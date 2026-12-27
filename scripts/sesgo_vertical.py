#!/usr/bin/env python
"""sesgo_vertical.py — Predicción, fijada antes de que llegue ningún punto anatómico, de la
componente vertical del TRE de R1, el registro por cortes del caso A, a partir del sesgo
vertical que el mismo registro tiene en el fantasma.

    uv run python scripts/sesgo_vertical.py prediccion --referencia <ejecución R1>

Protocolo, familia de variantes, regla y lectura: `docs/research/registro-sesgo-vertical.md`,
y la enmienda §11 de `docs/research/registro-caso-a-puntos-preregistro.md`. Este script solo
ejecuta lo que allí está fijado, **una sola vez**, desde un commit con el árbol limpio y los dos
documentos sin cambios. Se niega a pisar una salida que ya existe y a repetir desde cualquier
commit, y se niega si hay cualquier fichero en la carpeta de entregas de las observadoras, al
empezar o justo antes de escribir la predicción.

1. Carga R1 como `scripts/registro_navaja_arranques.py` (sin reingerir) y comprueba que la
   llamada del pipeline reproduce su pose (V0).
2. Lee de R1 su **muestreo**, que es entrada y no resultado: el paso en planta del campo y la
   altura de cada uno de sus cortes respecto a su plano oclusal.
3. Reconstruye con ese muestreo la familia fija de variantes de `fantasma_arcada` (las de la
   batería de `scripts/incertidumbre_arranque.py`, salvo F1 y F11), registra cada una como el
   pipeline y mide su sesgo vertical b: la media, sobre las coronas verdaderas, de la
   componente z (DICOM, +S) de corona registrada − corona verdadera.
4. Escribe la predicción: la mediana de b entre variantes y el intervalo [mín b, máx b].

**Convenio de signo, el mismo que el TRE vertical del pre-registro del TRE (§6, §11):**
vector = posición registrada − posición verdadera, en el marco del CBCT (DICOM LPS), y su
componente z, positiva hacia +S, que en la arcada superior es hacia la raíz. En los puntos
anatómicos: punto del escáner llevado al CBCT con el registro − punto del CBCT.

**Nada de la medida se imprime antes de quedar escrito**, y ninguna ruta de paciente llega a
las salidas: el `argv` se reconstruye de los argumentos ya interpretados, con cada ruta
sustituida por su papel, y el analizador no acepta abreviaturas. **No se corrige nada**: la
predicción no se resta de R1 ni de ningún registro.
"""

from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
import traceback
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))
sys.path.insert(0, str(RAIZ / "apps/agent-orchestrator/src"))
sys.path.insert(0, str(RAIZ / "scripts"))

import incertidumbre_arranque as ia  # noqa: E402
import registro_navaja_arranques as rn  # noqa: E402
from consistencia_registro import _sha  # noqa: E402
from fusion_agents.geometric import GeometricFusionAgent  # noqa: E402
from fusion_agents.por_cortes import banda, cortes, describe_cortes, motivos  # noqa: E402
from precision_registro import _git_rastrea  # noqa: E402

RESUMEN_EN = ("Runs the pre-registered prediction of the vertical component of case A's R1 "
              "landmark TRE from the slice registration's vertical bias on the synthetic "
              "phantom rebuilt with R1's sampling, before any landmark arrives.")

PROTOCOLO = "docs/research/registro-sesgo-vertical.md"
PREREGISTRO_TRE = "docs/research/registro-caso-a-puntos-preregistro.md"
DOCUMENTOS = (PROTOCOLO, PREREGISTRO_TRE)
"""§6: los dos documentos que fijan la predicción y su lectura; versionados y sin cambios."""

# =========================================================================== #
# Constantes del protocolo. El documento las fija; aquí solo se copian.
# =========================================================================== #
SALIDAS = "data/processed/sesgo-vertical"
"""§8: la carpeta de salidas, relativa a la copia principal; la ejecución lleva el commit."""
SUBCOMANDO = "prediccion"

CONTENEDOR_R1_SHA256 = "239e258e077d7b53a561740d67d8188705992dd00a3e992f38b5d05819f8034a"
COMMIT_R1 = "57eb021"
"""§2.1: R1 es `run-6` del caso A; los mismos valores que fijan la medida 3 y la nota de la
incertidumbre. Si allí cambiaran, este script se niega en vez de seguir a los otros."""

V0_MAX_MM = 0.01
"""§3.2: desplazamiento máximo de las coronas entre la pose reconstruida y la de R1."""

PASO_FINO_MM = 0.15
"""§2.2: la rejilla en z en la que caen los cortes del campo de R1 (la de su serie DICOM). Con
desenfoque, el fantasma se desenfoca en esta rejilla y luego se queda con los cortes de R1."""
TOLERANCIA_REJILLA_MM = 0.001
"""§3.3: lo más que puede separarse un corte de R1 de esa rejilla; si no, se detiene."""
DECIMALES_PLANTA = 3
"""§2.2: el paso en planta medido se redondea a milésimas de mm antes de dárselo al fantasma."""

FAMILIA_IDS = ("F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F12")
"""§2.3: las variantes de la batería que entran, en este orden. Fuera F1 (su muestreo y su
plano son los de la losa) y F11 (la boca inclinada mete error del plano dado en el sesgo)."""
FAMILIA: tuple[dict[str, Any], ...] = tuple(c for i in FAMILIA_IDS for c in ia.BATERIA
                                            if c["id"] == i)
"""§2.3: las configuraciones, copiadas de `BATERIA` tal cual (entran en la huella)."""
PARAMETROS_DE_MUESTREO = ("paso", "paso_z", "quita")
"""§2.3: lo único que se le quita a cada configuración; el resto, la anatomía, se queda."""

PUNTAS_FDI = (11, 13, 14, 16, 21, 23, 24, 26)
"""§3.4, descriptivo: los dientes de los puntos anatómicos. Su punta en el fantasma es el
vértice de corona verdadero más oclusal (menor z) de cada uno."""

FRASE_DENTRO = "compatible con el sesgo vertical del fantasma"
FRASE_FUERA = "el sesgo vertical del fantasma no explica la componente vertical de R1"
FRASE_ILEGIBLE = ("no legible: el desacuerdo vertical medio entre observadoras supera la "
                  "anchura del intervalo predicho")
FRASE_SIN_PREDICCION = "no se hace: no hay predicción"
"""§11 del pre-registro del TRE: la redacción fijada de la lectura."""

FUERA_DE_HUELLA = ("RAIZ",)


# =========================================================================== #
# El muestreo de R1
# =========================================================================== #
def _absolutas(campo: dict) -> np.ndarray:
    c = np.asarray(campo["centers"], dtype=np.float64)
    return c + np.asarray(campo.get("origin", np.zeros(3)), dtype=np.float64)


def alturas_de_corte(campo: dict) -> np.ndarray:
    """La altura de cada corte del campo, sin redondear: los cortes son los de
    `por_cortes.cortes` (z redondeada a milésimas) y de cada uno se toma la mediana de sus z."""
    z = _absolutas(campo)[:, 2]
    redondo = np.round(z, 3)
    unicos, inversa = np.unique(redondo, return_inverse=True)
    return np.array([float(np.median(z[inversa == i])) for i in range(len(unicos))])


def paso_en_planta(campo: dict, z_min: float, z_max: float) -> dict:
    """§2.2: el paso de la rejilla en planta, medido como lo mide `por_cortes` en cada corte (la
    mediana de la distancia al vecino más cercano), sobre los cortes de la banda; la mediana
    entre cortes, redondeada a `DECIMALES_PLANTA`."""
    centros = _absolutas(campo)
    redondo = np.round(centros[:, 2], 3)
    por_corte = {}
    for z in np.unique(redondo):
        if not z_min <= z <= z_max:
            continue
        xy = centros[redondo == z, :2]
        if len(xy) < 2:
            continue
        por_corte[float(z)] = float(np.median(cKDTree(xy).query(xy, k=2)[0][:, 1]))
    if not por_corte:
        raise ValueError("ningún corte de la banda tiene dos puntos: no se mide el paso")
    medido = float(np.median(list(por_corte.values())))
    return {"measured_mm": medido, "used_mm": round(medido, DECIMALES_PLANTA),
            "per_band_slice_mm": [por_corte[z] for z in sorted(por_corte)]}


def en_rejilla(relativas: np.ndarray, paso: float | None = None) -> tuple[np.ndarray, float]:
    """Las alturas llevadas a la rejilla de `paso` (`PASO_FINO_MM` si no se da) anclada en la
    primera, y lo más que se movió una. La rejilla es lo que deja desenfocar el fantasma antes
    de quedarse con los cortes."""
    paso = PASO_FINO_MM if paso is None else paso
    r = np.sort(np.asarray(relativas, dtype=np.float64))
    k = np.round((r - r[0]) / paso)
    llevadas = r[0] + paso * k
    return llevadas, float(np.abs(llevadas - r).max())


def muestreo_de(campo: dict, plano: float, arcada: str) -> dict:
    """§3.3: el muestreo de R1 en coordenadas del fantasma (plano oclusal en 0).

    `band_slices_preserved`: llevadas a la rejilla, caen en la banda **los mismos** cortes que
    en R1, no solo cuántos: cada uno a menos de `TOLERANCIA_REJILLA_MM` de su altura sin
    llevar."""
    z_min, z_max = banda(arcada, plano)
    alturas = alturas_de_corte(campo)
    redondas = cortes(_absolutas(campo))            # el mismo orden que `alturas`
    relativas = alturas - plano
    llevadas, residuo = en_rejilla(relativas)
    b0, b1 = banda(arcada, 0.0)
    en_banda = np.sort(llevadas[(llevadas >= b0) & (llevadas <= b1)])
    de_r1 = np.sort(relativas[(redondas >= z_min) & (redondas <= z_max)])
    serie = describe_cortes(redondas, z_min, z_max)
    mismos = bool(len(en_banda) == len(de_r1) == serie["slices_in_band"]
                  and np.allclose(en_banda, de_r1, rtol=0, atol=TOLERANCIA_REJILLA_MM))
    return {"occlusal_plane_mm": float(plano), "arch": arcada, "n_slices": int(len(alturas)),
            "relative_slices_mm": [float(z) for z in llevadas],
            "relative_band_slices_mm": [float(z) for z in en_banda],
            "r1_band_slices_minus_plane_mm": [float(z) for z in de_r1],
            "fine_grid_mm": PASO_FINO_MM, "max_snap_mm": residuo,
            "snap_tolerance_mm": TOLERANCIA_REJILLA_MM,
            "on_grid": bool(residuo <= TOLERANCIA_REJILLA_MM),
            "band_slices_preserved": mismos,
            "series": serie, "in_plane_step": paso_en_planta(campo, z_min, z_max)}


def con_muestreo(config: dict[str, Any], muestreo: dict) -> dict[str, Any]:
    """§2.3: la configuración `config` de la batería con el muestreo de R1: sin `paso`,
    `paso_z` ni `quita`, y con el paso en planta, la rejilla fina y los cortes de R1."""
    campo = {k: v for k, v in config["campo"].items() if k not in PARAMETROS_DE_MUESTREO}
    return {**config, "id": f"{config['id']}-A",
            "campo": {**campo, "paso": muestreo["in_plane_step"]["used_mm"],
                      "paso_z": muestreo["fine_grid_mm"],
                      "cortes_z": tuple(muestreo["relative_slices_mm"])}}


# =========================================================================== #
# El sesgo de cada variante
# =========================================================================== #
def cortes_de_banda(campo: dict, plano: float, arcada: str = "upper") -> list[float]:
    z_min, z_max = banda(arcada, plano)
    vistos = cortes(_absolutas(campo))
    return [float(z - plano) for z in vistos if z_min <= z <= z_max]


SERIE_COMPARADA = ("slices_in_band", "max_gap_mm", "sparse")
"""§3.4: lo que la descripción de la serie (`describe_cortes`) de cada variante tiene que
compartir con la de R1 para que el fantasma reproduzca su muestreo. El paso mediano de toda la
serie se escribe al lado pero no se exige: el fantasma no tiene tejido en todas las alturas de
R1, y los cortes vacíos no cuentan como cortes."""


def compara_serie(informe: dict, serie_r1: dict) -> dict:
    """§3.4: la descripción de la serie de una variante frente a la de R1."""
    return {"compared": {k: [informe.get(k), serie_r1.get(k)] for k in SERIE_COMPARADA},
            "median_step_mm_descriptive": [informe.get("median_step_mm"),
                                           serie_r1.get("median_step_mm")],
            "matches": all(informe.get(k) == serie_r1.get(k) for k in SERIE_COMPARADA)}


def mismos_cortes(a: Sequence[float], b: Sequence[float]) -> bool:
    """Las mismas alturas, a la milésima de mm con que `por_cortes` distingue los cortes."""
    x, y = np.sort(np.round(a, 3)), np.sort(np.round(b, 3))
    return bool(len(x) == len(y) and np.allclose(x, y, rtol=0, atol=1e-9))


def diferencia(P: np.ndarray, V: np.ndarray, verdad: np.ndarray) -> np.ndarray:
    """§3.4 y §4: posición registrada − posición verdadera, en el marco del CBCT. `P` lleva el
    escáner al CBCT (la inversa de `reg.ct_to_ios`); z positiva hacia +S, hacia la raíz en la
    arcada superior."""
    return rn.aplica(P, V) - verdad


def sesgo(dif: np.ndarray) -> dict:
    """§3.4: lo que se escribe del error de las coronas verdaderas (`dif`, registrada −
    verdadera, en el marco del CBCT)."""
    norma = np.linalg.norm(dif, axis=1)
    return {"n_crown_vertices": int(len(dif)),
            "vertical_mean_mm": float(dif[:, 2].mean()),
            "vertical_median_mm": float(np.median(dif[:, 2])),
            "horizontal_median_mm": float(np.median(np.linalg.norm(dif[:, :2], axis=1))),
            "median_mm": float(np.median(norma)), "p95_mm": float(np.percentile(norma, 95)),
            "max_mm": float(norma.max())}


def puntas(dif: np.ndarray, verdad: np.ndarray, etq: np.ndarray) -> dict:
    """§3.4, descriptivo: la componente vertical en la punta de cada diente de `PUNTAS_FDI`
    (su vértice de corona verdadero de menor z) y su media. No entra en la predicción."""
    por_diente = {}
    for fdi in PUNTAS_FDI:
        i = np.flatnonzero(etq == fdi)
        if len(i):
            por_diente[str(fdi)] = float(dif[i[np.argmin(verdad[i, 2])], 2])
    return {"per_tooth_mm": por_diente, "missing": [f for f in PUNTAS_FDI
                                                    if str(f) not in por_diente],
            "mean_mm": float(np.mean(list(por_diente.values()))) if por_diente else None}


def evalua_variante(config: dict[str, Any], banda_esperada: Sequence[float],
                    serie_r1: dict | None = None) -> dict:
    """§3.4: una variante. Construye, comprueba que sus cortes de la banda son los de R1,
    prepara como el pipeline (sin la medida de arranque, que no cambia la pose), comprueba que
    la descripción de su serie es la de R1 (`serie_r1`, si se da) y mide."""
    f = ia.construye(config)
    if f.plano is None:
        raise ValueError("la variante no da el plano: la familia lo fija en 0 (§2.2)")
    vistos = cortes_de_banda(f.campo, f.plano)
    if not mismos_cortes(vistos, banda_esperada):
        raise ValueError(f"los cortes de la banda del fantasma ({np.round(vistos, 3).tolist()})"
                         " no son los de R1")
    corona, destino, reg, informe = ia.prepara(f.campo, f.hu, f.V, f.etq,
                                               mide_arranque=False, plano=f.plano)
    if reg.arcada != "upper":
        raise ValueError("el fantasma es un maxilar y la base anatómica dice otra cosa")
    frente = None if serie_r1 is None else compara_serie(informe, serie_r1)
    if frente is not None and not frente["matches"]:
        raise ValueError(f"la serie del fantasma no es la de R1: {frente['compared']}")
    r = reg(corona, destino)
    P = rn.pose_de(r)
    dif = diferencia(P, f.V[f.corona], f.verdad[f.corona])
    return {"config": config, "registered": True, "pose": P, **rn._fila_registro(r),
            "band_slices_mm": vistos, "series_vs_r1": frente,
            "n_labelled_crown_vertices": int(len(corona)),
            "bias": sesgo(dif),
            "tips_descriptive": puntas(dif, f.verdad[f.corona], f.etq[f.corona]),
            "preparation_report": informe, "gate_reasons": motivos(informe)}


def evalua_familia(familia: Sequence[dict[str, Any]], muestreo: dict, salida: Path,
                   meta: dict) -> list[dict]:
    """Cada variante, en orden, con su JSON escrito antes de pasar a la siguiente. Una que
    lanza cualquier `Exception` se escribe con su tipo, mensaje y traza, y se sigue; deja la
    familia incompleta y sin predicción (§3.5). Una interrupción no se captura."""
    filas = []
    for base in familia:
        config = con_muestreo(base, muestreo)
        try:
            fila = evalua_variante(config, muestreo["relative_band_slices_mm"],
                                   muestreo.get("series"))
        except Exception as exc:  # noqa: BLE001 — §3.5: se escribe y se sigue
            fila = {"config": config, "registered": False, "error_type": type(exc).__name__,
                    "message": str(exc), "traceback": traceback.format_exc()}
        rn.escribe_etapa(salida, config["id"], fila, meta)
        filas.append(fila)
        print(f"· {config['id']}: " + ("hecha" if fila["registered"] else
                                       f"no se registra ({fila['error_type']})"))
    return filas


def prediccion_de(filas: Sequence[dict]) -> dict:
    """§3.5: la predicción, si y solo si registran todas las variantes de la familia.

    Punto = mediana de b (`vertical_mean_mm`) entre variantes; intervalo = [mín b, máx b]."""
    fallidas = [f["config"]["id"] for f in filas if not f["registered"]]
    por_variante = {f["config"]["id"]: f["bias"]["vertical_mean_mm"]
                    for f in filas if f["registered"]}
    base = {"statistic": "b = mean over true crown vertices of the z component (DICOM, +S) "
                         "of registered crown - true crown; positive = toward the root in "
                         "the upper arch",
            "n_variants": len(filas), "failed": fallidas,
            "per_variant_mm": por_variante,
            "per_variant_median_mm": {f["config"]["id"]: f["bias"]["vertical_median_mm"]
                                      for f in filas if f["registered"]}}
    if fallidas or not filas:
        return {**base, "prediction": None,
                "reason": "no todas las variantes de la familia registran: sin predicción, y "
                          "la lectura de §11 no se hace (§3.5)"}
    b = np.array(list(por_variante.values()))
    return {**base, "prediction": {"point_mm": float(np.median(b)),
                                   "interval_mm": [float(b.min()), float(b.max())],
                                   "width_mm": float(b.max() - b.min())},
            "reason": None}


def lectura(media_vertical_mm: float | None, prediccion: dict | None, *,
            observadoras: int, desacuerdo_vertical_mm: float | None = None) -> dict:
    """§11 del pre-registro del TRE: la lectura descriptiva de R1, con la redacción fijada.

    `media_vertical_mm`: la media, entre los puntos comunes, de la componente z (DICOM, +S)
    del TRE de R1 (punto del escáner llevado al CBCT − punto del CBCT), sobre el punto medio
    de las dos observadoras; con una sola entrega, el de esa observadora. `prediccion`: el
    bloque `prediction` de `prediccion.json` (o `None`). `desacuerdo_vertical_mm`: la media,
    entre los puntos comunes, de |Δz| entre las dos observadoras en el CBCT. Los valores se
    comparan sin redondear; los extremos del intervalo cuentan como dentro."""
    conforme = observadoras == 2
    salida: dict[str, Any] = {"conformant": conforme, "observers": observadoras,
                              "mean_vertical_mm": media_vertical_mm, "prediction": prediccion,
                              "vertical_disagreement_mm": desacuerdo_vertical_mm,
                              "readable": None, "inside": None}
    if prediccion is None or media_vertical_mm is None:
        return {**salida, "reading": FRASE_SIN_PREDICCION}
    if conforme:
        if desacuerdo_vertical_mm is None:
            raise ValueError("con dos observadoras hace falta su desacuerdo vertical")
        if desacuerdo_vertical_mm > prediccion["width_mm"]:
            return {**salida, "readable": False, "reading": FRASE_ILEGIBLE}
        salida["readable"] = True
    lo, hi = prediccion["interval_mm"]
    dentro = bool(lo <= media_vertical_mm <= hi)
    frase = FRASE_DENTRO if dentro else FRASE_FUERA
    if not conforme:
        frase += " (no conforme al protocolo: una sola observadora)"
    return {**salida, "inside": dentro, "reading": frase}


# =========================================================================== #
# R1: V0 y el muestreo
# =========================================================================== #
def anotaciones_vacias(carpeta: Path) -> bool:
    """§6: la misma guarda que al empezar (`rn.comprueba_anotaciones`), como valor."""
    try:
        rn.comprueba_anotaciones(carpeta)
    except SystemExit:
        return False
    return True


def ejecuta(datos: rn.Datos, salida: Path, meta: dict, anotaciones: Path) -> dict:
    corona, destino, reg, informe = rn.prepara_a(datos.campo, datos.hu, datos.V, datos.etq)
    if reg.arcada != "upper":
        raise SystemExit("El caso A es un maxilar y la base anatómica dice otra cosa.")
    r = reg(corona, destino)
    T0 = rn.pose_de(r)
    v0 = float(rn.desplazamiento(T0, datos.T_ref, corona).max())
    rn.escribe_etapa(salida, "V0", {"pass": v0 <= V0_MAX_MM, "max_mm": v0,
                                    "limit_mm": V0_MAX_MM, "pose": T0,
                                    "reference_pose": datos.T_ref, **rn._fila_registro(r),
                                    "preparation_report": informe}, meta)
    print(f"· V0: máx {v0:.2e} mm (límite {V0_MAX_MM})")
    if v0 > V0_MAX_MM:
        return {"aborted": "V0", "stages": ["V0"]}

    muestreo = muestreo_de(datos.campo, float(reg.plano), reg.arcada)
    # Registro de coherencia, no una guarda: sale de las mismas entradas que el informe de V0,
    # así que coincide por construcción (§3.3).
    muestreo["matches_preparation_report"] = bool(
        muestreo["series"] == {k: informe[k] for k in muestreo["series"]})
    rn.escribe_etapa(salida, "muestreo", muestreo, meta)
    if not (muestreo["on_grid"] and muestreo["band_slices_preserved"]):
        print("· muestreo: no se puede reproducir en el fantasma; se detiene sin predecir")
        return {"aborted": "muestreo", "stages": ["V0", "muestreo"]}
    print(f"· muestreo: {muestreo['n_slices']} cortes, "
          f"{len(muestreo['relative_band_slices_mm'])} en la banda")

    filas = evalua_familia(FAMILIA, muestreo, salida, meta)
    etapas = ["V0", "muestreo"] + [f["config"]["id"] for f in filas]
    # §6: la guarda de entregas otra vez, justo antes de escribir la predicción. Una entrega
    # que llega durante la ejecución deja la ejecución sin predicción, no con una predicción
    # que diría haberse hecho antes de ningún punto.
    final = {"at": datetime.now(UTC).isoformat(), "empty": anotaciones_vacias(anotaciones)}
    if not final["empty"]:
        print("· entregas: ha llegado algún fichero durante la ejecución; no se predice")
        return {"aborted": "anotaciones", "stages": etapas, "annotations_final_check": final}
    p = prediccion_de(filas)
    rn.escribe_etapa(salida, "prediccion", {
        "schema": "histora-sesgo-vertical/1.0", **p,
        "sign_convention": "TRE vector = registered scanner landmark in the CBCT frame - "
                           "CBCT landmark (DICOM LPS); vertical = its z, positive toward +S "
                           "(toward the root in the upper arch)",
        "reading_rule": "§11 of " + PREREGISTRO_TRE,
        "correction_applied": False}, meta)
    if p["prediction"] is None:
        print(f"· predicción: ninguna ({', '.join(p['failed'])} no registran)")
    else:
        q = p["prediction"]
        print(f"· predicción: {q['point_mm']:+.3f} mm, intervalo "
              f"[{q['interval_mm'][0]:+.3f}, {q['interval_mm'][1]:+.3f}] mm")
    return {"stages": etapas + ["prediccion"], "annotations_final_check": final}


# =========================================================================== #
# Disciplina: huellas, guardas, salidas
# =========================================================================== #
def huella_constantes() -> dict:
    """§8: sha256 de los valores resueltos de las constantes de los módulos que registran, del
    fantasma, de `incertidumbre_arranque` (la batería y el movimiento del escáner) y propias."""
    por_modulo = {m: rn.valores_resueltos(vars(importlib.import_module(m)))
                  for m in rn.MODULOS_HUELLA}
    por_modulo["fantasma_arcada"] = rn.valores_resueltos(vars(ia.fantasma_arcada()))
    por_modulo["incertidumbre_arranque"] = rn.valores_resueltos(vars(ia),
                                                                excluye=ia.FUERA_DE_HUELLA)
    propias = rn.valores_resueltos(globals(), excluye=FUERA_DE_HUELLA)
    return {"sha256": rn._huella(por_modulo),
            "per_module_sha256": {m: rn._huella(v) for m, v in por_modulo.items()},
            "values": por_modulo, "script_sha256": rn._huella(propias),
            "script_values": propias}


def checkout_principal() -> Path:
    return rn.checkout_principal()


def _revision() -> dict:
    return rn._revision()


def _entorno() -> dict:
    return rn._entorno()


def _documento_sin_cambios(ruta: str) -> bool:
    """`git diff --quiet HEAD -- <ruta>`: ni cambios en el árbol ni en el índice."""
    try:
        return subprocess.run(["git", "diff", "--quiet", "HEAD", "--", ruta], cwd=RAIZ,
                              capture_output=True).returncode == 0
    except OSError:
        return False


def _blob(ruta: str) -> str:
    return subprocess.run(["git", "rev-parse", f"HEAD:{ruta}"], cwd=RAIZ, check=True,
                          capture_output=True, text=True).stdout.strip()


def comprueba_documentos() -> list[dict]:
    """§6: los dos documentos están versionados y sin cambios; se guarda el blob de cada uno."""
    salida = []
    for ruta in DOCUMENTOS:
        if not _git_rastrea(ruta):
            raise SystemExit(f"{ruta} no está en git: se fija antes de medir (§6).")
        if not _documento_sin_cambios(ruta):
            raise SystemExit(f"{ruta} tiene cambios sin confirmar: se mide desde el commit "
                             "que lo fija (§6).")
        salida.append({"path": ruta, "git_blob": _blob(ruta)})
    return salida


def comprueba_r1(referencia: Path) -> tuple[Path, dict]:
    """§2.1: R1 es la fijada, o no se ejecuta (commit, árbol limpio y sha256 del contenedor)."""
    if ia.CONTENEDOR_R1_SHA256 != CONTENEDOR_R1_SHA256 or ia.COMMIT_R1 != COMMIT_R1:
        raise SystemExit("La nota de la incertidumbre ya no apunta a R1: no se sigue.")
    return ia.comprueba_r1(referencia)


def salida_de(git_head: str) -> Path:
    """`<copia principal>/data/processed/sesgo-vertical/<commit[:12]>`."""
    return checkout_principal() / SALIDAS / git_head[:12]


def argv_registrado(args: argparse.Namespace) -> list[str]:
    """§8: los argumentos ya interpretados, con cada ruta sustituida por su papel."""
    return ["scripts/sesgo_vertical.py", str(args.sub), "--referencia", "<referencia>"]


def analizador() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    sub = ap.add_subparsers(dest="sub", required=True)
    p = sub.add_parser(SUBCOMANDO, allow_abbrev=False,
                       help="La predicción de la componente vertical del TRE de R1.")
    p.add_argument("--referencia", type=Path, required=True,
                   help="La ejecución R1: con run-record.json, artifacts/ y export/*.uos.")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    args = analizador().parse_args(argv[1:])

    # --- Disciplina, antes de tocar ningún dato (§6, §8).
    codigo = _revision()
    if codigo["git_head"] is None or codigo["git_dirty"]:
        raise SystemExit("El árbol de código está sucio (o no hay git): la predicción se "
                         "ejecuta desde un commit limpio (§6).")
    documentos = comprueba_documentos()
    anotaciones = checkout_principal() / rn.ANOTACIONES
    rn.comprueba_anotaciones(anotaciones)
    comprobada = datetime.now(UTC).isoformat()
    salida = salida_de(codigo["git_head"])
    previas = sorted(p.name for p in salida.parent.iterdir()) if salida.parent.is_dir() else []
    if salida.exists() or previas:
        raise SystemExit(f"ya existe una ejecución ({', '.join(previas)}): la predicción no se "
                         "pisa ni se repite desde otro commit (§6).")
    referencia = args.referencia.expanduser()
    contenedor, de_referencia = comprueba_r1(referencia)

    registro: dict[str, Any] = {
        "schema": "histora-run-record/1.0", "script": "scripts/sesgo_vertical.py",
        "subcommand": args.sub, "status": "running", "argv": argv_registrado(args),
        "output": f"{SALIDAS}/{salida.name}", "protocol": documentos, "code": codigo,
        "environment": _entorno(),
        "agents": {GeometricFusionAgent.name: GeometricFusionAgent.version},
        "constants": None, "inputs": None,
        # §6: vacía al empezar; la segunda comprobación, justo antes de escribir la
        # predicción, se añade al terminar.
        "annotations_guard": {"path": rn.ANOTACIONES, "empty": True,
                              "checks": [{"at": comprobada, "empty": True}]},
        "started_at": datetime.now(UTC).isoformat(), "finished_at": None,
        "scope": "A prediction of the vertical component of case A's R1 landmark TRE from the "
                 "slice registration's vertical bias on a synthetic phantom with R1's "
                 "sampling. Not a correction, not accuracy, not clinical validation.",
    }
    salida.mkdir(parents=True)
    rn.escribe_registro(salida, registro)

    estado: str = "error"
    tipo_error: str | None = "desconocido"
    resultado: dict = {}
    try:
        huellas = huella_constantes()
        meta: dict[str, Any] = {"protocol": documentos, "code": codigo,
                                "constants_sha256": huellas["sha256"],
                                "script_constants_sha256": huellas["script_sha256"]}
        registro["constants"] = huellas
        datos = rn.carga_referencia(referencia, contenedor, de_referencia or {})
        registro.update({"inputs": {**datos.entradas,
                                    "phantom_sha256": _sha(RAIZ / ia.FANTASMA)},
                         "teeth": rn.declara_dientes("A", datos.etq)})
        meta["inputs"] = {k: v for k, v in registro["inputs"].items() if k.endswith("sha256")}
        rn.escribe_registro(salida, registro)
        resultado = ejecuta(datos, salida, meta, anotaciones)
        estado, tipo_error = ("aborted" if "aborted" in resultado else "ok"), None
    except BaseException as exc:
        tipo_error = type(exc).__name__
        raise
    finally:
        final = resultado.pop("annotations_final_check", None)
        if final is not None:
            registro["annotations_guard"]["checks"].append(final)
            registro["annotations_guard"]["empty"] = bool(final["empty"])
        registro.update(resultado)
        registro["status"] = estado
        registro["error_type"] = tipo_error
        registro["finished_at"] = datetime.now(UTC).isoformat()
        registro["outputs"] = {p.name: _sha(p) for p in sorted(salida.glob("*.json"))
                               if p.name != "run-record.json"}
        rn.escribe_registro(salida, registro)
    if "aborted" in resultado:
        print(f"Se detiene en {resultado['aborted']} sin predecir; la causa va en una enmienda.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
