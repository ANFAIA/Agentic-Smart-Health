#!/usr/bin/env python
"""dispersion_semilla.py — ¿Cubre la dispersión con la semilla que declara ahora el camino
clásico del registro el error de corona verdadero del fantasma denso? Y la que declara para
el caso B.

    uv run python scripts/dispersion_semilla.py fantasma
    uv run python scripts/dispersion_semilla.py b --referencia <ejecución de referencia de B>

Protocolo, batería, criterios y lectura: `docs/research/registro-dispersion-semilla.md`. Este
script solo ejecuta lo que allí está fijado, **una vez por subcomando**, desde un commit con el
árbol limpio y el documento sin cambios. Se niega a pisar una salida que ya existe y a repetir
un subcomando que ya tiene salida desde cualquier commit.

**La dispersión declarada** es la que `fusion_agents.semilla.prepara_clasico` deja en
`informe["seed_spread_mm"]`, redondeada como la ve el gate: el desplazamiento de las coronas
del escáner entre la pose del pipeline (semilla 0) y las de las semillas 1…8. La primaria es
su mediana, U_semilla. **Es precisión**: no ve un sesgo que compartan todas las poses.

- `fantasma`: la batería fija de series densas sobre `fantasma_arcada`, que tiene verdad. Por
  configuración, el error verdadero E de las coronas frente a U_semilla, y si la pose es la
  misma con la medida encendida y apagada (P1). P1, P2 y P4 en `criterios.json`, con la razón
  de tiempos del fantasma solo descriptiva.
- `b`: carga la referencia del caso B como `scripts/registro_navaja_arranques.py` (sin
  reingerir), comprueba que la llamada del pipeline la reproduce (V0), que la medida no mueve
  la pose (P1), cuánto tiempo le añade (P3) y que lo declarado es finito (P4), y escribe la
  dispersión declarada con las líneas del gate y su comparación con la medida 3 (P5,
  descriptiva).

Si la declaración se queda encendida lo decide `decision_de_envio`, que junta las dos partes:
P1 y P4 del fantasma (`criterios.json`) y P1, P3 y P4 de B (`declaracion.json`).

**Nada de la medida se imprime antes de quedar escrito**, y ninguna ruta de paciente llega a
las salidas: el `argv` se reconstruye de los argumentos ya interpretados, con cada ruta
sustituida por su papel, y el analizador no acepta abreviaturas.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import subprocess
import sys
import time
import traceback
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))
sys.path.insert(0, str(RAIZ / "apps/agent-orchestrator/src"))
sys.path.insert(0, str(RAIZ / "scripts"))

import registro_navaja_arranques as rn  # noqa: E402
from consistencia_registro import _sha  # noqa: E402
from fusion_agents.geometric import GeometricFusionAgent  # noqa: E402
from fusion_agents.preparacion import BARRIDO_OBJETIVO, HU_CORONA  # noqa: E402
from fusion_agents.registration import icp  # noqa: E402
from fusion_agents.semilla import (  # noqa: E402
    N_SEMILLAS_DISPERSION,
    VUELTA_SEMILLA_MM,
    motivos,
    prepara_clasico,
    semillas_de_dispersion,
)
from registro_navaja_arranques import _git_rastrea  # noqa: E402

RESUMEN_EN = ("Runs the pre-registered check of whether the seed spread the classic "
              "scan-to-CBCT registration now declares covers the true crown error on a dense "
              "synthetic phantom, and declares it for case B.")

PROTOCOLO = "docs/research/registro-dispersion-semilla.md"

# =========================================================================== #
# Constantes del protocolo. El documento las fija; aquí solo se copian.
# =========================================================================== #
SALIDAS = "data/processed/dispersion-semilla"
"""§8: la carpeta de salidas, relativa a la copia principal; cada una lleva el commit."""
FANTASMA = "packages/fusion-agents/tests/fantasma_arcada.py"
"""El fantasma con verdad. Vive con los tests de `fusion-agents` y se carga por su ruta."""

CONTENEDOR_B_SHA256 = "c1baaf680771b675fe83e74be473fb0c377920a5dd0b333197ad0cabd06d82f7"
COMMIT_B = "eef9d27"
"""§2.2: la referencia del caso B de la medida 3. Si allí cambiara, este script se niega en
vez de seguir al otro."""

ARCADA_FANTASMA = "maxilar"
"""§2.1: el escaneo del fantasma es `escaneo_superior`; en el pipeline la arcada sale del
nombre del fichero."""
DOS_ARCADAS = True
"""§2.1 y §3.3: lo que pasa `caso_completo.py` a `fuse`, y con lo que se registró el caso B."""

V0_MAX_MM = 0.01
"""§3.3: desplazamiento máximo de las coronas entre la pose reconstruida y la de referencia."""
P1_MAX_MM = 0.0
"""§4: la pose con la medida de la semilla es la misma que sin ella, sin tolerancia."""
P2_FRACCION = 0.8
"""§4: E ≤ U_semilla en al menos esta fracción, redondeada hacia arriba, de `GRUPO_P2`."""
P3_LIMITE_S = 120.0
"""§4, P3 sobre B: segundos que la medida puede añadir a `prepara_clasico` (mínimo de dos con
ella menos mínimo de dos sin ella). Un presupuesto de ingeniería, no una prueba científica."""
ORDEN_P3 = (False, True, False, True)
"""§3.3: el orden fijo de las cuatro llamadas cronometradas en B (`mide_semilla`), después de
una llamada sin la medida que calienta y no se cronometra."""

MEDIDA3_B_MEDIANAS_MM = (0.56, 2.09, 1.76, 0.82, 0.31, 0.63, 10.64, 25.61)
"""§5, P5: la mediana del desplazamiento de las coronas respecto a T₀ de los registros
completos desde cero de la medida 3 con las semillas 1…8 (`navaja.json`), a 0,01 mm. Ya vista."""
MEDIDA3_B_VUELTAS = (7, 8)
"""§5, P5: las semillas de 1…8 que la medida 3 dio por vuelta (mediana > 5 mm)."""
MEDIDA3_B_TASA = (7, 20)
"""§5, P5: vueltas y registros completos desde cero de la medida 3 en el caso B."""

MOVIMIENTO_ESCANER = {"eje": (0.3, 1.0, 0.2), "grados": 97.0,
                      "traslacion_mm": (40.0, -12.0, 80.0)}
"""§2.1: el escáner está en su propio marco, `fichero = R·mundo + t`."""

LOSA_DENSA = {"paso": 0.4, "z_desde": -3.0, "z_hasta": 9.0, "paso_z": 0.45,
              "losa_x": (-30.0, 30.0), "losa_y": (30.0, 46.0), "losa_z": 0.15, "hu": 2200.0,
              "origen": (3.0, -2.0, 1.5)}
"""§2.1, D1: las coronas en cortes de −3 a 9 mm, y una losa de esmalte lejos de la arcada para
que el plano salga del modo, como en el pipeline."""

_DENSA_08 = {"paso": 0.4, "paso_z": 0.8}
_DENSA_045 = {"paso": 0.4, "paso_z": 0.45, "raices": "realistas"}
_CAPA = {**_DENSA_045, "esmalte": "capa", "desenfoque_mm": 0.18}

BATERIA: tuple[dict[str, Any], ...] = (
    {"id": "D1", "campo": "losa_densa", "escaneo": {}, "plano": None, "objetivos": 1},
    {"id": "D2", "campo": _DENSA_08, "escaneo": {}, "plano": 0.0, "objetivos": 2},
    {"id": "D3", "campo": _DENSA_045, "escaneo": {}, "plano": 0.0, "objetivos": 2},
    {"id": "D4", "campo": _CAPA, "escaneo": {}, "plano": 0.0, "objetivos": 5},
    {"id": "D5", "campo": {**_CAPA, "oclusion": "sobremordida"}, "escaneo": {}, "plano": 0.0,
     "objetivos": 5},
    {"id": "D6", "campo": _CAPA,
     "escaneo": {"encia": "cuello", "corona": "corta", "desborde_mm": 0.0}, "plano": 0.0,
     "objetivos": 5},
    {"id": "D7", "campo": _CAPA,
     "escaneo": {"encia": "cuello", "corona": "corta", "desborde_mm": 1.0}, "plano": 0.0,
     "objetivos": 5},
    {"id": "D8", "campo": _CAPA,
     "escaneo": {"encia": "cuello", "corona": "corta", "desborde_mm": 3.0}, "plano": 0.0,
     "objetivos": 5},
    {"id": "D9", "campo": _DENSA_045,
     "escaneo": {"encia": "cuello", "corona": "corta", "desborde_mm": 3.0}, "plano": 0.0,
     "objetivos": 2},
    {"id": "D10", "campo": _CAPA,
     "escaneo": {"encia": "cuello", "corona": "normal", "desborde_mm": 3.0}, "plano": 0.0,
     "objetivos": 5},
    {"id": "D11", "campo": {**_DENSA_08, "inclinacion": {"eje": (1.0, 0.0, 0.0),
                                                       "grados": 10.0}},
     "escaneo": {}, "plano": 0.0, "objetivos": 2},
    {"id": "D12", "campo": {**_DENSA_045, "esmalte": "cascara", "dentina": 1200.0},
     "escaneo": {}, "plano": 0.0, "objetivos": 2},
)
"""§2.1: la batería fija. Es la de `docs/research/registro-incertidumbre-arranque.md` (F1…F12)
sin el hueco: la misma anatomía, los mismos escaneos y el mismo plano, con todos los cortes de la
rejilla. `campo` son los argumentos de `fantasma_arcada.campo_cbct` (o `"losa_densa"`, ver
`LOSA_DENSA`); `escaneo`, los de `escaneo_superior`; `plano`, el que se pasa a
`nubes_para_registro` (`None`: el modo del esmalte, como en el pipeline).

`objetivos` (§2.3, descriptivo): cuántos objetivos distintos puede elegir el árbitro entre los
cinco umbrales de `BARRIDO_OBJETIVO`, deducido de los valores que da `campo_cbct`. No cambia
el grupo de P2; el script lo vuelve a contar y lo informa."""

GRUPO_P2 = tuple(c["id"] for c in BATERIA)
"""§2.3, §4: P2 se lee en TODA la batería. Ninguna configuración tiene U_semilla = 0 por
construcción: las dos escalas gruesas de `icp` submuestrean siempre con la semilla, y todos
los escaneos tienen más vértices que `MUESTRA`."""


def minimo_cubiertas(n: int) -> int:
    """§4: el 80 % de `n`, redondeado hacia arriba, como entero (12 → 10)."""
    return math.ceil(round(P2_FRACCION * n, 9))


P2_MINIMO = minimo_cubiertas(len(GRUPO_P2))
"""§4: cuántas de `GRUPO_P2` tienen que quedar cubiertas: 10 de las 12."""

MODULOS_HUELLA = (*rn.MODULOS_HUELLA, "fusion_agents.semilla")
"""§8: los de la medida 3 más el de la semilla."""
FUERA_DE_HUELLA = ("RAIZ",)

CLAVES_DE_LA_MEDIDA = ("seed_spread_mm", "sin_dispersion_semilla")
"""§3.2, P1: lo único que la medida añade al informe."""

MINIMO_ARBITRO = 500
"""El mínimo de gaussianas de un candidato del árbitro (literal en `_objetivo_por_arbitro`).
Solo para contar `objetivos` (descriptivo)."""


# =========================================================================== #
# El fantasma
# =========================================================================== #
def fantasma_arcada() -> ModuleType:
    """`fantasma_arcada`, cargado por su ruta (no es un paquete) y una sola vez."""
    if "fantasma_arcada" in sys.modules:
        return sys.modules["fantasma_arcada"]
    spec = importlib.util.spec_from_file_location("fantasma_arcada", RAIZ / FANTASMA)
    if spec is None or spec.loader is None:
        raise SystemExit(f"No se puede cargar {FANTASMA}.")
    modulo = importlib.util.module_from_spec(spec)
    sys.modules["fantasma_arcada"] = modulo
    spec.loader.exec_module(modulo)
    return modulo


@dataclass
class Fantasma:
    """Una configuración construida. `verdad` es dónde está cada vértice de `V` en el CBCT."""

    campo: dict[str, np.ndarray]
    hu: np.ndarray
    V: np.ndarray
    etq: np.ndarray
    corona: np.ndarray
    verdad: np.ndarray
    plano: float | None


def _campo_losa_densa(fa: ModuleType) -> tuple[dict[str, np.ndarray], np.ndarray]:
    p = LOSA_DENSA
    gx, gy = np.meshgrid(np.arange(-32, 32, p["paso"]), np.arange(-16, 20, p["paso"]),
                         indexing="ij")
    xy = np.c_[gx.ravel(), gy.ravel()]
    sup, fs = fa.centros_coronas("upper")
    inf, fi = fa.centros_coronas("lower")
    capas = []
    for z in np.round(np.arange(p["z_desde"], p["z_hasta"], p["paso_z"]), 3):
        q = np.c_[xy, np.full(len(xy), z)]
        capas.append(q[fa._dentro(q, sup, fs, True) | fa._dentro(q, inf, fi, False)])
    lx, ly = np.meshgrid(np.arange(*p["losa_x"], p["paso"]), np.arange(*p["losa_y"], p["paso"]),
                         indexing="ij")
    capas.append(np.c_[lx.ravel(), ly.ravel(), np.full(lx.size, p["losa_z"])])
    c = np.vstack(capas)
    origen = np.asarray(p["origen"], dtype=np.float64)
    return ({"centers": (c - origen).astype(np.float32), "origin": origen},
            np.full(len(c), p["hu"]))


def campo_de(config: dict[str, Any]) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Solo el campo de `config`: `(campo, hu, inclinacion)`, sin escanear.

    `inclinacion` es la matriz con la que se giró la boca (la identidad si no se giró); la
    batería la guarda como eje y grados para que entre en la huella."""
    fa = fantasma_arcada()
    if config["campo"] == "losa_densa":
        campo, hu = _campo_losa_densa(fa)
        return campo, hu, np.eye(3)
    argumentos = dict(config["campo"])
    inclinacion = np.eye(3)
    if "inclinacion" in argumentos:
        giro = argumentos.pop("inclinacion")
        inclinacion = fa.rotacion(np.asarray(giro["eje"]), giro["grados"])
        argumentos["inclinacion"] = inclinacion
    campo, hu = fa.campo_cbct(**argumentos)
    return campo, hu, inclinacion


def construye(config: dict[str, Any]) -> Fantasma:
    """`config` de `BATERIA`, con el escáner en su propio marco."""
    fa = fantasma_arcada()
    campo, hu, inclinacion = campo_de(config)
    Vw, _, etq = fa.escaneo_superior(**config["escaneo"])
    # La corona verdadera: el mismo escaneo sin desborde (el desborde solo cambia etiquetas).
    sin_desborde = {**config["escaneo"], **({"desborde_mm": 0.0}
                                             if "desborde_mm" in config["escaneo"] else {})}
    Vw0, _, etq0 = fa.escaneo_superior(**sin_desborde)
    if not np.array_equal(Vw, Vw0):
        raise ValueError("el desborde cambió los vértices del escaneo, no solo las etiquetas")
    m = MOVIMIENTO_ESCANER
    rot = fa.rotacion(np.asarray(m["eje"]), m["grados"])
    return Fantasma(campo=campo, hu=hu,
                    V=fa.mueve(Vw, rot, np.asarray(m["traslacion_mm"])),
                    etq=np.asarray(etq, dtype=np.int64), corona=np.asarray(etq0) > 0,
                    verdad=fa.mueve(Vw, inclinacion, np.zeros(3)), plano=config["plano"])


# =========================================================================== #
# La medida
# =========================================================================== #
def prepara(campo: dict, hu: np.ndarray, V: np.ndarray, etq: np.ndarray, *, arcada: str,
            mide_semilla: bool, plano: float | None = None) -> tuple:
    """Lo que hace `IngestionPipeline.prepara_registro` en el camino clásico, con el
    interruptor: `prepara_clasico` con las etiquetas del escáner y `dos_arcadas`."""
    return prepara_clasico(campo, V, arcada=arcada, hu=hu, plano=plano,
                           dos_arcadas=DOS_ARCADAS, etiquetas=etq, mide_semilla=mide_semilla)


def _identico(a: Any, b: Any) -> bool:
    """Igualdad byte a byte: arrays por tipo, forma y bytes; dicts y secuencias por elemento;
    lo demás por tipo y valor."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_identico(a[k], b[k]) for k in a)
    if isinstance(a, list | tuple):
        return len(a) == len(b) and all(_identico(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def misma_pose(con: tuple, sin: tuple, X: np.ndarray) -> dict:
    """§3.2, P1: lo devuelto con la medida y sin ella, y la pose de cada uno sobre `X`.

    El informe se compara entero salvo lo único que añade la medida: `seed_spread_mm`, o
    `sin_dispersion_semilla` si no se pudo medir (eso lo ve P4, no P1). La pose es la del
    agente: `icp` sobre las nubes devueltas."""
    origen, destino, informe = con
    origen2, destino2, informe2 = sin

    def resto(i: dict) -> dict:
        return {k: v for k, v in i.items() if k not in CLAVES_DE_LA_MEDIDA}

    identicos = {
        "origin": _identico(np.asarray(origen), np.asarray(origen2)),
        "target": _identico(np.asarray(destino), np.asarray(destino2)),
        "report_without_seed_spread": _identico(resto(informe), dict(informe2)),
        "measurement_only_with": (any(k in informe for k in CLAVES_DE_LA_MEDIDA)
                                  and not any(k in informe2 for k in CLAVES_DE_LA_MEDIDA)),
    }
    r, r2 = icp(origen, destino), icp(origen2, destino2)
    P, P2 = rn.pose_de(r), rn.pose_de(r2)
    maximo = float(rn.desplazamiento(P, P2, X).max())
    return {"pass": bool(all(identicos.values()) and maximo <= P1_MAX_MM),
            "max_mm": maximo, "limit_mm": P1_MAX_MM, "identical": identicos,
            "_pose": P, "_reg": r}


def objetivos_distintos(campo: dict, hu: np.ndarray, informe: dict) -> int:
    """§2.3 (descriptivo): cuántos objetivos distintos entre los umbrales del árbitro, sobre
    el lóbulo que eligió la preparación (corona y lado del plano del informe)."""
    centros = np.asarray(campo["centers"], dtype=np.float64)
    if "origin" in campo:
        centros = centros + np.asarray(campo["origin"], dtype=np.float64)
    hu = np.asarray(hu)
    dentro = hu >= HU_CORONA if "n_corona" in informe else np.ones(len(hu), dtype=bool)
    plano = informe.get("plano_oclusal_mm")
    if plano is not None:
        lado = dentro & (centros[:, 2] >= plano if informe.get("arcada") == "maxilar"
                         else centros[:, 2] < plano)
        if lado.sum() >= MINIMO_ARBITRO:
            dentro = lado
    vistos = set()
    for u in BARRIDO_OBJETIVO:
        m = dentro & (hu >= u)
        if m.sum() >= MINIMO_ARBITRO:
            vistos.add(m.tobytes())
    return len(vistos)


def sana(d: dict | None) -> bool:
    """§4, P4: `seed_spread_mm` con mediana, máximo y altura finitos, y las vueltas y las que
    no convergen contadas como enteros, una mediana por semilla."""
    if not d:
        return False
    return (all(math.isfinite(float(d[k])) for k in ("median", "max", "vertical"))
            and isinstance(d.get("flips"), int) and isinstance(d.get("not_converged"), int)
            and len(d.get("per_seed_median") or []) == N_SEMILLAS_DISPERSION
            and all(math.isfinite(float(x)) for x in d["per_seed_median"]))


PASOS = ("construye", "calentamiento", "sin_medida", "con_medida", "evaluacion")
"""§2.1: los pasos de `evalua_config`, en orden. Una configuración que lanza dice en cuál
(`failed_step`); en cualquiera de ellos es fallo de P1 y de P4 (§4)."""


def evalua_config(config: dict[str, Any], paso: dict[str, str] | None = None) -> dict:
    """§3.2: una configuración de la batería. Sin y con la medida, cronometradas.

    Una llamada sin la medida, sin cronometrar, calienta, y se cronometra `prepara_clasico` sin
    la medida y luego con ella, una vez cada una. `paso["step"]` lleva el paso en curso (`PASOS`),
    para que quien capture una excepción sepa dónde saltó."""
    paso = {} if paso is None else paso
    paso["step"] = "construye"
    f = construye(config)
    argumentos = {"arcada": ARCADA_FANTASMA, "plano": f.plano}
    paso["step"] = "calentamiento"
    prepara(f.campo, f.hu, f.V, f.etq, mide_semilla=False, **argumentos)
    paso["step"] = "sin_medida"
    t = time.perf_counter()
    sin = prepara(f.campo, f.hu, f.V, f.etq, mide_semilla=False, **argumentos)
    t_sin = time.perf_counter() - t
    paso["step"] = "con_medida"
    t = time.perf_counter()
    con = prepara(f.campo, f.hu, f.V, f.etq, mide_semilla=True, **argumentos)
    t_con = time.perf_counter() - t
    paso["step"] = "evaluacion"
    informe = con[2]
    d = informe.get("seed_spread_mm")
    X = f.V[f.etq > 0] if (d or {}).get("population") == "crown" else f.V
    p1 = misma_pose(con, sin, X)
    P, r = p1.pop("_pose"), p1.pop("_reg")
    dif = rn.aplica(P, f.V[f.corona]) - f.verdad[f.corona]
    norma = np.linalg.norm(dif, axis=1)
    error = {"n_crown_vertices": int(f.corona.sum()),
             "median_mm": float(np.median(norma)), "p95_mm": float(np.percentile(norma, 95)),
             "max_mm": float(norma.max()),
             "vertical_median_mm": float(np.median(dif[:, 2])),
             "vertical_mean_mm": float(dif[:, 2].mean())}
    objetivos = objetivos_distintos(f.campo, f.hu, informe)
    fila: dict[str, Any] = {
        "config": config, "registered": True, "pose": P,
        **rn._fila_registro(r), "n_vertices": int(len(f.V)),
        "n_labelled_crown_vertices": int((f.etq > 0).sum()),
        "arbiter_target_sets": objetivos,
        "target_sets_declaration_holds": objetivos == config["objetivos"],
        "error": error, "seed_spread_mm": d, "P1": p1,
        "seconds_without_seeds": t_sin, "seconds_with_seeds": t_con,
        "preparation_report": informe, "gate_lines": motivos(informe),
        "chosen_pose_is_flip": bool(error["median_mm"] > VUELTA_SEMILLA_MM),
    }
    if d:
        fila.update({"U_seed_mm": float(d["median"]),
                     "covered": bool(error["median_mm"] <= d["median"]),
                     "covered_max": bool(error["median_mm"] <= d["max"]),
                     "covered_vertical": bool(abs(error["vertical_median_mm"])
                                              <= d["vertical"])})
    else:
        fila.update({"U_seed_mm": None, "covered": False, "covered_max": False,
                     "covered_vertical": False})
    return fila


def evalua_bateria(bateria: Sequence[dict[str, Any]], salida: Path, meta: dict) -> list[dict]:
    """Cada configuración, en orden, con su JSON escrito antes de pasar a la siguiente. Una
    que lanza **cualquier** `Exception` se escribe con el paso en que saltó, su tipo, su
    mensaje y su traza, y se sigue: cuenta como no cubierta y como fallo de P1 y de P4 (§2.1,
    §4). Una interrupción no se captura."""
    filas = []
    for config in bateria:
        paso: dict[str, str] = {}
        try:
            fila = evalua_config(config, paso)
        except Exception as exc:  # noqa: BLE001 — §2.1: se escribe y se sigue
            fila = {"config": config, "registered": False,
                    "failed_step": paso.get("step"), "error_type": type(exc).__name__,
                    "message": str(exc), "traceback": traceback.format_exc()}
        rn.escribe_etapa(salida, config["id"], fila, meta)
        filas.append(fila)
        if fila["registered"]:
            print(f"· {config['id']}: E {fila['error']['median_mm']:.3f} mm · U_semilla "
                  f"{fila['U_seed_mm']} mm · P1 {rn._si(fila['P1']['pass'])}")
        else:
            print(f"· {config['id']}: no se registra ({fila['error_type']} en "
                  f"{fila['failed_step']})")
    return filas


REGLA_DE_ENVIO = (
    "§5: la declaración se queda encendida por defecto si y solo si P1 pasa en el fantasma y "
    "en B, P3 pasa en B y P4 pasa en el fantasma y en B. P1 y P4 del fantasma piden las 12 "
    "configuraciones: una que lanza, en cualquier paso, es fallo de los dos. Cualquiera de los "
    "cinco sin evaluar es que no se queda: P3 sin evaluar (b no se ejecuta o se detiene en V0), "
    "o P1 y P4 del fantasma sin evaluar (fantasma no se ejecuta, falla o se interrumpe antes de "
    "criterios.json). P2 solo decide la redacción de AGENTS.md y de la nota; la línea del gate "
    "ya dice que no acota el error.")


def criterios(filas: Sequence[dict]) -> dict:
    """§4: la parte del fantasma. P1 y P4 deciden si la declaración se queda; P2 solo la
    redacción; la razón de tiempos y los subgrupos por objetivos son descriptivos."""
    hechas = [f for f in filas if f["registered"]]
    lanzadas = [{"id": f["config"]["id"], "failed_step": f.get("failed_step"),
                 "error_type": f["error_type"], "message": f["message"]}
                for f in filas if not f["registered"]]
    # §4: P1 y P4 se piden en TODAS las configuraciones. Una que lanza, en el paso que sea,
    # no ha mostrado ni que la pose no cambia ni que lo declarado es finito: falla los dos.
    no_hechas = [f["config"]["id"] for f in filas if not f["registered"]]
    p1 = {"pass": bool(hechas) and not no_hechas and all(f["P1"]["pass"] for f in hechas),
          "limit_mm": P1_MAX_MM, "n": len(filas), "n_registered": len(hechas),
          "max_mm": max((f["P1"]["max_mm"] for f in hechas), default=None),
          "failing": [f["config"]["id"] for f in hechas if not f["P1"]["pass"]],
          "not_registered_count_as_failing": no_hechas}

    grupo = [f for f in filas if f["config"]["id"] in GRUPO_P2]
    cubiertas = [f["config"]["id"] for f in grupo if f["registered"] and f["covered"]]
    minimo = minimo_cubiertas(len(grupo))
    p2 = {"pass": bool(grupo) and len(cubiertas) >= minimo,
          "group": "the whole battery: no configuration has U_seed = 0 by construction",
          "ids": [f["config"]["id"] for f in grupo], "n": len(grupo),
          "fraction_required": P2_FRACCION, "minimum_covered": minimo,
          "covered": len(cubiertas), "covered_ids": cubiertas,
          "not_registered_count_as_uncovered": [f["config"]["id"] for f in grupo
                                                if not f["registered"]],
          "descriptive": {
              "covered_max": sum(bool(f["covered_max"]) for f in grupo if f["registered"]),
              "covered_vertical": sum(bool(f["covered_vertical"]) for f in grupo
                                      if f["registered"])}}

    por_objetivos: dict[str, dict] = {}
    for f in hechas:
        k = str(f["config"]["objetivos"])
        g = por_objetivos.setdefault(k, {"ids": [], "covered": 0})
        g["ids"].append(f["config"]["id"])
        g["covered"] += int(bool(f["covered"]))
    objetivos = {"criterion": None, "by_declared_target_sets": por_objetivos,
                 "holds": all(f["target_sets_declaration_holds"] for f in hechas),
                 "mismatched": [f["config"]["id"] for f in hechas
                                if not f["target_sets_declaration_holds"]]}

    t_sin = sum(f["seconds_without_seeds"] for f in hechas)
    t_con = sum(f["seconds_with_seeds"] for f in hechas)
    razon = {"criterion": None,
             "note": "descriptive only: the cost criterion is P3 on case B (declaracion.json)",
             "seconds_without": t_sin, "seconds_with": t_con,
             "factor": (t_con / t_sin) if t_sin > 0 else None,
             "per_config_factor": {f["config"]["id"]: (f["seconds_with_seeds"]
                                                       / f["seconds_without_seeds"])
                                   if f["seconds_without_seeds"] > 0 else None
                                   for f in hechas}}

    p4 = {"pass": (bool(hechas) and not no_hechas
                   and all(sana(f["seed_spread_mm"]) for f in hechas)),
          "n": len(filas), "n_registered": len(hechas),
          "failing": [f["config"]["id"] for f in hechas if not sana(f["seed_spread_mm"])],
          "not_registered_count_as_failing": no_hechas,
          "flips": {f["config"]["id"]: f["seed_spread_mm"]["flips"] for f in hechas
                    if sana(f["seed_spread_mm"])},
          "not_converged": {f["config"]["id"]: f["seed_spread_mm"]["not_converged"]
                            for f in hechas if sana(f["seed_spread_mm"])},
          "base_not_converged": [f["config"]["id"] for f in hechas if not f["converged"]]}
    vueltas_elegidas = {"criterion": None,
                        "chosen_pose_is_flip": [f["config"]["id"] for f in hechas
                                                if f["chosen_pose_is_flip"]]}
    return {"P1": p1, "P2": p2, "P4": p4, "target_sets_descriptive": objetivos,
            "chosen_flips_descriptive": vueltas_elegidas,
            "phantom_time_ratio_descriptive": razon, "not_registered": lanzadas,
            "phantom_part": {
                "decides_shipping": {"P1_phantom": p1["pass"], "P4_phantom": p4["pass"]},
                "decides_wording_only": {"P2": p2["pass"],
                                         "docs_must_say_seed_spread_does_not_bound_error":
                                             not p2["pass"]},
                "other_part": "declaracion.json of the b subcommand (P1_b, P3_b, P4_b)",
                "rule": REGLA_DE_ENVIO}}


def decision_de_envio(fantasma: dict | None, b: dict | None) -> dict:
    """§5: la decisión del commit de resultados, juntando `criterios.json` (`fantasma`;
    `None` si no existe porque `fantasma` no se ejecutó, falló o se interrumpió) y
    `declaracion.json` (`b`; `None` si no existe porque `b` no se ejecutó o se detuvo en V0).
    Lo que no se evaluó cuenta como no cumplido."""
    parte = (fantasma or {}).get("phantom_part", {}).get("decides_shipping", {})
    de_b = (b or {}).get("b_part", {}).get("decides_shipping", {})
    evaluados = (("P1_phantom", parte.get("P1_phantom")), ("P4_phantom", parte.get("P4_phantom")),
                 ("P1_b", de_b.get("P1_b")), ("P3_b", de_b.get("P3_b")),
                 ("P4_b", de_b.get("P4_b")))
    se_queda = all(v is True for _, v in evaluados)
    declara = []
    if de_b.get("P3_b") is None:
        declara.append("P3 no se evaluó: el coste en un caso real es desconocido y la "
                       "declaración no se queda")
    if parte.get("P1_phantom") is None or parte.get("P4_phantom") is None:
        declara.append("P1 y P4 del fantasma no se evaluaron (no hay criterios.json): la "
                       "declaración no se queda")
    redaccion = (fantasma or {}).get("phantom_part", {}).get("decides_wording_only", {})
    return {"ships": se_queda, "mide_semilla_default": se_queda,
            "failed": [k for k, v in evaluados if v is False],
            "not_evaluated": [k for k, v in evaluados if v is None], "declared": declara,
            "docs_must_say_seed_spread_does_not_bound_error":
                redaccion.get("docs_must_say_seed_spread_does_not_bound_error"),
            "rule": REGLA_DE_ENVIO}


# =========================================================================== #
# Caso B
# =========================================================================== #
def prepara_b(datos: rn.Datos, *, mide_semilla: bool) -> tuple:
    """La llamada del pipeline del caso B: `caso_completo.py` con `dos_arcadas=True`, la
    arcada del nombre y las etiquetas del escáner."""
    return prepara(datos.campo, datos.hu, datos.V, datos.etq, arcada=rn.ARCADA_B,
                   mide_semilla=mide_semilla)


def p3_de(sin: Sequence[float], con: Sequence[float]) -> dict:
    """§4, P3: el mínimo con la medida menos el mínimo sin ella, frente a `P3_LIMITE_S`."""
    extra = min(con) - min(sin)
    return {"pass": bool(extra <= P3_LIMITE_S), "limit_s": P3_LIMITE_S,
            "extra_seconds": extra, "min_seconds_without": min(sin),
            "min_seconds_with": min(con), "seconds_without": list(sin),
            "seconds_with": list(con)}


def cronometra(datos: rn.Datos) -> tuple[dict, tuple]:
    """§3.3, P3 sobre B: las entradas ya cargadas, fuera del cronómetro; una llamada sin la
    medida que calienta y no se cronometra; después solo `prepara_clasico`, en el orden fijo
    `ORDEN_P3` (sin, con, sin, con), y de cada variante el mínimo de sus dos tiempos.

    Devuelve P3 y el último resultado sin la medida, que es el que compara P1."""
    prepara_b(datos, mide_semilla=False)  # calentamiento
    tiempos: dict[bool, list[float]] = {False: [], True: []}
    sin: tuple = ()
    for mide in ORDEN_P3:
        t = time.perf_counter()
        resultado = prepara_b(datos, mide_semilla=mide)
        tiempos[mide].append(time.perf_counter() - t)
        if not mide:
            sin = resultado
    p3 = p3_de(tiempos[False], tiempos[True])
    p3["order"] = ["with" if m else "without" for m in ORDEN_P3]
    p3["warm_up"] = "one untimed call without the seed measurement"
    return p3, sin


def p5_de(d: dict) -> dict:
    """§4, P5 (descriptivo): lo declarado en B frente a lo que la medida 3 ya dio."""
    medianas = [float(x) for x in d.get("per_seed_median") or []]
    return {"criterion": None,
            "declared_flips": int(d["flips"]), "of": len(d["seeds"]),
            "measure3_flip_seeds_among_1_8": list(MEDIDA3_B_VUELTAS),
            "measure3_flips_from_scratch": {"flips": MEDIDA3_B_TASA[0],
                                            "runs": MEDIDA3_B_TASA[1]},
            "same_flip_count_as_measure3": int(d["flips"]) == len(MEDIDA3_B_VUELTAS),
            "per_seed_median_mm": medianas,
            "measure3_per_seed_median_mm": list(MEDIDA3_B_MEDIANAS_MM),
            "per_seed_median_same_as_measure3":
                medianas == list(MEDIDA3_B_MEDIANAS_MM),
            "note": "Measure 3's flip rate on case B is already known (7 of 20 from scratch; "
                    "seeds 7 and 8 among 1-8): this checks the code path, not a discovery."}


def ejecuta_b(datos: rn.Datos, salida: Path, meta: dict) -> dict:
    coronas = datos.V[datos.etq > 0]
    # V0 con la llamada del pipeline tal cual (la medida de la semilla encendida por defecto).
    con = prepara_b(datos, mide_semilla=True)
    origen, destino, informe = con
    r = icp(origen, destino)
    T = rn.pose_de(r)
    v0 = float(rn.desplazamiento(T, datos.T_ref, coronas).max())
    rn.escribe_etapa(salida, "V0", {"pass": v0 <= V0_MAX_MM, "max_mm": v0,
                                    "limit_mm": V0_MAX_MM, "pose": T,
                                    "reference_pose": datos.T_ref, **rn._fila_registro(r),
                                    "hu_target": informe.get("hu_objetivo"),
                                    "occlusal_plane_mm": informe.get("plano_oclusal_mm")}, meta)
    print(f"· V0: máx {v0:.2e} mm (límite {V0_MAX_MM})")
    if v0 > V0_MAX_MM:
        return {"aborted": "V0", "stages": ["V0"]}
    p3, sin = cronometra(datos)
    p1 = misma_pose(con, sin, coronas)
    p1.pop("_pose")
    p1.pop("_reg")
    d = informe.get("seed_spread_mm")
    p4 = {"pass": sana(d)}
    p5 = p5_de(d) if d else None
    rn.escribe_etapa(salida, "declaracion", {
        "seed_spread_mm": d, "gate_lines": motivos(informe), "P1": p1, "P3": p3, "P4": p4,
        "P5": p5, "preparation_report": informe,
        "b_part": {"decides_shipping": {"P1_b": p1["pass"], "P3_b": p3["pass"],
                                        "P4_b": p4["pass"]},
                   "other_part": "criterios.json of the fantasma subcommand (P1_phantom, "
                                 "P4_phantom; P2 decides the wording only)",
                   "rule": REGLA_DE_ENVIO},
        "population": "seed_spread_mm: los vértices del escáner con FDI > 0 de derived/"
                      "seg_teeth, todos (no la submuestra), juntando las 8 semillas. Son las "
                      "etiquetas del contenedor (la entrada de la medida 3), no el etq_ios que "
                      "caso_completo.py pasa a fuse: en su código (eef9d27 y este commit) el "
                      "contenedor las escribe desde esa misma variable, sin reasignarla entre "
                      "fuse y exportar, convertida a int16, pero no se ha comprobado byte a "
                      "byte. Lo declarado es la medida sobre las etiquetas del contenedor.",
        "reading": "§5: precisión declarada del camino clásico en B; no es exactitud ni un "
                   "TRE."}, meta)
    if d:
        print(f"· B: U_semilla {d['median']} mm (máx {d['max']}, altura {d['vertical']}) · "
              f"vueltas {d['flips']} de {len(d['seeds'])} · P1 {rn._si(p1['pass'])} · P3 "
              f"+{p3['extra_seconds']:.1f} s ({rn._si(p3['pass'])}) · P4 {rn._si(p4['pass'])}")
    else:
        print("· B: sin seed_spread_mm (ver declaracion.json) · P4 NO")
    return {"stages": ["V0", "declaracion"]}


# =========================================================================== #
# Disciplina: huellas, guardas, salidas
# =========================================================================== #
def huella_constantes() -> dict:
    """§8: sha256 de los valores resueltos de las constantes de los módulos que registran, de
    las del fantasma y de las de este script."""
    por_modulo = {m: rn.valores_resueltos(vars(importlib.import_module(m)))
                  for m in MODULOS_HUELLA}
    por_modulo["fantasma_arcada"] = rn.valores_resueltos(vars(fantasma_arcada()))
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


def _protocolo_sin_cambios() -> bool:
    """`git diff --quiet HEAD -- <protocolo>`: ni cambios en el árbol ni en el índice."""
    try:
        return subprocess.run(["git", "diff", "--quiet", "HEAD", "--", PROTOCOLO], cwd=RAIZ,
                              capture_output=True).returncode == 0
    except OSError:
        return False


def _blob_del_protocolo() -> str:
    return subprocess.run(["git", "rev-parse", f"HEAD:{PROTOCOLO}"], cwd=RAIZ, check=True,
                          capture_output=True, text=True).stdout.strip()


def comprueba_protocolo() -> dict:
    """§6: el documento está versionado y sin cambios; se guarda su blob de git."""
    if not _git_rastrea(PROTOCOLO):
        raise SystemExit(f"{PROTOCOLO} no está en git: se fija antes de medir (§6).")
    if not _protocolo_sin_cambios():
        raise SystemExit(f"{PROTOCOLO} tiene cambios sin confirmar: se mide desde el commit "
                         "que lo fija (§6).")
    return {"path": PROTOCOLO, "git_blob": _blob_del_protocolo()}


def comprueba_b(referencia: Path) -> tuple[Path, dict]:
    """§2.2: la referencia de B es la fijada, o no se ejecuta (commit, árbol limpio y sha256
    del contenedor)."""
    if (rn.CONTENEDOR_SHA256, rn.COMMIT_REFERENCIA) != (CONTENEDOR_B_SHA256, COMMIT_B):
        raise SystemExit("La referencia del caso B de la medida 3 ya no es la fijada: no se "
                         "sigue.")
    return rn.comprueba_referencia(referencia)


def salida_de(sub: str, git_head: str) -> Path:
    """`<copia principal>/data/processed/dispersion-semilla/<sub>-<commit[:12]>`."""
    return checkout_principal() / SALIDAS / f"{sub}-{git_head[:12]}"


def argv_registrado(args: argparse.Namespace) -> list[str]:
    """§8: los argumentos ya interpretados, con cada ruta sustituida por su papel."""
    salida = ["scripts/dispersion_semilla.py", str(args.sub)]
    if args.sub == "b":
        salida += ["--referencia", "<referencia>"]
    return salida


def analizador() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    sub = ap.add_subparsers(dest="sub", required=True)
    sub.add_parser("fantasma", allow_abbrev=False,
                   help="La batería fija de series densas sobre el fantasma: P1, P2 y P4.")
    b = sub.add_parser("b", allow_abbrev=False,
                       help="La dispersión declarada para el caso B: V0, P1, P3, P4 y P5.")
    b.add_argument("--referencia", type=Path, required=True,
                   help="La ejecución de referencia del caso B: con run-record.json, "
                        "artifacts/ y export/*.uos.")
    return ap


def ejecuta_fantasma(salida: Path, meta: dict) -> dict:
    filas = evalua_bateria(BATERIA, salida, meta)
    c = criterios(filas)
    rn.escribe_etapa(salida, "criterios", c, meta)
    print("· criterios: " + " · ".join(f"{k} {rn._si(c[k]['pass'])}"
                                       for k in ("P1", "P2", "P4"))
          + f" · cubiertas {c['P2']['covered']} de {c['P2']['n']}"
          f" (mínimo {c['P2']['minimum_covered']})")
    return {"stages": [f["config"]["id"] for f in filas] + ["criterios"]}


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    args = analizador().parse_args(argv[1:])

    # --- Disciplina, antes de tocar ningún dato (§6, §8).
    codigo = _revision()
    if codigo["git_head"] is None or codigo["git_dirty"]:
        raise SystemExit("El árbol de código está sucio (o no hay git): la medida se ejecuta "
                         "desde un commit limpio (§6).")
    protocolo = comprueba_protocolo()
    salida = salida_de(args.sub, codigo["git_head"])
    previas = sorted(p.name for p in salida.parent.glob(f"{args.sub}-*")) \
        if salida.parent.is_dir() else []
    if salida.exists() or previas:
        raise SystemExit(f"ya existe una ejecución de `{args.sub}` ({', '.join(previas)}): "
                         "una ejecución no se pisa ni se repite desde otro commit (§6).")
    referencia = contenedor = de_referencia = None
    if args.sub == "b":
        referencia = args.referencia.expanduser()
        contenedor, de_referencia = comprueba_b(referencia)

    registro: dict[str, Any] = {
        "schema": "ash-run-record/1.0", "script": "scripts/dispersion_semilla.py",
        "subcommand": args.sub, "status": "running", "argv": argv_registrado(args),
        "output": f"{SALIDAS}/{salida.name}", "protocol": protocolo, "code": codigo,
        "environment": _entorno(),
        "agents": {GeometricFusionAgent.name: GeometricFusionAgent.version},
        "seeds": list(semillas_de_dispersion()),
        "constants": None, "inputs": None,
        "started_at": datetime.now(UTC).isoformat(), "finished_at": None,
        "scope": "Whether the declared seed spread of the classic registration covers the "
                 "true crown error on a dense synthetic phantom; the declared value for case "
                 "B. Not accuracy, not a TRE.",
    }
    salida.mkdir(parents=True)
    rn.escribe_registro(salida, registro)

    estado, tipo_error = "error", "desconocido"
    resultado: dict = {}
    try:
        huellas = huella_constantes()
        meta: dict[str, Any] = {"subcommand": args.sub, "protocol": protocolo, "code": codigo,
                                "constants_sha256": huellas["sha256"],
                                "script_constants_sha256": huellas["script_sha256"]}
        registro["constants"] = huellas
        if args.sub == "b":
            assert referencia is not None and contenedor is not None
            datos = rn.carga_referencia(referencia, contenedor, de_referencia or {})
            registro.update({"inputs": datos.entradas,
                             "teeth": rn.declara_dientes(datos.etq)})
            meta["inputs"] = {k: v for k, v in datos.entradas.items() if k.endswith("sha256")}
            rn.escribe_registro(salida, registro)
            resultado = ejecuta_b(datos, salida, meta)
        else:
            registro["inputs"] = {"phantom_sha256": _sha(RAIZ / FANTASMA)}
            meta["inputs"] = registro["inputs"]
            rn.escribe_registro(salida, registro)
            resultado = ejecuta_fantasma(salida, meta)
        estado, tipo_error = ("aborted" if "aborted" in resultado else "ok"), None
    except BaseException as exc:
        tipo_error = type(exc).__name__
        raise
    finally:
        registro.update(resultado)
        registro["status"] = estado
        registro["error_type"] = tipo_error
        registro["finished_at"] = datetime.now(UTC).isoformat()
        registro["outputs"] = {p.name: _sha(p) for p in sorted(salida.glob("*.json"))
                               if p.name != "run-record.json"}
        rn.escribe_registro(salida, registro)
    if "aborted" in resultado:
        print("V0 no se cumple: el procedimiento no reproduce la referencia de B. Se detiene "
              "sin declarar; la causa va en una enmienda.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
