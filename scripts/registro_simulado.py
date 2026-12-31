#!/usr/bin/env python
"""registro_simulado.py — A qué distancia de su sitio deja el registro las coronas de un simulado.

    R=data/processed/registro-simulado
    uv run python scripts/registro_simulado.py mide $R/apartados-1/* --salida $R/medida-1 \\
        --parecido $R/parecido-1.json
    uv run python scripts/registro_simulado.py resume $R/medida-1 --parecido $R/parecido-1.json

Los pacientes los fabrican `scripts/paciente_simulado.py` y `scripts/cbct_simulado.py`, y las
etiquetas FDI de cada escaneo las pone `scripts/segmentar_fdi.py` como en un caso real, en
`fdi-superior/` y `fdi-inferior/` de la carpeta del paciente. Qué se mide, con qué criterios y qué
no se puede afirmar: `docs/research/registro-simulado.md`.

Cada escaneo pasa por la ingesta y la fusión de `caso_completo.py`, sin cambiar nada de ellas, en
cuatro condiciones: el registro por defecto (`auto`) y el anatómico, con la serie CBCT completa y
con huecos. El error de cada vértice de corona es la distancia entre dónde lo deja el registro y
dónde está de verdad en el paciente. Qué vértices son corona lo dice el clínico que etiquetó la
arcada, no nuestro segmentador. Los superiores con huecos se registran además por cortes con el
plano oclusal de verdad, que es como se hizo la predicción de S4.

Con `--registros auto bordes` compara el registro por defecto con el de `fusion_agents.bordes`, sin
S4. Además le da a `bordes` el escaneo del paciente siguiente, que tendría que vetar. Qué lo decide
está en `docs/research/registro-por-bordes.md`.

`mide` escribe un JSON por escaneo y condición y se salta los que ya están: si se corta, se vuelve
a lanzar igual. `resume` saca la tabla y dice si se cumple cada criterio de la nota. `--parecido` es
lo que escribe `scripts/parecido_cbct.py` con esos pacientes, y dice si el simulador vale: se pasa
antes de medir.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))
sys.path.insert(0, str(RAIZ / "apps/agent-orchestrator/src"))
sys.path.insert(0, str(RAIZ / "scripts"))

from agent_orchestrator.pipeline import (  # noqa: E402
    DEFAULT_HITL_THRESHOLD,
    CaseInput,
    IngestionPipeline,
    PipelineResult,
)
from caso_completo import escribe_registro, registro_ejecucion  # noqa: E402
from fusion_agents import por_cortes  # noqa: E402
from fusion_agents.registration import (  # noqa: E402
    EPSILON_IOS_CBCT_MM,
    kabsch,
    quaternion_to_matrix,
)
from ingestion_agents import ArtifactStore, cbct_agent  # noqa: E402
from ingestion_agents.mesh_agent import read_mesh  # noqa: E402
from precision_registro import _a_json, limpia  # noqa: E402

RESUMEN_EN = "Measures the CBCT-to-scanner registration error on simulated patients."

ARCADAS = {"superior": "upper", "inferior": "lower"}
REGISTROS = ("auto", "anatomico")

ESCANEOS, CUBIERTOS = 24, 20  # un grupo apartado son doce pacientes con dos arcadas; S2 pide 20

# A la serie del caso clínico le falta más de la mitad de los cortes. En las coronas conserva uno de
# cada tres, sueltos, y es ahí donde se quitan aquí.
MEDIO_ALTO_CORONAS_MM, UNO_DE_CADA = 12.0, 3

# S4: lo que `docs/research/registro-sesgo-vertical.md` predijo que se irían hacia la raíz. Se
# predijo con el plano oclusal exacto; el producto lo busca en el esmalte.
SESGO_PREDICHO_MM = (0.22, 0.75)
SUPERIORES_POR_CORTES = 10  # con menos de los doce, S4 no se puede evaluar
POR_CORTES, CON_EL_PLANO = "fusion_agents.por_cortes", "auto con el plano verdadero"

# S6 y S7, de 24: cuántos buenos puede vetar `bordes`, y cuántos escaneos de otra persona tiene que
# vetar por lo menos. Y con cuántos dentro del límite basta para que sustituya a `auto`.
BUENOS_VETADOS, DE_OTRO_VETADOS, DENTRO_PARA_CAMBIAR = 2, 22, 20
DE_OTRO = "bordes con el escaneo de otro"
SERIES = {"completa": False, "con huecos": True}


def con_huecos(serie: cbct_agent.Serie, paciente: str) -> cbct_agent.Serie:
    """La serie sin dos de cada tres cortes en las coronas, como la leería el `cbct-agent` si no
    estuvieran. Cada paciente (`grupo/número`) pierde los suyos."""
    rng = np.random.default_rng(list(paciente.encode()))
    quedan = np.abs(serie.z - serie.z.mean()) > MEDIO_ALTO_CORONAS_MM
    ternas = np.arange(0, len(serie.z) - UNO_DE_CADA + 1, UNO_DE_CADA)
    quedan[ternas + rng.integers(0, UNO_DE_CADA, len(ternas))] = True
    z = serie.z[quedan]
    return replace(serie, volume=serie.volume[quedan], z=z, huecos=cbct_agent.cuenta_huecos(z),
                   spacing=(*serie.spacing[:2], float(np.median(np.diff(z)))))


def error_de(movidos: np.ndarray, sitio: np.ndarray, hacia_raiz: np.ndarray) -> dict[str, float]:
    """`vertical_mm` positivo: el registro deja las coronas demasiado hacia la raíz."""
    d = movidos - sitio
    n = np.linalg.norm(d, axis=1)
    return {"median_mm": float(np.median(n)), "p95_mm": float(np.percentile(n, 95)),
            "max_mm": float(n.max()), "vertical_mm": float(np.mean(d @ hacia_raiz))}


def dispersion_declarada(informe: dict) -> float | None:
    """Lo que el pipeline dice que se mueve su pose (mediana en las coronas), en mm."""
    if "uncertainty" in informe:
        return informe["uncertainty"]["U_median_mm"]
    medianas = [informe[k]["median"] for k in ("threshold_spread_mm", "start_spread_mm",
                                               "seed_spread_mm") if k in informe]
    return math.hypot(*medianas) if medianas else None


def lee_escaneo(carpeta: Path, nombre: str) -> tuple[Path, np.ndarray, np.ndarray]:
    """`(STL, vértices, etiquetas FDI)`, con las etiquetas limpias como en un caso real."""
    stl = carpeta / f"escaneo-{nombre}.stl"
    V = read_mesh(stl)["positions"].astype(np.float64)
    etiquetas = np.load(carpeta / f"fdi-{nombre}" / f"etiquetas_{ARCADAS[nombre]}.npy")
    return stl, V, limpia(V, etiquetas)[0]


def mide_escaneo(carpeta: Path, nombre: str, destino: Path, commit: str,
                 registros: tuple[str, ...] = REGISTROS, otro: Path | None = None) -> None:
    """Un escaneo con cada registro, con la serie completa y con huecos. S4 si es superior, y S7 si
    se da la carpeta de `otro` paciente."""
    condiciones = [(h, r) for h in (False, True) for r in registros]
    if nombre == "superior" and registros == REGISTROS:
        condiciones.append((True, CON_EL_PLANO))
    if "bordes" in registros and otro is not None:
        condiciones += [(False, DE_OTRO), (True, DE_OTRO)]
    pendientes = [(h, r) for h, r in condiciones
                  if not (destino / f"{_id(carpeta, nombre, r, h)}.json").is_file()]
    if not pendientes:
        return
    paciente = f"{carpeta.parent.name}/{carpeta.name}"
    stl, V, etiquetas = lee_escaneo(carpeta, nombre)
    with np.load(carpeta / "verdad.npz") as z:
        sitio = z[f"{nombre}_sitio"].astype(np.float64)
        fdi, boca = z[f"{nombre}_fdi"].astype(int), z["boca_a_cbct"]
    corona, plano = fdi > 0, float(boca[2, 3])
    raiz = boca[:, :3] @ np.array([0.0, 0.0, 1.0 if nombre == "superior" else -1.0])
    # Lo mejor que puede hacer un movimiento rígido: lo que queda es la deformación del escaneo.
    R, t = kabsch(V[corona], sitio[corona])
    suelo = error_de(V[corona] @ R.T + t, sitio[corona], raiz)
    completa = cbct_agent._read_series(carpeta / "serie")
    for huecos in sorted({h for h, _ in pendientes}):
        serie = con_huecos(completa, paciente) if huecos else completa
        with TemporaryDirectory(dir=destino) as tmp, \
                patch.object(cbct_agent, "_read_series", lambda _, s=serie: s):
            pipe = IngestionPipeline(ArtifactStore(Path(tmp) / "a"), quarantine_dir=Path(tmp) / "q",
                                     cbct_recorte_dental=True, cbct_max_primitivas=1_500_000)
            ingeridos: dict[Path, PipelineResult] = {}
            for registro in (q for h, q in pendientes if h == huecos):
                inicio = time.perf_counter()
                malla, fdi_malla = stl, etiquetas
                if registro == DE_OTRO and otro is not None:
                    malla, _, fdi_malla = lee_escaneo(otro, nombre)
                salida = {"patient": paciente, "arch": nombre, "mode": registro,
                          "slices_removed": huecos, "commit": commit, "floor": suelo}
                try:
                    if malla not in ingeridos:
                        ingeridos[malla] = pipe.run(CaseInput(
                            acquisition_id=_id(carpeta, nombre, "", huecos), mesh=malla,
                            cbct=carpeta / "serie"))
                    with patch.object(por_cortes, "plano_oclusal_del_esmalte", lambda _: plano) \
                            if registro == CON_EL_PLANO else nullcontext():
                        fus = pipe.fuse(
                            ingeridos[malla], malla=malla, dos_arcadas=True,
                            etiquetas_origen=fdi_malla,
                            registro={CON_EL_PLANO: "auto", DE_OTRO: "bordes"}.get(
                                registro, registro))
                except Exception as x:  # cuenta como un escaneo sin pose, y se dice cuál
                    salida |= {"exception": f"{type(x).__name__}: {x}"}
                else:
                    salida |= _lo_que_dice(fus, plano)
                    if registro != DE_OTRO and "rotation" in salida:
                        salida |= _en_que_se_equivoca(salida, V, sitio, fdi, raiz, R)
                salida["seconds"] = round(time.perf_counter() - inicio, 1)
                ruta = destino / f"{_id(carpeta, nombre, registro, huecos)}.json"
                ruta.with_suffix(".tmp").write_text(json.dumps(
                    _a_json(salida), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                ruta.with_suffix(".tmp").replace(ruta)


def _lo_que_dice(fus: PipelineResult, plano: float) -> dict:
    """La pose que da la fusión y lo que declara de ella."""
    informe = fus.registration_report or {}
    salida = {"method": informe.get("method", "ICP clásico"), "report": informe,
              "gate": fus.hitl_reasons, "vetoed": informe.get("veto") is not None}
    if "occlusal_plane_mm" in informe:
        salida["plane_error_mm"] = informe["occlusal_plane_mm"] - plano
    tr = fus.snapshot.provenance.transform if fus.snapshot is not None else None
    if fus.snapshot is None or tr is None:
        return salida
    return salida | {"confidence": fus.snapshot.provenance.confidence,
                     "declared_mm": dispersion_declarada(informe),
                     "rotation": quaternion_to_matrix(tr.rotation),
                     "translation": np.asarray(tr.translation)}


def _en_que_se_equivoca(dice: dict, V: np.ndarray, sitio: np.ndarray, fdi: np.ndarray,
                        raiz: np.ndarray, R: np.ndarray) -> dict:
    """El error de esa pose, en toda la corona y diente a diente."""
    corona, G = fdi > 0, dice["rotation"]
    movidos = V @ G.T + dice["translation"]
    giro = np.degrees(np.arccos(np.clip((np.trace(G @ R.T) - 1) / 2, -1, 1)))
    return {"error": error_de(movidos[corona], sitio[corona], raiz), "rotation_deg": float(giro),
            "per_tooth": {str(q): error_de(movidos[fdi == q], sitio[fdi == q], raiz)
                          for q in np.unique(fdi[corona])}}


def _id(carpeta: Path, nombre: str, registro: str, huecos: bool) -> str:
    partes = (carpeta.parent.name, carpeta.name, nombre, registro.replace(" ", "-"),
              "huecos" if huecos else "completa")
    return "-".join(p for p in partes if p)


def criterios(f: list[dict]) -> dict[str, dict]:
    """S1, S2 y S3 de la nota (§5) en una condición. `met` es `None` si no se puede decir: faltan
    escaneos, o para S3 no hay fallos que mirar.

    Un escaneo sin pose falla S1 y en S3 va aparte. Uno vetado cuenta por su error, como todos. El
    que no declara ninguna incertidumbre no cubre.
    """
    con_pose = [x for x in f if "error" in x]
    mal = [x for x in con_pose if x["error"]["max_mm"] > EPSILON_IOS_CBCT_MM]
    dentro = len(con_pose) - len(mal)
    declarado = [x["declared_mm"] for x in con_pose if x["declared_mm"] is not None]
    cubre = sum(x["declared_mm"] is not None and x["error"]["median_mm"] <= x["declared_mm"]
                for x in con_pose)
    avisa = sum(x["confidence"] < DEFAULT_HITL_THRESHOLD for x in mal)
    estan = len(f) == ESCANEOS
    return {"S1": {"met": dentro == ESCANEOS if estan else None, "count": dentro, "of": len(f)},
            "S2": {"met": cubre >= CUBIERTOS if estan else None, "count": cubre, "of": len(f),
                   "declared_median_mm": float(np.median(declarado)) if declarado else None},
            "S3": {"met": 10 * avisa >= 9 * len(mal) if estan and mal else None, "count": avisa,
                   "of": len(mal), "without_pose": len(f) - len(con_pose),
                   "trusted": sum(x["confidence"] >= DEFAULT_HITL_THRESHOLD for x in con_pose)}}


def sesgo_vertical(filas: list[dict]) -> dict[str, dict]:
    """S4: cuánto deja hacia la raíz las coronas superiores el registro por cortes.

    Lo decide el plano oclusal verdadero, que es como se hizo la predicción. Al lado va el mismo
    número con el plano que busca el producto, y cuánto se equivoca al buscarlo.
    """
    salida = {}
    for modo in (CON_EL_PLANO, "auto"):
        f = [x for x in filas
             if (x["mode"], x["slices_removed"], x["arch"]) == (modo, True, "superior")]
        e = [x for x in f if "error" in x and x["method"] == POR_CORTES]
        alturas = [x["error"]["vertical_mm"] for x in e]
        salida[modo] = {"n": len(e), "of": len(f),
                        "mean_mm": float(np.mean(alturas)) if e else None,
                        "plane_error_mm": sorted(round(x["plane_error_mm"], 1) for x in e)}
    s = salida[CON_EL_PLANO]
    lo, hi = SESGO_PREDICHO_MM
    s["met"] = (lo <= s["mean_mm"] <= hi
                if s["n"] >= SUPERIORES_POR_CORTES and s["of"] == ESCANEOS // 2 else None)
    return salida


def gana(filas: list[dict]) -> dict[str, dict]:
    """S5: `bordes` frente a `auto`, escaneo a escaneo. No dar pose es lo peor."""
    def error(x: dict, cifra: str) -> float:
        return x["error"][cifra] if "error" in x else math.inf

    salida = {}
    for serie, huecos in SERIES.items():
        nuevo, viejo = ({(x["patient"], x["arch"]): x for x in filas
                         if (x["mode"], x["slices_removed"]) == (modo, huecos)}
                        for modo in ("bordes", "auto"))
        los_dos = nuevo.keys() & viejo.keys()
        cerca = sum(error(nuevo[k], "median_mm") < error(viejo[k], "median_mm") for k in los_dos)
        pierde = sum(error(nuevo[k], "max_mm") > EPSILON_IOS_CBCT_MM >= error(viejo[k], "max_mm")
                     for k in los_dos)
        salida[serie] = {
            "met": cerca >= CUBIERTOS and not pierde if len(los_dos) == ESCANEOS else None,
            "closer": cerca, "of": len(los_dos), "lost": pierde}
    return salida


def vetos(filas: list[dict]) -> dict[str, dict]:
    """S6 y S7: cuántos escaneos buenos veta `bordes`, y cuántos de los que son de otra persona."""
    salida = {}
    for serie, huecos in SERIES.items():
        suyo, de_otro = ([x for x in filas if (x["mode"], x["slices_removed"]) == (modo, huecos)]
                         for modo in ("bordes", DE_OTRO))
        buenos = [x for x in suyo
                  if "error" in x and x["error"]["max_mm"] <= EPSILON_IOS_CBCT_MM]
        s6, s7 = (sum(x.get("vetoed", False) for x in f) for f in (buenos, de_otro))
        salida[serie] = {
            "S6": {"met": s6 <= BUENOS_VETADOS if len(suyo) == ESCANEOS else None,
                   "count": s6, "of": len(buenos)},
            "S7": {"met": s7 >= DE_OTRO_VETADOS if len(de_otro) == ESCANEOS else None,
                   "count": s7, "of": len(de_otro)}}
    return salida


def cambia_auto(resumen: dict) -> bool | None:
    """La decisión, en las dos series: 20 de 24 dentro del límite (S1 pide los 24), S2, S3, S5, S6 y
    S7. S3 sin ningún fallo que mirar no lo impide. `None` si falta algo por medir."""
    vale, decide = resumen["validity"], []
    for serie in SERIES:
        c = resumen["conditions"][f"bordes, {serie}"]["criteria"]
        completos = [resumen["S5"][serie], *resumen["vetoes"][serie].values(), c["S2"]]
        if vale is None or any(x["met"] is None for x in completos):
            return None
        nada_que_mirar = not c["S3"]["of"] + c["S3"]["without_pose"]
        decide += [c["S1"]["count"] >= DENTRO_PARA_CAMBIAR, c["S3"]["met"] or nada_que_mirar,
                   *(x["met"] for x in completos)]
    return bool(vale["met"] and all(decide))


def resume(filas: list[dict], parecido: dict | None = None) -> dict:
    """Las cifras y los criterios de cada condición, S4 o S5, y si el simulador vale (§3)."""
    modos = {x["mode"] for x in filas}
    condiciones = {}
    for registro in ("auto", "bordes", "anatomico"):
        for huecos in (False, True):
            f = [x for x in filas if (x["mode"], x["slices_removed"]) == (registro, huecos)]
            e = [x["error"] for x in f if "error" in x]
            if not f:
                continue
            c = {"criteria": criterios(f), "methods": Counter(x.get("method", "—") for x in f),
                 "seconds_median": float(np.median([x["seconds"] for x in f]))}
            if e:
                maximos, medianas = ([x[q] for x in e] for q in ("max_mm", "median_mm"))
                c |= {"median_mm": float(np.median(medianas)),
                      "median_range_mm": [min(medianas), max(medianas)],
                      "max_median_mm": float(np.median(maximos)), "max_worst_mm": max(maximos),
                      "vertical_mean_mm": float(np.mean([x["vertical_mm"] for x in e]))}
            condiciones[f"{registro}, {'con huecos' if huecos else 'completa'}"] = c
    vale = None
    if parecido is not None:
        if len(parecido["simulated"]) != len({x["patient"] for x in filas}):
            raise ValueError("el parecido no es de estos pacientes: no son los mismos")
        fuera = [k for k, v in parecido["comparison"].items() if not v["ok"]]
        vale = {"met": not fuera, "outside": fuera}
    resumen = {"commits": sorted({x["commit"] for x in filas}), "conditions": condiciones,
               "S4": sesgo_vertical(filas), "validity": vale}
    if "bordes" in modos:
        resumen |= {"S5": gana(filas), "vetoes": vetos(filas)}
        resumen["change_auto"] = cambia_auto(resumen)
    return resumen


def _fila(*celdas: str) -> str:
    return f"| {' | '.join(celdas)} |"


def informe_md(r: dict) -> str:
    """Las dos tablas y las frases que van a la nota."""
    si = {True: "sí", False: "no", None: "no evaluable"}
    cifras = [_fila("Registro y serie", "Con qué método", "Error mediano (mm)",
                    "Peor punto, mediana", "Peor punto, peor caso", "Hacia la raíz (+)"),
              "|---|---|---|---|---|---|"]
    cumple = [_fila("Registro y serie", "S1 · El registro es aceptable",
                    "S2 · Lo que declara es honesto", "S3 · Avisa cuando falla"),
              "|---|---|---|---|"]
    for k, c in r["conditions"].items():
        como = ", ".join(f"{n} {m.removeprefix('fusion_agents.')}" for m, n in c["methods"].items())
        if "median_mm" in c:
            cifras.append(_fila(
                f"`{k}`", como,
                "{:.2f} ({:.2f}–{:.2f})".format(c["median_mm"], *c["median_range_mm"]),
                f"{c['max_median_mm']:.2f}", f"{c['max_worst_mm']:.2f}",
                f"{c['vertical_mean_mm']:+.2f}"))
        else:
            cifras.append(_fila(f"`{k}`", como, "ninguno da pose", "", "", ""))
        s1, s2, s3 = (c["criteria"][q] for q in ("S1", "S2", "S3"))
        declara = s2["declared_median_mm"]
        cumple.append(_fila(
            f"`{k}`",
            f"{si[s1['met']]}: dentro de {EPSILON_IOS_CBCT_MM} mm en toda la corona, "
            f"{s1['count']} de {s1['of']}",
            f"{si[s2['met']]}: lo declarado cubre el error mediano en {s2['count']} de {s2['of']}"
            + (f"; declara {declara:.2f} mm de mediana" if declara is not None else ""),
            f"{si[s3['met']]}: {s3['count']} de los {s3['of']} que fallan tienen confianza por "
            f"debajo de {DEFAULT_HITL_THRESHOLD}; sin pose, {s3['without_pose']}; llegan a "
            f"{DEFAULT_HITL_THRESHOLD}, {s3['trusted']} de {s3['of'] + s1['count']}"))
    lineas = [f"Medido con el código de {', '.join(f'`{c}`' for c in r['commits'])}.", "",
              *cifras, "", *cumple, ""]
    s4, producto, vale = r["S4"][CON_EL_PLANO], r["S4"]["auto"], r["validity"]
    lo, hi = SESGO_PREDICHO_MM
    if s4["n"]:
        lineas.append(
            f"S4 · Con el plano oclusal verdadero, {s4['n']} de {s4['of']} superiores van por "
            f"cortes y quedan de media a {s4['mean_mm']:+.2f} mm hacia la raíz. Se predijo entre "
            f"{lo:+.2f} y {hi:+.2f}. ¿Se sostiene? {si[s4['met']]}.")
    if producto["n"]:
        e = producto["plane_error_mm"]
        lineas.append(
            f"Con el plano que busca el producto, que no decide: {producto['n']} de "
            f"{producto['of']} van por cortes y quedan a {producto['mean_mm']:+.2f} mm. Al "
            f"buscarlo se equivoca entre {e[0]:+.1f} y {e[-1]:+.1f} mm.")
    for serie, s5 in r.get("S5", {}).items():
        lineas.append(
            f"S5 · Serie {serie}: `bordes` queda más cerca que `auto` en {s5['closer']} de "
            f"{s5['of']}, y saca del límite {s5['lost']} que `auto` dejaba dentro. ¿Gana? "
            f"{si[s5['met']]}.")
    for serie, v in r.get("vetoes", {}).items():
        s6, s7 = v["S6"], v["S7"]
        lineas.append(
            f"S6 y S7 · Serie {serie}: `bordes` veta {s6['count']} de los {s6['of']} buenos (¿se "
            f"cumple? {si[s6['met']]}) y {s7['count']} de los {s7['of']} escaneos de otra persona "
            f"(¿se cumple? {si[s7['met']]}).")
    if "change_auto" in r:
        lineas += ["", f"¿Pasa `auto` a usar `bordes`? {si[r['change_auto']]}."]
    lineas += ["", "Validez · " + (
        "sin comprobar: falta `--parecido`." if vale is None else
        "todas las cifras del §3 caen dentro de lo admitido en estos pacientes." if vale["met"] else
        f"NO VALE: se salen {', '.join(vale['outside'])}.")]
    return "\n".join(lineas) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    orden = ap.add_subparsers(dest="orden", required=True)
    m = orden.add_parser("mide", help="Registra los pacientes y mide el error de cada escaneo.")
    m.add_argument("pacientes", type=Path, nargs="+")
    m.add_argument("--salida", type=Path, required=True)
    m.add_argument("--procesos", type=int, default=1)
    m.add_argument("--registros", nargs="+", default=REGISTROS, choices=("auto", "bordes",
                                                                         "anatomico"))
    r = orden.add_parser("resume", help="La tabla y los criterios de una carpeta ya medida.")
    r.add_argument("salida", type=Path)
    for q in (m, r):
        q.add_argument("--parecido", type=Path, help="Lo que escribe parecido_cbct.py con ellos.")
    args = ap.parse_args(argv)
    parecido = args.parecido and json.loads(args.parecido.read_text(encoding="utf-8"))
    if args.orden == "mide":
        ejecucion = registro_ejecucion(sys.argv if argv is None else argv, 0)
        codigo = ejecucion["code"]
        commit = codigo["git_head"][:10] + (" con cambios" if codigo["git_dirty"] else "")
        args.salida.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(args.procesos) as ex:
            siguiente = dict(zip(args.pacientes, args.pacientes[1:] + args.pacientes[:1],
                                 strict=True)) if len(args.pacientes) > 1 else {}
            tareas = [ex.submit(mide_escaneo, p, n, args.salida, commit, tuple(args.registros),
                                siguiente.get(p))
                      for p in args.pacientes for n in ARCADAS]
            for hecha in tareas:
                hecha.result()
        ejecucion["finished_at"] = datetime.now(UTC).isoformat()
        escribe_registro(ejecucion, args.salida)
    filas = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(args.salida.glob("*-*.json"))
             if p.name != "run-record.json"]
    resumen = resume(filas, parecido)
    for nombre, texto in (("resumen.json", json.dumps(resumen, indent=2) + "\n"),
                          ("resumen.md", informe_md(resumen))):
        (args.salida / nombre).write_text(texto, encoding="utf-8")
    print(texto)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
