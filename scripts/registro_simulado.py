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

Cada escaneo pasa por la ingesta y la fusión de `caso_completo.py`, sin cambiar nada de ellas, con
la serie CBCT completa y con huecos. `--registros` dice con cuáles de los de `prepara_registro`; si
no, con el de por defecto (`auto`). El error de cada vértice de corona es la distancia entre dónde
lo deja el registro y dónde está de verdad en el paciente. Qué vértices son corona lo dice el
clínico que etiquetó la arcada, no nuestro segmentador. A `auto` se le da además el escaneo del
paciente siguiente, que tendría que vetar.

⚠️ En las notas, `auto` es lo que se hacía antes (por cortes, que ya no está, o el clásico) y
`bordes`, el `auto` de ahora. S4 y S5 eran sobre los registros que se quitaron. Las cifras de cada
nota se repiten desde el commit que dice.

Con `--corte 0.5`, el CBCT se acaba a media corona y deja fuera la mitad de la que se registra, como
uno de un solo maxilar. Cada corte, en su carpeta. `--registros auto antes` lo compara con el
programa que había hasta entonces, que no lo miraba.

Si el paciente se movió a media toma (`SALTO=2 scripts/fabrica_simulados.sh GRUPO`), su boca sale
dos veces, y se mide el error con cada copia. El resumen dice en cuántos lo nota el programa.

Con `--ortodoncia`, entre el CBCT y el escaneo se han movido dientes. `alinear` mueve 1,5 mm los
seis de delante, cada uno hacia un lado; `retraer`, 3 mm hacia atrás los seis; `ensanchar`, 1,5 mm
hacia fuera los de detrás. El error se mide solo en los que no se han movido.

`mide` escribe un JSON por escaneo y condición y se salta los que ya están: si se corta, se vuelve
a lanzar igual. `resume` saca la tabla y dice si se cumple cada criterio de la nota. `--parecido` es
lo que escribe `scripts/parecido_cbct.py` con esos pacientes, y dice si el simulador vale: se pasa
antes de medir.
"""

from __future__ import annotations

import argparse
import json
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
from scipy.spatial import cKDTree

RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))
sys.path.insert(0, str(RAIZ / "apps/agent-orchestrator/src"))
sys.path.insert(0, str(RAIZ / "scripts"))

from agent_orchestrator.pipeline import (  # noqa: E402
    DEFAULT_HITL_THRESHOLD,
    REGISTROS,
    CaseInput,
    IngestionPipeline,
    PipelineResult,
)
from analysis_agents import (  # noqa: E402
    absorbe_islas,
    afina_fronteras,
    quita_motas,
    rellena_etiquetas,
    rellena_huecos_interiores,
)
from caso_completo import escribe_registro, registro_ejecucion  # noqa: E402
from export_agents.stl import write_binary_stl  # noqa: E402
from fusion_agents import bordes  # noqa: E402
from fusion_agents.registration import (  # noqa: E402
    EPSILON_IOS_CBCT_MM,
    kabsch,
    quaternion_to_matrix,
)
from ingestion_agents import ArtifactStore, cbct_agent  # noqa: E402
from ingestion_agents.mesh_agent import read_mesh  # noqa: E402
from registro_entre_cbct import _a_json  # noqa: E402

RESUMEN_EN = "Measures the CBCT-to-scanner registration error on simulated patients."

ARCADAS = {"superior": "upper", "inferior": "lower"}

ESCANEOS, CUBIERTOS = 24, 20  # un grupo apartado son doce pacientes con dos arcadas; S2 pide 20

# A la serie del caso clínico le falta más de la mitad de los cortes. En las coronas conserva uno de
# cada tres, sueltos, y es ahí donde se quitan aquí.
MEDIO_ALTO_CORONAS_MM, UNO_DE_CADA = 12.0, 3

# S6 y S7, de 24: cuántos buenos puede vetar `auto`, y cuántos escaneos de otra persona tiene que
# vetar por lo menos.
BUENOS_VETADOS, DE_OTRO_VETADOS = 2, 22
DE_OTRO = "auto con el escaneo de otro"
ANTES = "antes"  # `auto` sin mirar si el CBCT se acaba a media corona, como hasta la 0.6.0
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


def cortada(
    serie: cbct_agent.Serie, corona: np.ndarray, fuera: float, hacia_raiz: np.ndarray
) -> cbct_agent.Serie:
    """La serie acabada a media corona: sin los cortes donde cae esa parte de `corona`, contando
    desde las cúspides."""
    suben = hacia_raiz[2] > 0  # los de arriba tienen la raíz más arriba que las cúspides
    plano = np.quantile(corona[:, 2], fuera if suben else 1 - fuera)
    quedan = serie.z >= plano if suben else serie.z <= plano
    return replace(serie, volume=serie.volume[quedan], z=serie.z[quedan])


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
    return informe.get("seed_spread_mm", {}).get("median")


def limpia(V: np.ndarray, etiquetas: np.ndarray) -> np.ndarray:
    """Las limpiezas que hace `caso_completo.py` antes de separar los dientes que se tocan."""
    e = rellena_etiquetas(V, etiquetas.astype(np.int64))
    for paso in (absorbe_islas, afina_fronteras, quita_motas, rellena_huecos_interiores):
        e, _ = paso(V, e)
    return e


def lee_escaneo(carpeta: Path, nombre: str) -> tuple[Path, np.ndarray, np.ndarray]:
    """`(STL, vértices, etiquetas FDI)`, con las etiquetas limpias como en un caso real."""
    stl = carpeta / f"escaneo-{nombre}.stl"
    V = read_mesh(stl)["positions"].astype(np.float64)
    etiquetas = np.load(carpeta / f"fdi-{nombre}" / f"etiquetas_{ARCADAS[nombre]}.npy")
    return stl, V, limpia(V, etiquetas)


def _lado(diente: int) -> int:
    """1 si es de la derecha del paciente, y -1 si es de la izquierda."""
    return 1 if diente // 10 in (1, 4) else -1


def mueve_dientes(V: np.ndarray, fdi: np.ndarray, como: str, semilla: str
                  ) -> tuple[np.ndarray, list[int]]:
    """Los vértices del escaneo con dientes movidos por una ortodoncia, y cuáles se han movido.

    Cada corona va entera. La derecha y el frente salen de dónde está cada diente en la arcada.
    """
    centros = {int(d): V[fdi == d].mean(axis=0) for d in np.unique(fdi[fdi > 0])}
    delante, detras = ([c for d, c in centros.items() if (d % 10 <= 3) == frente]
                       for frente in (True, False))
    frente = np.mean(delante, axis=0) - np.mean(detras, axis=0)
    derecha = (np.mean([c for d, c in centros.items() if _lado(d) > 0], axis=0)
               - np.mean([c for d, c in centros.items() if _lado(d) < 0], axis=0))
    frente = frente / np.linalg.norm(frente)
    derecha = derecha - (derecha @ frente) * frente
    derecha = derecha / np.linalg.norm(derecha)
    azar = np.random.default_rng(list(semilla.encode()))
    V, movidos = V.copy(), []
    for d in centros:
        if (d % 10 <= 3) == (como == "ensanchar"):
            continue
        if como == "ensanchar":
            hacia, mm = _lado(d) * derecha, 1.5
        elif como == "retraer":
            hacia, mm = -frente, 3.0
        else:
            angulo, arriba = azar.uniform(0, 2 * np.pi), azar.uniform(-0.3, 0.3)
            hacia = (np.cos(angulo) * frente + np.sin(angulo) * derecha
                     + arriba * np.cross(derecha, frente))
            hacia, mm = hacia / np.linalg.norm(hacia), 1.5
        V[fdi == d] += mm * hacia
        movidos.append(d)
    return V, movidos


def mide_escaneo(carpeta: Path, nombre: str, destino: Path, commit: str,
                 registros: tuple[str, ...] = ("auto",), otro: Path | None = None,
                 corte: float = 0.0, ortodoncia: str | None = None) -> None:
    """Un escaneo con cada registro, con la serie completa y con huecos. S7 si se da la carpeta de
    `otro` paciente. Con `corte`, al CBCT le falta esa parte de las coronas. Con `ortodoncia`, al
    escaneo se le mueven dientes, y solo se mide con la serie completa."""
    condiciones = [(h, r) for h in ((False,) if ortodoncia else (False, True)) for r in registros]
    if "auto" in registros and otro is not None and not ortodoncia:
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
    movidos: list[int] = []
    if ortodoncia:
        caras = read_mesh(stl)["faces"]
        V, movidos = mueve_dientes(V, fdi, ortodoncia, f"{carpeta.name}/{nombre}")
        stl = destino / "escaneos" / carpeta.name / stl.name
        stl.parent.mkdir(parents=True, exist_ok=True)
        write_binary_stl(stl, V, caras)
        # Al leerlo los vértices salen en otro orden, y cada uno se lleva lo suyo.
        leidos = read_mesh(stl)["positions"].astype(np.float64)
        cual = cKDTree(V).query(leidos)[1]
        V, etiquetas, fdi, sitio = leidos, etiquetas[cual], fdi[cual], sitio[cual]
        fdi = np.where(np.isin(fdi, movidos), 0, fdi)  # el error, solo en los que no se han movido
    corona, salto = fdi > 0, salto_de(carpeta)
    raiz = boca[:, :3] @ np.array([0.0, 0.0, 1.0 if nombre == "superior" else -1.0])
    # Lo mejor que puede hacer un movimiento rígido: lo que queda es la deformación del escaneo.
    R, t = kabsch(V[corona], sitio[corona])
    suelo = error_de(V[corona] @ R.T + t, sitio[corona], raiz)
    completa = cbct_agent._read_series(carpeta / "serie")
    for huecos in sorted({h for h, _ in pendientes}):
        serie = con_huecos(completa, paciente) if huecos else completa
        if corte:
            serie = cortada(serie, sitio[corona], corte, raiz)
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
                          "slices_removed": huecos, "cut_off": corte, "commit": commit,
                          "floor": suelo, "orthodontics": ortodoncia, "moved_teeth": movidos}
                try:
                    if malla not in ingeridos:
                        ingeridos[malla] = pipe.run(CaseInput(
                            acquisition_id=_id(carpeta, nombre, "", huecos), mesh=malla,
                            cbct=carpeta / "serie"))
                    with (patch.multiple(bordes, CORTADA=1.0, SIN_CORONAS=1.0)
                          if registro == ANTES else nullcontext()):
                        fus = pipe.fuse(
                            ingeridos[malla], malla=malla, dos_arcadas=True,
                            etiquetas_origen=fdi_malla,
                            registro="auto" if registro in (DE_OTRO, ANTES) else registro)
                except Exception as x:  # cuenta como un escaneo sin pose, y se dice cuál
                    salida |= {"exception": f"{type(x).__name__}: {x}"}
                else:
                    salida |= _lo_que_dice(fus)
                    if registro != DE_OTRO and "rotation" in salida:
                        salida |= _en_que_se_equivoca(salida, V, sitio, fdi, raiz, R)
                        if salto.any():
                            otra = _en_que_se_equivoca(salida, V, sitio + salto, fdi, raiz, R)
                            salida["error_other_copy"] = otra["error"]
                salida["seconds"] = round(time.perf_counter() - inicio, 1)
                ruta = destino / f"{_id(carpeta, nombre, registro, huecos)}.json"
                ruta.with_suffix(".tmp").write_text(json.dumps(
                    _a_json(salida), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                ruta.with_suffix(".tmp").replace(ruta)


def salto_de(carpeta: Path) -> np.ndarray:
    """Cuánto se desplazó el paciente a media toma, en mm. Ceros si no se movió."""
    ruta = carpeta / "cbct.json"
    dice = json.loads(ruta.read_text(encoding="utf-8")) if ruta.is_file() else {}
    return np.array(dice.get("jump_mm", [0.0] * 3))


def _lo_que_dice(fus: PipelineResult) -> dict:
    """La pose que da la fusión y lo que declara de ella."""
    informe = fus.registration_report or {}
    salida = {"method": informe.get("method", "ICP clásico"), "report": informe,
              "gate": fus.hitl_reasons, "vetoed": informe.get("veto") is not None}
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


def vetos(filas: list[dict]) -> dict[str, dict]:
    """S6 y S7: cuántos escaneos buenos veta `auto`, y cuántos de los que son de otra persona."""
    salida = {}
    for serie, huecos in SERIES.items():
        suyo, de_otro = ([x for x in filas if (x["mode"], x["slices_removed"]) == (modo, huecos)]
                         for modo in ("auto", DE_OTRO))
        buenos = [x for x in suyo
                  if "error" in x and x["error"]["max_mm"] <= EPSILON_IOS_CBCT_MM]
        s6, s7 = (sum(x.get("vetoed", False) for x in f) for f in (buenos, de_otro))
        salida[serie] = {
            "S6": {"met": s6 <= BUENOS_VETADOS if len(suyo) == ESCANEOS else None,
                   "count": s6, "of": len(buenos)},
            "S7": {"met": s7 >= DE_OTRO_VETADOS if len(de_otro) == ESCANEOS else None,
                   "count": s7, "of": len(de_otro), "trusted": sum(
                       x.get("confidence", 0) >= DEFAULT_HITL_THRESHOLD for x in de_otro)}}
    return salida


def nota_que_se_movio(filas: list[dict]) -> dict[str, dict[str, int]]:
    """En cuántos escaneos suyos `auto` dice que el paciente se movió a media toma, porque la boca
    sale dos veces. Y en cuántos de los que acepta lo declarado cubre el error con las dos copias.
    """
    salida = {}
    for serie, huecos in SERIES.items():
        suyos = [x for x in filas if (x["mode"], x["slices_removed"]) == ("auto", huecos)]
        aceptados = [x for x in suyos if "error" in x and not x.get("vetoed")]
        salida[serie] = {
            "of": len(suyos), "vetoed": sum(x.get("vetoed", False) for x in suyos),
            "warned": sum(bool((x.get("report", {}).get("second_image") or {}).get("moved"))
                          for x in aceptados),
            "covered": sum((x["declared_mm"] or 0) >= max(
                x[e]["median_mm"] for e in ("error", "error_other_copy") if e in x)
                for x in aceptados)}
    return salida


def con_ortodoncia(filas: list[dict]) -> dict | None:
    """Con dientes movidos: cuántos acepta, si en ellos las coronas que no se han movido quedan en
    su sitio, y si los dientes en los que dice que se apoya son de los que no se han movido."""
    if not (f := [x for x in filas if x.get("orthodontics")]):
        return None
    aceptados = [x for x in f if "error" in x and not x["vetoed"]]
    apoyos = [int(d) in x["moved_teeth"] for x in aceptados
              for d in x["report"].get("supported_by") or []]
    return {"how": f[0]["orthodontics"], "of": len(f), "accepted": len(aceptados),
            "only_on_some_teeth": sum(bool(x["report"].get("supported_by")) for x in aceptados),
            "accepted_inside": sum(x["error"]["max_mm"] <= EPSILON_IOS_CBCT_MM for x in aceptados),
            "trusted": sum(x["confidence"] >= DEFAULT_HITL_THRESHOLD for x in aceptados),
            "supporting_teeth": len(apoyos), "supporting_but_moved": sum(apoyos)}


def resume(filas: list[dict], parecido: dict | None = None) -> dict:
    """Las cifras y los criterios de cada condición, los vetos y si el simulador vale (§3)."""
    modos = {x["mode"] for x in filas}
    if len(cortes := {x.get("cut_off", 0.0) for x in filas}) > 1:
        raise ValueError("hay escaneos con el CBCT cortado a distintas alturas: cada una, aparte")
    if len({x.get("orthodontics") for x in filas}) > 1:
        raise ValueError("hay escaneos con ortodoncias distintas: cada una, aparte")
    condiciones = {}
    for registro in sorted(modos - {DE_OTRO}):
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
               "validity": vale, "cut_off": max(cortes, default=0.0),
               "moved": nota_que_se_movio(filas), "orthodontics": con_ortodoncia(filas)}
    if DE_OTRO in modos:
        resumen["vetoes"] = vetos(filas)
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
              *([f"El CBCT deja fuera el {r['cut_off']:.0%} de las coronas.", ""]
                if r["cut_off"] else []),
              *cifras, "", *cumple, ""]
    for serie, v in r.get("vetoes", {}).items():
        s6, s7 = v["S6"], v["S7"]
        lineas.append(
            f"S6 y S7 · Serie {serie}: `auto` veta {s6['count']} de los {s6['of']} buenos (¿se "
            f"cumple? {si[s6['met']]}) y {s7['count']} de los {s7['of']} escaneos de otra persona "
            f"(¿se cumple? {si[s7['met']]}); {s7['trusted']} de estos llegan a "
            f"{DEFAULT_HITL_THRESHOLD}.")
    for serie, m in r["moved"].items():
        lineas.append(
            f"¿Se movió el paciente? Serie {serie}: de {m['of']}, `auto` veta {m['vetoed']} y "
            f"avisa en otros {m['warned']}. De los {m['of'] - m['vetoed']} que no veta, lo que "
            f"declara cubre el error en {m['covered']}.")
    if o := r.get("orthodontics"):
        lineas.append(
            f"Con dientes movidos (`{o['how']}`): de {o['of']}, acepta {o['accepted']}, "
            f"{o['only_on_some_teeth']} de ellos apoyándose solo en parte de los dientes. En "
            f"{o['accepted_inside']} la corona de los que no se han movido queda dentro de "
            f"{EPSILON_IOS_CBCT_MM} mm, y {o['trusted']} llegan a {DEFAULT_HITL_THRESHOLD}. De los "
            f"{o['supporting_teeth']} dientes en los que se apoya, se habían movido "
            f"{o['supporting_but_moved']}.")
    vale = r["validity"]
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
    m.add_argument("--registros", nargs="+", default=("auto",),
                   choices=(*REGISTROS, ANTES))
    m.add_argument("--corte", type=float, default=0.0, metavar="PARTE",
                   help="Qué parte de las coronas deja fuera el CBCT, de 0 a 1.")
    m.add_argument("--ortodoncia", choices=("alinear", "retraer", "ensanchar"),
                   help="Mueve dientes del escaneo, como si los hubieran movido después del CBCT.")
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
                                siguiente.get(p), args.corte, args.ortodoncia)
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
