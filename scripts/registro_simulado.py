#!/usr/bin/env python
"""registro_simulado.py — A qué distancia de su sitio deja el registro las coronas de un simulado.

    R=data/processed/registro-simulado
    uv run python scripts/registro_simulado.py mide $R/apartados-1/* --salida $R/medida-1
    uv run python scripts/registro_simulado.py resume $R/medida-1 --parecido $R/parecido-1.json

Los pacientes los fabrican `scripts/paciente_simulado.py` y `scripts/cbct_simulado.py`, y las
etiquetas FDI de cada escaneo las pone `scripts/segmentar_fdi.py` como en un caso real, en
`fdi-superior/` y `fdi-inferior/` de la carpeta del paciente. Qué se mide, con qué criterios y qué
no se puede afirmar: `docs/research/registro-simulado.md`.

Cada escaneo pasa por la ingesta y la fusión de `caso_completo.py`, sin cambiar nada de ellas, en
cuatro condiciones: el registro por defecto (`auto`) y el anatómico, con la serie CBCT completa y
con huecos. El error de cada vértice de corona es la distancia entre dónde lo deja el registro y
dónde está de verdad en el paciente. Qué vértices son corona lo dice el clínico que etiquetó la
arcada, no nuestro segmentador.

`mide` escribe un JSON por escaneo y condición y se salta los que ya están: si se corta, se vuelve
a lanzar igual. `resume` saca la tabla y dice si se cumple cada criterio de la nota. Con
`--parecido`, que es lo que escribe `scripts/parecido_cbct.py`, dice también si el simulador vale.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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
)
from caso_completo import escribe_registro, registro_ejecucion  # noqa: E402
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

# La serie incompleta del caso clínico conserva en las coronas uno de cada tres o cuatro cortes,
# sueltos y sin orden.
SE_QUEDAN = 1 / 3

# S4: lo que `docs/research/registro-sesgo-vertical.md` predijo que se irían hacia la raíz.
SESGO_PREDICHO_MM = (0.22, 0.75)


def con_huecos(serie: cbct_agent.Serie, semilla: int) -> cbct_agent.Serie:
    """La serie sin parte de sus cortes, como la leería el `cbct-agent` si no estuvieran."""
    quedan = np.random.default_rng(semilla).random(len(serie.z)) < SE_QUEDAN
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


def mide_escaneo(carpeta: Path, nombre: str, destino: Path) -> None:
    """Las cuatro condiciones de un escaneo."""
    pendientes = [(h, r) for h in (False, True) for r in REGISTROS
                  if not (destino / f"{_id(carpeta, nombre, r, h)}.json").is_file()]
    if not pendientes:
        return
    stl = carpeta / f"escaneo-{nombre}.stl"
    V = read_mesh(stl)["positions"].astype(np.float64)
    etiquetas = limpia(V, np.load(
        carpeta / f"fdi-{nombre}" / f"etiquetas_{ARCADAS[nombre]}.npy"))[0]
    with np.load(carpeta / "verdad.npz") as z:
        sitio = z[f"{nombre}_sitio"].astype(np.float64)
        fdi, boca = z[f"{nombre}_fdi"].astype(int), z["boca_a_cbct"][:, :3]
    corona = fdi > 0
    raiz = boca @ np.array([0.0, 0.0, 1.0 if nombre == "superior" else -1.0])
    # Lo mejor que puede hacer un movimiento rígido: lo que queda es la deformación del escaneo.
    R, t = kabsch(V[corona], sitio[corona])
    suelo = error_de(V[corona] @ R.T + t, sitio[corona], raiz)
    completa = cbct_agent._read_series(carpeta / "serie")
    for huecos in sorted({h for h, _ in pendientes}):
        serie = con_huecos(completa, int(carpeta.name)) if huecos else completa
        with TemporaryDirectory(dir=destino) as tmp, \
                patch.object(cbct_agent, "_read_series", lambda _, s=serie: s):
            pipe = IngestionPipeline(ArtifactStore(Path(tmp) / "a"), quarantine_dir=Path(tmp) / "q",
                                     cbct_recorte_dental=True, cbct_max_primitivas=1_500_000)
            r = pipe.run(CaseInput(acquisition_id=_id(carpeta, nombre, "", huecos), mesh=stl,
                                   cbct=carpeta / "serie"))
            for registro in (q for h, q in pendientes if h == huecos):
                inicio = time.perf_counter()
                fus = pipe.fuse(r, malla=stl, dos_arcadas=True, etiquetas_origen=etiquetas,
                                registro=registro)
                informe = fus.registration_report or {}
                salida = {"patient": f"{carpeta.parent.name}/{carpeta.name}", "arch": nombre,
                          "mode": registro, "slices_removed": huecos,
                          "method": informe.get("method", "ICP clásico"),
                          "seconds": round(time.perf_counter() - inicio, 1), "floor": suelo,
                          "report": informe, "gate": fus.hitl_reasons}
                tr = fus.snapshot.provenance.transform if fus.snapshot is not None else None
                if tr is not None:
                    G, d = quaternion_to_matrix(tr.rotation), np.asarray(tr.translation)
                    movidos = V @ G.T + d
                    declarada = dispersion_declarada(informe)
                    salida |= {
                        "error": error_de(movidos[corona], sitio[corona], raiz),
                        "rotation_deg": float(np.degrees(np.arccos(np.clip(
                            (np.trace(G @ R.T) - 1) / 2, -1, 1)))),
                        "per_tooth": {str(q): error_de(movidos[fdi == q], sitio[fdi == q], raiz)
                                      for q in np.unique(fdi[corona])},
                        "confidence": fus.snapshot.provenance.confidence, "declared_mm": declarada,
                        "rotation": G, "translation": d}
                ruta = destino / f"{_id(carpeta, nombre, registro, huecos)}.json"
                ruta.with_suffix(".tmp").write_text(json.dumps(
                    _a_json(salida), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                ruta.with_suffix(".tmp").replace(ruta)


def _id(carpeta: Path, nombre: str, registro: str, huecos: bool) -> str:
    return "-".join(p for p in (carpeta.parent.name, carpeta.name, nombre, registro,
                                "huecos" if huecos else "completa") if p)


def criterios(f: list[dict]) -> dict[str, dict]:
    """S1, S2 y S3 de la nota (§5) en una condición. Un escaneo sin pose falla S1 y en S3 va aparte;
    el que no declara ninguna incertidumbre no cubre."""
    con_pose = [x for x in f if "error" in x]
    mal = [x for x in con_pose if x["error"]["max_mm"] > EPSILON_IOS_CBCT_MM]
    dentro = len(con_pose) - len(mal)
    cubre = sum(x["declared_mm"] is not None and x["error"]["median_mm"] <= x["declared_mm"]
                for x in con_pose)
    avisa = sum(x["confidence"] < DEFAULT_HITL_THRESHOLD for x in mal)
    return {"S1": {"met": dentro == len(f), "count": dentro, "of": len(f)},
            "S2": {"met": 24 * cubre >= 20 * len(f), "count": cubre, "of": len(f)},
            "S3": {"met": 10 * avisa >= 9 * len(mal), "count": avisa, "of": len(mal),
                   "without_pose": len(f) - len(con_pose)}}


def sesgo_vertical(filas: list[dict]) -> dict | None:
    """S4: cuánto deja hacia la raíz las coronas superiores el registro `auto` con huecos."""
    f = [x for x in filas
         if (x["mode"], x["slices_removed"], x["arch"]) == ("auto", True, "superior")]
    e = [x["error"]["vertical_mm"] for x in f if "error" in x]
    if not e:
        return None
    media = float(np.mean(e))
    return {"met": SESGO_PREDICHO_MM[0] <= media <= SESGO_PREDICHO_MM[1], "mean_mm": media,
            "predicted_mm": list(SESGO_PREDICHO_MM), "n": len(e), "without_pose": len(f) - len(e)}


def resume(filas: list[dict], parecido: dict | None = None) -> dict:
    """Las cifras y los criterios de cada condición, S4 y si el simulador vale (§3)."""
    condiciones = {}
    for registro in REGISTROS:
        for huecos in (False, True):
            f = [x for x in filas if (x["mode"], x["slices_removed"]) == (registro, huecos)]
            e = [x for x in f if "error" in x]
            if not f:
                continue
            c = {"criteria": criterios(f),
                 "seconds_median": float(np.median([x["seconds"] for x in f]))}
            if e:
                maximos = np.array([x["error"]["max_mm"] for x in e])
                medianas = np.array([x["error"]["median_mm"] for x in e])
                bien = [x for x in e if x["error"]["max_mm"] <= EPSILON_IOS_CBCT_MM]
                c |= {"median_mm": float(np.median(medianas)),
                      "median_range_mm": [float(medianas.min()), float(medianas.max())],
                      "max_median_mm": float(np.median(maximos)),
                      "max_worst_mm": float(maximos.max()),
                      "vertical_mean_mm": float(np.mean([x["error"]["vertical_mm"] for x in e])),
                      "good_sent_to_review": [sum(x["confidence"] < DEFAULT_HITL_THRESHOLD
                                                  for x in bien), len(bien)]}
            condiciones[f"{registro}, {'con huecos' if huecos else 'completa'}"] = c
    vale = None
    if parecido is not None:
        if len(parecido["simulated"]) != len({x["patient"] for x in filas}):
            raise ValueError("el parecido no es de estos pacientes: no son los mismos")
        fuera = [k for k, v in parecido["comparison"].items() if not v["ok"]]
        vale = {"met": not fuera, "outside": fuera}
    return {"conditions": condiciones, "S4": sesgo_vertical(filas), "validity": vale}


def _fila(*celdas: str) -> str:
    return f"| {' | '.join(celdas)} |"


def informe_md(r: dict) -> str:
    """Las dos tablas y las dos frases que van a la nota."""
    si = {True: "sí", False: "no"}
    cifras = [_fila("Registro y serie", "Error mediano (mm)", "Peor punto, mediana",
                    "Peor punto, peor caso", "Hacia la raíz (+)",
                    "Buenos que también manda a revisión"), "|---|---|---|---|---|---|"]
    cumple = [_fila("Registro y serie", "S1 · El registro es aceptable",
                    "S2 · Lo que declara es honesto", "S3 · Avisa cuando falla"),
              "|---|---|---|---|"]
    for k, c in r["conditions"].items():
        if "median_mm" in c:
            cifras.append(_fila(
                f"`{k}`", "{:.2f} ({:.2f}–{:.2f})".format(c["median_mm"], *c["median_range_mm"]),
                f"{c['max_median_mm']:.2f}", f"{c['max_worst_mm']:.2f}",
                f"{c['vertical_mean_mm']:+.2f}", "{} de {}".format(*c["good_sent_to_review"])))
        else:
            cifras.append(_fila(f"`{k}`", "ninguno da pose", "", "", "", ""))
        s1, s2, s3 = (c["criteria"][q] for q in ("S1", "S2", "S3"))
        aparte = f"; {s3['without_pose']} sin pose, aparte" if s3["without_pose"] else ""
        cumple.append(_fila(
            f"`{k}`",
            f"{si[s1['met']]}: dentro de {EPSILON_IOS_CBCT_MM} mm en toda la corona, "
            f"{s1['count']} de {s1['of']}",
            f"{si[s2['met']]}: lo declarado cubre el error mediano en {s2['count']} de {s2['of']}",
            f"{si[s3['met']]}: avisa en {s3['count']} de los {s3['of']} que fallan{aparte}"))
    lineas = [*cifras, "", *cumple]
    s4, vale = r["S4"], r["validity"]
    if s4 is not None:
        lineas += ["", f"S4 · Las {s4['n']} superiores en `auto` con huecos quedan de media a "
                   f"{s4['mean_mm']:+.2f} mm hacia la raíz. Se predijo entre "
                   f"{s4['predicted_mm'][0]:+.2f} y {s4['predicted_mm'][1]:+.2f}: "
                   f"{'se sostiene' if s4['met'] else 'no se sostiene'}."
                   + (f" {s4['without_pose']} sin pose no cuentan." if s4["without_pose"] else "")]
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
    s = orden.add_parser("resume", help="La tabla y los criterios de una carpeta ya medida.")
    s.add_argument("carpeta", type=Path)
    s.add_argument("--parecido", type=Path, help="Lo que escribe parecido_cbct.py con ellos.")
    args = ap.parse_args(argv)
    if args.orden == "mide":
        ejecucion = registro_ejecucion(sys.argv if argv is None else argv, 0)
        args.salida.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(args.procesos) as ex:
            tareas = [ex.submit(mide_escaneo, p, n, args.salida)
                      for p in args.pacientes for n in ARCADAS]
            for hecha in tareas:
                hecha.result()
        ejecucion["finished_at"] = datetime.now(UTC).isoformat()
        escribe_registro(ejecucion, args.salida)
    carpeta = args.salida if args.orden == "mide" else args.carpeta
    filas = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(carpeta.glob("*-*.json"))
             if p.name != "run-record.json"]
    parecido = getattr(args, "parecido", None)
    resumen = resume(filas, parecido and json.loads(parecido.read_text(encoding="utf-8")))
    (carpeta / "resumen.json").write_text(json.dumps(resumen, indent=2) + "\n", encoding="utf-8")
    (carpeta / "resumen.md").write_text(informe_md(resumen), encoding="utf-8")
    print(informe_md(resumen))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
