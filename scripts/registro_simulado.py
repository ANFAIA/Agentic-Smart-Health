#!/usr/bin/env python
"""registro_simulado.py — A qué distancia de su sitio deja el registro las coronas de un simulado.

    R=data/processed/registro-simulado
    uv run python scripts/registro_simulado.py mide $R/apartados-1/* --salida $R/medida-1
    uv run python scripts/registro_simulado.py resume $R/medida-1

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
a lanzar igual.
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

# La serie incompleta del caso clínico conserva en las coronas un tercio de los cortes, en tandas
# seguidas separadas por saltos de unos 2 mm.
DEJA_MM, QUITA_MM = 1.0, 2.0


def con_huecos(serie: cbct_agent.Serie) -> cbct_agent.Serie:
    """La serie sin parte de sus cortes, como la leería el `cbct-agent` si no estuvieran."""
    quedan = (serie.z - serie.z[0]) % (DEJA_MM + QUITA_MM) < DEJA_MM - 1e-6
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
        serie = con_huecos(completa) if huecos else completa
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


def resume(filas: list[dict]) -> dict[str, dict]:
    """Una fila por condición. Un registro que no da pose cuenta como que no cumple."""
    salida = {}
    for registro in REGISTROS:
        for huecos in (False, True):
            f = [x for x in filas if (x["mode"], x["slices_removed"]) == (registro, huecos)]
            e = [x for x in f if "error" in x]
            if not e:
                continue
            maximos = np.array([x["error"]["max_mm"] for x in e])
            medianas = np.array([x["error"]["median_mm"] for x in e])
            mal = [x for x in e if x["error"]["max_mm"] > EPSILON_IOS_CBCT_MM]
            cubre = [x["declared_mm"] is not None and x["error"]["median_mm"] <= x["declared_mm"]
                     for x in e]
            salida[f"{registro}, {'con huecos' if huecos else 'completa'}"] = {
                "n": len(f), "without_pose": len(f) - len(e),
                "within_limit": len(e) - len(mal),
                "median_mm": float(np.median(medianas)),
                "median_range_mm": [float(medianas.min()), float(medianas.max())],
                "max_median_mm": float(np.median(maximos)), "max_worst_mm": float(maximos.max()),
                "vertical_mean_mm": float(np.mean([x["error"]["vertical_mm"] for x in e])),
                "declared_covers": int(sum(cubre)),
                "bad_sent_to_review": [sum(x["confidence"] < DEFAULT_HITL_THRESHOLD for x in mal),
                                       len(mal)],
                "good_sent_to_review": [sum(x["confidence"] < DEFAULT_HITL_THRESHOLD for x in e
                                            if x not in mal), len(e) - len(mal)],
                "seconds_median": float(np.median([x["seconds"] for x in e]))}
    return salida


def tabla_md(resumen: dict[str, dict]) -> str:
    lineas = [f"| Registro y serie | Dentro de {EPSILON_IOS_CBCT_MM} mm en toda la corona | Error "
              "mediano (mm) | Peor punto, mediana | Peor punto, peor caso | Hacia la raíz (+) | Lo "
              "declarado cubre | Malos que manda a revisión |", "|---|---|---|---|---|---|---|---|"]
    lineas += [f"| `{k}` | {r['within_limit']} de {r['n']} | {r['median_mm']:.2f} "
               f"({r['median_range_mm'][0]:.2f}–{r['median_range_mm'][1]:.2f}) | "
               f"{r['max_median_mm']:.2f} | {r['max_worst_mm']:.2f} | {r['vertical_mean_mm']:+.2f} "
               f"| {r['declared_covers']} de {r['n']} | "
               f"{r['bad_sent_to_review'][0]} de {r['bad_sent_to_review'][1]} |"
               for k, r in resumen.items()]
    return "\n".join(lineas) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    orden = ap.add_subparsers(dest="orden", required=True)
    m = orden.add_parser("mide", help="Registra los pacientes y mide el error de cada escaneo.")
    m.add_argument("pacientes", type=Path, nargs="+")
    m.add_argument("--salida", type=Path, required=True)
    m.add_argument("--procesos", type=int, default=1)
    s = orden.add_parser("resume", help="La tabla de una carpeta ya medida.")
    s.add_argument("carpeta", type=Path)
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
    resumen = resume(filas)
    (carpeta / "resumen.json").write_text(json.dumps(resumen, indent=2) + "\n", encoding="utf-8")
    (carpeta / "resumen.md").write_text(tabla_md(resumen), encoding="utf-8")
    print(tabla_md(resumen))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
