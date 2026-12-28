#!/usr/bin/env python
"""tre_bolas.py — Error del registro CBCT↔escáner, medido con un modelo con bolas pegadas.

    D=data/processed/bolas/modelo-a/escaneo-1
    # 1. ¿Vale el escaneo? Busca las bolas y deja el STL sin ellas.
    uv run python scripts/tre_bolas.py --stl superior-1.stl --cbct serie/ \\
        --diametro 5.95 --bolas 10 --salida $D
    # 2. Las etiquetas FDI del escaneo sin bolas, como en cualquier caso.
    uv run python scripts/segmentar_fdi.py --arcada upper --referencias-entrenamiento 18 \\
        --escaneo $D/superior-1-sin-bolas.stl --salida $D/fdi
    # 3. Registra como en un caso real y mide el error.
    uv run python scripts/tre_bolas.py --stl superior-1.stl --cbct serie/ \\
        --diametro 5.95 --bolas 10 --registro auto --arcadas 2 \\
        --fdi $D/fdi/etiquetas_upper.npy --salida $D/auto

Cómo se prepara y se escanea el modelo: `docs/spec/uos-protocolo-modelo-con-bolas.md`. Diseño,
límites y lectura, fijados antes de tener ningún escaneo:
`docs/research/registro-modelo-con-bolas.md`.

Las bolas dan la transformación verdadera del escáner al CBCT. Si no cumplen los límites de la
nota se dice por qué y **no se mide nada contra ellas** (código de salida 1). Si los cumplen, se
tapan en las dos modalidades y el modelo pasa por la ingesta y la fusión de `caso_completo.py`,
sin cambiar nada de ellas. El error es la distancia entre dónde deja el pipeline cada vértice de
corona y dónde lo ponen las bolas.

Los DICOM no se tocan: las bolas se tapan en memoria. Con `--huecos` se imita una serie a la que
le faltan cortes, también en memoria; la referencia sale siempre de la serie completa.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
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
from analysis_agents.orientacion import marco_orientado  # noqa: E402
from caso_completo import escribe_registro, registro_ejecucion  # noqa: E402
from consistencia_registro import _digesto_serie, _sha  # noqa: E402
from export_agents.anatomia import anatomical_frame  # noqa: E402
from export_agents.stl import write_binary_stl  # noqa: E402
from fusion_agents import bolas as fb  # noqa: E402
from fusion_agents.preparacion import arcada_del_nombre  # noqa: E402
from fusion_agents.registration import EPSILON_IOS_CBCT_MM, quaternion_to_matrix  # noqa: E402
from fusion_agents.semilla import poblacion  # noqa: E402
from ingestion_agents import ArtifactStore, cbct_agent  # noqa: E402
from ingestion_agents.mesh_agent import read_mesh  # noqa: E402
from precision_registro import _a_json, limpia  # noqa: E402

RESUMEN_EN = ("Measures the CBCT-to-scanner registration error against spheres glued to a "
              "dental model.")


# La serie incompleta del caso clínico conserva en las coronas un tercio de los cortes, en tandas
# seguidas separadas por saltos de unos 2 mm.
DEJA_MM, QUITA_MM = 1.0, 2.0


def con_huecos(serie: cbct_agent.Serie) -> cbct_agent.Serie:
    """La serie sin parte de sus cortes, como la leería el `cbct-agent` si no estuvieran."""
    quedan = (serie.z - serie.z[0]) % (DEJA_MM + QUITA_MM) < DEJA_MM
    z = serie.z[quedan]
    return replace(serie, volume=serie.volume[quedan], z=z, huecos=cbct_agent.cuenta_huecos(z),
                   spacing=(*serie.spacing[:2], float(np.median(np.diff(z)))))


def registra(stl: Path, serie: cbct_agent.Serie, etiquetas: np.ndarray | None,
             args: argparse.Namespace) -> PipelineResult:
    """La ingesta y la fusión de `caso_completo.py`. La serie entra ya tapada, desde memoria."""
    pipe = IngestionPipeline(ArtifactStore(args.salida / "artifacts"),
                             quarantine_dir=args.salida / "quarantine",
                             cbct_recorte_dental=True, cbct_max_primitivas=1_500_000)
    caso = CaseInput(acquisition_id="modelo-con-bolas", mesh=stl, cbct=args.cbct)
    with patch.object(cbct_agent, "_read_series", lambda _: serie):
        r = pipe.run(caso)
    return pipe.fuse(r, malla=stl, dos_arcadas=args.arcadas == 2, etiquetas_origen=etiquetas,
                     registro=args.registro)


def dispersion_declarada(informe: dict) -> float | None:
    """Lo que el pipeline dice que se mueve su pose (mediana en las coronas), en mm."""
    if "uncertainty" in informe:
        return informe["uncertainty"]["U_median_mm"]
    medianas = [informe[k]["median"] for k in ("threshold_spread_mm", "start_spread_mm",
                                               "seed_spread_mm") if k in informe]
    return math.hypot(*medianas) if medianas else None


def lectura_a1(maximo: float, incertidumbre: float) -> str:
    """El criterio A1 con la incertidumbre de la referencia (§5 de la nota)."""
    if maximo + incertidumbre <= EPSILON_IOS_CBCT_MM:
        return "cumple"
    return "falla" if maximo - incertidumbre > EPSILON_IOS_CBCT_MM else "indeterminado"


def mide(fus: PipelineResult, malla: dict, etiquetas: np.ndarray | None, ref: dict) -> dict:
    """El error de la pose del pipeline contra la de las bolas, sobre las coronas del escáner."""
    informe = fus.registration_report or {}
    salida: dict = {"method": informe.get("method", "ICP clásico"), "report": informe,
                    "gate": fus.hitl_reasons}
    t = fus.snapshot.provenance.transform if fus.snapshot is not None else None
    if t is None:
        return salida
    V, F = malla["positions"], malla["faces"]
    base = None if etiquetas is None else anatomical_frame(V, etiquetas)[0]
    oclusal = marco_orientado(V, F)[1][2] if base is None else base.oclusal
    pose = quaternion_to_matrix(t.rotation), np.asarray(t.translation)
    verdad = ref["rotation"], ref["translation"]
    raiz = -(verdad[0] @ oclusal)
    coronas, donde, _ = poblacion(V, etiquetas)
    error = fb.error_de_pose(coronas, pose, verdad, raiz)
    declarada = dispersion_declarada(informe)
    salida.update(
        rotation=pose[0], translation=pose[1], confidence=fus.snapshot.provenance.confidence,
        population=donde, error=error,
        below_uncertainty=error["median_mm"] <= ref["uncertainty_mm"],
        a1=lectura_a1(error["max_mm"], ref["uncertainty_mm"]), declared_mm=declarada,
        declared_covers=None if declarada is None else error["median_mm"] <= declarada)
    if donde == "crown":
        salida["per_tooth"] = {str(p): fb.error_de_pose(V[etiquetas == p], pose, verdad, raiz)
                               for p in np.unique(etiquetas[etiquetas > 0])}
    return salida


def informe_md(r: dict) -> str:
    ref, bolas = r["reference"], r["balls"]
    lineas = ["# Registro CBCT↔escáner contra el modelo con bolas", "",
              f"{r['n_balls']} bolas de {r['diameter_mm']} mm de diámetro. Se encuentran "
              f"{len(bolas['scan'])} en el escaneo y {len(bolas['cbct'])} en el CBCT.", ""]
    if "rotation" in ref:
        lineas += ["| Referencia | Valor | Límite |", "|---|---|---|",
                   f"| Bolas que casan | {len(ref['pairs'])} | ≥ {fb.MINIMO_BOLAS} |",
                   *(f"| Radio en {donde} (real {r['diameter_mm'] / 2:.2f}) | "
                     f"{ref['fitted_radius_mm'][k]:.2f} mm | ± {fb.TOLERANCIA_RADIO_MM} |"
                     for k, donde in (("scan", "el escaneo"), ("cbct", "el CBCT"))),
                   f"| Residuo del ajuste | {ref['residual_rms_mm']:.3f} mm | |",
                   f"| Peor bola predicha con las demás | {ref['uncertainty_mm']:.3f} mm | "
                   f"≤ {fb.PREDICCION_MAXIMA_MM} |",
                   f"| Escala entre los dos aparatos | {ref['scale']:.4f} | "
                   f"1 ± {fb.ESCALA_MAXIMA} |", ""]
    if ref["reasons"]:
        return "\n".join([*lineas, "**La referencia no vale y no se mide nada contra ella:**", "",
                          *(f"- {m}." for m in ref["reasons"]), ""])
    lineas += [f"**La referencia vale.** Un error menor de {ref['uncertainty_mm']:.2f} mm no se "
               "distingue de cero.", ""]
    if len(ref["pairs"]) < r["n_balls"]:
        lineas += [f"{r['n_balls'] - len(ref['pairs'])} bolas no casan entre los dos aparatos y no "
                   "se usan: se movieron, o uno no las vio bien.", ""]
    g = r.get("registration")
    if g is None:
        return "\n".join(lineas)
    lineas += [f"## Registro `{r['mode']}`: {g['method']}", ""]
    if "error" not in g:
        return "\n".join([*lineas, "El pipeline no dio ninguna pose:", "",
                          *(f"- {m}" for m in g["gate"]), ""])

    def fila(nombre: str, e: dict) -> str:
        return (f"| {nombre} | {e['median_mm']:.2f} | {e['p95_mm']:.2f} | {e['max_mm']:.2f} | "
                f"{e['vertical_mm']:+.2f} |")

    lineas += ["| | Mediana (mm) | p95 | Máximo | Hacia la raíz (+) |", "|---|---|---|---|---|",
               fila("**Coronas**" if g["population"] == "crown" else "**Todo el escaneo**",
                    g["error"]),
               *(fila(p, e) for p, e in g.get("per_tooth", {}).items()), "",
               f"- Incertidumbre de la referencia: {ref['uncertainty_mm']:.2f} mm.",
               f"- Giro: {g['error']['rotation_deg']:.2f}°.",
               f"- Criterio A1 (máximo ≤ {EPSILON_IOS_CBCT_MM} mm, con la incertidumbre de la "
               f"referencia): **{g['a1']}**."]
    if g["below_uncertainty"]:
        lineas.append("- La mediana es menor que esa incertidumbre: no se distingue de cero.")
    if g["declared_mm"] is not None:
        lineas.append(f"- El pipeline declara que su pose se mueve {g['declared_mm']:.2f} mm "
                      f"(mediana): {'cubre' if g['declared_covers'] else '**no cubre**'} el error.")
    lineas.append(f"- Confianza que le da el pipeline: {g['confidence']:.2f}. Por debajo de "
                  f"{DEFAULT_HITL_THRESHOLD} la manda a revisión.")
    if r["slices_removed"]:
        lineas.append(f"- Serie con huecos: se dejó {DEJA_MM:g} mm y se quitaron {QUITA_MM:g}, "
                      "una y otra vez.")
    return "\n".join([*lineas, ""])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stl", type=Path, required=True,
                    help="El escaneo. Su nombre dice la arcada: superior o inferior.")
    ap.add_argument("--cbct", type=Path, required=True, help="Carpeta de la serie DICOM.")
    ap.add_argument("--diametro", type=float, required=True, help="El de las bolas, medido (mm).")
    ap.add_argument("--bolas", type=int, required=True, help="Cuántas hay pegadas.")
    ap.add_argument("--registro", choices=("no", "auto", "anatomico"), default="no",
                    help="`no`: solo comprueba la referencia y escribe el STL sin bolas.")
    ap.add_argument("--arcadas", type=int, choices=(1, 2),
                    help="Cuántas se ven en el CBCT. Hace falta para registrar.")
    ap.add_argument("--fdi", type=Path,
                    help="Etiquetas de `segmentar_fdi.py` sobre el STL sin bolas.")
    ap.add_argument("--huecos", action="store_true",
                    help=f"Imita una serie incompleta: deja {DEJA_MM:g} mm y quita {QUITA_MM:g}.")
    ap.add_argument("--salida", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.registro != "no" and (args.arcadas is None or arcada_del_nombre(args.stl) is None):
        ap.error("para registrar hacen falta --arcadas y que el nombre del STL diga si es la "
                 "arcada superior o la inferior")
    ejecucion = registro_ejecucion(sys.argv if argv is None else argv, 0)

    malla = read_mesh(args.stl)
    serie = cbct_agent._read_series(args.cbct)
    if serie.huecos:
        ap.error(f"a la serie le faltan {serie.huecos} cortes: las bolas necesitan la completa")
    radio = args.diametro / 2
    # El paso medio, no el mediano que usa el agente: con las alturas redondeadas a la milésima,
    # el error del mediano se suma corte a corte.
    paso_z = float(serie.z[-1] - serie.z[0]) / (len(serie.z) - 1)
    rejilla = (*serie.spacing[:2], paso_z), (*serie.origin_xy, float(serie.z[0]))
    en_malla = fb.bolas_en_malla(malla["positions"], malla["faces"], radio, args.bolas)
    en_cbct = fb.bolas_en_volumen(serie.volume, *rejilla, radio, args.bolas)
    ref = fb.referencia(en_malla, en_cbct, radio, args.bolas)
    resultado: dict = {
        "schema": "ash-sphere-tre/1.0", "stl_sha256": _sha(args.stl),
        "cbct_sha256": _digesto_serie(args.cbct), "diameter_mm": args.diametro,
        "n_balls": args.bolas, "mode": args.registro, "slices_removed": args.huecos,
        "voxel_mm": rejilla[0],
        "balls": {k: [dict(zip(("center_mm", "radius_mm", "rms_mm", "coverage"), b, strict=True))
                      for b in bolas] for k, bolas in (("scan", en_malla), ("cbct", en_cbct))},
        "reference": ref,
    }
    args.salida.mkdir(parents=True, exist_ok=True)
    if not ref["reasons"]:
        en_escaneo, en_volumen = fb.centros_a_tapar(en_malla, en_cbct,
                                                    (ref["rotation"], ref["translation"]))
        sin_bolas = args.salida / f"{args.stl.stem}-sin-bolas.stl"
        write_binary_stl(sin_bolas, *fb.tapa_malla(malla["positions"], malla["faces"],
                                                   en_escaneo, radio))
        if args.registro != "no":
            malla = read_mesh(sin_bolas)
            etiquetas = None
            if args.fdi is not None:
                crudas = np.load(args.fdi)
                if len(crudas) != len(malla["positions"]):
                    ap.error(f"--fdi trae {len(crudas)} etiquetas y {sin_bolas.name} tiene "
                             f"{len(malla['positions'])} vértices: no son del mismo escaneo")
                etiquetas = limpia(malla["positions"], crudas)[0]
            fb.tapa_volumen(serie.volume, *rejilla, en_volumen, radio)
            if args.huecos:
                serie = con_huecos(serie)
            fus = registra(sin_bolas, serie, etiquetas, args)
            resultado["registration"] = mide(fus, malla, etiquetas, ref)
    (args.salida / "tre-bolas.json").write_text(
        json.dumps(_a_json(resultado), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    texto = informe_md(resultado)
    (args.salida / "tre-bolas.md").write_text(texto, encoding="utf-8")
    ejecucion["finished_at"] = datetime.now(UTC).isoformat()
    escribe_registro(ejecucion, args.salida)
    print(texto)
    return 1 if ref["reasons"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
