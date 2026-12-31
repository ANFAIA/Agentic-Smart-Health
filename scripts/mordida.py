#!/usr/bin/env python
"""El resalte de un caso, en milímetros, a partir de sus dos arcadas numeradas.

    for a in upper lower; do
        ~/.venvs/dental-gpu/bin/python scripts/segmentar_fdi.py --escaneo CASO/$a.stl --arcada $a \\
            --referencias-entrenamiento 18 --salida SALIDA
    done
    uv run python scripts/mordida.py --superior CASO/upper.stl --inferior CASO/lower.stl \\
        --numeracion SALIDA

Escribe `SALIDA/mordida.json`: la medida en el contrato (`core_schemas.Medida`) y lo que tiene que
mirar una persona. `caso_completo.py --mordida` la añade al caso. Cómo se mide, cuánto coincide con
un clínico y por qué no se da el solapamiento: `docs/research/mordida.md`.

⚠️ Los dos escaneos tienen que venir **en mordida**, como los deja el escáner cuando registra el
cierre. Si no se tocan, o si las muelas de uno se meten más de 1,5 mm en las del otro, no se mide.
**Lo demás no se nota:** con la mandíbula corrida 2 mm hacia delante o hacia atrás sale un número,
2 mm equivocado y sin aviso.

⚠️ **No distingue los dientes de leche.** Si el paciente aún tiene incisivos de leche, no lo uses:
saldría un número igual, y sin aviso.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

RESUMEN_EN = "Measures a case's overjet, in millimetres, from its two numbered arches."
RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))

from analysis_agents.mordida import (  # noqa: E402
    ACTIVAS,
    NORMAL_MM,
    Arcada,
    NoMedible,
    avisos,
    como_medidas,
    mide,
)
from ingestion_agents.mesh_agent import read_mesh  # noqa: E402


def carga(escaneo: Path, numeracion: Path, arcada: str) -> tuple[Arcada, dict]:
    """La arcada numerada y el registro que dejó `segmentar_fdi.py`."""
    with np.load(numeracion / f"segmentacion_{arcada}.npz") as z:
        a = Arcada(z["V"], z["F"], z["limpias"])
    if not np.array_equal(np.asarray(read_mesh(escaneo)["positions"], dtype=a.V.dtype), a.V):
        raise SystemExit(f"⚠ {numeracion}/segmentacion_{arcada}.npz no es de {escaneo.name}.")
    return a, json.loads((numeracion / f"fdi_{arcada}.json").read_text())


def confianza(registros: list[dict], arcadas: tuple[str, str] = ("upper", "lower")) -> float:
    """El eslabón más débil: la peor confianza de los incisivos centrales que se comparan."""
    quienes = {arcadas[0]: {11, 21}, arcadas[1]: {31, 41}}
    peor = [f["confianza"] for r in registros for f in r["instancias"]
            if f["fdi"] in quienes[r["arcada"]] and f["n"] >= 200]
    return math.exp(min(peor)) if peor else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--superior", type=Path, required=True, help="Escaneo de la arcada superior.")
    ap.add_argument("--inferior", type=Path, required=True, help="Escaneo de la inferior.")
    ap.add_argument("--numeracion", type=Path, required=True,
                    help="La --salida de segmentar_fdi.py, con las dos arcadas.")
    ap.add_argument("--salida", type=Path, default=None,
                    help="Por defecto, mordida.json dentro de --numeracion.")
    args = ap.parse_args()
    escaneos = (args.superior, args.inferior)
    (superior, rs), (inferior, ri) = (carga(e, args.numeracion, a) for e, a in
                                      zip(escaneos, ("upper", "lower"), strict=True))
    huellas = tuple(hashlib.sha256(e.read_bytes()).hexdigest() for e in escaneos)
    medidas, motivos = [], []
    try:
        m = mide(superior, inferior)
    except NoMedible as e:
        motivos.append(f"mordida sin medir: {e}")
    else:
        fiable = confianza([rs, ri])
        medidas = como_medidas(
            m, escaneos=huellas, confianza=fiable,
            modelo=f"{rs['checkpoint']['file']} sha256:{rs['checkpoint']['sha256']}")
        motivos = avisos(m, fiable)
    salida = args.salida or args.numeracion / "mordida.json"
    salida.write_text(json.dumps(
        {"schema": "ash-mordida/1.0", "escaneos": huellas,
         "medidas": [x.model_dump(mode="json") for x in medidas], "motivos": motivos},
        indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for x in medidas:
        print(f"{x.nombre}: {x.texto}")
    if apagadas := [n for n in NORMAL_MM if n not in ACTIVAS]:
        print(f"No se da: {', '.join(apagadas)}. No cumplió su criterio (docs/research/mordida.md)")
    for motivo in motivos:
        print(f"⚠ {motivo}")
    print(f"→ {salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
