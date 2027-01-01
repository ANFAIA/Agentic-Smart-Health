#!/usr/bin/env python
"""Declara que una persona corrigió el borde de algunos dientes en las etiquetas de un escaneo.

    uv run python scripts/declara_correccion.py SALIDA/etiquetas_upper.npy \\
        CORREGIDAS/etiquetas_upper.npy --por dentist --fecha 2026-11-04 \\
        --origen "Curvas cerradas trazadas sobre el escaneo en 3D Slicer"
    uv run python scripts/caso_completo.py --caso CASO --fdi CORREGIDAS/etiquetas_upper.npy

El primer fichero es el que escribió `segmentar_fdi.py`, y el segundo, el mismo con los bordes
corregidos. El script cuenta él solo qué dientes cambian y cuántos vértices, y lo escribe junto a
las corregidas, en `fdi_<arcada>.json`. No cambia ninguna etiqueta.

Con eso, el contenedor dice qué dientes corrigió una persona y no se los atribuye al modelo. Sin
declararlo también se nota, porque `segmentar_fdi.py` guarda la huella de lo que escribe: sale en la
revisión humana, pero no se sabe quién fue.

Si después corrige otra persona, el primer fichero es el de la corrección anterior. Los dientes que
ella no toca siguen a nombre de quien los corrigió.

⚠️ **Sin nombres.** `--por` es un papel, y `--origen` viaja en el contenedor tal como se escribe.

⚠️ Es para el borde de un diente. Para quitar uno o cambiarle el número hay que volver a numerar con
la lista de piezas (`segmentar_fdi.py --denticion`).
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path
from typing import get_args

RESUMEN_EN = "Declares that a person corrected the border of some teeth in a scan's labels."
RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))

from analysis_agents.correccion import declara  # noqa: E402
from uos.derivados import LabelCorrection  # noqa: E402

PAPELES = get_args(LabelCorrection.model_fields["by"].annotation)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("partida", type=Path, help="Las etiquetas que había antes de corregir.")
    ap.add_argument("corregidas", type=Path,
                    help="Las corregidas: el mismo nombre de fichero, en otra carpeta.")
    ap.add_argument("--por", choices=PAPELES, required=True,
                    help="Qué es quien corrigió: dentista, higienista o técnico.")
    ap.add_argument("--fecha", type=date.fromisoformat, required=True, metavar="AAAA-MM-DD",
                    help="El día en que se corrigió.")
    ap.add_argument("--origen", required=True, metavar="FRASE",
                    help="De dónde sale el borde nuevo, en una frase y sin nombres.")
    args = ap.parse_args()
    if args.fecha > date.today():
        ap.error(f"--fecha {args.fecha}: ese día aún no ha llegado")
    if not args.origen.strip():
        ap.error("--origen está vacío")
    for ruta in (args.partida, args.corregidas):
        if not ruta.is_file():
            ap.error(f"no está {ruta}")
    try:
        corregidos = declara(args.partida, args.corregidas, {
            "by": args.por, "date": args.fecha.isoformat(), "source": args.origen.strip()})
    except ValueError as e:
        ap.error(str(e))
    for diente, c in corregidos.items():
        print(f"{diente}: {c['vertices_changed']:,} vértices · {c['by']} · {c['date']}")
    print(f"→ junto a {args.corregidas}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
