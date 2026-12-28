#!/usr/bin/env python
"""La lista de piezas de un paciente, sacada de sus informes, para que la repase una persona.

    uv run python scripts/denticion.py CASO/*.pdf --salida CASO/denticion.json
    uv run python scripts/denticion.py CASO/*.pdf --salida CASO/denticion.json \\
        --ausentes 14 --resto-presentes upper --revisada

Con ella numera `segmentar_fdi.py --denticion` un escaneo en el que faltan dientes. Ver
`docs/research/numeracion-con-huecos.md`.

**De un informe se saca lo que dice y nada más.** Una pieza que da por ausente, ausente. Una de la
que cuenta raíces, conductos, pH o hallazgos, presente. Donde dos informes se contradicen no se
elige: la pieza se queda sin examinar y se avisa. Los informes en tabla los leen unas reglas; los
escritos en prosa, con `--informes-en-prosa`, un modelo de lenguaje de esta máquina.

⚠️ **Para recolocar los números hay que saber qué pasa con todas las piezas de la 1 a la 7 de cada
lado.** Muchos informes solo nombran las que faltan, y que las demás estén lo tiene que decir una
persona (`--resto-presentes`): «no examinada» no es «presente». El script dice cuáles faltan por
saber.

En la lista no van nombres de fichero, que suelen llevar los del paciente: los informes van por su
sha256.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

RESUMEN_EN = "Builds a patient's tooth list from their reports, for a person to review."
RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))

from analysis_agents.denticion import codigos_de_arcada, de_leche_en  # noqa: E402
from core_schemas import Denticion, EstadoPieza, Hallazgo, RegionalObservation  # noqa: E402
from ingestion_agents.lector_local import MODELO  # noqa: E402
from ingestion_agents.ontology import is_valid_fdi  # noqa: E402
from ingestion_agents.report_agent import ReportAgent  # noqa: E402

ARCADAS = ("upper", "lower")
SIMBOLO = {EstadoPieza.PRESENTE: "●", EstadoPieza.AUSENTE: "×", EstadoPieza.IMPLANTE: "○",
           EstadoPieza.NO_EXAMINADA: "·"}


def de_observaciones(
        observaciones: Iterable[RegionalObservation]) -> tuple[dict[str, EstadoPieza], list[str]]:
    """Lo que dicen los informes de cada pieza, y las piezas en las que se contradicen."""
    dicho: dict[str, set[EstadoPieza]] = defaultdict(set)
    for o in observaciones:
        dicho[o.region_id].add(EstadoPieza.AUSENTE if Hallazgo.AUSENTE in o.attributes.hallazgos
                               else EstadoPieza.PRESENTE)
    return ({c: next(iter(e)) for c, e in dicho.items() if len(e) == 1},
            sorted(c for c, e in dicho.items() if len(e) > 1))


def por_saber(lista: Denticion, arcada: str) -> list[int]:
    """Las piezas de la 1 a la 7 de las que falta saber algo para poder recolocar."""
    return [c for c in codigos_de_arcada(arcada) if c % 10 < 8
            and lista.estado(c) is EstadoPieza.NO_EXAMINADA and de_leche_en(lista, c) is None]


def dibuja(lista: Denticion) -> str:
    """El odontograma en texto: es lo que se repasa."""
    lineas = []
    for arcada in ARCADAS:
        codigos = codigos_de_arcada(arcada)
        filas = ([str(c) for c in codigos], [f" {SIMBOLO[lista.estado(c)]}" for c in codigos])
        lineas += ["  " + " ".join(f[:8]) + "  |  " + " ".join(f[8:]) for f in filas] + [""]
    leche = sorted(c for c, e in lista.piezas.items()
                   if c[0] in "5678" and e is EstadoPieza.PRESENTE)
    if leche:
        lineas += ["  De leche: " + ", ".join(leche), ""]
    return "\n".join([*lineas, "  ● presente   × ausente   ○ implante   · sin examinar"])


def _fdi(texto: str) -> str:
    if not is_valid_fdi(texto):
        raise argparse.ArgumentTypeError(f"{texto} no es un código FDI (11-48 o 51-85)")
    return texto


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("informes", type=Path, nargs="*", help="Informes del caso: PDF, TXT o MD.")
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--informes-en-prosa", nargs="?", const=MODELO, metavar="MODELO",
                    help="Leer los informes también con un modelo de lenguaje de esta máquina "
                         f"(Ollama; por defecto `{MODELO}`).")
    for estado in ("ausentes", "presentes", "implantes"):
        ap.add_argument(f"--{estado}", type=_fdi, nargs="+", default=[], metavar="FDI",
                        help="Lo dice una persona, y manda sobre los informes.")
    ap.add_argument("--resto-presentes", choices=ARCADAS, nargs="+", default=[],
                    help="Da por presentes, de la 1 a la 7, las piezas de esa arcada de las que "
                         "nadie ha dicho nada.")
    ap.add_argument("--revisada", action="store_true",
                    help="Una persona la ha dado por buena. Sin esto, numerar con ella va a "
                         "revisión.")
    args = ap.parse_args()
    if args.salida.exists():
        ap.error(f"{args.salida} ya existe y puede llevar correcciones de una persona. "
                 "Elige otro nombre.")

    observaciones: list[RegionalObservation] = []
    for ruta in args.informes:
        r = ReportAgent(backend="local" if args.informes_en_prosa else "rules",
                        model=args.informes_en_prosa).ingest(ruta)
        observaciones += r.regional
        print(f"{ruta.name}: {len(r.regional)} piezas"
              + (f". ⚠ {r.ingestion.detail}" if r.ingestion.detail else ""))
        for texto in r.para_revisar:
            print(f"  ✎ {texto}")
    piezas, contradichas = de_observaciones(observaciones)
    if contradichas:
        print(f"⚠ los informes se contradicen en {', '.join(contradichas)}: sin examinar.")
    a_mano = {c: e for e, codigos in ((EstadoPieza.AUSENTE, args.ausentes),
                                      (EstadoPieza.PRESENTE, args.presentes),
                                      (EstadoPieza.IMPLANTE, args.implantes)) for c in codigos}
    piezas |= a_mano
    lista = Denticion(origen="persona" if a_mano or args.resto_presentes else "informe",
                      fuentes=sorted({o.provenance.source_file for o in observaciones}),
                      revisada=args.revisada, piezas=piezas)
    resto = {str(c): EstadoPieza.PRESENTE for a in args.resto_presentes
             for c in por_saber(lista, a)}
    lista = lista.model_copy(update={"piezas": dict(sorted((resto | piezas).items()))})
    if not lista.piezas:
        ap.error("ni los informes ni nadie dicen nada de ninguna pieza: no hay lista.")

    print("\n" + dibuja(lista) + "\n")
    for arcada in ARCADAS:
        faltan = por_saber(lista, arcada)
        if 0 < len(faltan) < 14:
            print(f"⚠ para recolocar los números de `{arcada}` falta saber de "
                  f"{', '.join(map(str, faltan))}. Si están todas: --resto-presentes {arcada}")
    if not lista.revisada:
        print("⚠ sin revisar: repásala y dala por buena con --revisada, o cambiando `revisada` en "
              "el fichero.")
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(lista.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"→ {args.salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
