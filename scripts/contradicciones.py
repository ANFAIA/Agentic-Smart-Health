#!/usr/bin/env python
"""¿Se contradicen las fuentes de un caso? Lo mira en su `.uos`.

    uv run python scripts/contradicciones.py caso.uos

Compara lo que dicen los informes, lo que un modelo leyó en ellos, la ficha, la lista de piezas
con la que se numeró el escaneo, y lo que un modelo ve en el escaneo y en el CBCT. Las reglas son
la tabla `packages/uos/src/uos/contradicciones/reglas.csv`; por qué son estas, en
`docs/architecture/008-contradicciones.md`.

⚠️ **No dice quién tiene razón.** Enseña lo que afirma cada fuente, en qué sitio del contenedor lo
pone y con qué capa. Que no encuentre nada no quiere decir que el caso esté bien: solo que las
fuentes no se contradicen en lo que esta tabla mira.

Sale con 1 si algo bloquea y con 2 si el fichero no se puede leer o no es un `.uos` válido.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

RESUMEN_EN = "Says where the sources of a case contradict each other, without picking a winner."
RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))

from uos.contradicciones import Comparison, Contradiction, compare_sources  # noqa: E402
from uos.contradicciones.fuentes import FUENTES, Statement  # noqa: E402
from uos.ficha import RECORD  # noqa: E402
from uos.validador import validate  # noqa: E402

TITULOS = {
    "block": "BLOQUEA. Alguien tiene que aclararlo antes de enviar el caso",
    "warn": "AVISA. Conviene mirarlo",
}
#: Quién lo puso ahí, que es lo que quiere decir la capa.
QUIEN = {
    "report": "copiado del informe", "record": "lo escribió una persona",
    "list": "por viajar con la segmentación, no por ser de un modelo",
    **dict.fromkeys(("model", "scan", "cbct"), "lo dice un modelo"),
}


def _donde(s: Statement) -> str:
    if s.layer is None:
        return s.where
    # La lista viaja con las etiquetas. Si no, solo queda su copia en la ficha.
    copia = s.source == "list" and s.path.startswith(RECORD)
    return f"{s.where}, {'lo copió el programa en la ficha' if copia else QUIEN[s.source]}"


def _una(c: Contradiction) -> list[str]:
    """`NO  el informe: ausente`, y debajo dónde lo pone."""
    delante = [c.answered(s) for s in c.statements]
    ancho = max(map(len, delante)) + 2 if any(delante) else 0
    lineas = [f"\n  {c.title}"]
    for s, que in zip(c.statements, delante, strict=True):
        lineas += [f"    {que:<{ancho}}{s}", f"    {'':<{ancho}}  {_donde(s)}"]
    return lineas


def dibuja(c: Comparison) -> str:
    """Las contradicciones, por gravedad, con lo que dice cada fuente y dónde."""
    hablan = [f"{FUENTES[s]} ({n} pieza{'' if n == 1 else 's'})" for s, n in c.sources.items() if n]
    lineas = [f"Se comparan: {', '.join(hablan) or 'ninguna fuente'}"]
    if faltan := [nombre for s, nombre in FUENTES.items() if not c.sources.get(s)]:
        lineas.append(f"No están, o no dicen nada comparable de ninguna pieza: {', '.join(faltan)}")
    lineas += [f"Sin comparar: {n}" for n in c.notes]
    for accion, titulo in TITULOS.items():
        suyas = [x for x in c.contradictions if x.action == accion]
        if suyas:
            lineas.append(f"\n{titulo} ({len(suyas)})")
            lineas += [linea for x in suyas for linea in _una(x)]
    lineas.append(
        "\nEsto no dice quién tiene razón: lo decide una persona. Si las dos cosas son ciertas, "
        "apuntar en la ficha lo que lo explica (una extracción con su fecha, un implante, un "
        "puente, el día del escaneo, el año en que nació un niño) quita el aviso."
        if c.contradictions else
        "\nLas fuentes que hay no se contradicen en lo que miran las reglas.")
    return "\n".join(lineas)


def _visible(texto: str) -> str:
    """El caso lo escribió otro: nada que no se pueda ver llega a la pantalla. Tampoco cómo se
    llama su fichero, que suele ser como el paciente."""
    return "".join(x if x.isprintable() or x == "\n" else "?" for x in texto)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ruta", type=Path, help="El caso (.uos).")
    args = ap.parse_args()
    try:
        informe = validate(args.ruta)
        if not informe.valid:
            raise ValueError("no es un UOS válido: " + "; ".join(informe.errors[:3]))
        hallado = compare_sources(args.ruta)
    except (OSError, ValueError, zipfile.BadZipFile) as e:
        porque = e.strerror if isinstance(e, OSError) else e
        print(_visible(f"no se puede comparar el caso: {porque}"), file=sys.stderr)
        return 2
    except (AttributeError, LookupError, TypeError) as e:
        # El validador no mira la forma de todo lo que se lee aquí.
        print(_visible("no se puede comparar el caso: alguno de sus ficheros no tiene la forma "
                       f"que debería ({type(e).__name__}: {e})"), file=sys.stderr)
        return 2
    print(_visible(dibuja(hallado)))
    return int(any(x.action == "block" for x in hallado.contradictions))


if __name__ == "__main__":
    raise SystemExit(main())
