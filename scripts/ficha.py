#!/usr/bin/env python
"""La ficha de un caso: una plantilla para rellenarla y qué le falta antes de enviarla.

    uv run python scripts/ficha.py plantilla --destino lab_manufacturing --trabajo crown \\
        --salida CASO/ficha.json
    uv run python scripts/ficha.py falta CASO/ficha.json
    uv run python scripts/ficha.py falta caso.uos --destino second_opinion

Con ella exporta `caso_completo.py --ficha`. Los campos y las reglas son las tablas de
`packages/uos/src/uos/ficha/`; por qué son estos, en `docs/architecture/007-ficha-completa.md`.

**`plantilla`** solo pregunta lo que ese destino y ese trabajo piden. Lo que empieza por `_` es
ayuda y se puede dejar o borrar. Una entrada que se queda como está no cuenta.

**`falta`** dice qué bloquea y qué avisa, con su fuente, y sale con 1 si algo bloquea. ⚠️
Encuentra huecos, no errores: lo que está escrito puede estar mal. Y un caso con huecos sigue
siendo un `.uos` válido; eso lo dice `valida_uos.py`.

⚠️ La ficha es dato clínico: no se versiona. Sin nombres, ni número de colegiado, ni fecha de
nacimiento: van en los documentos firmados, que viajan aparte.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from collections.abc import Iterable
from datetime import date
from itertools import groupby
from pathlib import Path
from typing import Any

RESUMEN_EN = "Writes a dental record template and says what a case lacks before it is sent."
RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))

from core_schemas import AuthorRole  # noqa: E402
from uos.contenedor import read_manifest_from  # noqa: E402
from uos.ficha import RECORD, Record, expects, places, read_record  # noqa: E402
from uos.ficha.catalogo import (  # noqa: E402
    CATALOG,
    DERIVED,
    LEVELS,
    RULES,
    Condicion,
    Regla,
    cita,
)
from uos.ficha.falta import Falta, facts, missing  # noqa: E402
from uos.identificadores import ESQUEMA_RECORD  # noqa: E402
from uos.manifiesto import Deidentification, PHIState, PurposeOfUse  # noqa: E402
from uos.validador import validate  # noqa: E402

DESTINOS = {
    "treatment": "tratamiento", "second_opinion": "segunda opinión",
    "lab_manufacturing": "laboratorio", "research": "investigación",
    "model_training": "entrenamiento de modelos",
}
TITULOS = {
    "block": "BLOQUEA. Sin esto no se debería enviar",
    "warn": "AVISA. Se puede enviar, y el aviso viaja con el caso",
    "remind": "RECUERDA. Esto no va en la ficha",
    "unchecked": "SIN COMPROBAR",
}
AYUDA = {
    "known": "con dato: escribe `value`",
    "absent": "no lo tiene",
    "unknown": "se preguntó y no se sabe",
    "not_asked": "no se preguntó, o no se exploró",
    "en blanco": "deja `status` y `value` en null: es que falta",
}
REPITE = {
    "tooth": "una entrada por pieza del trabajo",
    "position": "una entrada por pieza; las de la lista de piezas y los informes se ponen solas",
    "sextant": "una entrada por sextante: upper_right, upper_front, upper_left, lower_left, "
               "lower_front, lower_right",
    "site": "una entrada por pieza y punto: MB, B, DB, ML, L, DL",
    "image": "una entrada por imagen: el nombre del fichero, o `cbct`",
    "lesion": "una entrada por lesión, numeradas",
    "neighbor": "una entrada para la pieza y otra para cada una de al lado",
    "concern_site": "una entrada por punto de la pieza: MB, B, DB, ML, L, DL",
}


# ── Plantilla ──────────────────────────────────────────────────────────────────────────
def _vale(c: Condicion, trabajo: str | None) -> bool | None:
    """Si se cumple con ese tipo de trabajo; `None` si depende de lo que se rellene."""
    if c.field != "work_type" or trabajo is None:
        return None
    return (trabajo in c.values) != (c.op == "!=")


def _condicion(c: Condicion) -> str:
    """`diabetes`, `material = metal-cerámica`… con las palabras del catálogo."""
    if c.field.startswith("@"):
        return {"@scan": "el caso lleva escaneo o CBCT", "@cbct": "el caso lleva CBCT"}[c.field]
    if c.field == "age":
        return f"edad {c.op} {c.values[0]}"
    if c.field == "work_arch":
        return f"el trabajo es de la arcada de {CATALOG['splint_arch'].options[c.values[0]]}"
    nombres = " / ".join(CATALOG[n].es for n in c.field.split("|"))
    campo = CATALOG[c.field.split("|")[0]]
    dichos = {**campo.options, "true": "sí", "absent": campo.none}
    valores = " o ".join(dichos.get(v, v) for v in c.values)
    return f"{nombres}: {'distinto de ' if c.op == '!=' else ''}{valores or 'sí'}"


def _motivo(r: Regla, grupo: str, n: str, dudas: list[Condicion]) -> str:
    """Por qué se pregunta: qué pasa si falta, cuándo y quién lo pide."""
    primero, *_ = nombres = grupo.split("|")
    otros = [x for x in nombres if x != n]
    si = []
    if r.needs and n == primero:
        opciones = CATALOG[n].options
        si.append("si falta " + ", ".join(
            " o ".join(opciones[v] for v in x.split("|")) for x in r.needs))
    if r.stale:
        si.append("si es antiguo")
    if otros:
        si.append("si tampoco está " + " ni ".join(otros))
    texto = " ".join(["bloquea" if r.action == "block" else "avisa", " y ".join(si)]).rstrip()
    if dudas:
        texto += ", solo cuando " + "; ".join(map(_condicion, dudas))
    return f"{texto}. Lo pide: " + "; ".join(cita(s)[0] for s in r.source)


def plantilla(destino: PurposeOfUse, trabajo: str | None = None, fecha: date | None = None,
              autor: str | None = None) -> dict[str, Any]:
    """La ficha en blanco, solo con lo que piden ese destino y ese trabajo."""
    def de(reglas: Iterable[Regla]) -> set[str]:
        return {n for r in reglas for f in r.fields for n in f.split("|")}

    def mira(c: Condicion) -> tuple[str, ...]:
        """Los campos de los que sale una condición."""
        return () if c.field[0] == "@" else DERIVED.get(c.field) or tuple(c.field.split("|"))

    suyas = [r for r in RULES if destino in r.purposes]
    valen = [r for r in suyas if all(_vale(c, trabajo) is not False for c in r.when)]
    # Lo que solo se pide para otro trabajo: una corona no pregunta qué pieza es el póntico.
    ajenos = de(suyas) - de(valen)
    piden: dict[str, list[str]] = {}
    deciden: dict[str, list[str]] = {}
    repite: dict[str, str] = {}
    for r in valen:
        dudas = [c for c in r.when if _vale(c, trabajo) is None
                 and not (mira(c) and ajenos.issuperset(mira(c)))]
        suyos = [(f, n) for f in r.fields for n in f.split("|")]
        for grupo, n in suyos:
            piden.setdefault(n, []).append(_motivo(r, grupo, n, dudas))
            if r.each:
                repite.setdefault(n, REPITE.get(r.each[0], f"una entrada en {', '.join(r.each)}"))
        for n in {n for c in dudas for n in mira(c)} - ajenos:
            deciden.setdefault(n, []).extend(CATALOG[x].es for _, x in suyos)

    entradas = []
    for n, campo in CATALOG.items():
        if campo.type in ("attribute", "manifest") or n not in {*piden, *deciden}:
            continue
        ayuda: dict[str, Any] = {"_pregunta": campo.es, "_valor": expects(campo)}
        if campo.options:
            ayuda["_valor"] = ("una lista con palabras" if campo.type == "codes"
                               else "una palabra") + " de `_opciones`"
            ayuda["_opciones"] = campo.options
        if campo.scales:
            ayuda["_escalas"] = {e: " ".join(v) for e, v in campo.scales.items()}
        if campo.none:
            ayuda["_absent"] = campo.none
        if len(campo.levels) > 1:
            ayuda["_target"] = places(campo)
        ayuda["_por_que"] = list(dict.fromkeys(piden.get(n, []))) or [
            "de esto depende si hace falta: " + "; ".join(dict.fromkeys(deciden[n]))]
        if n in repite or campo.repeat:
            ayuda["_repetir"] = repite.get(
                n, "una entrada por cada uno, y sus detalles con el mismo número: el primero va "
                "sin él y el segundo lleva `item`: 2 en `target`")
        dado = trabajo if n == "work_type" else None
        entradas.append({
            "field": n, **ayuda,
            "target": {k: 1 if k in ("order", "lesion") else None for k in LEVELS[campo.levels[0]]},
            "status": "known" if dado else None, "value": dado,
            **({"unit": campo.unit} if campo.unit else {}),
            **({"scale": None} if campo.type == "grade" else {}),
            **({"reviewed": False} if campo.type == "text" or campo.open_scale else {}),
            "observed": fecha and fecha.isoformat(), "author": autor,
        })
    return {
        "_ayuda": {
            "que_es": f"Ficha para {DESTINOS[destino]}. Lo que empieza por `_` es ayuda.",
            "status": AYUDA,
            "target": "a qué se refiere. Sin valor se puede dejar en null, y vale para todo: "
                      "un solo `not_asked` dice que no se exploró ninguna pieza",
            "reviewed": "en el texto libre, y en una nota con una escala que no esté en "
                        "`_escalas`: `true` cuando alguien ha comprobado que no lleva nombres ni "
                        "nada que identifique",
            "observed": "fecha en que se preguntó o se exploró",
            "author": [a.value for a in AuthorRole if a is not AuthorRole.MODEL],
            "consent": "para qué ha dado permiso el paciente: " + ", ".join(DESTINOS),
            "personal": "`true` en una nota que no se envía",
        },
        "schema": ESQUEMA_RECORD, "purpose": destino.value, "consent": [], "entries": entradas,
    }


# ── ¿Falta algo? ───────────────────────────────────────────────────────────────────────
def de_contenedor(ruta: Path, destino: PurposeOfUse | None
                  ) -> tuple[Record, PurposeOfUse | None, dict[str, bool]]:
    """La ficha de un `.uos`, para qué se envía y lo que el propio contenedor ya dice."""
    informe = validate(ruta)
    if not informe.valid:
        raise ValueError(f"{ruta.name} no es un UOS válido: " + "; ".join(informe.errors[:3]))
    with zipfile.ZipFile(ruta) as z:
        m, _ = read_manifest_from(z.read("manifest.json"))
        ficha = (Record.model_validate_json(z.read(RECORD)) if RECORD in z.namelist()
                 else Record(schema=ESQUEMA_RECORD))
        destino = destino or m.purpose_of_use or ficha.purpose
        limpio = m.deidentification is not None and (
            Deidentification.LIMPIA_RASGOS in m.deidentification.options)
        hechos = {} if destino is None else facts(
            m.assets, z.read, declared=limpio or m.phi_state is PHIState.IDENTIFIED,
            consent=m.subject.consent.scope if m.subject.consent else [], purpose=destino)
    return ficha, destino, hechos


def dibuja(faltas: Iterable[Falta]) -> str:
    """Lo que falta, por gravedad, y debajo la fuente que lo pide."""
    lineas = []
    for accion, grupo in groupby(faltas, key=lambda f: f.action):
        suyas = list(grupo)
        lineas.append(f"\n{TITULOS[accion]} ({len(suyas)})")
        for regla, misma in groupby(suyas, key=lambda f: f.rule):
            lineas += [f"  · {f}" for f in misma]
            if accion != "unchecked":
                lineas += [f"      {texto}: {url}" for texto, url in map(cita, regla.source)]
    return "\n".join(lineas) or "\nNo falta nada de lo que piden las reglas."


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ordenes = ap.add_subparsers(dest="orden", required=True)
    p = ordenes.add_parser("plantilla", help="Escribe un fichero para rellenar.")
    p.add_argument("--destino", type=PurposeOfUse, choices=list(PurposeOfUse), required=True)
    p.add_argument("--trabajo", choices=list(CATALOG["work_type"].options),
                   help="Qué se encarga al laboratorio.")
    p.add_argument("--fecha", type=date.fromisoformat,
                   help="Se pone en todas las entradas: cuándo se preguntó, como 2026-12-31.")
    p.add_argument("--autor", choices=[a.value for a in AuthorRole if a is not AuthorRole.MODEL],
                   help="Se pone en todas las entradas: quién las rellena, por su función.")
    p.add_argument("--salida", type=Path, required=True)
    f = ordenes.add_parser("falta", help="Dice qué bloquea y qué avisa.")
    f.add_argument("ruta", type=Path, help="Una ficha (.json) o un caso (.uos).")
    f.add_argument("--destino", type=PurposeOfUse, choices=list(PurposeOfUse),
                   help="Por defecto, el que diga la ficha o el caso.")
    args = ap.parse_args()

    if args.orden == "plantilla":
        if args.trabajo and args.destino is not PurposeOfUse.FABRICACION:
            ap.error("--trabajo es solo para --destino lab_manufacturing")
        if args.salida.exists():
            ap.error(f"{args.salida} ya existe y puede estar rellena. Elige otro nombre.")
        doc = plantilla(args.destino, args.trabajo, args.fecha, args.autor)
        args.salida.parent.mkdir(parents=True, exist_ok=True)
        args.salida.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n",
                               encoding="utf-8")
        print(f"→ {args.salida}: {len(doc['entries'])} preguntas")
        return 0

    try:
        if args.ruta.suffix == ".uos":
            ficha, destino, hechos = de_contenedor(args.ruta, args.destino)
        else:
            ficha = read_record(args.ruta)
            destino, hechos = args.destino or ficha.purpose, {}
    except (OSError, ValueError, zipfile.BadZipFile) as e:
        print(f"no se puede leer {args.ruta}:\n{e}", file=sys.stderr)
        return 2
    if destino is None:
        ap.error("no dice para qué se envía: elige --destino")
    faltas = missing(ficha, destino, hechos)
    print(f"{args.ruta.name} → {DESTINOS[destino]} · {len(ficha.entries)} entrada(s)")
    print(dibuja(faltas))
    return int(any(x.action == "block" for x in faltas))


if __name__ == "__main__":
    raise SystemExit(main())
