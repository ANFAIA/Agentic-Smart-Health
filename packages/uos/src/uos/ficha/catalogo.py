"""Las tablas de la ficha: campos, códigos, reglas y fuentes (ADR 007).

Son cuatro CSV y se abren con una hoja de cálculo. ⚠️ **Añadir un campo es añadir una fila en
`campos.csv`; aquí no hay nada que tocar.** Las listas de `reglas.csv` son una propuesta: no
las ha revisado todavía ni un dentista, ni un técnico, ni nadie de protección de datos.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from importlib.resources import files

#: Los niveles a los que se puede referir un dato, y qué claves del `target` los nombran.
LEVELS: dict[str, tuple[str, ...]] = {
    "case": (), "arch": ("arch",), "sextant": ("sextant",), "tooth": ("tooth",),
    "surface": ("tooth", "surface"), "site": ("tooth", "site"), "root": ("tooth", "root"),
    "furcation": ("tooth", "entrance"), "order": ("order",), "order_tooth": ("order", "tooth"),
    "image": ("image",), "lesion": ("lesion",),
}

#: Los sistemas de códigos que se admiten. ⚠️ CDT y SNODENT no están: piden licencia de pago.
SYSTEMS = {
    "snomed": "http://snomed.info/sct",
    "loinc": "http://loinc.org",
    "icd10es": "https://www.sanidad.gob.es/estadEstudios/estadisticas/normalizacion/CIE10/2026/",
    "hl7": "http://terminology.hl7.org/CodeSystem/FDI-surface",
    "atc": "http://www.whocc.no/atc",
    "omd": "https://www.omd.pt/content/uploads/2026/05/Tabela-Nomenclatura-OMD_2026.pdf",
}

#: Lo que pide cada licencia que se escriba junto a los códigos.
ATTRIBUTION = {
    "snomed": (
        "SNOMED CT identifiers and names, unchanged, from the Global Patient Set, produced by "
        "SNOMED International under the Creative Commons Attribution-NoDerivatives 4.0 "
        "International License (https://www.snomed.org/gps). SNOMED CT is © and ® SNOMED "
        "International."
    ),
    "loinc": (
        "This material contains content from LOINC (http://loinc.org). LOINC is copyright © "
        "Regenstrief Institute, Inc. and the Logical Observation Identifiers Names and Codes "
        "(LOINC) Committee and is available at no cost under the license at "
        "http://loinc.org/license. LOINC® is a registered United States trademark of "
        "Regenstrief Institute, Inc."
    ),
    "icd10es": (
        "CIE-10-ES, edición 2026, Ministerio de Sanidad de España, consultada el 28 de "
        "diciembre de 2026. Traducción de ICD-10-CM, © National Center for Health Statistics."
    ),
}


@dataclass(frozen=True)
class Campo:
    """Una fila de `campos.csv`."""

    name: str
    group: str
    levels: tuple[str, ...]
    type: str
    unit: str
    min: float | None
    max: float | None
    repeat: bool
    es: str
    en: str
    options: dict[str, str]             # valor -> cómo se dice en español
    scales: dict[str, tuple[str, ...]]  # escala -> sus valores; vacío: no se comprueban
    open_scale: bool                    # si vale cualquier otra escala
    none: str                           # qué quiere decir `absent`; vacío: no es respuesta
    source: tuple[str, ...]


@dataclass(frozen=True)
class Codigo:
    """Una fila de `codigos.csv`: el código que corresponde a uno o varios valores."""

    when: dict[str, str | None]  # campo o parte de la pieza -> valor; None: cualquiera
    scale: str
    system: str
    code: str
    display: str


@dataclass(frozen=True)
class Condicion:
    """`campo`, `campo = a, b`, `campo != a`, `age < 18` o un hecho del contenedor, `@cbct`."""

    field: str
    op: str
    values: tuple[str, ...]


@dataclass(frozen=True)
class Regla:
    """Una fila de `reglas.csv`. Hacen falta todos sus `fields`; de `a|b` basta con uno."""

    purposes: tuple[str, ...]
    action: str
    fields: tuple[str, ...]
    when: tuple[Condicion, ...]
    when_text: str
    each: tuple[str, ...]
    needs: tuple[str, ...]
    stale: str
    source: tuple[str, ...]
    es: str
    en: str


def _filas(nombre: str) -> list[dict[str, str]]:
    texto = (files("uos.ficha") / nombre).read_text(encoding="utf-8")
    return list(csv.DictReader(texto.splitlines()))


def _trozos(celda: str, sep: str | None = None) -> tuple[str, ...]:
    return tuple(t.strip() for t in celda.split(sep) if t.strip())


def _campo(f: dict[str, str]) -> Campo:
    escalas = _trozos(f["scales"], "|")
    return Campo(
        name=f["name"], group=f["group"], levels=_trozos(f["levels"]), type=f["type"],
        unit=f["unit"], min=float(f["min"]) if f["min"] else None,
        max=float(f["max"]) if f["max"] else None, repeat=bool(f["repeat"]),
        es=f["es"], en=f["en"], none=f["none"], source=_trozos(f["source"], ";"),
        options={v.strip(): t.strip() for v, t in
                 (o.split(":", 1) for o in _trozos(f["options"], "|"))},
        scales={e.partition(":")[0]: _trozos(e.partition(":")[2]) for e in escalas if e != "*"},
        open_scale="*" in escalas,
    )


def _codigo(f: dict[str, str]) -> Codigo:
    when = {}
    for trozo in _trozos(f["when"]):
        campo, _, valor = trozo.partition("=")
        when[campo] = valor or None
    return Codigo(when, f["scale"], f["system"], f["code"], f["display"])


def _condicion(texto: str) -> Condicion:
    campo, op, valores = (re.split(r"\s*(!=|>=|=|<)\s*", texto, maxsplit=1) + ["", ""])[:3]
    return Condicion(campo, op or "=", _trozos(valores, ","))


def _regla(f: dict[str, str]) -> Regla:
    return Regla(
        purposes=_trozos(f["purposes"]), action=f["action"], fields=_trozos(f["fields"]),
        when=tuple(_condicion(c) for c in _trozos(f["when"], ";")), when_text=f["when"],
        each=_trozos(f["each"]), needs=_trozos(f["needs"]), stale=f["stale"],
        source=_trozos(f["source"], ";"), es=f["es"], en=f["en"],
    )


CATALOG: dict[str, Campo] = {f["name"]: _campo(f) for f in _filas("campos.csv")}
CODES: tuple[Codigo, ...] = tuple(_codigo(f) for f in _filas("codigos.csv"))
RULES: tuple[Regla, ...] = tuple(_regla(f) for f in _filas("reglas.csv"))
SOURCES: dict[str, dict[str, str]] = {f["key"]: f for f in _filas("fuentes.csv")}


def cita(fuente: str) -> tuple[str, str]:
    """`rd1594 art. 1` → el texto que se lee y su enlace. La ley se dice, y de dónde es."""
    clave, _, sitio = fuente.partition(" ")
    f = SOURCES[clave]
    ley = f" (ley, {f['law']})" if f["law"] else ""
    return f"{f['name']}{', ' + sitio if sitio else ''}{ley}", f["url"]
