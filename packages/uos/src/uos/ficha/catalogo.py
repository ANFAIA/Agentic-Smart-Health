"""Las tablas de la ficha: campos, códigos, reglas y fuentes (ADR 007).

Son cuatro CSV y se abren con una hoja de cálculo. ⚠️ **Añadir un campo es añadir una fila en
`campos.csv`; aquí no hay nada que tocar.** Las listas de `reglas.csv` son una propuesta: no
las ha revisado todavía ni un dentista, ni un técnico, ni nadie de protección de datos.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.resources import files
from itertools import product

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

#: Qué forma tienen los códigos que puede escribir una persona, por sistema: un nombre propio no
#: la tiene. Los de `hl7` no están: son caras de un diente, y salen del sitio. De `icd10es` valen
#: los diagnósticos y los procedimientos, que son siete caracteres sin I ni O. Se pide además una
#: cifra o que acabe en `ZZ`, como la radioterapia y la hipnosis: si no, cabría un apellido.
CODE_SHAPES = {
    "snomed": r"\d{6,18}", "loinc": r"\d{1,7}-\d",
    "icd10es": r"[A-Z]\d[0-9A-Z](\.[0-9A-Z]{1,4})?|(?=.*\d|.{5}ZZ)[0-9A-HJ-NP-Z]{7}",
    "atc": r"[A-Z](\d\d([A-Z]([A-Z](\d\d)?)?)?)?", "omd": r"\d\d\.(\d\d|[A-Z]\d)\.\d\d\.\d\d",
}

#: Las condiciones de `reglas.csv` que no son un campo, y de qué campos salen: la edad, y la
#: arcada del trabajo, que es la de sus piezas o la de la férula.
DERIVED = {"age": ("birth_year",), "work_arch": ("work_teeth", "splint_arch")}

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
        "diciembre de 2026. Los diagnósticos son la traducción de ICD-10-CM, © National Center for "
        "Health Statistics; los procedimientos, la de ICD-10-PCS, de los Centers for Medicare & "
        "Medicaid Services."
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
    identifies: bool                    # si el valor lleva hasta el paciente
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
    """`campo`, `campo = a, b`, `campo != a`, `age < 18` o un hecho del contenedor, `@cbct`.

    `!=` mira cada sitio de la regla, y se cumple también si no consta nada.
    """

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
        es=f["es"], en=f["en"], none=f["none"], identifies=bool(f["identifies"]),
        source=_trozos(f["source"], ";"),
        options={v.strip(): t.strip() for v, t in
                 (o.split(":", 1) for o in _trozos(f["options"], "|"))},
        scales={e.partition(":")[0]: _trozos(e.partition(":")[2]) for e in escalas if e != "*"},
        open_scale="*" in escalas,
    )


def _codigos(f: dict[str, str]) -> Iterator[Codigo]:
    """Los códigos de una fila. `surface=M|D` son dos, y viaja el de la cara que sea."""
    partes = [t.partition("=") for t in _trozos(f["when"])]
    for valores in product(*(v.split("|") for _, _, v in partes)):
        when = {campo: v or None for (campo, _, _), v in zip(partes, valores, strict=True)}
        yield Codigo(when, f["scale"], f["system"], f["code"], f["display"])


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
CODES: tuple[Codigo, ...] = tuple(c for f in _filas("codigos.csv") for c in _codigos(f))
RULES: tuple[Regla, ...] = tuple(_regla(f) for f in _filas("reglas.csv"))
SOURCES: dict[str, dict[str, str]] = {f["key"]: f for f in _filas("fuentes.csv")}


def cita(fuente: str) -> tuple[str, str]:
    """`rd1594 art. 1` → el texto que se lee y su enlace. La ley se dice, y de dónde es."""
    clave, _, sitio = fuente.partition(" ")
    f = SOURCES[clave]
    ley = f" (ley, {f['law']})" if f["law"] else ""
    return f"{f['name']}{', ' + sitio if sitio else ''}{ley}", f["url"]
