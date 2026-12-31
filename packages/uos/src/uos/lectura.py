"""La lista de lectura de un CBCT: qué regiones hay que mirar y cuáles ha mirado ya alguien.

**Por qué existe.** Quien hace un CBCT responde del volumen entero, no solo de la pieza por la que
lo pidió, y sin una lista es fácil dejarse una región sin mirar.

La lista es cerrada y no es nuestra: son las regiones que nombra la norma del colegio de dentistas
de Ontario ([`GUIA`]), que las reparte según la altura del campo. Cada región guarda su nombre en la
guía, en inglés y literal, al lado del nuestro. La Comisión Europea pide lo mismo (*Radiation
Protection 172*, 2012, principios 7, 19 y 20) y también corta en 8 cm, pero pone la articulación
temporomandibular con la mandíbula.

⚠️ **Nunca dice qué hay en una región.** Solo si alguien la ha mirado, y no hay dónde escribir otra
cosa: decir que hay o no hay un hallazgo es diagnosticar. Todas empiezan sin mirar, y ningún
programa las marca: una marca lleva la función de la persona que miró y cuándo. El nombre no,
porque en un caso no entran nombres.

⚠️ **Una marca vale para unas imágenes.** La lista guarda la huella de las que se miraron. Si llega
la exportación completa de una serie recortada, los cortes nuevos no los ha visto nadie.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Any

from uos.identificadores import ESQUEMA_VOLUME_READING

GUIA = {
    "title": "Standard of Practice: Dental CT Scanners",
    "issuer": "Royal College of Dental Surgeons of Ontario",
    "date": "2011-04-18",
    "url": "https://cdn.agilitycms.com/rcdso/pdf/standards-of-practice/"
           "RCDSO_Standard_of_Practice__Dental_CT_Scanners.pdf",
    "rule": "No matter the size, it is imperative that the entire field of view generated is "
            "examined and systematically reviewed for the presence of disease, regardless of the "
            "specific reason for which it was ordered and taken.",
}
# La guía llama pequeño a un campo de 8 cm de alto o menos. Los equipos de 8 cm miden algún
# milímetro más (320 cortes de 0,2515 mm son 80,5), así que se compara redondeado al centímetro.
CAMPO_PEQUENO_CM = 8


@dataclass(frozen=True)
class Region:
    nombre: str
    en_la_guia: str
    especialista: bool = True
    """Si la guía pide formación de especialista para informar de ella (p. 4).

    Son las mismas que no espera en un campo de 8 cm de alto o menos.
    """


REGIONES: Mapping[str, Region] = MappingProxyType({
    "teeth": Region("Dientes", "the teeth", especialista=False),
    "supporting_structures": Region(
        "Soporte de los dientes (nivel del hueso y zona de los ápices)",
        "their supporting structures", especialista=False),
    "mandible": Region("Mandíbula", "the mandible", especialista=False),
    "maxilla": Region("Maxilar, hasta el suelo de las fosas nasales",
                      "the maxilla up to the floor of the nose", especialista=False),
    "temporomandibular_joint": Region("Articulación temporomandibular (ATM)",
                                      "the temporomandibular joint"),
    "paranasal_sinuses": Region("Senos paranasales", "the paranasal sinuses"),
    "airway_spaces": Region("Vía aérea", "the airway spaces"),
    "skull_base": Region("Base del cráneo", "the base of the skull"),
    "intracranial_structures": Region("Interior del cráneo", "intracranial structures"),
    "cervical_spine": Region("Columna cervical", "the cervical spine"),
    "neck": Region("Cuello", "the neck"),
})

SIN_MIRAR = "not_reviewed"
ESTADOS: Mapping[str, str] = MappingProxyType({
    SIN_MIRAR: "sin mirar",
    "reviewed": "mirada",
    "not_in_field": "fuera del campo",
    "not_assessable": "no se puede valorar con esta imagen",
})
QUIEN: Mapping[str, str] = MappingProxyType({"dentist": "dentista", "radiologist": "radiólogo"})


@dataclass(frozen=True)
class Marca:
    """Lo que una persona dice de una región: si la ha mirado. Nada de lo que vio.

    Desmarcar también es decirlo: si no quedara escrito, la marca volvería desde una copia vieja.
    """

    estado: str
    quien: str
    cuando: datetime

    def __post_init__(self) -> None:
        if self.estado not in ESTADOS:
            raise ValueError(f"«{self.estado}» no es un estado: {', '.join(ESTADOS)}")
        if self.quien not in QUIEN:
            raise ValueError(f"solo una persona marca una región ({', '.join(QUIEN)}), no "
                             f"«{self.quien}»")
        if self.cuando.tzinfo is None:
            raise ValueError("una marca tiene que decir en qué zona horaria se hizo")


Lectura = Mapping[str, Marca]
"""Lo último que se dijo de cada región. De la que no está, nadie ha dicho nada."""


def campo_pequeno(alto_mm: float) -> bool:
    return round(alto_mm / 10) <= CAMPO_PEQUENO_CM


def marca(lectura: Lectura, region: str, estado: str, quien: str, cuando: datetime) -> Lectura:
    """La lista con una región más marcada, o desmarcada con `not_reviewed`."""
    if region not in REGIONES:
        raise ValueError(f"«{region}» no está en la lista: {', '.join(REGIONES)}")
    return {**lectura, region: Marca(estado, quien, cuando)}


def junta(*lecturas: Lectura) -> Lectura:
    """Lo último que se dijo de cada región, esté en la lista que esté."""
    marcas = [par for lectura in lecturas for par in lectura.items()]
    return dict(sorted(marcas, key=lambda par: par[1].cuando))


def hechas(lectura: Lectura) -> int:
    """Cuántas regiones están marcadas. Las que alguien desmarcó no cuentan."""
    return sum(m.estado != SIN_MIRAR for m in lectura.values())


def documento(lectura: Lectura, imagenes: str | None) -> dict[str, Any]:
    """La lista entera, con las regiones sin mirar dichas una a una.

    `imagenes` es la huella de las que se miraron (`uos.serie.huella`).
    """
    return {
        "schema": ESQUEMA_VOLUME_READING,
        "guideline": GUIA,
        "images_sha256": imagenes,
        "scope": "The marks hold only for the images in `images_sha256`; for any other, start "
                 "again. `needs_specialist` is a training requirement of the guideline (p. 4), "
                 "and nobody checked that whoever marked the region meets it.",
        "states": {
            SIN_MIRAR: "nobody has said that they looked at it, or somebody took it back",
            "reviewed": "a person looked at it; what they saw is in their report, not here",
            "not_in_field": "a person checked that this region is not in the image",
            "not_assessable": "a person looked, and this image does not allow assessing it",
        },
        "regions": [
            {"region": id_, "guideline_term": r.en_la_guia, "needs_specialist": r.especialista,
             "state": m.estado if (m := lectura.get(id_)) else SIN_MIRAR,
             "by": m.quien if m else None, "at": m.cuando.isoformat() if m else None}
            for id_, r in REGIONES.items()],
    }


def de_documento(doc: Mapping[str, Any]) -> Lectura:
    """Las marcas de una lista guardada. Lo que no se entiende es un error, no «sin mirar»."""
    if doc.get("schema") != ESQUEMA_VOLUME_READING:
        raise ValueError(f"lista de lectura en un formato que no conozco: {doc.get('schema')!r}")
    lectura: Lectura = {}
    try:
        for r in doc["regions"]:
            if (r["state"], r["by"]) != (SIN_MIRAR, None):
                lectura = marca(lectura, r["region"], r["state"], r["by"],
                                datetime.fromisoformat(r["at"]))
    except (KeyError, TypeError) as exc:
        raise ValueError(f"lista de lectura mal escrita: {exc!r}") from exc
    return lectura
