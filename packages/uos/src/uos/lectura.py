"""La lista de lectura de un CBCT: qué regiones hay que mirar y cuáles ha mirado ya alguien.

**Por qué existe.** Quien hace un CBCT responde del volumen entero, no solo de la pieza por la que
lo pidió, y sin una lista es fácil dejarse una región sin mirar.

La lista es cerrada y no es nuestra: son las regiones que nombra la norma del colegio de dentistas
de Ontario ([`GUIA`]), que las reparte según el tamaño del campo. La Comisión Europea usa el mismo
reparto (*Radiation Protection 172*, 2012, §4 y principios 19 y 20). Cada región guarda su nombre
en la guía, en inglés y literal, al lado del nuestro.

⚠️ **Nunca dice qué hay en una región.** Solo si alguien la ha mirado, y no hay dónde escribir otra
cosa: decir que hay o no hay un hallazgo es diagnosticar. Todas empiezan sin mirar, y ningún
programa las marca: una marca lleva la función de la persona que miró y la fecha. El nombre no,
porque en un caso no entran nombres.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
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
# La guía llama pequeño a un campo de 8 cm o menos. Los equipos de 8 cm miden algún milímetro más
# (320 cortes de 0,2515 mm son 80,5), así que se compara redondeado al centímetro.
CAMPO_PEQUENO_CM = 8


@dataclass(frozen=True)
class Region:
    nombre: str
    en_la_guia: str
    campo_pequeno: bool = False
    """Si la guía la espera ya en un campo de 8 cm o menos. Las demás, solo en uno mayor."""


REGIONES: Mapping[str, Region] = MappingProxyType({
    "teeth": Region("Dientes", "the teeth", True),
    "supporting_structures": Region(
        "Soporte de los dientes (nivel del hueso y zona de los ápices)",
        "their supporting structures", True),
    "mandible": Region("Mandíbula", "the mandible", True),
    "maxilla": Region("Maxilar, hasta el suelo de las fosas nasales",
                      "the maxilla up to the floor of the nose", True),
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
    """Lo que una persona dice de una región: si la ha mirado. Nada de lo que vio."""

    estado: str
    quien: str
    fecha: date

    def __post_init__(self) -> None:
        if self.estado not in ESTADOS or self.estado == SIN_MIRAR:
            raise ValueError(f"«{self.estado}» no es una marca; sin marca, la región sigue sin "
                             "mirar")
        if self.quien not in QUIEN:
            raise ValueError(f"solo una persona marca una región ({', '.join(QUIEN)}), no "
                             f"«{self.quien}»")


Lectura = Mapping[str, Marca]
"""Las regiones marcadas. La que no está, sigue sin mirar."""


def campo_pequeno(*lados_mm: float) -> bool:
    return round(max(lados_mm) / 10) <= CAMPO_PEQUENO_CM


def marca(lectura: Lectura, region: str, estado: str, quien: str, fecha: date) -> Lectura:
    """La lista con una región más marcada, o desmarcada si vuelve a `not_reviewed`."""
    if region not in REGIONES:
        raise ValueError(f"«{region}» no está en la lista: {', '.join(REGIONES)}")
    resto = {r: m for r, m in lectura.items() if r != region}
    return resto if estado == SIN_MIRAR else {**resto, region: Marca(estado, quien, fecha)}


def documento(lectura: Lectura) -> dict[str, Any]:
    """La lista entera, con las regiones sin mirar dichas una a una."""
    return {
        "schema": ESQUEMA_VOLUME_READING,
        "guideline": GUIA,
        "states": {
            SIN_MIRAR: "nobody has said that they looked at it",
            "reviewed": "a person looked at it; what they saw is in their report, not here",
            "not_in_field": "a person checked that this region is not in the image",
            "not_assessable": "a person looked, and this image does not allow assessing it",
        },
        "regions": [
            {"region": id_, "guideline_term": r.en_la_guia,
             "state": m.estado if (m := lectura.get(id_)) else SIN_MIRAR,
             "by": m.quien if m else None, "date": m.fecha.isoformat() if m else None}
            for id_, r in REGIONES.items()],
    }


def de_documento(doc: Mapping[str, Any]) -> Lectura:
    """Las marcas de una lista guardada. Lo que no se entiende es un error, no «sin mirar»."""
    if doc.get("schema") != ESQUEMA_VOLUME_READING:
        raise ValueError(f"lista de lectura en un formato que no conozco: {doc.get('schema')!r}")
    lectura: Lectura = {}
    for r in doc["regions"]:
        if r["state"] != SIN_MIRAR:
            fecha = date.fromisoformat(r["date"])
            lectura = marca(lectura, r["region"], r["state"], r["by"], fecha)
    return lectura
