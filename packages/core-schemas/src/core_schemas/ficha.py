"""La ficha dental: una sola forma para cualquier dato del caso (ADR 007).

Aquí está la forma y nada más. Qué campos hay, qué valores admite cada uno y cuáles faltan
antes de enviar un caso son tablas, y viven en `uos.ficha`.

Las descripciones de los campos van en inglés porque de ellas salen las tablas de la
especificación.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    model_validator,
)

from core_schemas.models import FDICode


class EntryStatus(StrEnum):
    """Qué se sabe de un dato. El vacío no está aquí: es que no hay entrada.

    ⚠️ «No tiene alergias» y «nadie se lo preguntó» son lo contrario para quien trata al
    paciente, y con el campo en blanco se ven igual.
    """

    KNOWN = "known"          # se conoce el valor
    ABSENT = "absent"        # se preguntó o se miró, y no lo tiene
    UNKNOWN = "unknown"      # se preguntó y nadie supo contestar
    NOT_ASKED = "not_asked"  # nadie preguntó ni miró


class AuthorRole(StrEnum):
    """Quién puso el dato, por su función. El nombre no entra en un caso."""

    DENTIST = "dentist"
    HYGIENIST = "hygienist"
    TECHNICIAN = "technician"
    SOFTWARE = "software"
    MODEL = "model"


class RecordTarget(BaseModel):
    """A qué se refiere una entrada. Vacío es el caso entero.

    Las partes van con palabras o letras y nunca con números: la cara 1 es mesial en
    Alemania y oclusal en Finlandia.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    arch: Literal["upper", "lower"] | None = Field(default=None, description="Dental arch.")
    sextant: Literal[
        "upper_right", "upper_front", "upper_left", "lower_left", "lower_front", "lower_right"
    ] | None = Field(default=None, description="Sextant, on the patient's side.")
    tooth: FDICode | None = Field(default=None, description="Tooth, ISO 3950 (FDI).")
    supernumerary: bool = Field(
        default=False, description="The extra tooth next to `tooth`, not `tooth` itself.")
    surface: Literal["M", "D", "O", "I", "B", "L", "cervical", "root"] | None = Field(
        default=None, description="Surface of the tooth, by letter.")
    site: Literal["MB", "B", "DB", "ML", "L", "DL"] | None = Field(
        default=None, description="One of the six gum sites: mesial, middle or distal, "
        "buccal or lingual.")
    root: Literal[
        "single", "mesial", "distal", "mesiobuccal", "distobuccal", "palatal"
    ] | None = Field(default=None, description="Root of the tooth.")
    entrance: Literal["B", "L", "M", "D"] | None = Field(
        default=None, description="Entrance of the furcation.")
    order: int | None = Field(default=None, ge=1, description="Laboratory order.")
    lesion: int | None = Field(default=None, ge=1, description="Lesion.")
    image: str | None = Field(
        default=None, min_length=1,
        description="Image: the `uri` of an asset, or a number when it is not in the case.")
    item: int | None = Field(
        default=None, ge=1,
        description="Which one, when a field repeats: medicine 1, medicine 2. Without it, "
        "the first.")

    @model_validator(mode="after")
    def _las_partes_son_de_una_pieza(self) -> RecordTarget:
        partes = (self.surface, self.site, self.root, self.entrance)
        if self.tooth is None and (self.supernumerary or any(partes)):
            raise ValueError("una superficie, un punto o una raíz necesitan su `tooth`")
        return self


class RecordEntry(BaseModel):
    """Un dato de la ficha. Todos tienen esta forma; el campo dice cuál es."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    id: UUID | None = Field(
        default=None,
        description="Identifier of the entry, kept in every later version of the case. A "
        "container always carries it; it is only missing while the record is being filled in.")
    field: str = Field(description="Field of the catalogue this entry answers.")
    target: RecordTarget = Field(
        default=RecordTarget(), description="What it refers to. Empty is the whole case.")
    status: EntryStatus = Field(
        description="`known`, `absent` (asked or examined, and there is none), `unknown` "
        "(asked, and nobody could say) or `not_asked`.")
    value: StrictBool | StrictInt | StrictFloat | StrictStr | list[StrictStr] | None = Field(
        default=None, description="Present when and only when the status is `known`.")
    unit: str | None = Field(default=None, description="Unit, when the catalogue names one.")
    scale: str | None = Field(
        default=None, description="Scale of a grade. A grade without it is rejected.")
    observed: date | None = Field(
        default=None, description="Date it was asked, examined or measured.")
    author: AuthorRole | None = Field(
        default=None, description="Who entered it, by role. Never a name.")
    source_ref: str | None = Field(
        default=None,
        description="`uri` of the asset it was taken from; `null` when the author states it.")
    reviewed: bool | None = Field(
        default=None,
        description="On free text, and on a grade whose scale is not in the table: whether "
        "someone checked that it names nobody.")
    personal: bool = Field(
        default=False, description="Private note of the clinician. It never travels.")

    @model_validator(mode="after")
    def _valor_solo_si_se_conoce(self) -> RecordEntry:
        """Un `absent` con valor, o un `known` sin él, se contradicen.

        El error dice el campo y no el valor: puede acabar guardado, y es dato clínico.
        """
        if (self.status is EntryStatus.KNOWN) != (self.value is not None):
            raise ValueError(
                f"`{self.field}`: el valor va con `known` y solo con `known`, y su estado es "
                f"`{self.status}`")
        return self
