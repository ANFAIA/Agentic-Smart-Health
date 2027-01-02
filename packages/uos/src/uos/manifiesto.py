"""El manifiesto: `manifest.json`. Es el contrato del contenedor, y se valida como tal.

Cada campo del spec v0.4 §4 con su tipo. Lo que NO se declara aqui no puede entrar en un
`.uos`, que es justo el punto: un lector tiene que poder negarse en vez de adivinar.
"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Annotated, ClassVar

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

UOS_VERSION = "0.4"

# Media type propuesto (§2.2), NO registrado. Arbol `vnd.` con el nombre del formato y el de nadie
# mas (RFC 6838 §3.2, la forma `vnd.mudpie`), asi que sigue valiendo lo mantenga quien lo
# mantenga. Sufijo `+zip` porque un `.uos` ES un ZIP (RFC 6839 §3.6). Hasta que se registre, la
# identificacion positiva es que la PRIMERA entrada del ZIP sea `manifest.json` con un
# `uos_version`.
MEDIA_TYPE = "application/vnd.uos+zip"

_RFC_3339 = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})", re.ASCII | re.IGNORECASE)
_DIA = re.compile(r"\d{4}(-\d{2}){0,2}", re.ASCII)


def _con_zona(v: object) -> object:
    """Una hora del formato es RFC 3339 con su zona (§4.1). Sin zona no dice qué momento es."""
    if isinstance(v, datetime):
        bien = v.tzinfo is not None
    else:
        bien = isinstance(v, str) and bool(_RFC_3339.fullmatch(v))
    if not bien:
        raise ValueError("no es una hora RFC 3339 con su zona, como 2027-01-02T10:00:00Z")
    return v


#: Una hora del formato. El esquema publicado la da igual que un `datetime`.
Momento = Annotated[datetime, BeforeValidator(_con_zona)]


def es_dia(v: str) -> bool:
    """Si es un día que existe, o solo su mes o su año: `2027-01-02`, `2027-01`, `2027`."""
    try:
        return bool(_DIA.fullmatch(v) and date.fromisoformat(v + "-01-01"[len(v) - 4:]))
    except ValueError:
        return False


def mal_nombrada(entrada: str) -> bool:
    """Si una entrada del ZIP incumple el §2.1: es relativa, va con `/`, en ASCII y sin `..`.

    No es purismo: quien extraiga por nombre sin mirarlo escribe fuera de su carpeta.
    """
    return bool(re.search(r"^/|^[A-Za-z]:|\\|(^|/)\.\.(/|$)|[^ -~]", entrada))


class PHIState(StrEnum):
    """Anonimizacion como ESTADO EXPLICITO (§4.18), no como suposicion.

    Un `.uos` dice en que estado esta y los visores lo respetan —banner, politicas de
    export—. Sin este campo, «no se si lleva datos identificables» y «no los lleva» serian
    indistinguibles, que es la peor forma de manejar PHI.
    """

    IDENTIFIED = "identified"
    PSEUDONYMIZED = "pseudonymized"
    ANONYMIZED = "anonymized"
    QUARANTINED = "quarantined"


class AssetKind(StrEnum):
    """`kind` de un asset (§4.2). El nivel UOS-Core solo exige `mesh_gs_scene` (§13.1)."""

    VOLUME = "volume"
    MESH_GS_SCENE = "mesh_gs_scene"
    IMAGE2D = "image2d"
    SIGNAL = "signal"
    DERIVED_SEG = "derived_seg"
    DOCUMENT = "document"


# Orden de carga progresiva (§4.2): menor = antes. La escena de malla primero porque es
# lo que permite ensenar algo util habiendo leido solo el manifiesto y el asset mas ligero.
PRIORIDAD = {
    AssetKind.MESH_GS_SCENE: 10,
    AssetKind.IMAGE2D: 20,
    AssetKind.VOLUME: 30,
    AssetKind.SIGNAL: 30,
    AssetKind.DERIVED_SEG: 40,
    AssetKind.DOCUMENT: 50,
}


class Clearance(BaseModel):
    """Que dice UNA jurisdiccion sobre este asset (B-5).

    Sustituye al par `status` + `jurisdictions`, que no se podia leer: `status` era texto
    libre y `jurisdictions: []` era ambiguo —¿ninguna, o no declarado?—, que es justo la
    ambiguedad que el formato prohibe en `fdi_targets` y en `derivation`. Un estado sin
    jurisdiccion no significa nada: «investigational» es una afirmacion frente a UN
    regulador, no una propiedad del fichero.
    """

    model_config = ConfigDict(extra="forbid")
    jurisdiction: str = Field(
        description=(
            "Regulator the statement is made before, e.g. `EU` or `US`. A status without a "
            "jurisdiction means nothing."
        ),
    )
    regime: str = Field(
        description=(
            "Regulatory framework under that jurisdiction, e.g. `MDR` or `FDA-510k`."
        ),
    )
    status: ClearanceStatus = Field(
        description=(
            "What this jurisdiction says about the asset under that regime."
        ),
    )
    #: El numero de expediente o de autorizacion, cuando existe. `None` NO es "no hay":
    #: es "no consta aqui", igual que `weights_sha256` en el sidecar de `derived/`.
    reference: str | None = Field(
        default=None,
        description=(
            "Dossier or clearance number when one exists. `null` is 'not recorded here', never "
            "'there is none'."
        ),
    )


class ClearanceStatus(StrEnum):
    """Vocabulario CERRADO. `status` era `str | None` y por tanto texto libre: dos
    emisores escribian «investigational» y «Investigational (EU MDR)» y ningun lector
    podia compararlos."""

    NO_ES_PRODUCTO = "not_a_device"
    INVESTIGACION = "investigational"
    PRESENTADO = "submitted"
    AUTORIZADO = "cleared"
    RETIRADO = "withdrawn"


class Regulatory(BaseModel):
    """La capa regulatoria del asset (§3.1) y lo que un regulador dice de el.

    **Las tres capas.** 1 es lo adquirido y su transcripcion; 2 es lo COMPUTADO por un
    procedimiento sin modelo clinico preentrenado a partir de fuentes declaradas —
    registraciones automaticas, conversiones de formato, submuestreos—; 3 es salida de
    modelo, o lo que depende de una, como el color de cada diente. El 2 no existia: el
    documento admitia `1..3` y solo definia el 1 y el 3, asi que todo el computo
    determinista viajaba como capa 1 sin que nadie lo dijera (B-5).

    **La 2 no se desmonta y la 3 si.** La 3 vive solo bajo `derived/` porque borrar ese
    directorio tiene que quitar toda la inferencia. La 2 puede vivir fuera, pero **tiene
    que declarar `derived_from`**: si es reproducible, se tiene que poder decir a partir
    de que, o la afirmacion no se puede comprobar.

    ⚠️ **`clearances: []` significa NO DECLARADO**, por definicion escrita y no por
    convencion. El validador avisa por cada asset de capa 3 que llegue vacio.
    """

    model_config = ConfigDict(extra="forbid")
    layer: int = Field(
        default=1,
        ge=1,
        le=3,
        description=(
            "Regulatory layer of the content: 1 acquired or transcribed, 2 computed "
            "from declared sources without a pretrained clinical model, 3 model output. "
            "Reproducibility is recorded separately, not guaranteed by a layer number. "
            "Layer 3 MUST "
            "live under `derived/`."
        ),
    )
    clearances: list[Clearance] = Field(
        default_factory=list,
        description=(
            "What each regulator says about this asset. An empty list is 'nothing declared', not "
            "'cleared everywhere'."
        ),
    )


class PurposeOfUse(StrEnum):
    """Para que se emitio ESTE contenedor (B-4). Vocabulario cerrado.

    Un `.uos` que sale hacia un laboratorio protesico, hacia un colega para una segunda
    opinion y hacia un pipeline de entrenamiento son **tres actos juridicos distintos**, y
    el contenedor no distinguia ninguno. El proposito es lo primero que pregunta cualquier
    revision de proteccion de datos y es lo que decide que capas pueden viajar; sin el,
    cada receptor tiene que suponerlo.
    """

    TRATAMIENTO = "treatment"
    FABRICACION = "lab_manufacturing"
    SEGUNDA_OPINION = "second_opinion"
    INVESTIGACION = "research"
    ENTRENAMIENTO = "model_training"


class Consent(BaseModel):
    """Para que consintio el paciente. `scope` es lo que limita `purpose_of_use`."""

    model_config = ConfigDict(extra="forbid")
    #: Referencia al recurso `Consent` de FHIR R4 cuando el caso vive en un servidor.
    #: `None` mientras no exista, misma regla que `FHIRResource.resource`.
    fhir_consent: str | None = Field(
        default=None,
        description=(
            "Reference to the FHIR `Consent` resource that records it. The container carries the "
            "pointer, never the document."
        ),
    )
    scope: list[PurposeOfUse] = Field(
        default_factory=list,
        description=(
            "Purposes the subject consented to. An empty list is 'not declared'."
        ),
    )
    obtained: Momento | None = Field(
        default=None,
        description=(
            "When consent was obtained, RFC 3339."
        ),
    )


class Tool(BaseModel):
    """Que programa aplico la de-identificacion, para poder repetirla o auditarla."""

    model_config = ConfigDict(extra="forbid")
    name: str = Field(description="Name of the software that performed the operation.")
    version: str | None = Field(
        default=None,
        description=(
            "Its version string, as the tool reports it."
        ),
    )
    sha256: str | None = Field(
        default=None,
        description=(
            "Digest of the tool binary or image, when the writer can compute it."
        ),
    )


class Deidentification(BaseModel):
    """QUE se hizo para de-identificar, en el vocabulario de DICOM PS3.15 Anexo E (B-3).

    ⚠️ **`phi_state` solo no puede sostener lo que afirma.** Trata la de-identificacion
    como una propiedad de las etiquetas DICOM, y el contenedor lleva cosas que identifican
    a una persona sin ninguna etiqueta: `scene/field.ply` es la densidad del CBCT con
    tejido blando incluido, y de ahi se reconstruye una **superficie facial** —«imagen
    comparable» a una fotografia de cara completa bajo HIPAA Safe Harbor, y dato biometrico
    bajo el RGPD—. La denticion identifica por si sola: de eso vive la odontologia forense.

    Por eso `pseudonymized` y `anonymized` exigen este bloque. No cambia lo que el
    contenedor lleva; cambia que diga **que se hizo** en lugar de **como quedo**, que es la
    unica de las dos afirmaciones que alguien puede comprobar.
    """

    model_config = ConfigDict(extra="forbid")
    profile: str = Field(
        description=(
            "DICOM PS3.15 Annex E confidentiality profile applied, by its standard name."
        ),
    )
    #: Las opciones con nombre del Anexo E: `CleanDescriptors`,
    #: `CleanRecognizableVisualFeatures`, `RetainLongitudinalTemporalInformationModifiedDates`...
    options: list[str] = Field(
        default_factory=list,
        description=(
            "Named options applied on top of the profile, e.g. `CleanRecognizableVisualFeatures` "
            "for defacing. This is where a reader learns whether the face was removed."
        ),
    )
    #: Sobre que assets se ejecuto. El validador avisa por cada `volume` o `image2d` que
    #: no aparezca aqui: no estar en la lista significa que no se le aplico nada.
    applied_to: list[str] = Field(
        default_factory=list,
        description=(
            "Asset ids the de-identification was applied to. Assets not listed were not processed."
        ),
    )
    tool: Tool | None = Field(
        default=None,
        description=(
            "Software that performed it, so a recipient can tell a documented pipeline from a "
            "manual pass."
        ),
    )
    #: ⚠️ **El desplazamiento de fechas es la CLAVE de re-identificacion.** Solo viaja si
    #: el contenedor ya se declara `identified`; en cualquier otro estado va a `null`,
    #: porque publicarlo deshace la medida que dice haber aplicado.
    date_shift_days: int | None = Field(
        default=None,
        description=(
            "Constant offset applied to every date, in days. Needed to compare two visits after "
            "shifting; `null` means dates were not shifted."
        ),
    )
    note: str | None = Field(
        default=None,
        description=(
            "Free text for anything the fields above cannot express. Not machine-readable by "
            "design."
        ),
    )

    #: La opcion de PS3.15 que quita la superficie facial reconstruible (el «defacing»).
    LIMPIA_RASGOS: ClassVar[str] = "CleanRecognizableVisualFeatures"
    #: La de no tocar las fechas. El perfil basico las quita, asi que dejarlas hay que decirlo.
    FECHAS_EXACTAS: ClassVar[str] = "RetainLongitudinalTemporalInformationFullDates"
    #: Y la de dejar los UID de la serie, que el perfil basico cambia por otros.
    UID_ORIGINALES: ClassVar[str] = "RetainUIDs"


class Device(BaseModel):
    """El equipo, con claves FIJAS y **sin numero de serie** (B-3).

    Era `map str -> str` sin restriccion, y un mapa libre en un contenedor clinico acaba
    conteniendo el serial del equipo — que bajo HIPAA Safe Harbor es identificador
    directo, en la misma lista que el nombre. Si un flujo lo necesita, va en
    `deidentification.note` y el contenedor se declara `identified`.
    """

    model_config = ConfigDict(extra="forbid")
    manufacturer: str | None = Field(
        default=None,
        description=(
            "Equipment manufacturer. Fixed key rather than free text so two containers can be "
            "compared."
        ),
    )
    model: str | None = Field(default=None, description="Equipment model name.")
    software_version: str | None = Field(
        default=None,
        description=(
            "Version of the software running on the equipment. No serial number is carried: it "
            "identifies a machine, and through it a site."
        ),
    )


class Acquisition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    time: Momento | None = Field(
        default=None,
        description=(
            "When the asset was captured, RFC 3339. `null` when the original did not record it."
        ),
    )
    device: Device = Field(
        default_factory=lambda: Device(),
        description=(
            "Equipment that captured it."
        ),
    )


class Projection(BaseModel):
    """Que clase de imagen 2D es y a que piezas apunta (§7).

    `fdi_targets` va VACIO cuando no se sabe, que con una foto suelta de una carpeta de
    clinica es lo normal: nadie anoto a que diente apunta. Vacio significa «no consta»,
    no «ninguno» — y adivinarlo desde los pixeles es justo el trabajo que el proyecto no
    da por hecho.
    """

    model_config = ConfigDict(extra="forbid")
    type: str = Field(
        description=(
            "Projection geometry of a 2D image, e.g. `panoramic` or `bitewing`."
        ),
    )
    fdi_targets: list[str] = Field(
        default_factory=list,
        description=(
            "Teeth the projection is aimed at, in FDI/ISO-3950. An empty list is 'not declared', "
            "never 'no teeth'."
        ),
    )


class Part(BaseModel):
    """Fichero de una serie: hash exacto y comprobaciones parciales UID/PixelData.

    El digest de UID y PixelData almacenado no incluye geometria ni rescale. No
    acredita equivalencia semantica; una reescritura exige actualizar los hashes.
    """

    model_config = ConfigDict(extra="forbid")
    name: str = Field(
        description=(
            "Path of this file inside the directory asset. Names are ordering data for a DICOM "
            "series, so they are carried even though identity does not depend on them."
        ),
    )
    sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description=(
            "SHA-256 over the whole file, lowercase hex. Proves these exact bytes."
        ),
    )
    bytes: int = Field(ge=0, description="Size of the file in bytes.")
    #: `(0008,0018)`. La identidad clinica del corte, estable a traves de la de-identificacion.
    sop_instance_uid: str | None = Field(
        default=None,
        description=(
            "DICOM SOP Instance UID `(0008,0018)`. The identity DICOM itself defines, and what "
            "survives de-identification when UIDs are retained."
        ),
    )
    #: SHA-256 sobre el VALOR del elemento PixelData, sin cabecera.
    pixel_data_sha256: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        description=(
            "SHA-256 over the value of the PixelData element `(7FE0,0010)` alone, without the "
            "header. It hashes stored bytes, not canonical decoded pixels or geometry; "
            "it does not establish semantic equivalence after header changes."
        ),
    )


#: Una uri que no es una ruta sino la identidad del fichero. Ver `Asset._direccion_y_custodia`.
DIRECCION = re.compile(r"sha256:[0-9a-f]{64}")


def direccion_de_contenido(sha256: str) -> str:
    """`sha256:<hex>` — como se nombra un asset que no viaja dentro del contenedor."""
    return f"sha256:{sha256}"


class Asset(BaseModel):
    """El sobre comun a todo asset (§4.2).

    `sha256` no es decorativo: es lo que identifica el fichero (§3.4), y lo que deja a quien
    tenga un original comprobar que es el de este caso.
    """

    model_config = ConfigDict(extra="forbid")
    id: str = Field(
        description=(
            "Stable identifier of the asset within this container, unique across `assets[]`."
        ),
    )
    kind: AssetKind = Field(
        description=(
            "What the asset is, which fixes how a reader should treat it."
        ),
    )
    visit: str = Field(description="Id of the visit this asset belongs to.")
    uri: str = Field(
        description=(
            "Path inside the ZIP for a carried asset, or `sha256:<hex>` for a referenced one. A "
            "referenced original occupies no path at all."
        ),
    )
    media_type: str = Field(description="IANA media type of the payload.")
    sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description=(
            "SHA-256 of the payload, lowercase hex. For a directory asset it is the digest over "
            "`parts[]`, not over concatenated bytes."
        ),
    )
    bytes: int = Field(
        ge=0,
        description=(
            "Size of the payload in bytes; the sum over `parts[]` for a directory asset."
        ),
    )
    frame: str = Field(
        description=(
            "Id of the coordinate frame this asset's coordinates are expressed in. It MUST be "
            "reachable from the canonical frame."
        ),
    )
    acquisition: Acquisition = Field(
        default_factory=lambda: Acquisition(),
        description=(
            "When and on what equipment it was captured."
        ),
    )
    load_priority: int = Field(
        default=30,
        description=(
            "Hint for a reader fetching by HTTP range: lower loads first. A hint, never a "
            "requirement."
        ),
    )
    regulatory: Regulatory = Field(
        default_factory=lambda: Regulatory(),
        description=(
            "Regulatory layer and clearances of this asset's content."
        ),
    )
    # Solo en assets que son un directorio (`uri` acabada en `/`). Ver `Part` y
    # `digesto_de_partes`.
    # ⚠️ `projection` describe QUE tipo de imagen es y a que dientes apunta (§7). Donde estaba la
    # camara no tiene campo: una foto intraoral de una carpeta de clinica no lo dice, y
    # calcularlo exige la fusion foto↔malla, que esta medida y no converge barata sin
    # calibracion.
    projection: Projection | None = Field(
        default=None,
        description=(
            "Projection geometry, for 2D radiographs only. `null` for everything else."
        ),
    )

    parts: list[Part] = Field(
        default_factory=list,
        description=(
            "One entry per file when the asset is a directory, such as a DICOM series. This is "
            "what lets a validator say which slice is wrong instead of 'the series does not match'."
        ),
    )
    # Sidecar que describe el asset sin obligar a parsearlo. Lo pide §6.1 para el volumen:
    # un visor web no deberia necesitar un parser DICOM completo para saber que le llega.
    sidecar_uri: str | None = Field(
        default=None,
        description=(
            "Path to a JSON sidecar describing the payload, so a reader can inspect it without a "
            "parser for its format."
        ),
    )
    # ⚠️ **De que otros assets sale este (§4.2).** `scene/scene.glb` es la malla del escaner
    # convertida a glTF, con los mismos triangulos. Sin este enlace, quien reciba el contenedor
    # no sabe que es una conversion y no otra fuente si no abre el GLB.
    derived_from: list[str] = Field(
        default_factory=list,
        description=(
            "Ids of the assets this one was derived from. An empty list does not establish "
            "provenance. Clinical inference with explicitly unresolved sources is reported "
            "as incomplete and requires review."
        ),
    )
    #: D-3 · `(0020,000E)` y `(0020,000D)`. Lo que DICOM define como identidad de la serie
    #: y del estudio, para que un PACS pueda casar este asset con lo que ya tiene.
    series_instance_uid: str | None = Field(
        default=None,
        description=(
            "DICOM Series Instance UID `(0020,000E)`, so a recipient holding the series by another "
            "channel can tell it is this one."
        ),
    )
    study_instance_uid: str | None = Field(
        default=None,
        description=(
            "DICOM Study Instance UID `(0020,000D)`."
        ),
    )
    # ⚠️ **El asset NO viaja dentro del contenedor: solo su identidad.** Es lo que hace
    # TODO original adquirido —DICOM, STL, fotos, informes—: se referencia por su direccion
    # de contenido y se acredita por `sha256`. No es un perfil ni una variante; es el
    # formato, y por eso el defecto de este campo es lo unico que sorprende: `False` porque
    # describe el sobre, no una recomendacion.
    #
    # Lo que el contenedor afirma de un asset asi es «se que fichero es», no «lo tengo»
    # (§3.4.3). Sus bytes no se pueden comprobar desde dentro, y no se finge: `parts` sigue
    # viajando para que quien SI lo custodie pueda demostrar que no le falta un corte.
    #
    # El validador lo dice UNA vez por contenedor y no una por asset: si todos los
    # originales son externos siempre, un aviso por cada uno no distingue nada.
    external: bool = Field(
        default=False,
        description=(
            "True when the asset is referenced and not carried; its uri is then a content "
            "address. The reference writer externalises acquired originals; the format "
            "also permits embedded payloads, validated against their declared bytes."
        ),
    )
    #: Pista de donde vive el original. Vacio es NO DECLARADO, nunca «no hay donde».
    locators: list[Locator] = Field(
        default_factory=list,
        description=(
            "Where to find this asset when it is referenced and not carried. Hints, never a "
            "contract: a reader verifies by hash and MUST open the container without resolving any "
            "of them. An empty list is NOT DECLARED."
        ),
    )

    @field_validator("uri")
    @classmethod
    def _relativa_y_ascii(cls, v: str) -> str:
        """Como cualquier entrada del ZIP (`mal_nombrada`).

        La direccion de contenido (`sha256:<hex>`) se acepta aparte: no es una ruta, asi
        que las reglas de ruta no se le aplican. Que solo pueda usarla un asset externo lo
        comprueba `_direccion_y_custodia`.
        """
        if DIRECCION.fullmatch(v):
            return v
        if mal_nombrada(v):
            raise ValueError("las rutas internas son relativas, con `/`, ASCII y sin '..'")
        return v

    @model_validator(mode="after")
    def _direccion_y_custodia(self) -> Asset:
        """Un asset externo se nombra por su CONTENIDO; uno interno, por su sitio.

        **Por que la uri de un externo es el hash.** Un asset que no viaja no tiene «sitio
        dentro del contenedor», asi que una ruta seria una promesa sobre un ZIP en el que
        no esta. Lo unico que sigue siendo cierto de el es **que fichero es**, y eso es
        exactamente lo que dice una direccion de contenido. Es la misma convencion que el
        `ArtifactStore` del proyecto usa desde el principio (`sha256:<hex>`), asi que un
        resolvedor que ya tenga un almacen direccionado por contenido no necesita saber
        nada de UOS para servirlo.

        ⚠️ Y tiene una propiedad que una ruta no tiene: **no puede llevar dato de
        paciente**. La ruta local de un caso clinico lleva el directorio del paciente; un
        hash no lleva nada. Referenciar saca ficheros del contenedor, no identidades.

        Se comprueba en los dos sentidos, y el segundo importa igual: una direccion de
        contenido en un asset que SI viaja seria un asset imposible de localizar dentro del
        ZIP.
        """
        es_direccion = bool(DIRECCION.fullmatch(self.uri))
        if self.external and not es_direccion:
            raise ValueError(
                f"asset {self.id}: es externo y su uri es una ruta. Un asset "
                "que no viaja se nombra por su contenido: `sha256:<hex>`."
            )
        if es_direccion:
            if not self.external:
                raise ValueError(
                    f"asset {self.id}: su uri es una direccion de contenido pero el asset "
                    "viaja dentro; entonces no habria forma de encontrarlo en el ZIP."
                )
            if self.uri.split(":", 1)[1] != self.sha256:
                raise ValueError(
                    f"asset {self.id}: la direccion de contenido y el campo `sha256` no "
                    "son el mismo hash."
                )
        return self


def digesto_de_partes(partes: list[Part]) -> str:
    """El `sha256` de un asset-directorio: un hash sobre sus partes, ordenadas (§3.4.2).

    Lo define la norma **y no lo elige el escritor**: si el validador lo calculara de otra
    forma, un contenedor valido daria invalido y nadie sabria cual de los dos tiene razon.

    ⚠️ **Sobre la IDENTIDAD de la serie, no sobre una serializacion suya (D-3).** Iba sobre
    el nombre y el hash del fichero, y los dos cambian al de-identificar: reescribir
    cabeceras cambia el hash, y el paso de de-identificacion es el mas comun de un flujo
    clinico. Un digesto asi identificaba «esta copia concreta de esta serie», no la serie.

    Cuando los cortes declaran su `sop_instance_uid` y su `pixel_data_sha256` se usan esos:
    el UID es la identidad que DICOM define y el hash de pixeles es lo que la
    de-identificacion no toca. Cuando no los declaran se cae al nombre y al hash del
    fichero, que es lo que habia — un contenedor antiguo sigue verificando, y el que trae
    identidad la usa. Los nombres siguen en `parts[]` como dato de ordenacion.
    """
    import hashlib

    h = hashlib.sha256()
    identidad = all(p.sop_instance_uid and p.pixel_data_sha256 for p in partes)
    if identidad:
        for p in sorted(partes, key=lambda x: x.sop_instance_uid or ""):
            h.update(f"{p.sop_instance_uid}\0{p.pixel_data_sha256}\n".encode())
        return h.hexdigest()
    for p in sorted(partes, key=lambda x: x.name):
        h.update(f"{p.name}\0{p.sha256}\n".encode())
    return h.hexdigest()


class AnatomicalConvention(StrEnum):
    """La convencion de ejes del frame (D-2).

    ⚠️ **«Diestro» fija la quiralidad, no la orientacion.** DICOM es LPS; un escaner
    intraoral usa un sistema arbitrario del aparato; glTF es Y-arriba sin significado
    anatomico. Los tres pueden ser diestros y no coincidir en nada util: un lector que
    reciba el frame del escaner no sabe cual de sus direcciones es anterior, superior o
    derecha del paciente. Cualquier medida clinica sobre el modelo —un angulo, una
    distancia a una estructura— necesita saberlo, y hasta ahora habia que mirar la imagen.
    """

    #: +X izquierda del paciente, +Y posterior, +Z superior. Es lo que DICOM impone.
    LPS = "LPS"
    #: +X derecha, +Y anterior, +Z superior. Frecuente en neuroimagen.
    RAS = "RAS"
    #: Sistema propio del aparato, sin significado anatomico declarado.
    DISPOSITIVO = "device"


class OcclusionRecord(StrEnum):
    """Como se registro la relacion entre arcadas (D-9).

    ⚠️ **Es la registracion clinicamente mas importante de un caso dental y el formato no
    la nombraba.** Mandibula<->maxila —el registro de mordida— es lo que decide si dos
    arcadas se pueden mirar juntas, y un formato dental que no le da nombre invita a que
    cada escritor la llame distinto. El caso de referencia es solo maxilar y por eso no
    aparecia; eso es una razon para reservarla, no para omitirla.

    Y **el silencio no es «no hay»**: un caso con dos arcadas declara como la registro o
    declara `not_recorded`, que es una afirmacion distinta de no decir nada.
    """

    #: Escaneo lateral adicional con los dientes en contacto.
    ESCANEO_MORDIDA = "bite_scan"
    #: Articulador o registro fisico llevado a digital.
    ARTICULADOR = "articulator"
    #: No se registro. Dicho, no callado.
    NO_REGISTRADA = "not_recorded"
    #: El caso trae una sola arcada, asi que no hay relacion que registrar.
    NO_APLICA = "single_arch"


class RegistrationFitness(StrEnum):
    """Para que sirve una registracion, medido y no supuesto (D-9).

    ⚠️ **`rms_error_mm` es un promedio global y no decide un uso clinico.** Para cirugia
    guiada de implantes lo que importa es el error maximo local en la zona de interes:
    0,666 mm de RMS es aceptable para visualizar y no para planificar. Un lector
    **MUST NOT** suponer aptitud para un uso que no este en la lista, y la lista vacia
    significa NO DECLARADO.
    """

    VISUALIZACION = "visualization"
    MEDICION = "measurement"
    CIRUGIA_GUIADA = "guided_surgery"


class SiteKind(StrEnum):
    """Sitios que NO son un diente (D-9).

    `uos_fdi` solo etiqueta dientes, asi que no habia forma de senalar un lecho de
    implante, una zona edentula ni un pilar protesico — que es de lo que trata media
    rehabilitacion. Se declara el vocabulario aunque este emisor todavia no los produzca:
    reservarlo es lo que evita que cada escritor invente el suyo.
    """

    LECHO_IMPLANTE = "implant_site"
    EDENTULO = "edentulous"
    PONTICO = "pontic"
    PILAR = "abutment"


class LocatorKind(StrEnum):
    """Como se dice donde vive un original que no viaja."""

    DICOMWEB = "dicomweb"    # QIDO-RS/WADO-RS por SeriesInstanceUID (DICOM PS3.18)
    AE_TITLE = "ae_title"    # el Application Entity de un PACS, para DIMSE clasico
    URL = "url"              # cualquier otro endpoint HTTP
    OPAQUE = "opaque"        # una referencia que solo significa algo dentro de una institucion


class Locator(BaseModel):
    """Donde ENCONTRAR un original referenciado. Pista, nunca contrato.

    Sin esto, `sha256:<hex>` identifica un fichero que nadie puede ir a buscar: el formato
    resolvia la verificacion —cualquiera que tenga la serie puede probar que es esa— y
    dejaba sin resolver la localizacion, que es el paso anterior.

    ⚠️ **Un locator puede ser PHI y por eso `identifying` no tiene defecto.** Una URL con
    el directorio del paciente, un AE title que nombra la clinica o un host que la
    identifica llevan identidad aunque el contenedor este de-identificado. Callarlo seria
    dejar que «no identifica» y «no se ha mirado» se parezcan, que es justo lo que este
    formato no permite en ningun otro sitio.
    """

    model_config = ConfigDict(extra="forbid")
    kind: LocatorKind = Field(description="How the location is expressed.")
    value: str = Field(
        description=(
            "The locator itself: a QIDO-RS query, an AE title, a URL, or an institution-local "
            "reference."
        ),
    )
    identifying: bool = Field(
        description=(
            "Whether the locator itself carries identifying information, such as a patient "
            "directory in a URL or an AE title that names the clinic. It has no default on "
            "purpose: silence here would be indistinguishable from having checked."
        ),
    )
    note: str = Field(
        default="",
        description=(
            "Anything a recipient needs in order to use it, such as which network it is reachable "
            "from."
        ),
    )


class Frame(BaseModel):
    """Un sistema de coordenadas con nombre. El canonico es el hub geometrico (§3.2).

    ⚠️ **Un frame es POR ADQUISICION, no por aparato (D-2).** Dos escaneos del mismo
    paciente en visitas distintas son frames distintos aunque salgan del mismo escaner.
    Compartir frame equivale a afirmar que las dos nubes ya estan en el mismo espacio, y
    entre dos visitas eso es falso: el paciente se movio, la mordida cambio, o las dos.
    """

    model_config = ConfigDict(extra="forbid")
    id: str = Field(description="Stable identifier of the frame within this container.")
    description: str = Field(
        default="",
        description=(
            "Human-readable name of the frame. Free text, and never load-bearing."
        ),
    )
    units: str = Field(
        default="mm",
        description=(
            "Length unit of coordinates in this frame. Millimetres everywhere in this version."
        ),
    )
    handedness: str = Field(
        default="right",
        description=(
            "Handedness of the axes, `right` or `left`. A reader that ignores it renders a "
            "mirrored case that looks correct."
        ),
    )
    #: D-2. `None` es NO DECLARADO y no equivale a `device`.
    anatomical: AnatomicalConvention | None = Field(
        default=None,
        description=(
            "Anatomical axis convention, such as `LPS` or `RAS`. `null` is NOT DECLARED, and is "
            "not the same as a device convention."
        ),
    )
    #: D-1 · el identificador que DICOM ya define para un sistema de coordenadas, etiqueta
    #: `(0020,0052)`. `frame.ct_001` es una cadena que se invento el escritor: un lector
    #: que reciba la serie por otro canal no tiene forma de saber que es ESA serie salvo
    #: por confianza. El UID es global y unico, y **se LEE de la serie, nunca se inventa**
    #: (misma regla que ya rige para `orientation` en el sidecar del volumen).
    dicom_frame_of_reference_uid: str | None = Field(
        default=None,
        description=(
            "DICOM Frame of Reference UID `(0020,0052)`. Read from the series, never invented: it "
            "is the only frame identifier that means the same thing outside this container."
        ),
    )


class Registration(BaseModel):
    """Relacion espacial entre dos frames. **Objeto de primera clase** (§4.4).

    Toda relacion es explicita, auditable y firmable. La transformada lleva puntos de
    `source_frame` a `target_frame`, en milimetros y mano derecha.

    ⚠️ `verified_by` vacio en un registro `auto_dl` significa PROVISIONAL, y el visor tiene
    que indicarlo. Un alineamiento automatico que nadie ha mirado no es lo mismo que uno
    firmado, y presentarlos igual seria exactamente el fallo callado que el spec evita.
    """

    model_config = ConfigDict(extra="forbid")
    id: str = Field(description="Stable identifier of this registration edge.")
    source_frame: str = Field(description="Id of the frame points are taken from.")
    target_frame: str = Field(description="Id of the frame points are taken to.")
    transform_4x4_row_major: list[float] = Field(
        min_length=16,
        max_length=16,
        description=(
            "The rigid transform as sixteen numbers, row-major, millimetres. glTF expects "
            "column-major, so a reader targeting glTF MUST transpose."
        ),
    )
    method: str = Field(
        description=(
            "How the transform was obtained, e.g. `icp_surface` or `manual`."
        ),
    )
    rms_error_mm: float | None = Field(
        default=None,
        description=(
            "Root-mean-square residual of the fit, in millimetres. It is measured on the points "
            "that were fitted, so it is systematically optimistic."
        ),
    )
    #: D-9 · el error MAXIMO local, que es el que decide un uso clinico. El RMS es un
    #: promedio y se reparte: puede ser bueno y esconder una zona mala.
    max_error_mm: float | None = Field(
        default=None,
        description=(
            "Largest residual over the fitted points, in millimetres. An RMS hides a local failure "
            "that this exposes."
        ),
    )
    #: Error medido en puntos que NO se usaron para calcular la registracion (TRE). El RMS
    #: se mide sobre los puntos que si se usaron y por tanto es sistematicamente optimista.
    target_registration_error_mm: float | None = Field(
        default=None,
        description=(
            "Registration error measured at points that did NOT take part in the fit, in "
            "millimetres. This is the error a clinical measurement across the seam actually "
            "inherits."
        ),
    )
    #: La region donde se midio el TRE, porque un TRE sin region no dice nada.
    tre_region: str | None = Field(
        default=None,
        description=(
            "Where the target registration error was measured. A TRE without its region is not "
            "comparable with another."
        ),
    )
    #: ⚠️ Vacio significa NO DECLARADO, y un lector **MUST NOT** suponer aptitud para un
    #: uso que no este aqui. Es la misma regla que `fdi_targets` y `clearances`.
    fit_for: list[RegistrationFitness] = Field(
        default_factory=list,
        description=(
            "What this registration is accurate enough for, declared rather than inferred from the "
            "residual. An empty list is 'not assessed'."
        ),
    )
    computed: Momento | None = Field(
        default=None,
        description=(
            "When the transform was computed, RFC 3339."
        ),
    )
    operator: str | None = Field(
        default=None,
        description=(
            "Who or what produced the estimate. A machine here with an empty `verified_by` means "
            "provisional."
        ),
    )
    verified_by: str | None = Field(
        default=None,
        description=(
            "Who checked it. `null` means nobody did, and a viewer MUST present the edge as "
            "provisional."
        ),
    )
    #: ⚠️ **Sin defecto a proposito (B-5).** Con `default_factory` toda registracion
    #: llegaba con `layer: 1` puesto y no habia forma de distinguir «se declaro capa 1» de
    #: «nadie lo declaro». Una registracion calculada por una maquina es computo, no
    #: adquisicion, y el validador exige que lo diga cuando `operator` empieza por `auto:`.
    regulatory: Regulatory | None = Field(
        default=None,
        description=(
            "Regulatory layer of the transform itself, when it was produced by a model rather than "
            "fitted."
        ),
    )

    #: Prefijo con el que una maquina firma `operator`. Ver `provisional`.
    #: `ClassVar` para que pydantic no lo tome por un campo del manifiesto.
    AUTO: ClassVar[str] = "auto:"

    #: D-9 · el id RESERVADO del registro de mordida. Reservarlo es lo que evita que cada
    #: escritor lo llame distinto y que dos contenedores no se puedan comparar.
    OCLUSION: ClassVar[str] = "reg.mandible_to_maxilla"

    @property
    def automatico(self) -> bool:
        """Lo calculó un programa, o nadie dice quién lo hizo: callarlo no lo hace mejor."""
        return not self.operator or self.operator.startswith(self.AUTO)

    @property
    def provisional(self) -> bool:
        """Automatico y sin verificar por una persona.

        ⚠️ **Mira QUIEN lo calculo, no COMO.** Antes exigia `method == "auto_dl"`, y la
        consecuencia es que no cubria ni nuestro propio caso: la unica registracion que
        emitimos declara `method: "icp_surface"` con `operator: "auto:geometric-fusion-
        agent@0.2.0"` y `verified_by` vacio. Automatica, sin revisar, 0,666 mm de residuo
        — y no disparaba la regla que existe para ella.

        Una salvaguarda escrita contra el nombre de UN algoritmo deja de funcionar en
        cuanto alguien usa otro, que es siempre. Lo que decide si una alineacion es
        provisional es si la miro una persona; `method` describe la tecnica y es otro dato.
        """
        return self.automatico and not self.verified_by


class Visit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(description="Stable identifier of the visit within this container.")
    date: str = Field(
        description=(
            "Date of the encounter. Shifted when `deidentification.date_shift_days` is set."
        ),
    )
    label: str = Field(default="", description="Human-readable name for the encounter. Free text.")

    @field_validator("date")
    @classmethod
    def _dia(cls, v: str) -> str:
        """Un día, o solo su mes o su año: quien quita fechas para ceder el caso deja el año."""
        if not es_dia(v):
            raise ValueError("no es un día como 2027-01-02, ni un mes o un año")
        return v


class Subject(BaseModel):
    """El paciente, SIEMPRE por seudonimo. El nombre no entra en un `.uos`."""

    model_config = ConfigDict(extra="forbid")
    #: ⚠️ **HMAC con clave, NUNCA un hash simple del identificador clinico.** El espacio de
    #: identificadores de una clinica es pequeno, asi que un hash sin clave se invierte por
    #: diccionario y el seudonimo no seudonimiza nada. Ver `cbct_agent.pseudonymize`.
    pseudonym: str = Field(
        description=(
            "The subject's pseudonym. Always a pseudonym: a direct identifier MUST NOT appear here."
        ),
    )
    fhir_patient: str | None = Field(
        default=None,
        description=(
            "Reference to a FHIR `Patient` resource held elsewhere. A pointer, never the record."
        ),
    )
    consent: Consent | None = Field(
        default=None,
        description=(
            "What the subject consented to, and for which purposes."
        ),
    )


class FHIRResource(BaseModel):
    """A que recurso FHIR R4 corresponde un asset (§4.24), para el conector con el PMS.

    ⚠️ **`resource` es una referencia y `resource_type` un TIPO, y no son lo mismo.** Una
    referencia, como `ImagingStudy/is-9911`, es la de un recurso que existe en un servidor
    concreto. Nosotros no tenemos ese servidor: el caso no ha pasado por ningun PMS y no hay
    identificador que citar. Declarar uno inventado seria exactamente el fallo del ADR 003
    —plausible, silencioso y ya dentro del contrato—, porque un conector que lo leyera
    intentaria resolverlo.

    Asi que se declara lo que SI se sabe: el tipo de recurso al que corresponde cada asset.
    Es una afirmacion de tipo, verdadera hoy y sin servidor, y es lo que un conector
    necesita para saber que crear. `resource` queda para cuando el caso viva en un PMS de
    verdad y alguien pueda rellenarlo.
    """

    model_config = ConfigDict(extra="forbid")
    resource_type: str = Field(
        description=(
            "FHIR resource type this asset maps to, e.g. `Observation` or `ImagingSelection`."
        ),
    )
    resource: str | None = Field(
        default=None,
        description=(
            "Reference to the resource instance, when one exists outside the container."
        ),
    )
    note: str = Field(
        default="",
        description=(
            "Why this mapping was chosen. Free text, for the reader who disagrees with it."
        ),
    )


class Extension(BaseModel):
    """Una extension del formato, DECLARADA (§12).

    **Por que hace falta.** El mecanismo es el de glTF: un lector abre el fichero, ve que
    extensiones trae, y sabe si puede leerlo entero, en parte o nada. Sin el, lo que va en
    directorios propios —la capa clinica, los descriptores de gaussianas medidas— **un lector
    ajeno lo ignora sin enterarse de que lo ignora**. Eso convierte un formato abierto en
    uno que solo el emisor lee entero, que es justo lo que UOS existe para evitar.

    ⚠️ La distincion entre `used` y `required` es el corazon del mecanismo, no burocracia:
    `required` dice «sin entender esto NO abras el fichero». Una extension que solo anade
    informacion va en `used` y nunca en `required` — si estuviera, un visor conforme se
    negaria a abrir un caso que podria enseniar perfectamente.
    """

    model_config = ConfigDict(extra="forbid")
    name: str = Field(
        description=(
            "Prefixed extension name. The `uos_` prefix is reserved to this specification; "
            "anyone else uses a prefix of their own."
        ),
    )
    version: str = Field(description="Version of the extension, independent of the format version.")
    uri: str | None = Field(
        default=None,
        description=(
            "Path to the extension's payload inside the container, declared as an asset like any "
            "other."
        ),
    )
    schema_id: str | None = Field(
        default=None,
        description=(
            "Identifier of the schema its payload validates against."
        ),
    )
    description: str = Field(
        default="",
        description=(
            "One line on what the extension adds, so a reader that skips it can say what it "
            "skipped."
        ),
    )


class Provenance(BaseModel):
    """Chain de hashes entre versiones del caso (§11.1). `.uos` es append-only logico."""

    model_config = ConfigDict(extra="forbid")
    prev_manifest_sha256: str | None = Field(
        default=None,
        description=(
            "SHA-256 of the previous version's manifest. This is what makes the history a chain "
            "rather than a claim."
        ),
    )
    chain: str | None = Field(
        default=None,
        description=(
            "Path to the append-only chain file. Present without `prev_manifest_sha256` means a "
            "history exists that this manifest does not point into."
        ),
    )


class Manifest(BaseModel):
    """`manifest.json`. DEBE ser la primera entrada fisica del ZIP (§2.1)."""

    model_config = ConfigDict(extra="forbid")
    uos_version: str = Field(
        default=UOS_VERSION,
        description=(
            "Format version this container declares. A reader MUST check it before anything else."
        ),
    )
    case_id: str = Field(
        description=(
            "Stable case identifier, conventionally `urn:uuid:<v5>`. It MUST NOT encode patient "
            "identity."
        ),
    )
    created: Momento = Field(
        default_factory=lambda: datetime.now(UTC),
        description=(
            "When this manifest was written, RFC 3339 in UTC."
        ),
    )
    generator: dict[str, str] = Field(
        description=(
            "Who wrote this container: name and version of the writer."
        ),
    )
    phi_state: PHIState = Field(
        description=(
            "What identifiable content the container carries. It is a statement about the whole "
            "container, and a reader decides what it may do with it from here."
        ),
    )
    #: ⚠️ Obligatorio cuando `phi_state` no es `identified` (B-3): declarar un estado sin
    #: decir que medidas lo produjeron es una afirmacion que nadie puede comprobar.
    deidentification: Deidentification | None = Field(
        default=None,
        description=(
            "What de-identification was applied, to which assets, and with what tool. `null` means "
            "none was declared, which is not the same as none being needed."
        ),
    )
    #: Para que se emitio ESTE contenedor (B-4). Tiene que estar dentro de
    #: `subject.consent.scope`: no se puede emitir para algo que el paciente no consintio.
    purpose_of_use: PurposeOfUse | None = Field(
        default=None,
        description=(
            "What this container was assembled for. It bounds what a recipient may do with it, and "
            "is checked against the subject's consent."
        ),
    )
    subject: Subject = Field(description="The patient, always by pseudonym.")
    canonical_frame: Frame = Field(
        description=(
            "The frame every other frame must be reachable from. It is the geometric hub of the "
            "case."
        ),
    )
    frames: list[Frame] = Field(
        default_factory=list,
        description=(
            "Every coordinate frame named in the case, besides the canonical one."
        ),
    )
    visits: list[Visit] = Field(
        default_factory=list,
        description=(
            "The temporal axis: one entry per clinical encounter."
        ),
    )
    assets: list[Asset] = Field(
        default_factory=list,
        description=(
            "The data plane: every file the container carries or references. The manifest is "
            "exhaustive, so a reader never walks the ZIP to discover content."
        ),
    )
    registrations: list[Registration] = Field(
        default_factory=list,
        description=(
            "The relations: the transforms that place each frame with respect to another, each "
            "with its residual."
        ),
    )
    #: D-9 · como se registro la relacion entre arcadas. `None` es no declarado y el
    #: validador avisa: en un caso de dos arcadas es la registracion que mas importa.
    occlusion: OcclusionRecord | None = Field(
        default=None,
        description=(
            "How the two arches relate, for a case that has both. Silence is never 'there is "
            "none': a two-arch case MUST declare a registration or say why it cannot."
        ),
    )
    fhir_map: dict[str, FHIRResource] = Field(
        default_factory=dict,
        description=(
            "Which FHIR resource each asset maps to, so a clinical system can ingest the case "
            "without knowing this format."
        ),
    )
    # Extensiones del formato. Ver `Extension` — es propuesta nuestra, no v0.3.
    extensions: dict[str, Extension] = Field(
        default_factory=dict,
        description=(
            "Extensions this container declares, by name."
        ),
    )
    extensions_used: list[str] = Field(
        default_factory=list,
        description=(
            "Names of extensions present. A reader that does not implement one still opens the "
            "case and can say what it left unread."
        ),
    )
    # Vacio a proposito en todo lo que emitimos: nada de lo nuestro impide abrir el caso.
    extensions_required: list[str] = Field(
        default_factory=list,
        description=(
            "Names of extensions a reader MUST implement to open the case correctly. Listing one "
            "here refuses readers, so it is for cases that would be misread otherwise."
        ),
    )
    provenance: Provenance = Field(
        default_factory=lambda: Provenance(),
        description=(
            "The link to the previous version of this case, and to the chain that records every "
            "version."
        ),
    )

    def json_canonico(self) -> str:
        """JSON estable: mismas claves, mismo orden, misma salida.

        Hace falta para la cadena de hashes: si el mismo manifiesto se serializara distinto
        entre ejecuciones, `prev_manifest_sha256` cambiaria sin que cambiara nada.
        """
        return self.model_dump_json(indent=1, exclude_none=False)
