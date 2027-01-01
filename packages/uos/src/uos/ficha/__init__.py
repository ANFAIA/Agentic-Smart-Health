"""`clinical/record.json` — la ficha del caso: por qué viene, qué salud tiene, qué se pide.

**Por qué no va en `clinical/observations.json`.** Aquel fichero es la transcripción de los
informes, y un lector de hoy tiene que seguir abriéndolo igual. Este lo rellena una persona, y
viaja aparte, con su propia extensión `uos_record`, que nadie está obligado a leer.

Un solo tipo de entrada para todo (`core_schemas.RecordEntry`). Qué campos hay y qué valores
admite cada uno son filas de `campos.csv`; qué falta antes de enviar, filas de `reglas.csv`
(`uos.ficha.falta`). ⚠️ **El programa guarda y no calcula**: ni estadio, ni grado, ni riesgos.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from datetime import date
from itertools import count
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import UUID, uuid5

from core_schemas import (
    AuthorRole,
    Derivation,
    EntryStatus,
    Hallazgo,
    RecordEntry,
    RecordTarget,
    TwinSnapshot,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from uos.ficha.catalogo import (
    ATTRIBUTION,
    CATALOG,
    CODE_SHAPES,
    CODES,
    LEVELS,
    SYSTEMS,
    Campo,
    Codigo,
)
from uos.identificadores import ESQUEMA_RECORD
from uos.manifiesto import PurposeOfUse

RECORD = "clinical/record.json"

#: Los convenios que viajan en CADA fichero, letra por letra. ⚠️ El del margen de la encía es
#: el que más daño hace si se calla: hay encuestas que lo escriben con el signo contrario, y sin
#: convenio una encía retirada se lee como una encía crecida.
CONVENTIONS = {
    "gingival_margin": (
        "millimetres from the cement-enamel junction to the gum margin: positive when the gum "
        "has receded and the root shows, negative when the gum covers the junction"
    ),
    "overjet": "positive when the upper teeth are ahead of the lower ones, negative when behind",
    "overbite": "positive when the upper teeth cover the lower ones, negative for an open bite",
    "tooth": "ISO 3950 (FDI)",
}

_CODIGO = re.compile(r"([a-z0-9]+)(?:\|\d[\w.-]{0,19})?\|([^|\s]+)", re.ASCII)
FDI = re.compile(r"[1-4][1-8]|[5-8][1-5]")
_FECHA = re.compile(r"\d{4}(-\d{2}){0,2}", re.ASCII)
#: Una nota de una escala que no está en el catálogo: corta, sin espacios, y con cifras, en
#: números romanos o con tres mayúsculas como mucho. Un nombre no cabe.
_NOTA = re.compile(r"(?=.{1,10}$)(\S*[0-9]\S*|[IVX]+|[A-Z]{1,3})")
_ANOS = range(1900, 2101)
#: Cómo se nombra un fichero: por la `uri` de su asset, que es una huella si el original no viaja y
#: un sitio dentro del contenedor si viaja. Y con un número, una imagen que no está en el caso.
_HUELLA = re.compile(r"sha256:[0-9a-f]{64}")
_DENTRO = re.compile(r"(scene|volume|images|clinical|derived)/.+")
_NUMERO = re.compile(r"[1-9]\d*", re.ASCII)


class Notice(BaseModel):
    """Algo que falta, o que no se ha podido comprobar. Quien recibe el caso tiene que verlo."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["block", "warn"] = Field(
        description="`block`: the case should not have left without it. While one is here, the "
        "container is not `UOS-Distributable`.")
    fields: list[str] = Field(
        description="Fields any of which would have answered. Empty: only `note` says it.")
    state: Literal["blank", "unknown", "not_asked", "outdated", "unusual", "unchecked"] = Field(
        description="Why it is not enough. `unchecked`: nobody has filled in `fields`, and "
        "whether `values` are needed depends on it.")
    targets: list[RecordTarget] = Field(
        default_factory=list, description="Where it is missing. Empty: the whole case.")
    values: list[str] = Field(
        default_factory=list,
        description="Options of the field that are missing; for an attribute, the fields without "
        "it; for `unchecked`, the fields that depend on it.")
    note: str | None = Field(default=None, description="What to look at, when no field says it.")
    source: list[Annotated[str, Field(pattern=r"^https?://\S+$")]] = Field(
        description="URLs of the sources that ask for it.")


class VocabularyCode(BaseModel):
    """El código que le corresponde a un valor de los que hay en el fichero."""

    model_config = ConfigDict(extra="forbid")

    when: dict[str, bool | str | None] = Field(
        description="Fields and parts of `target` with the value that is coded; `null` is any.")
    scale: str | None = Field(
        default=None, description="Scale of the grade, when the code is for that one only.")
    system: str = Field(description="One of the keys of `systems`.")
    code: str = Field(description="Identifier in that system.")
    display: str = Field(description="Its official name, unchanged.")


class Vocabulary(BaseModel):
    """Los códigos de lo que hay en el fichero, para leerlo sin tener el catálogo."""

    model_config = ConfigDict(extra="forbid")

    mapping: str = Field(description="Who has reviewed the equivalences.")
    systems: dict[str, str] = Field(description="Code systems in use, by the name used here.")
    codes: list[VocabularyCode] = Field(description="One for each value that has a code.")
    attribution: list[str] = Field(description="What each licence asks to be written.")


class Record(BaseModel):
    """La ficha. La misma forma para rellenarla, para comprobarla y para viajar."""

    model_config = ConfigDict(extra="forbid")

    schema_id: Literal["uos-record/1.0"] = Field(alias="schema")
    # Para qué destino se comprobó. El que vale es el `purpose_of_use` del manifiesto; el
    # validador exige que no se contradigan.
    purpose: PurposeOfUse | None = None
    # Solo mientras se rellena: al escribir pasa a `subject.consent.scope`, que es su sitio.
    consent: list[PurposeOfUse] | None = None
    conventions: dict[str, str] = Field(default_factory=dict)
    vocabulary: Vocabulary | None = None
    notices: list[Notice] = Field(default_factory=list)
    entries: list[RecordEntry] = Field(default_factory=list)


def read_record(ruta: Path) -> Record:
    """Lee una ficha rellenada a mano. Eleva `ValueError` si algo no encaja con el catálogo.

    Las claves que empiezan por `_` son la ayuda de la plantilla. Una entrada sin estado ni
    valor es un hueco en blanco, o sea que no es una entrada; con valor, se da por `known`.
    """
    doc = json.loads(ruta.read_text(encoding="utf-8"))
    crudas = doc.get("entries", []) if isinstance(doc, dict) else None
    if not isinstance(crudas, list) or not all(isinstance(e, dict) for e in crudas):
        raise ValueError("no es una ficha: tiene que ser un objeto con una lista de `entries`")
    doc = {k: v for k, v in doc.items() if not k.startswith("_")}
    entradas = []
    for cruda in crudas:
        e = {k: v for k, v in cruda.items() if not k.startswith("_")}
        if e.get("status") is None and e.get("value") is not None:
            e["status"] = "known"
        if e.get("status") is not None:
            entradas.append(e)
    try:
        record = Record.model_validate({**doc, "entries": entradas})
    except ValidationError as e:
        raise ValueError(shape_errors(e, [x.get("field") for x in entradas])) from None
    if fallos := problems(record):
        raise ValueError("\n".join(fallos))
    return record


def shape_errors(e: ValidationError, fields: Sequence[object] = ()) -> str:
    """Qué no tiene la forma que debe, y dónde. Sin el valor: suele llevar el nombre del paciente.

    Con `fields`, cada entrada se dice por su campo y no por su número.
    """
    def sitio(loc: tuple[int | str, ...]) -> str:
        if fields and loc[0] == "entries" and len(loc) > 1:
            loc = (f"`{fields[int(loc[1])]}`", *loc[2:])
        return ".".join(map(str, loc))

    return "; ".join(": ".join(filter(None, (sitio(x["loc"]), x["msg"])))
                     for x in e.errors(include_url=False, include_input=False)[:5])


# ── Comprobar contra el catálogo ───────────────────────────────────────────────────────
def problems(record: Record, assets: Collection[str] | None = None) -> list[str]:
    """Lo que no encaja con el catálogo. Un dato que falta no es un problema: es un hueco.

    `assets` son las `uri` del manifiesto, si la ficha ya va dentro de un contenedor. Entonces se
    exige además lo que solo se pide a lo que viaja: identificador en cada entrada, los convenios,
    nada personal, y que los ficheros que nombra estén declarados.

    ⚠️ Cada fallo dice el campo y nunca el valor ni el nombre de un fichero: el mensaje puede
    acabar guardado, y ahí suele ir el nombre del paciente.
    """
    fallos: list[str] = []
    for e in record.entries:
        fallos += [f"`{e.field}`{_en(e.target)}: {f}" for f in _fallos(e, assets)]
    veces = _veces(record.entries)
    fallos += [f"`{campo}`{_en(sitio)}: está dos veces; si son dos cosas distintas, numéralas "
               "con `item`" for (campo, sitio), n in veces.items() if n > 1]
    fallos += _ninguno_y_alguno(record)
    ids = [e.id for e in record.entries if e.id]
    if len(set(ids)) != len(ids):
        fallos.append("hay dos entradas con el mismo `id`")
    # ⚠️ También en una ficha a mano: con otro convenio, los valores que trae dicen otra cosa.
    suyos, manda = record.conventions.items(), CONVENTIONS.items()
    if mal := {k for k, _ in (suyos - manda if assets is None else suyos ^ manda)}:
        cuales = sorted({k if k in CONVENTIONS else "una clave que no existe" for k in mal})
        fallos.append(f"`conventions` no es el de la norma, letra por letra, en "
                      f"{', '.join(cuales)}: con otro convenio los valores dicen otra cosa, así "
                      "que hay que pasarlos antes al de la norma")
    if assets is not None:
        if record.consent is not None:
            fallos.append("`consent` no viaja aquí: su sitio es `subject.consent` del manifiesto")
        if ajenos := {n for x in record.notices for n in x.fields} - CATALOG.keys():
            fallos.append(f"`notices` habla de {len(ajenos)} campo(s) que no están en el catálogo")
    return fallos


def _veces(entradas: Iterable[RecordEntry]) -> Counter[tuple[str, RecordTarget]]:
    """Cuántas respuestas hay a cada cosa. Una nota personal no es una respuesta."""
    return Counter((e.field, mismo_sitio(e.target)) for e in entradas if not e.personal)


def sextante(fdi: str) -> str:
    cuadrante = (int(fdi[0]) - 1) % 4 + 1
    if int(fdi[1]) <= 3:
        return "upper_front" if cuadrante <= 2 else "lower_front"
    return ("upper_right", "upper_left", "lower_left", "lower_right")[cuadrante - 1]


def sitio_entero(t: RecordTarget) -> dict[str, object]:
    """El sitio con todo lo que implica: la 16 es de arriba y de su sextante.

    Sin el número de `item`: ese no dice dónde, dice cuál.
    """
    d = t.model_dump(exclude_defaults=True, exclude={"item"})
    if t.tooth:
        d["sextant"] = sextante(t.tooth)
        if d.pop("supernumerary", False):
            d["tooth"] = f"{t.tooth}+"  # el diente de más no es su vecino
    if "sextant" in d:
        d["arch"] = str(d["sextant"]).split("_")[0]
    return d


def mismo_sitio(t: RecordTarget) -> RecordTarget:
    """El sitio dicho de una sola manera: lo que no lleva número es el número 1."""
    return t.model_copy(update={"item": None}) if t.item == 1 else t


def _ninguno_y_alguno(record: Record) -> Iterable[str]:
    """«No tiene alergias» y una alergia, a la vez.

    De lo que se repite, lo que va en texto es la cosa —una alergia, un medicamento—, y su
    `absent` es que no hay ninguna. Lo demás son detalles suyos: `medication_end` sin fecha es
    que ese lo sigue tomando.
    """
    def cosa(e: RecordEntry) -> tuple[str, RecordTarget]:
        return e.field, e.target.model_copy(update={"item": None})

    suyas = [e for e in record.entries if not e.personal]
    alguno = {cosa(e) for e in suyas if e.status is EntryStatus.KNOWN}
    for e in suyas:
        c = CATALOG.get(e.field)
        if c and c.repeat and c.type == "text" and e.status is EntryStatus.ABSENT and (
                cosa(e) in alguno):
            yield f"`{e.field}`{_en(e.target)}: dice que no hay, y a la vez pone alguno"


def _en(t: RecordTarget) -> str:
    """El sitio, para un mensaje. El nombre que le puso la clínica a una imagen no se repite."""
    partes = t.model_dump(exclude_defaults=True)
    if t.image and not (_HUELLA.fullmatch(t.image) or _NUMERO.fullmatch(t.image)):
        partes["image"] = "…"
    return " (" + ", ".join(f"{k} {v}" for k, v in partes.items()) + ")" if partes else ""


def _fallos(e: RecordEntry, assets: Collection[str] | None) -> Iterable[str]:
    c = CATALOG.get(e.field)
    if c is None:
        yield "no está en el catálogo"
        return
    if c.type == "attribute":
        yield "no es un campo, es un atributo que llevan todas las entradas"
        return
    if c.type == "manifest":
        yield f"su sitio es el manifiesto ({c.en})"
        return
    if e.author is AuthorRole.MODEL:
        yield "lo propuso un modelo, y lo que propone un modelo va en `derived/`"
    if fallo := _mal_sitio(c, e):
        yield fallo
    if e.status is EntryStatus.ABSENT and not c.none:
        yield "«no lo tiene» no es una respuesta para este campo"
    if e.observed and e.observed.year not in _ANOS:
        yield "el año de `observed` no puede ser"
    con_valor = e.status is EntryStatus.KNOWN
    if con_valor:  # sin valor, la unidad y la escala que dejó la plantilla no dicen nada
        yield from filter(None, (_mal_valor(c, e.value) or _mala_escala(c, e), _mala_unidad(c, e)))
        if e.reviewed is not None and not (c.type == "text" or c.open_scale):
            yield "`reviewed` es solo para lo que se escribe a mano"
    if assets is not None:
        if e.id is None:
            yield "no lleva `id`"
        if e.personal:
            yield "es una anotación personal, y lo personal no viaja"
        if free_text(e) and e.reviewed is None:
            yield "no dice si alguien ha revisado el texto (`reviewed`)"
        if _ajeno(e, assets):
            yield "nombra un fichero que no es del caso, o no lo nombra por la `uri` de su asset"


def free_text(e: RecordEntry) -> bool:
    """Si lleva algo escrito a mano, que puede nombrar a alguien: un texto, o una nota en una
    escala que no está en el catálogo."""
    c = CATALOG[e.field]
    return e.status is EntryStatus.KNOWN and (
        c.type == "text" or (c.type == "grade" and e.scale not in c.scales))


def identifying(record: Record) -> list[str]:
    """Los campos con valor que llevan hasta el paciente: el número de serie de un implante."""
    return sorted({e.field for e in record.entries if e.status is EntryStatus.KNOWN
                   and not e.personal and e.field in CATALOG and CATALOG[e.field].identifies})


def _fichero(e: RecordEntry) -> str | None:
    """El fichero que es la respuesta: el dibujo del diseño, la foto de la lesión."""
    campo = CATALOG.get(e.field)
    return e.value if campo and campo.type == "file" and isinstance(e.value, str) else None


def _ajeno(e: RecordEntry, caso: Collection[str]) -> bool:
    """Si nombra un fichero que no está entre los del `caso`.

    Un número solo vale para una imagen que se describe y no está. Y la huella de un documento que
    aquí no se declara no nombra a nadie: el validador la señala, y no la rechaza.
    """
    respuesta, imagen, de = _fichero(e), e.target.image, e.source_ref
    return ((respuesta is not None and respuesta not in caso)
            or (imagen is not None and imagen not in caso and not _NUMERO.fullmatch(imagen))
            or (de is not None and de not in caso and not _HUELLA.fullmatch(de)))


def _mal_sitio(c: Campo, e: RecordEntry) -> str | None:
    """Un valor va en su nivel. Sin valor puede hablar de algo más ancho: «no se sondó» es del
    caso, y «no se revisó la encía de arriba», de tres sextantes."""
    claves = set(e.target.model_dump(exclude_defaults=True)) - {"supernumerary"}
    if "item" in claves and not c.repeat:
        return "no se repite, así que no lleva `item`"
    claves -= {"item"}
    niveles = [set(LEVELS[n]) for n in c.levels]
    if claves in niveles:
        return None
    if e.status is not EntryStatus.KNOWN and any(claves <= x for n in niveles for x in _ancho(n)):
        return None
    return f"su `target` es: {places(c)}"


def _ancho(nivel: set[str]) -> Iterable[set[str]]:
    """Las partes que nombran ese nivel o algo que lo contiene: la pieza, su sextante, su arcada."""
    yield nivel
    if "tooth" in nivel:
        yield (nivel & {"order"}) | {"sextant"}
    if nivel & {"tooth", "sextant"}:
        yield (nivel & {"order"}) | {"arch"}


def places(c: Campo) -> str:
    """Las partes del `target` que admite un campo: `tooth+surface, o tooth`."""
    return ", o ".join("+".join(LEVELS[n]) or "vacío (todo el caso)" for n in c.levels)


def _se_ve(v: Any) -> bool:
    """Si es un texto con algo escrito. Un espacio, también el de ancho cero, no es un dato."""
    return isinstance(v, str) and any(x.isprintable() and not x.isspace() for x in v)


def _mal_valor(c: Campo, v: Any) -> str | None:
    """Por qué `v` no vale para el campo, o `None`."""
    texto = _se_ve(v)
    lista = isinstance(v, list) and bool(v) and len(set(v)) == len(v)
    numero = (isinstance(v, int | float) and not isinstance(v, bool)
              and (c.min is None or c.min <= v) and (c.max is None or v <= c.max))
    vale = {
        "text": texto and len(v.strip()) <= 2000,
        "file": texto and v != "cbct" and not _NUMERO.fullmatch(v),
        "code": texto and v in c.options,
        "codes": lista and set(v) <= set(c.options),
        "teeth": lista and all(FDI.fullmatch(x) for x in v),
        "coding": texto and _es_codigo(v),
        "date": texto and _es_fecha(v),
        "day": texto and len(v) == 10 and _es_fecha(v),
        "flag": v is True,
        "grade": texto,
        "number": numero,
        "integer": numero and isinstance(v, int),
    }[c.type]
    return None if vale else f"no vale; se espera {expects(c)}"


def expects(c: Campo) -> str:
    """Qué forma tiene el valor de un campo, para pedirlo o para decir que no la tiene."""
    rango = f" entre {c.min:g} y {c.max:g}" if c.min is not None and c.max is not None else ""
    return {
        "text": "un texto de hasta 2000 letras",
        "file": "el nombre de un fichero del caso",
        "code": "uno de: " + ", ".join(c.options),
        "codes": "una lista con: " + ", ".join(c.options),
        "teeth": 'una lista de piezas: ["16"]',
        "coding": "`sistema|código` o `sistema|versión|código`, con la forma de los de "
                  + ", ".join(sorted(CODE_SHAPES)),
        "date": "una fecha: 2026, 2026-05 o 2026-05-31",
        "day": "una fecha completa: 2026-05-31",
        "flag": "`true`" + ("; si no lo tiene, el estado `absent`" if c.none else ""),
        "grade": "la nota entre comillas, con su `scale`",
        "number": "un número" + rango,
        "integer": "un número entero, sin decimales," + rango,
    }[c.type]


def _es_codigo(v: str) -> bool:
    m = _CODIGO.fullmatch(v)
    if m is None or m[1] not in CODE_SHAPES:
        return False
    return bool(re.fullmatch(CODE_SHAPES[m[1]], m[2], re.ASCII)) and (
        m[1] != "snomed" or cuadra_snomed(m[2]))


def cuadra_snomed(codigo: str) -> bool:
    """Si el último dígito, que es de control (Verhoeff), cuadra: caza una cifra mal copiada."""
    filas = [list(range(10)), [1, 5, 7, 6, 2, 8, 3, 0, 9, 4]]
    for _ in range(6):
        filas.append([filas[-1][x] for x in filas[1]])
    c = 0
    for i, digito in enumerate(reversed(codigo)):
        p = filas[i % 8][int(digito)]
        # El producto del grupo de simetrías del pentágono: giros, de 0 a 4, y vueltas, de 5 a 9.
        c = (c + p) % 5 + 5 * (p >= 5) if c < 5 else (c - p) % 5 + 5 * (p < 5)
    return c == 0


def _es_fecha(v: str) -> bool:
    try:
        return bool(_FECHA.fullmatch(v)) and (
            date.fromisoformat(v + "-01-01"[len(v) - 4:]).year in _ANOS)
    except ValueError:
        return False


def _mala_unidad(c: Campo, e: RecordEntry) -> str | None:
    if e.unit == (c.unit or None):
        return None
    return f"la unidad es `{c.unit}` y hay que escribirla" if c.unit else "no lleva unidad"


def _mala_escala(c: Campo, e: RecordEntry) -> str | None:
    """⚠️ Un «grado 2» de movilidad es hasta 1 mm en una escala y más de 1 mm en otra."""
    if c.type != "grade":
        return "no lleva escala" if e.scale else None
    if not _se_ve(e.scale):
        return "una nota sin su escala no se acepta (`scale`)"
    if e.scale in c.scales:
        valores = c.scales[e.scale]
        return None if e.value in valores else (
            f"no es de la escala {e.scale}: {' '.join(valores)}")
    if not c.open_scale:
        return f"la escala tiene que ser: {', '.join(c.scales)}"
    return None if _NOTA.fullmatch(str(e.value)) else (
        "la nota va sola: `2`, `II` o `ND3`. Lo demás, en un campo de texto")


# ── Rellenar con lo que el caso ya sabe ────────────────────────────────────────────────
_DE_LA_LISTA: dict[str, dict[str, Any]] = {
    "present": {"status": "known", "value": "present"},
    "absent": {"status": "known", "value": "missing"},
    "implant": {"status": "known", "value": "implant"},
    "not_examined": {"status": "not_asked"},
}


def _sin_diente(
    sitio: RecordTarget, suyas: Iterable[RecordEntry], propuestas: list[tuple[RecordEntry, bool]],
) -> list[tuple[RecordEntry, bool]]:
    """Quién dice que ahí no hay diente, y si `uos.contradicciones` lo verá. Si la persona ha dicho
    cómo está la pieza, vale lo suyo."""
    def estado(e: RecordEntry) -> bool:
        return (e.field, e.target, e.status) == ("tooth_status", sitio, EntryStatus.KNOWN)

    persona = [(e, True) for e in suyas if estado(e)]
    return [(e, c) for e, c in persona or propuestas
            if estado(e) and e.value in ("missing", "implant")]


def prefill(
    record: Record, snapshot: TwinSnapshot, denticion: Mapping[str, Any] | None,
    cbct: Iterable[str], lista_dentro: bool = True,
) -> tuple[Record, list[str], list[str]]:
    """La ficha con lo que ya consta, solo donde ella calla, y dónde no coinciden.

    Lo último va en dos listas. En la segunda está si la pieza está o no, que lo compara
    `uos.contradicciones` en el contenedor escrito y sabe cuándo no chocan: solo hace falta si esa
    comparación falla. Lo que ella no puede ver va en la primera: una lista de piezas que no viaja
    (`lista_dentro`), y lo que la persona dejó sin contestar.

    `cbct` son las `uri` de los volúmenes. De un JPG no se dice nada: puede ser una foto o una
    radiografía. De los informes salen las piezas ausentes y las caries que transcribió un
    patrón; lo que propuso un modelo se queda en `derived/`. Una caries no se apunta donde consta
    que no hay diente: el informe que la vio puede ser de antes de perderlo. Todo va con `author:
    software` y sin fecha: la del informe viaja con su dato, en `observations.json`. Lo personal
    se cae aquí: no viaja, así que no contesta por nada.
    """
    propuestas: list[tuple[RecordEntry, bool]] = []

    def propone(campo: str, sitio: RecordTarget, ref: str | None, comparan: bool = False,
                **dato: Any) -> None:
        propuestas.append((RecordEntry(
            field=campo, target=sitio, source_ref=ref, author=AuthorRole.SOFTWARE, **dato),
            comparan))

    for uri in cbct:
        propone("image_kind", RecordTarget(image=uri), None, status="known", value="cbct")
    refs = (denticion or {}).get("source_refs") or []
    unico = refs[0] if len(refs) == 1 else None  # de varios, no consta de cuál salió cada pieza
    for fdi, estado in ((denticion or {}).get("states") or {}).items():
        propone("tooth_status", RecordTarget(tooth=fdi), unico, lista_dentro,
                **_DE_LA_LISTA[estado])
    for obs in snapshot.regional:
        fuente = obs.provenance.source_file
        if obs.provenance.derivation is not Derivation.DETERMINISTIC:
            continue
        ref = fuente if fuente.startswith("sha256:") else None
        sitio = RecordTarget(tooth=obs.region_id)
        if Hallazgo.AUSENTE in obs.attributes.hallazgos:
            propone("tooth_status", sitio, ref, True, status="known", value="missing")
        if Hallazgo.CARIES in obs.attributes.hallazgos:
            propone("caries", sitio, ref, status="known", value=True)

    suyas = [e for e in record.entries if not e.personal]
    puestas = {(e.field, e.target): e for e in suyas}
    avisos: list[str] = []
    comparados: list[str] = []
    for nueva, comparan in propuestas:
        if nueva.field == "caries" and (faltan := _sin_diente(nueva.target, suyas, propuestas)):
            (comparados if any(c for _, c in faltan) else avisos).append(
                f"ficha, `caries`{_en(nueva.target)}: un informe la trae y no se apunta, porque la "
                f"pieza consta como {faltan[0][0].value!r}")
            continue
        # «Sin caries» dicho de toda la boca también habla de la 16.
        entero = sitio_entero(nueva.target).items()
        niega = next((e for e in suyas if (e.field, e.status) == (
            nueva.field, EntryStatus.ABSENT) and sitio_entero(e.target).items() <= entero), None)
        vieja = niega or puestas.setdefault((nueva.field, nueva.target), nueva)
        if nueva.status is not EntryStatus.NOT_ASKED and (
                vieja.status, vieja.value) != (nueva.status, nueva.value):
            (comparados if comparan and vieja.status is EntryStatus.KNOWN else avisos).append(
                f"ficha, `{nueva.field}`{_en(nueva.target)}: viaja "
                f"{vieja.value or vieja.status.value!r}, y el caso trae también "
                f"{nueva.value or nueva.status.value!r}")
    return record.model_copy(update={"entries": list(puestas.values())}), avisos, comparados


# ── Escribir ───────────────────────────────────────────────────────────────────────────
def unknown_files(record: Record, names: Iterable[str]) -> list[str]:
    """Los campos que nombran un fichero que no está entre los del caso (`names`).

    ⚠️ Dice el campo y no el nombre: se lo puso la clínica y suele llevar el del paciente. Las
    `uri` se comprueban al escribir, que es cuando se conocen las del caso.
    """
    citados = {r for e in record.entries for r in (_fichero(e), e.target.image, e.source_ref) if r}
    caso = {"cbct", *names, *(r for r in citados if _HUELLA.fullmatch(r) or _DENTRO.fullmatch(r))}
    return [f"`{e.field}`{_en(e.target)}" for e in record.entries if _ajeno(e, caso)]


def name_files(record: Record, names: Mapping[str, str]) -> Record:
    """Cambia los nombres de fichero por la `uri` de su asset. `names` es `{nombre: uri}`.

    ⚠️ El nombre de un fichero de la clínica lleva a menudo el del paciente, así que ninguno
    viaja: el que no se reconoce se queda como está, y `problems` lo rechaza sin decirlo.
    `cbct` se puede nombrar siempre. Si el volumen no está en el contenedor, la imagen se describe
    con un número que no tenga otra, y de lo que salió de él no se dice de dónde.
    """
    usados = {e.target.image for e in record.entries}
    numero = next(str(n) for n in count(1) if str(n) not in usados)

    def uri(ref: str | None, sin_cbct: str | None) -> str | None:
        return names.get(ref, sin_cbct if ref == "cbct" else ref) if ref else None

    entradas = [
        e.model_copy(update={
            "target": e.target.model_copy(update={"image": uri(e.target.image, numero)}),
            "source_ref": uri(e.source_ref, None),
            "value": names.get(f, f) if (f := _fichero(e)) else e.value,
        }) for e in record.entries
    ]
    veces = _veces(entradas)
    if dobles := sorted({f"`{e.field}`" for e in entradas
                         if veces[e.field, mismo_sitio(e.target)] > 1}):
        raise ValueError("dos ficheros del caso tienen el mismo contenido, y la ficha contesta "
                         f"por los dos en {', '.join(dobles)}: deja solo lo de uno")
    return record.model_copy(update={"entries": entradas})


def ready(record: Record, case_id: str) -> Record:
    """La ficha como va a viajar: con los convenios, sin lo personal, y cada entrada con su `id` y
    con la marca del texto.

    El `id` que falte sale del caso, el campo y el sitio, así que la siguiente versión del
    caso le da el mismo.
    """
    caso = UUID(case_id)
    entradas = []
    for e in record.entries:
        if e.personal:
            continue
        con_valor = e.status is EntryStatus.KNOWN
        sitio = mismo_sitio(e.target).model_dump_json(exclude_defaults=True)
        entradas.append(e.model_copy(update={
            "id": e.id or uuid5(caso, f"{e.field} {sitio}"),
            "unit": e.unit if con_valor else None,
            "scale": e.scale if con_valor else None,
            "reviewed": bool(e.reviewed) if free_text(e) else None,
        }))
    return record.model_copy(update={
        "entries": entradas, "consent": None, "conventions": CONVENTIONS})


def to_json(record: Record, notices: list[Notice]) -> str:
    """El contenido de `clinical/record.json`. Lo que no se declara no se escribe."""
    return json.dumps({
        "schema": ESQUEMA_RECORD,
        **({"purpose": record.purpose.value} if record.purpose else {}),
        "conventions": record.conventions,
        "vocabulary": _vocabulario(record.entries),
        "notices": [n.model_dump(mode="json", exclude_defaults=True) for n in notices],
        "entries": [e.model_dump(mode="json", exclude_defaults=True) for e in record.entries],
    }, indent=1, ensure_ascii=False)


def dice(e: RecordEntry, valor: str | None) -> bool:
    """Si la entrada dice `valor`: uno concreto, `absent`, o `None`, cualquiera conocido."""
    if valor == EntryStatus.ABSENT:
        return e.status is EntryStatus.ABSENT
    if e.status is not EntryStatus.KNOWN:
        return False
    valores = e.value if isinstance(e.value, list) else [e.value]
    return valor is None or valor in valores or (valor == "true" and e.value is True)


def _vocabulario(entradas: list[RecordEntry]) -> dict[str, Any]:
    """Los códigos de lo que hay en ESTE fichero, para leerlo sin tener el catálogo.

    ⚠️ Van como propuestos: nadie de terminología ha revisado la equivalencia. Y ante la duda no
    va ninguno: un código equivocado no se distingue de uno bueno.
    """
    por_sitio: dict[RecordTarget, dict[str, RecordEntry]] = defaultdict(dict)
    for e in entradas:
        por_sitio[mismo_sitio(e.target)][e.field] = e

    def vale(c: Codigo, sitio: RecordTarget, datos: dict[str, RecordEntry]) -> bool:
        for clave, valor in c.when.items():
            if clave in RecordTarget.model_fields:
                parte = getattr(sitio, clave)
                if parte is None or valor not in (None, parte):
                    return False
            elif clave not in datos or not dice(datos[clave], valor) or (
                    c.scale and datos[clave].scale != c.scale):
                return False
        return True

    codigos = [c for c in CODES if any(vale(c, s, d) for s, d in por_sitio.items())]
    escritos = {str(e.value).partition("|")[0] for e in entradas
                if CATALOG[e.field].type == "coding" and e.value}
    sistemas = {c.system for c in codigos} | escritos
    return {
        "mapping": "proposed: no terminologist has reviewed these equivalences",
        "systems": {k: v for k, v in SYSTEMS.items() if k in sistemas},
        "codes": [
            {"when": {k: True if v == "true" else v for k, v in c.when.items()},
             **({"scale": c.scale} if c.scale else {}),
             "system": c.system, "code": c.code, "display": c.display}
            for c in codigos
        ],
        "attribution": [v for k, v in ATTRIBUTION.items() if k in sistemas],
    }
