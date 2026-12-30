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
from collections import defaultdict
from collections.abc import Iterable, Mapping
from datetime import date
from itertools import count
from pathlib import Path
from typing import Any, Literal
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
from pydantic import BaseModel, ConfigDict, Field

from uos.ficha.catalogo import ATTRIBUTION, CATALOG, CODES, LEVELS, SYSTEMS, Campo, Codigo
from uos.identificadores import ESQUEMA_RECORD
from uos.manifiesto import PurposeOfUse

RECORD = "clinical/record.json"

#: Los convenios que viajan en CADA fichero. ⚠️ El del margen de la encía es el que más daño
#: hace si se calla: el mismo código LOINC se usa con el signo contrario en dos sitios, y sin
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

_CODIGO = re.compile(r"([a-z0-9]+)(\|[^|\s]+)?\|[^|\s]+")
FDI = re.compile(r"[1-4][1-8]|[5-8][1-5]")
_FECHA = re.compile(r"\d{4}(-\d{2}){0,2}")
#: Cómo se nombra dentro del contenedor un fichero del caso: por su contenido. O con un
#: número, si es una imagen que se describe y no está en el caso.
_FICHERO = re.compile(r"sha256:[0-9a-f]{64}|[1-9]\d*")


class Notice(BaseModel):
    """Algo que falta y que no impedía enviar el caso. Quien lo recibe tiene que verlo."""

    model_config = ConfigDict(extra="forbid")

    fields: list[str] = Field(description="Fields any of which would have answered.")
    state: Literal["blank", "unknown", "not_asked", "outdated", "unusual"]
    targets: list[RecordTarget] = Field(
        default_factory=list, description="Where it is missing. Empty: the whole case.")
    values: list[str] = Field(default_factory=list, description="Values that are missing.")
    note: str | None = None
    source: list[str] = Field(description="URLs of the sources that ask for it.")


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
    vocabulary: dict[str, Any] = Field(default_factory=dict)
    notices: list[Notice] = Field(default_factory=list)
    entries: list[RecordEntry] = Field(default_factory=list)


def read_record(ruta: Path) -> Record:
    """Lee una ficha rellenada a mano. Eleva `ValueError` si algo no encaja con el catálogo.

    Las claves que empiezan por `_` son la ayuda de la plantilla. Una entrada sin estado ni
    valor es un hueco en blanco, o sea que no es una entrada; con valor, se da por `known`.
    """
    doc = {k: v for k, v in json.loads(ruta.read_text(encoding="utf-8")).items() if k[0] != "_"}
    entradas = []
    for cruda in doc.get("entries", []):
        e = {k: v for k, v in cruda.items() if k[0] != "_"}
        if e.get("status") is None and e.get("value") is not None:
            e["status"] = "known"
        if e.get("status") is not None:
            entradas.append(e)
    record = Record.model_validate({**doc, "entries": entradas})
    if fallos := problems(record):
        raise ValueError("\n".join(fallos))
    return record


# ── Comprobar contra el catálogo ───────────────────────────────────────────────────────
def problems(record: Record, *, container: bool = False) -> list[str]:
    """Lo que no encaja con el catálogo. Un dato que falta no es un problema: es un hueco.

    `container=True` añade lo que solo se exige a lo que ya viaja: identificador en cada
    entrada, ficheros nombrados por su contenido y nada marcado como personal.
    """
    fallos: list[str] = []
    vistos: set[tuple[str, RecordTarget]] = set()
    for e in record.entries:
        fallos += [f"`{e.field}`{_en(e.target)}: {f}" for f in _fallos(e, container)]
        if (e.field, e.target) in vistos:
            fallos.append(f"`{e.field}`{_en(e.target)}: está dos veces; si son dos cosas "
                          "distintas, numéralas con `item`")
        vistos.add((e.field, e.target))
    if container:
        ids = [e.id for e in record.entries]
        if len(set(ids)) != len(ids):
            fallos.append("hay dos entradas con el mismo `id`, o alguna sin él")
        if record.consent is not None:
            fallos.append("`consent` no viaja aquí: su sitio es `subject.consent` del manifiesto")
        if faltan := CONVENTIONS.keys() - record.conventions.keys():
            fallos.append(f"faltan los convenios de {sorted(faltan)}: sin ellos el signo de un "
                          "número se puede leer al revés")
    return fallos


def _en(t: RecordTarget) -> str:
    partes = t.model_dump(exclude_defaults=True)
    return " (" + ", ".join(f"{k} {v}" for k, v in partes.items()) + ")" if partes else ""


def _fallos(e: RecordEntry, container: bool) -> Iterable[str]:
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
    con_valor = e.status is EntryStatus.KNOWN
    if con_valor:  # sin valor, la unidad y la escala que dejó la plantilla no dicen nada
        yield from filter(None, (_mal_valor(c, e.value), _mala_unidad(c, e), _mala_escala(c, e)))
        if e.reviewed is not None and c.type != "text":
            yield "`reviewed` es solo para texto libre"
    if container:
        if e.id is None:
            yield "no lleva `id`"
        if e.personal:
            yield "es una anotación personal, y lo personal no viaja"
        if con_valor and c.type == "text" and e.reviewed is None:
            yield "no dice si alguien ha revisado el texto (`reviewed`)"
        for ref in (*named_files(e), *filter(None, [e.source_ref])):
            if not _FICHERO.fullmatch(ref):
                yield f"nombra un fichero por {ref!r} y no por su contenido (`sha256:…`)"


def named_files(e: RecordEntry) -> list[str]:
    """Los ficheros del caso de los que habla. El documento del que sale va en `source_ref`."""
    campo = CATALOG.get(e.field)
    valor = e.value if campo and campo.type == "file" else None
    return [str(ref) for ref in (e.target.image, valor) if ref is not None]


def _mal_sitio(c: Campo, e: RecordEntry) -> str | None:
    """Un valor va en su nivel. Sin valor puede ir más arriba: «no se sondó» es del caso."""
    claves = set(e.target.model_dump(exclude_defaults=True)) - {"supernumerary"}
    if "item" in claves and not c.repeat:
        return "no se repite, así que no lleva `item`"
    claves -= {"item"}
    niveles = [set(LEVELS[n]) for n in c.levels]
    if claves in niveles:
        return None
    if e.status is not EntryStatus.KNOWN:
        if any(claves <= n for n in niveles):
            return None
        if claves in ({"arch"}, {"sextant"}) and any("tooth" in n for n in niveles):
            return None
    return f"su `target` es: {places(c)}"


def places(c: Campo) -> str:
    """Las partes del `target` que admite un campo: `tooth+surface, o tooth`."""
    return ", o ".join("+".join(LEVELS[n]) or "vacío (todo el caso)" for n in c.levels)


def _mal_valor(c: Campo, v: Any) -> str | None:
    """Por qué `v` no vale para el campo, o `None`."""
    texto = isinstance(v, str)
    lista = isinstance(v, list) and bool(v) and len(set(v)) == len(v)
    vale = {
        "text": texto and 0 < len(v.strip()) <= 2000,
        "file": texto and bool(v),
        "code": texto and v in c.options,
        "codes": lista and set(v) <= set(c.options),
        "teeth": lista and all(FDI.fullmatch(x) for x in v),
        "coding": texto and _es_codigo(v),
        "date": texto and _es_fecha(v),
        "flag": v is True,
        "grade": texto and bool(v),
        "number": (isinstance(v, int | float) and not isinstance(v, bool)
                   and (c.min is None or c.min <= v) and (c.max is None or v <= c.max)),
    }[c.type]
    return None if vale else f"{v!r} no vale; se espera {expects(c)}"


def expects(c: Campo) -> str:
    """Qué forma tiene el valor de un campo, para pedirlo o para decir que no la tiene."""
    return {
        "text": "un texto de hasta 2000 letras",
        "file": "el nombre de un fichero del caso",
        "code": "uno de: " + ", ".join(c.options),
        "codes": "una lista con: " + ", ".join(c.options),
        "teeth": 'una lista de piezas: ["16"]',
        "coding": "`sistema|código`, con sistema " + ", ".join(sorted(SYSTEMS)),
        "date": "una fecha: 2026, 2026-05 o 2026-05-31",
        "flag": "`true`" + ("; si no lo tiene, el estado `absent`" if c.none else ""),
        "grade": "la nota entre comillas, con su `scale`",
        "number": "un número" + (f" entre {c.min:g} y {c.max:g}"
                                 if c.min is not None and c.max is not None else ""),
    }[c.type]


def _es_codigo(v: str) -> bool:
    m = _CODIGO.fullmatch(v)
    return m is not None and m.group(1) in SYSTEMS


def _es_fecha(v: str) -> bool:
    if not _FECHA.fullmatch(v):
        return False
    try:
        date.fromisoformat(v + "-01-01"[len(v) - 4:])
    except ValueError:
        return False
    return True


def _mala_unidad(c: Campo, e: RecordEntry) -> str | None:
    if e.unit == (c.unit or None):
        return None
    return f"la unidad es `{c.unit}` y hay que escribirla" if c.unit else "no lleva unidad"


def _mala_escala(c: Campo, e: RecordEntry) -> str | None:
    """⚠️ Un «grado 2» de movilidad es hasta 1 mm en una escala y más de 1 mm en otra."""
    if c.type != "grade":
        return "no lleva escala" if e.scale else None
    if not e.scale:
        return "una nota sin su escala no se acepta (`scale`)"
    if e.scale not in c.scales:
        return None if c.open_scale else f"la escala tiene que ser: {', '.join(c.scales)}"
    valores = c.scales[e.scale]
    if valores and e.value not in valores:
        return f"{e.value!r} no es de la escala {e.scale}: {' '.join(valores)}"
    return None


# ── Rellenar con lo que el caso ya sabe ────────────────────────────────────────────────
_DE_LA_LISTA: dict[str, dict[str, Any]] = {
    "present": {"status": "known", "value": "present"},
    "absent": {"status": "known", "value": "missing"},
    "implant": {"status": "known", "value": "implant"},
    "not_examined": {"status": "not_asked"},
}


def prefill(
    record: Record, snapshot: TwinSnapshot, denticion: Mapping[str, Any] | None,
    images: Mapping[str, str],
) -> tuple[Record, list[str]]:
    """La ficha con lo que ya consta, solo donde ella calla, y dónde no coinciden.

    `images` es `{uri: tipo}`. De los informes salen las piezas ausentes y las caries que
    transcribió un patrón; lo que propuso un modelo se queda en `derived/`. Todo va con
    `author: software` y sin fecha: nadie ha leído la del documento, y la del caso es la de
    esta ejecución.
    """
    propuestas: list[RecordEntry] = []

    def propone(campo: str, sitio: RecordTarget, ref: str | None, **dato: Any) -> None:
        propuestas.append(RecordEntry(
            field=campo, target=sitio, source_ref=ref, author=AuthorRole.SOFTWARE, **dato))

    for uri, tipo in images.items():
        propone("image_kind", RecordTarget(image=uri), None, status="known", value=tipo)
    refs = (denticion or {}).get("source_refs") or []
    unico = refs[0] if len(refs) == 1 else None  # de varios, no consta de cuál salió cada pieza
    for fdi, estado in ((denticion or {}).get("states") or {}).items():
        propone("tooth_status", RecordTarget(tooth=fdi), unico, **_DE_LA_LISTA[estado])
    for obs in snapshot.regional:
        fuente = obs.provenance.source_file
        if obs.provenance.derivation is not Derivation.DETERMINISTIC:
            continue
        ref = fuente if fuente.startswith("sha256:") else None
        sitio = RecordTarget(tooth=obs.region_id)
        if Hallazgo.AUSENTE in obs.attributes.hallazgos:
            propone("tooth_status", sitio, ref, status="known", value="missing")
        if Hallazgo.CARIES in obs.attributes.hallazgos:
            propone("caries", sitio, ref, status="known", value=True)

    puestas = {(e.field, e.target): e for e in record.entries}
    avisos = []
    for nueva in propuestas:
        vieja = puestas.setdefault((nueva.field, nueva.target), nueva)
        # Si la pieza está o no lo compara `uos.contradicciones`, que sabe cuándo no chocan.
        if nueva.field != "tooth_status" and (
                vieja.status, vieja.value) != (nueva.status, nueva.value):
            avisos.append(
                f"ficha, `{nueva.field}`{_en(nueva.target)}: viaja "
                f"{vieja.value or vieja.status.value!r}, y el caso trae también "
                f"{nueva.value or nueva.status.value!r}")
    return record.model_copy(update={"entries": list(puestas.values())}), avisos


# ── Escribir ───────────────────────────────────────────────────────────────────────────
def unknown_files(record: Record, names: Iterable[str]) -> list[str]:
    """Los ficheros que la ficha nombra y no están entre los del caso (`names`)."""
    citados = {r for e in record.entries for r in (*named_files(e), e.source_ref) if r}
    return sorted({r for r in citados if not _FICHERO.fullmatch(r)} - {"cbct", *names})


def name_files(record: Record, names: Mapping[str, str]) -> Record:
    """Cambia los nombres de fichero por su contenido. `names` es `{nombre: uri}`.

    ⚠️ El nombre de un fichero de la clínica lleva a menudo el del paciente, así que ninguno
    viaja. Uno que no se reconoce para la escritura en vez de colarse. `cbct` se puede nombrar
    siempre: si el volumen no está en el contenedor, es una imagen que se describe y no viaja.
    """
    if faltan := unknown_files(record, names):
        raise ValueError(f"la ficha nombra ficheros que no son de este caso: {faltan}")
    usados = {e.target.image for e in record.entries}
    uris = {"cbct": next(str(n) for n in count(1) if str(n) not in usados), **names}

    def uri(ref: Any) -> Any:
        return uris.get(ref, ref) if isinstance(ref, str) else ref

    return record.model_copy(update={"entries": [
        e.model_copy(update={
            "target": e.target.model_copy(update={"image": uri(e.target.image)}),
            "source_ref": uri(e.source_ref),
            "value": uri(e.value) if CATALOG[e.field].type == "file" else e.value,
        }) for e in record.entries
    ]})


def ready(record: Record, case_id: str) -> Record:
    """Las entradas como van a viajar: sin lo personal, con su `id` y con la marca del texto.

    El `id` que falte sale del caso, el campo y el sitio, así que la siguiente versión del
    caso le da el mismo.
    """
    caso = UUID(case_id)
    entradas = []
    for e in record.entries:
        if e.personal:
            continue
        con_valor = e.status is EntryStatus.KNOWN
        sitio = e.target.model_dump_json(exclude_defaults=True)
        entradas.append(e.model_copy(update={
            "id": e.id or uuid5(caso, f"{e.field} {sitio}"),
            "unit": e.unit if con_valor else None,
            "scale": e.scale if con_valor else None,
            "reviewed": (bool(e.reviewed) if con_valor and CATALOG[e.field].type == "text"
                         else None),
        }))
    return record.model_copy(update={"entries": entradas, "consent": None})


def to_json(record: Record, notices: list[Notice]) -> str:
    """El contenido de `clinical/record.json`. Lo que no se declara no se escribe."""
    return json.dumps({
        "schema": ESQUEMA_RECORD,
        **({"purpose": record.purpose.value} if record.purpose else {}),
        "conventions": CONVENTIONS,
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

    ⚠️ Van como propuestos: nadie de terminología ha revisado la equivalencia.
    """
    por_sitio: dict[RecordTarget, dict[str, RecordEntry]] = defaultdict(dict)
    for e in entradas:
        por_sitio[e.target][e.field] = e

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
