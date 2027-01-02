"""La ficha del caso: el catálogo, las reglas de lo que falta y su viaje en el contenedor.

Las tablas son datos y las edita quien no programa, así que aquí se comprueba cada fila. De las
reglas se prueba lo que hacen, no que un dentista las daría por buenas: eso no lo ha mirado nadie.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
import zipfile
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import pydicom
import pytest
from core_schemas import (
    AuthorRole,
    ClinicalAttributes,
    Derivation,
    EntryStatus,
    Hallazgo,
    Modality,
    Provenance,
    RecordEntry,
    RecordTarget,
    RegionalObservation,
    RigidTransform,
    TwinSnapshot,
)
from ingestion_agents import synthetic
from uos import RECORD, Record, UOSExportAgent, missing, read_manifest, read_record, validate
from uos.auditoria import remove_inference
from uos.consulta import Caso
from uos.esquema import esquema_de_la_ficha
from uos.ficha import (
    CONVENTIONS,
    _vocabulario,
    cuadra_snomed,
    mismo_sitio,
    problems,
    ready,
    unknown_files,
)
from uos.ficha.catalogo import (
    CATALOG,
    CODES,
    DERIVED,
    LEVELS,
    RULES,
    SOURCES,
    SYSTEMS,
    _campo,
    cita,
)
from uos.ficha.falta import Falta, facts, notices
from uos.manifiesto import AssetKind, PHIState, PurposeOfUse

HOY = date(2026, 12, 28)
TRATAMIENTO, LABORATORIO = PurposeOfUse.TRATAMIENTO, PurposeOfUse.FABRICACION
OPINION, INVESTIGACION = PurposeOfUse.SEGUNDA_OPINION, PurposeOfUse.INVESTIGACION
ENTRENAMIENTO = PurposeOfUse.ENTRENAMIENTO
#: Lo que diría el contenedor de un caso con CBCT, permiso y todo declarado.
HECHOS = {"@scan": True, "@cbct": True, "patient_code": True, "consent_scope": True,
          "recognizable_person": True, "cbct_model": True, "cbct_voxel": True}


def dato(field: str, value: Any = None, status: str = "known", **kw: Any) -> RecordEntry:
    """Una entrada bien hecha: con fecha, autor, y la unidad o la marca que pida su campo."""
    sitio = {k: kw.pop(k) for k in list(kw) if k in RecordTarget.model_fields}
    campo = CATALOG[field]
    base: dict[str, Any] = {"observed": date(2026, 12, 27), "author": "dentist"}
    if status == "known":
        base |= {"unit": campo.unit or None, "reviewed": True if campo.type == "text" else None}
    return RecordEntry(field=field, value=value, status=status, target=RecordTarget(**sitio),
                       **(base | kw))


def ficha(*entradas: RecordEntry, **kw: Any) -> Record:
    return Record(schema="uos-record/1.0", entries=list(entradas), **kw)


def ejemplo(field: str, valores: tuple[str, ...] = ()) -> dict[str, Any]:
    """Un valor que el campo admite, con su escala si es una nota."""
    c = CATALOG[field]
    if c.type == "grade":
        escala, admite = next(iter(c.scales.items()), ("la de la clínica", ()))
        return {"value": admite[0] if admite else "1", "scale": escala}
    elegidos = list(dict.fromkeys(v.split("|")[0] for v in valores)) or list(c.options)[:1]
    return {"value": {
        "text": "un texto", "file": "foto.jpg", "code": elegidos[0] if elegidos else None,
        "codes": elegidos, "teeth": ["16"], "coding": "snomed|80967001", "date": "2026-12-01",
        "day": "2026-12-01", "flag": True, "number": c.min if c.min is not None else 1,
        "integer": 1980,
    }[c.type]}


#: Un sitio cualquiera de cada clase.
SITIO = {"tooth": "16", "surface": "M", "site": "MB", "root": "palatal", "arch": "upper",
         "sextant": "upper_right", "order": 1, "lesion": 1, "entrance": "B", "image": "1"}


def lo_que(faltas: list[Falta], accion: str) -> set[str]:
    return {f.fields for f in faltas if f.action == accion}


# ── Las tablas ─────────────────────────────────────────────────────────────────────────
def test_cada_fila_del_catalogo_tiene_tipo_nivel_y_fuente() -> None:
    tipos = {"text", "code", "codes", "coding", "number", "integer", "grade", "date", "day",
             "flag", "teeth", "file", "attribute", "manifest"}
    for c in CATALOG.values():
        assert c.type in tipos, c.name
        assert re.fullmatch(r"[a-z][a-z0-9_]*", c.name)
        assert c.es and c.en, c.name
        assert c.source and all(s.split()[0] in SOURCES for s in c.source), c.name
        assert bool(c.options) == (c.type in ("code", "codes")), c.name
        # Un valor llamado como un estado no se distinguiría de no tenerlo.
        assert not set(c.options) & set(EntryStatus), c.name
        assert c.type == "grade" or not (c.scales or c.open_scale), c.name
        assert c.type != "grade" or c.scales or c.open_scale, c.name
        assert all(c.scales.values()), f"{c.name}: una escala sin valores acepta cualquier cosa"
        assert c.type in ("number", "integer") or not (c.unit or c.min or c.max), c.name
        if c.type == "attribute":
            assert c.name in RecordEntry.model_fields
        else:
            assert c.levels and set(c.levels) <= LEVELS.keys(), c.name
    # `facts` tiene que saber de cada dato que vive en el manifiesto, y de ninguno más.
    del_manifiesto = {c.name for c in CATALOG.values() if c.type == "manifest"}
    assert facts([], lambda _: "", declared=False, consent=[], purpose=LABORATORIO).keys() == (
        del_manifiesto | {"@scan", "@cbct", "@images"})


def test_cada_campo_admite_lo_que_dice_y_una_fila_nueva_basta(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Añadir un campo es añadir una fila en `campos.csv`, sin tocar el código."""
    monkeypatch.setitem(CATALOG, "gum_colour", _campo({
        "name": "gum_colour", "group": "Teeth", "levels": "tooth", "type": "code", "unit": "",
        "min": "", "max": "", "repeat": "", "es": "Color de la encía", "en": "Gum colour",
        "options": "pink: rosa | red: roja", "scales": "", "none": "", "identifies": "",
        "source": "propia"}))
    for c in CATALOG.values():
        if c.type in ("attribute", "manifest"):
            continue
        for nivel in c.levels:
            sitio = {k: SITIO[k] for k in LEVELS[nivel]}
            assert problems(ficha(dato(c.name, **ejemplo(c.name), **sitio))) == [], c.name


def test_cada_regla_nombra_campos_y_valores_que_existen() -> None:
    each = {"tooth", "position", "sextant", "site", "image", "lesion", "neighbor", "concern_site"}
    for r in RULES:
        campos = [n for f in r.fields for n in f.split("|")]
        assert set(r.purposes) <= set(PurposeOfUse) and r.purposes
        assert r.action in ("block", "warn", "remind")
        assert set(campos) <= CATALOG.keys(), r
        assert r.source and all(s.split()[0] in SOURCES for s in r.source), r
        # Una regla sin campo solo dice algo, así que tiene que decirlo en los dos idiomas.
        assert bool(r.fields) != bool(r.es and r.en), r
        assert not r.stale or r.stale in CATALOG or re.fullmatch(r"\d+ (days|months)", r.stale)
        # Lo que solo propone este proyecto no para un envío.
        assert r.action != "block" or set(r.source) != {"propia"}, r
        assert set(r.each) <= each or all(re.fullmatch(r"[1-4][1-8]", x) for x in r.each), r
        for n in r.needs:
            assert set(n.split("|")) <= CATALOG[campos[0]].options.keys(), r
        for c in r.when:
            if c.field in (*DERIVED, "@scan", "@cbct"):
                continue
            for n in c.field.split("|"):
                validos = {*CATALOG[n].options, "absent", "true"} | {
                    v for vs in CATALOG[n].scales.values() for v in vs}
                assert CATALOG[n].type == "teeth" or set(c.values) <= validos, (r, c)


@pytest.mark.parametrize("destino", list(PurposeOfUse))
def test_lo_que_decide_una_regla_tambien_se_pide(destino: PurposeOfUse) -> None:
    """Una regla que depende de una pregunta que nadie hace no salta nunca, y nadie se entera."""
    suyas = [r for r in RULES if destino in r.purposes]
    piden = [set(f.split("|")) for r in suyas for f in r.fields]
    for r in suyas:
        for c in r.when:
            if c.field[0] == "@" or c.op == "!=":  # lo que excluye se cumple sin preguntar
                continue
            for campo in DERIVED.get(c.field, (c.field,)):
                assert any(p <= set(campo.split("|")) for p in piden), (destino, campo, r)


def test_no_sobra_ninguna_fuente_y_todas_se_pueden_abrir() -> None:
    usadas = {s.split()[0] for x in (*CATALOG.values(), *RULES) for s in x.source}
    assert usadas == SOURCES.keys()
    assert all(re.match(r"https?://\S+$", s["url"]) and s["name"] for s in SOURCES.values())
    # La ley se dice, y de dónde es.
    assert cita("rd1594 art. 1")[0] == "Real Decreto 1594/1994, art. 1 (ley, España)"
    assert "ley" not in cita("bsrd")[0]


def test_cada_codigo_se_refiere_a_algo_del_catalogo() -> None:
    assert cuadra_snomed("73211009") and not cuadra_snomed("73211008")
    for c in CODES:
        assert c.system in SYSTEMS and c.display, c
        assert c.system != "snomed" or cuadra_snomed(c.code), c
        for clave, valor in c.when.items():
            if clave in RecordTarget.model_fields:
                continue
            campo = CATALOG[clave]
            admite = {*campo.options, "true", "absent"} | {
                v for vs in campo.scales.values() for v in vs}
            assert valor is None or valor in admite, c
            assert not c.scale or c.scale in campo.scales, c
    assert len({(str(c.when), c.scale, c.system) for c in CODES}) == len(CODES)
    assert not {"cdt", "snodent", "icdas"} & {s.lower() for s in SYSTEMS}


# ── Qué se acepta en una entrada ───────────────────────────────────────────────────────
def test_los_cuatro_estados_y_el_hueco() -> None:
    """El hueco bloquea; «no lo tiene» vale; «no se sabe» y «no se preguntó» solo avisan."""
    esperado = {"known": None, "absent": None, "unknown": "warn", "not_asked": "warn"}
    assert set(esperado) == set(EntryStatus)
    for estado, accion in esperado.items():
        valor = "Penicilina" if estado == "known" else None
        faltas = missing(ficha(dato("allergy", valor, estado)), TRATAMIENTO, HECHOS, HOY)
        assert [f.action for f in faltas if f.fields == "allergy"] == ([accion] if accion else [])
    assert "allergy" in lo_que(missing(ficha(), TRATAMIENTO, HECHOS, HOY), "block")


def test_el_valor_existe_solo_si_consta() -> None:
    for estado, valor in (("known", None), ("absent", "Penicilina"), ("unknown", "x")):
        with pytest.raises(ValueError):
            dato("allergy", valor, estado)


def test_una_nota_sin_su_escala_se_rechaza() -> None:
    """Un «grado 2» de movilidad es hasta 1 mm en una escala y más de 1 mm en otra."""
    sin = problems(ficha(dato("mobility", "2", tooth="16")))
    assert len(sin) == 1 and "sin su escala" in sin[0]
    assert problems(ficha(dato("mobility", "2", tooth="16", scale="Miller"))) == []
    assert problems(ficha(dato("mobility", "2", tooth="16", scale="la de mi clínica"))) == []
    # En otra guía de color la nota mezcla letras y cifras.
    assert problems(ficha(dato("shade", "BL2", order=1, scale="Ivoclar Bleach"))) == []
    assert problems(ficha(dato("shade", "BL\u00a02", order=1, scale="Ivoclar Bleach")))
    assert "no es de la escala" in problems(
        ficha(dato("mobility", "7", tooth="16", scale="Miller")))[0]
    # La revisión rápida se usa con dos escalas, y ninguna más.
    assert "la escala tiene que ser" in problems(
        ficha(dato("gum_screening", "3", sextant="upper_right", scale="otra")))[0]
    # Sin nota no hay escala que pedir.
    assert problems(ficha(dato("mobility", status="absent", tooth="16"))) == []


def test_el_signo_de_la_encia_retirada_es_positivo_y_se_escribe() -> None:
    assert "positive when the gum has receded" in CONVENTIONS["gingival_margin"]
    for mm in (3, -2):
        assert problems(ficha(dato("gingival_margin", mm, tooth="16", site="B"))) == []
    sin_convenio = ficha(dato("gingival_margin", 3, tooth="16", site="B"))
    assert any("`conventions`" in p for p in problems(sin_convenio, []))


@pytest.mark.parametrize(("clave", "texto", "entrada"), [
    ("gingival_margin", "negative when the gum has receded",
     dato("gingival_margin", -4, tooth="11", site="B")),
    ("tooth", "Universal Numbering System", dato("concern_teeth", ["14"])),  # la 26 en FDI
])
def test_una_ficha_con_otro_convenio_se_rechaza(
        tmp_path: Path, caso: dict[str, Any], clave: str, texto: str, entrada: RecordEntry) -> None:
    """Al escribirla se le ponía encima el texto de la norma, y los valores decían otra cosa."""
    ruta, otra = tmp_path / "ficha.json", ficha(entrada, conventions={clave: texto})
    ruta.write_text(otra.model_dump_json(by_alias=True, exclude_defaults=True), encoding="utf-8")
    with pytest.raises(ValueError, match=f"`conventions` .* {clave}"):
        read_record(ruta)
    salida = UOSExportAgent(None).export(_snapshot(), tmp_path / "caso", ficha=otra, **caso)
    assert not salida.ok and "`conventions`" in salida.detail
    # Decir el de la norma vale, aunque no se digan los demás.
    assert problems(ficha(entrada, conventions={clave: CONVENTIONS[clave]})) == []


@pytest.mark.parametrize(("entrada", "porque"), [
    (dato("probing_depth", 5, tooth="16", site="B", unit=None), "la unidad es `mm`"),
    (dato("probing_depth", 50, tooth="16", site="B"), "entre 0 y 20"),
    (dato("probing_depth", 5, tooth="16"), "su `target` es: tooth+site"),
    (dato("shade", "A9", order=1, tooth="16", scale="VITA classical"), "no es de la escala"),
    (dato("caries", False, tooth="16"), "`absent`"),
    (dato("sex", "mujer"), "uno de: female"),
    (dato("concern_teeth", ["19"]), "lista de piezas"),
    (dato("procedure_date", "2026-02-31"), "una fecha"),
    (dato("condition_code", "cdt|D2740"), "sistema|código"),
    (dato("work_material", status="absent", order=1), "no es una respuesta"),
    (dato("sex", "female", item=2), "no se repite"),
    (dato("diagnosis", "Caries", author="model"), "derived/"),
    (RecordEntry(field="patient_name", status="unknown"), "no está en el catálogo"),
    (RecordEntry(field="patient_code", status="unknown"), "su sitio es el manifiesto"),
    (RecordEntry(field="observed", status="unknown"), "es un atributo"),
])
def test_lo_que_no_encaja_se_dice(entrada: RecordEntry, porque: str) -> None:
    [fallo] = problems(ficha(entrada))
    assert porque in fallo


def test_dos_respuestas_a_lo_mismo_no_valen_y_dos_alergias_si() -> None:
    a, b = dato("allergy", "Penicilina"), dato("allergy", "Látex")
    assert "está dos veces" in problems(ficha(a, b))[0]
    assert problems(ficha(a, b.model_copy(update={"target": RecordTarget(item=2)}))) == []
    # Sin número es la primera, así que con el 1 están repetidas, y las dos dan el mismo `id`.
    primera = b.model_copy(update={"target": RecordTarget(item=1)})
    assert "está dos veces" in problems(ficha(a, primera))[0]
    caso = "5f0c3f0e-0f3b-4b52-9d0e-2f3f0a7f2c11"
    assert ready(ficha(a), caso).entries[0].id == ready(ficha(primera), caso).entries[0].id
    # Dos cosas distintas no comparten `id`, y se dice al leer y no al acabar la ejecución.
    assert problems(ficha(dato("sex", "female", id=caso), dato("symptoms", "Dolor", id=caso))) == [
        "hay dos entradas con el mismo `id`"]


def test_una_nota_personal_no_repite_ni_contradice_la_respuesta() -> None:
    """No viaja, así que no es otra respuesta: se puede apuntar al lado de la que sí."""
    nota = "Repasar en la próxima visita"
    suya = dato("symptoms", nota, personal=True)
    assert problems(ficha(dato("symptoms", "Dolor al morder"), suya, suya)) == []
    assert problems(ficha(dato("allergy", status="absent"),
                          dato("allergy", nota, personal=True))) == []


def test_ninguna_alergia_y_una_alergia_a_la_vez_no_vale() -> None:
    f = ficha(dato("allergy", status="absent"), dato("allergy", "Penicilina", item=2))
    assert "a la vez pone alguno" in problems(f)[0]
    # Un detalle sí puede faltar en uno y constar en otro: el primero lo sigue tomando.
    assert problems(ficha(dato("medication", "A"), dato("medication", "B", item=2),
                          dato("medication_end", status="absent"),
                          dato("medication_end", "2020", item=2))) == []


@pytest.mark.parametrize("entrada", [
    dato("visit_reason", " \t"), dato("visit_reason", "\u200b"),
    dato("work_design_drawing", " ", order=1),
    dato("shade", " ", order=1, scale="VITA 3D-Master"),
    dato("shade_stump", "ND3", order=1, scale=" "),
    dato("shade", "Z99", order=1, scale="VITA 3D-Master"),
])
def test_un_espacio_o_un_color_que_no_existe_no_es_un_dato(entrada: RecordEntry) -> None:
    assert problems(ficha(entrada))


@pytest.mark.parametrize(("campo", "bien", "mal"), [
    ("birth_year", 1980, 1980.0), ("birth_year", 1980, "1980"), ("birth_year", 1980, 1850),
    ("image_date", "2026", "0001"), ("procedure_date", "1999-02", "2999-01-01"),
    ("prescription_date", "2026-12-28", "2026"), ("delivery_date", "2027-01-15", "2027-01"),
    ("diagnosis_code", "snomed|80967001", "snomed|1"),
    ("diagnosis_code", "snomed|20260701|80967001", "snomed|80967002"),  # una cifra cambiada
    ("diagnosis_code", "icd10es|K02.51", "icd10cm|K02.51"),
    ("diagnosis_code", "icd10es|2026|K02.3", "snomed|Ana-García-López"),
    ("medication_code", "atc|B01AA07", "atc|sintrom"),
    ("condition_code", "loinc|4548-4", "hl7|MOD"), ("procedure_code", "omd|01.A1.02.03", "omd|16"),
    # Los procedimientos de la CIE-10-ES: siete caracteres, sin I ni O. Un apellido no lo es.
    ("procedure_code", "icd10es|0CDWXZ0", "icd10es|0CDWXO0"),
    ("procedure_code", "icd10es|2026|0CDWXZ0", "icd10es|SANCHEZ"),
    ("procedure_code", "icd10es|GZFZZZZ", "icd10es|ALVAREZ"),  # la hipnosis no lleva cifras
    ("procedure_code", "icd10es|DHYBFZZ", "icd10es|DHYBFZA"),  # ni alguna radioterapia
])
def test_anos_fechas_y_codigos_se_comprueban_al_leer(
        tmp_path: Path, campo: str, bien: Any, mal: Any) -> None:
    ruta = tmp_path / "ficha.json"
    for valor, vale in ((bien, True), (mal, False)):
        sitio = {"image": "1"} if campo == "image_date" else (
            {"order": 1} if "order" in CATALOG[campo].levels else {})
        ruta.write_text(json.dumps({"schema": "uos-record/1.0", "entries": [
            {"field": campo, "value": valor, "target": sitio}]}), encoding="utf-8")
        if vale:
            assert read_record(ruta).entries[0].value == bien
        else:
            with pytest.raises(ValueError, match=f"`{campo}`"):
                read_record(ruta)


def test_un_numero_no_nombra_un_fichero() -> None:
    """Vale para una imagen que se describe y no está, y no para un dibujo que hay que adjuntar."""
    for entrada in (dato("work_design_drawing", "7", order=1), dato("lesion_photo", "1", lesion=1)):
        [fallo] = problems(ficha(entrada))
        assert "un fichero del caso" in fallo
    assert problems(ficha(dato("image_kind", "photo", image="7"))) == []


@pytest.mark.parametrize("entrada", [
    {"field": "allergy", "status": "absent", "value": "Ninguna, dice Ana Garcia"},
    {"field": "visit_reason", "status": "known", "valor": "Ana Garcia, tel. 600 000 000"},
    {"field": "symptoms", "value": "Dolor", "observed": "Garcia"},
])
def test_un_error_al_leer_dice_el_campo_y_no_el_valor(
        tmp_path: Path, entrada: dict[str, Any]) -> None:
    ruta = tmp_path / "ficha.json"
    ruta.write_text(json.dumps({"schema": "uos-record/1.0", "entries": [
        {"field": "sex", "value": None}, entrada]}), encoding="utf-8")
    with pytest.raises(ValueError, match=f"`{entrada['field']}`") as fallo:
        read_record(ruta)
    assert "Garcia" not in str(fallo.value) and fallo.value.__suppress_context__


def test_un_codigo_solo_va_donde_dice_lo_mismo() -> None:
    """Uno equivocado no se distingue de uno bueno: ante la duda, ninguno."""
    def codigos(*entradas: RecordEntry) -> set[str]:
        assert problems(ficha(*entradas)) == []
        return {c["code"] for c in _vocabulario(list(entradas))["codes"]}

    def caries(cara: str, hasta: str, como: str) -> tuple[RecordEntry, ...]:
        return (dato("caries", True, tooth="16", surface=cara),
                dato("caries_extent", hasta, tooth="16", surface=cara),
                dato("caries_activity", como, tooth="16", surface=cara))

    bifosfonato = (dato("bone_drug", "Alendronato"), dato("bone_drug_class", "bisphosphonate"))
    assert codigos(*bifosfonato, dato("bone_drug_end", status="absent")) == {"723950005", "Z79.83"}
    assert not codigos(*bifosfonato, dato("bone_drug_end", "2015"))
    assert not codigos(*bifosfonato)  # si no consta que lo siga tomando, tampoco
    for farmaco, cie in (("antiplatelet", "Z79.02"), ("other_anticoagulant", "Z79.01")):
        toma = dato("bleeding_drug", [farmaco])
        assert cie in codigos(toma, dato("bleeding_drug_lifelong", True))
        assert cie not in codigos(toma, dato("bleeding_drug_lifelong", status="absent"))
        assert cie not in codigos(toma)
    assert "768646002" in codigos(*caries("O", "moderate", "active"))
    raiz = codigos(*caries("root", "moderate", "active"))
    assert "234975001" in raiz and "768646002" not in raiz
    assert "K02.51" in codigos(*caries("O", "enamel", "active"))
    parada = codigos(*caries("O", "enamel", "inactive"))
    assert "K02.3" in parada and not {c for c in parada if c.startswith("K02.5")}
    for estado, snomed in (("symptomatic", "711638008"), ("asymptomatic", "711639000")):
        pulpa = dato("pulp_status", f"{estado}_irreversible_pulpitis", tooth="16")
        assert codigos(pulpa) == {snomed}
    assert codigos(dato("pain", True)) == {"22253000"}
    assert not codigos(dato("lesion_type", "lump", lesion=1),
                       dato("lesion_site", "Cuello", lesion=1))
    # PhenX escribe la recesión en negativo, y aquí es positiva.
    assert "64043-3" not in {c.code for c in CODES}


def test_lo_que_no_se_miro_se_puede_decir_de_una_vez() -> None:
    """«No se sondó» es del caso entero; un valor en milímetros, de un punto."""
    f = ficha(dato("gum_screening", "4", sextant="upper_right", scale="BPE"),
              dato("probing_depth", status="not_asked"))
    assert problems(f) == []
    [sondaje] = [x for x in missing(f, OPINION, HECHOS, HOY) if x.fields == "probing_depth"]
    assert (sondaje.action, sondaje.state) == ("warn", "not_asked")
    # Y de una arcada: lo que se dice de ella vale para lo que tiene dentro.
    arriba = ficha(dato("gum_screening", status="not_asked", arch="upper"),
                   dato("shade_incisal", status="absent", order=1, arch="upper"))
    assert problems(arriba) == []
    dicho = {str(t.sextant): x.state for x in missing(arriba, OPINION, HECHOS, HOY)
             if x.fields == "gum_screening" for t in x.targets}
    assert {s: e == "not_asked" for s, e in dicho.items()} == {
        s: s.startswith("upper") for s in dicho} and len(dicho) == 6
    # Un valor no: el código es de un sextante.
    assert problems(ficha(dato("gum_screening", "1", scale="BPE", arch="upper")))


# ── Las reglas, por destino ────────────────────────────────────────────────────────────
def _donde_cabe(campos: str, t: RecordTarget, exacto: bool) -> tuple[str, RecordTarget] | None:
    """Un campo de `a|b` y el sitio en que se puede contestar lo que falta en `t`."""
    dicho = t.model_dump(exclude_defaults=True)
    for campo in campos.split("|"):
        for nivel in CATALOG[campo].levels:
            claves = {*LEVELS[nivel], *(["item"] if CATALOG[campo].repeat else [])}
            if dicho.keys() <= claves and (dicho.keys() >= {*LEVELS[nivel]} or not exacto):
                return campo, RecordTarget(**{k: SITIO[k] for k in LEVELS[nivel]} | dicho)
    return None


def completa(destino: PurposeOfUse, *entradas: RecordEntry) -> Record:
    """Contesta lo que piden las reglas, y nada más, hasta que no piden nada."""
    f = ficha(*entradas, purpose=destino, consent=[destino])
    for _ in range(12):
        faltas = [x for x in missing(f, destino, HECHOS, HOY)
                  if x.action in ("block", "warn") and x.state != "unusual"]
        if not faltas:
            return f
        # Primero lo que ya dice su sitio. Lo demás espera: al saber qué piezas hay, el sondaje
        # pasa de pedirse por sextante a pedirse por punto.
        for exacto in (True, False):
            cabe = [(x, c) for x in faltas for t in x.targets
                    if (c := _donde_cabe(x.fields, t, exacto))]
            if cabe:
                break
        for x, (campo, t) in cabe:
            [previa] = [e for e in f.entries if (e.field, mismo_sitio(e.target)) == (
                campo, mismo_sitio(t))] or [None]
            ya = previa.value if previa and isinstance(previa.value, list) else []
            valor = {"value": "present"} if campo == "tooth_status" else ejemplo(
                campo, (*map(str, ya), *x.values))
            f.entries[:] = [e for e in f.entries if e is not previa]
            f.entries.append(dato(campo, **valor).model_copy(update={"target": t}))
    raise AssertionError(f"no se puede completar: {[str(x) for x in faltas]}")


@pytest.mark.parametrize("destino", list(PurposeOfUse))
@pytest.mark.parametrize("trabajo", list(CATALOG["work_type"].options))
def test_toda_regla_se_puede_cumplir(destino: PurposeOfUse, trabajo: str) -> None:
    """Contestando lo que se pide se llega a cero: ninguna regla pide lo que no se puede decir."""
    entradas = [dato("work_type", trabajo, order=1), dato("work_teeth", ["16", "15"], order=1),
                dato("specialty", list(CATALOG["specialty"].options)[
                    list(CATALOG["work_type"].options).index(trabajo) % 11])]
    f = completa(destino, *entradas)
    assert problems(f) == []


def test_tratamiento() -> None:
    f = ficha(
        dato("visit_reason", "Me duele al masticar"), dato("concern_teeth", ["36"]),
        dato("condition", status="absent"), dato("medication", "Warfarina"),
        dato("bleeding_drug", ["vitamin_k_antagonist"]), dato("symptoms", "Dolor al morder"),
        dato("problem_onset", "2026-11"), dato("diagnosis", status="unknown"),
        dato("procedure", status="absent"), dato("image_kind", "cbct", image="1"),
        *(dato("tooth_status", "implant" if p == "46" else "present", tooth=p)
          for p in _bocas() if p != "18"),
    )
    faltas = missing(f, TRATAMIENTO, HECHOS, HOY)
    assert lo_que(faltas, "block") == {
        "allergy", "tooth_status", "image_date", "implant_product|implant_udi",
        "implant_lot|implant_serial|implant_udi"}
    [pieza] = [x for x in faltas if x.fields == "tooth_status"]
    assert pieza.targets == (RecordTarget(tooth="18"),)
    # «No se sabe» deja salir el caso con un aviso, y el INR solo se pide a quien toma warfarina.
    assert {"diagnosis|diagnosis_code", "inr", "image_report", "gum_screening"} <= lo_que(
        faltas, "warn")
    sin_warfarina = [e for e in f.entries if e.field != "bleeding_drug"]
    assert "inr" not in lo_que(missing(ficha(*sin_warfarina), TRATAMIENTO, HECHOS, HOY), "warn")


def test_un_caso_urgente_no_se_bloquea_en_tratamiento_ni_en_segunda_opinion() -> None:
    normal, urgente = ficha(), ficha(dato("priority", "urgent"))
    for destino in (TRATAMIENTO, OPINION):
        assert lo_que(missing(normal, destino, HECHOS, HOY), "block")
        faltas = missing(urgente, destino, HECHOS, HOY)
        assert not lo_que(faltas, "block")
        assert "allergy" in lo_que(faltas, "warn")
    assert lo_que(missing(urgente, LABORATORIO, HECHOS, HOY), "block")


def test_segunda_opinion_de_encias() -> None:
    f = completa(OPINION, dato("specialty", "periodontics"),
                 dato("pending_decision", "confirm_plan"), dato("planned_procedure", "Cirugía"),
                 *(dato("gum_screening", "4" if s == "upper_front" else "1", scale="BPE", sextant=s)
                   for s in ("upper_right", "upper_front", "upper_left", "lower_left",
                             "lower_front", "lower_right")))
    puntos = [e for e in f.entries if e.field == "probing_depth"]
    # Seis puntos en las seis piezas de delante, y ninguno donde la revisión rápida no los pide.
    assert {e.target.tooth for e in puntos} == {"13", "12", "11", "21", "22", "23"}
    assert len(puntos) == 36

    sin = ficha(*(e for e in f.entries if e.field not in ("probing_depth", "question")))
    assert lo_que(missing(sin, OPINION, HECHOS, HOY), "block") == {"question", "probing_depth"}
    viejo = ficha(*(e.model_copy(update={"observed": date(2025, 12, 1)})
                    if e.field == "probing_depth" else e for e in f.entries))
    faltas = missing(viejo, OPINION, HECHOS, HOY)
    assert not lo_que(faltas, "block")
    assert {(x.fields, x.state) for x in faltas if x.action == "warn"} == {
        ("probing_depth", "outdated")}


def test_laboratorio_una_corona_de_metal_ceramica() -> None:
    corona = [
        dato("work_type", "crown", order=1), dato("work_teeth", ["16"], order=1),
        dato("work_material", "metal_ceramic", order=1), dato("allergy", status="unknown"),
        dato("prescription_date", "2026-12-20", order=1),
        dato("signed_prescription", True, order=1), dato("work_design_standard", True, order=1),
        dato("enclosure", ["upper_arch", "bite"]), dato("work_purpose", status="unknown", order=1),
    ]
    faltas = missing(ficha(*corona), LABORATORIO, HECHOS, HOY)
    # Sin el dato no se puede fabricar: aquí «no se sabe» también bloquea.
    assert {x.fields: x.values for x in faltas if x.action == "block"} | {
        "metal_ceramic_margin": ()} == {
        "work_purpose": (), "shade": (), "metal_ceramic_margin": (), "enclosure": ("lower_arch",)}
    # El borde se pide por fuera y por dentro.
    por_fuera = dato("metal_ceramic_margin", ["porcelain_shoulder_buccal"], order=1, tooth="16")
    [borde] = [x for x in missing(ficha(*corona, por_fuera), LABORATORIO, HECHOS, HOY)
               if x.fields == "metal_ceramic_margin"]
    assert [v.split("|")[0] for v in borde.values] == ["metal_collar_lingual"]
    assert {"allergy", "birth_year", "delivery_date", "finish_line"} <= lo_que(faltas, "warn")
    assert not {f for x in faltas for f in x.fields.split("|")} & {
        "bridge_role", "splint_arch", "shade_stump", "implant_platform"}

    # Con cerámica translúcida se ve el muñón, y es su color lo que hace falta.
    translucida = [*corona[:2], dato("work_material", "glass_ceramic", order=1), *corona[3:]]
    bloquea = lo_que(missing(ficha(*translucida), LABORATORIO, HECHOS, HOY), "block")
    assert "shade_stump" in bloquea and "metal_ceramic_margin" not in bloquea
    # Sin dientes enfrente no hay mordida que mandar.
    solo = ficha(*corona, dato("opposing_teeth", status="absent"))
    assert "enclosure" not in lo_que(missing(solo, LABORATORIO, HECHOS, HOY), "block")


def test_dos_encargos_no_se_mezclan() -> None:
    """El color de la corona no contesta por el de la carilla."""
    f = ficha(dato("work_type", "crown", order=1), dato("work_teeth", ["16"], order=1),
              dato("work_type", "veneer", order=2), dato("work_teeth", ["11", "21"], order=2),
              dato("shade", "A2", scale="VITA classical", order=1, tooth="16"),
              dato("shade", "A1", scale="VITA classical", order=2, tooth="11"))
    [color] = [x for x in missing(f, LABORATORIO, HECHOS, HOY) if x.fields == "shade"]
    assert color.targets == (RecordTarget(order=2, tooth="21"),)


def test_investigacion_y_entrenamiento() -> None:
    f = ficha(dato("symptoms", "Dolor", reviewed=False), dato("condition", status="absent"),
              dato("caries", True, tooth="16", author=None))
    hechos = {**HECHOS, "consent_scope": False, "cbct_model": False}
    comun = {"consent_scope", "reviewed"}
    investiga = missing(f, INVESTIGACION, hechos, HOY)
    assert lo_que(investiga, "block") == comun
    assert lo_que(investiga, "warn") == {"tooth_status", "author", "cbct_model", "terms_of_use"}
    assert {x.values for x in investiga if x.fields == "author"} == {("caries",)}
    entrena = missing(f, ENTRENAMIENTO, hechos, HOY)
    assert lo_que(entrena, "block") == comun | {"author", "terms_of_use"}
    assert lo_que(entrena, "warn") == {"tooth_status", "cbct_model"}
    assert any("protección de datos" in str(x) for x in entrena if x.action == "remind")


def test_lo_que_depende_del_contenedor_no_se_da_por_bueno_sin_verlo() -> None:
    faltas = missing(ficha(), INVESTIGACION, None, HOY)
    assert "consent_scope" in lo_que(faltas, "unchecked")
    assert "consent_scope" not in lo_que(faltas, "block")


def test_una_imagen_anterior_al_ultimo_tratamiento_avisa() -> None:
    f = [dato("image_kind", "periapical", image="1"), dato("image_date", "2026-03", image="1"),
         dato("image_teeth", ["16"], image="1")]
    for piezas in (f, f[:2]):  # también si la imagen no dice qué piezas enseña
        for cuando, avisa in (("2026-02-10", False), ("2026-05-10", True)):
            faltas = missing(ficha(*piezas, dato("procedure_date", cuando, tooth="16")),
                             TRATAMIENTO, HECHOS, HOY)
            assert any(x.fields == "image_date" and x.state == "outdated" for x in faltas) is avisa


def test_pedir_una_radiografia_recuerda_el_embarazo() -> None:
    faltas = missing(ficha(dato("request_type", "imaging")), TRATAMIENTO, HECHOS, HOY)
    assert "requested_imaging" in lo_que(faltas, "block")
    assert any("Embarazo" in str(x) for x in faltas if x.action == "remind")


@pytest.mark.parametrize("destino", list(PurposeOfUse))
def test_todo_lo_que_falta_se_puede_decir(destino: PurposeOfUse) -> None:
    """También lo que no se puede comprobar, con el contenedor delante y sin él."""
    for hechos in (None, {k: False for k in HECHOS}):
        faltas = missing(ficha(dato("request_type", "imaging")), destino, hechos, HOY)
        assert faltas and all(str(x) and "|" not in str(x).split("`")[0] for x in faltas)


def test_viaja_todo_lo_que_falta_y_no_los_recordatorios() -> None:
    faltas = missing(ficha(dato("request_type", "imaging"), dato("medication", "Sintrom")),
                     TRATAMIENTO, HECHOS, HOY)
    viajan = notices(faltas)
    for accion in ("block", "warn"):
        assert {"|".join(n.fields) for n in viajan if n.action == accion
                and n.state != "unchecked"} == lo_que(faltas, accion)
    assert lo_que(faltas, "remind") and len(viajan) == len(
        [x for x in faltas if x.action != "remind"])
    assert all(n.source and n.source[0].startswith("http") for n in viajan)
    # De lo que nadie contestó se dice qué depende de ello.
    [inr] = [n for n in viajan if n.state == "unchecked" and n.fields == ["bleeding_drug"]]
    assert inr.values == ["inr"]


@pytest.mark.parametrize("destino", list(PurposeOfUse))
def test_un_recordatorio_no_viaja_dentro_de_otro_aviso(destino: PurposeOfUse) -> None:
    """Con la pregunta en blanco, la frase del embarazo iba en lo que queda sin comprobar."""
    for f in (ficha(), ficha(dato("work_type", "veneer", order=1)),
              ficha(dato("work_teeth", ["16"], order=1))):
        for n in notices(missing(f, destino, HECHOS, HOY)):
            assert n.state != "unchecked" or (n.values and n.note is None), n


def test_el_segundo_tratamiento_no_hereda_el_resultado_del_primero() -> None:
    """La plantilla numera desde la segunda entrada: la que no lleva número es la primera."""
    for sitio in ({}, {"tooth": "16"}):
        dos = [dato("procedure", "Endodoncia", **sitio),
               dato("procedure", "Corona", item=2, **sitio)]
        for con, falta in (({}, 2), ({"item": 1}, 2), ({"item": 2}, 1)):
            f = ficha(*dos, dato("procedure_outcome", "Bien", **con, **sitio))
            [x] = [x for x in missing(f, TRATAMIENTO, HECHOS, HOY)
                   if x.fields == "procedure_outcome"]
            assert (x.action, x.targets) == ("block", (RecordTarget(item=falta, **sitio),))


def test_un_diente_de_leche_que_nadie_miro_no_contesta_por_el_sitio() -> None:
    boca = [dato("tooth_status", "present", tooth=p) for p in _bocas() if p != "15"]
    for leche, accion, pide in (
            (dato("tooth_status", "present", tooth="55"), None, None),
            (dato("tooth_status", status="not_asked", tooth="55"), "warn", "55"),
            (dato("tooth_status", status="unknown", tooth="55"), "warn", "55"),
            (dato("tooth_status", "missing", tooth="55"), "block", "15"),
            (dato("tooth_status", "present", tooth="55", supernumerary=True), "block", "15")):
        faltas = [x for x in missing(ficha(*boca, leche), TRATAMIENTO, HECHOS, HOY)
                  if x.fields == "tooth_status"]
        assert [(x.action, x.targets) for x in faltas] == (
            [(accion, (RecordTarget(tooth=pide),))] if accion else [])


@pytest.mark.parametrize(("tipo", "arcada", "adjunta", "falta"), [
    ("crown", dato("work_teeth", ["47"], order=1), [], ("lower_arch",)),
    ("crown", dato("work_teeth", ["47"], order=1), ["upper_arch"], ("lower_arch",)),
    ("crown", dato("work_teeth", ["47"], order=1), ["lower_arch"], ()),
    ("splint", dato("splint_arch", "both", order=1), ["upper_arch"], ("lower_arch",)),
    ("complete_denture", None, [], ("upper_arch|lower_arch",)),
])
def test_el_laboratorio_recibe_siempre_la_arcada_del_trabajo(
        tipo: str, arcada: RecordEntry | None, adjunta: list[str], falta: tuple[str, ...]) -> None:
    """Sin dientes enfrente no hay mordida que mandar, pero la arcada del trabajo sí."""
    f = ficha(dato("work_type", tipo, order=1), *([arcada] if arcada else []),
              dato("opposing_teeth", status="absent", order=1),
              *([dato("enclosure", adjunta, order=1)] if adjunta else []))
    faltas = [x for x in missing(f, LABORATORIO, HECHOS, HOY)
              if x.fields == "enclosure" and x.action == "block"]
    assert [x.values for x in faltas] == ([falta] if falta else [])


def _encargo(tipo: str, material: str, piezas: list[str], *mas: RecordEntry) -> Record:
    return ficha(dato("work_type", tipo, order=1), dato("work_material", material, order=1),
                 *([dato("work_teeth", piezas, order=1)] if piezas else []), *mas)


@pytest.mark.parametrize(("encargo", "no_pide"), [
    (_encargo("crown", "gold", ["47"]), {"shade", "shade_incisal", "shade_gingival"}),
    (_encargo("crown", "zirconia", ["47"], dato("shade", status="absent", order=1)), {"shade"}),
    (_encargo("bridge", "zirconia", ["14", "15"], *(
        dato("bridge_role", "abutment", order=1, tooth=p) for p in ("14", "15"))), {"pontic_form"}),
    (_encargo("splint", "acrylic", []), {"work_teeth", "shade"}),
    (_encargo("repair", "acrylic", [], dato("repair_request", "Base partida", order=1),
              dato("prescription_date", "2026-12-28", order=1),
              dato("signed_prescription", True, order=1)),
     {*CATALOG}),  # con lo que pide la ley no bloquea nada
    (_encargo("repair", "acrylic", ["47"]), {"enclosure"}),  # tampoco si dice las piezas
])
def test_el_laboratorio_no_bloquea_por_lo_que_el_trabajo_no_tiene(
        encargo: Record, no_pide: set[str]) -> None:
    assert problems(encargo) == []
    faltas = missing(encargo, LABORATORIO, HECHOS, HOY)
    assert not {n for x in faltas if x.action == "block" for n in x.fields.split("|")} & no_pide


def test_al_diente_falso_de_un_puente_no_se_le_pide_un_munon() -> None:
    puente = [dato("bridge_role", "pontic" if p == "15" else "abutment", order=1, tooth=p)
              for p in ("14", "15", "16")]
    for material, campo in (("glass_ceramic", "shade_stump"), ("zirconia", "finish_line"),
                            ("metal_ceramic", "metal_ceramic_margin")):
        faltas = missing(_encargo("bridge", material, ["14", "15", "16"], *puente),
                         LABORATORIO, HECHOS, HOY)
        [x] = [x for x in faltas if x.fields == campo]
        assert [t.tooth for t in x.targets] == ["14", "16"], campo
        # Lo que sí es suyo: la forma.
        [forma] = [x for x in faltas if x.fields == "pontic_form"]
        assert forma.targets == (RecordTarget(order=1, tooth="15"),)


def _pide_radiografia(*entradas: RecordEntry) -> bool:
    return any(x.action == "block" and x.values and "image_kind" in x.fields
               for x in missing(ficha(*entradas), OPINION, HECHOS, HOY))


FOTO, PERIAPICAL, PANORAMICA, CON_CBCT = (
    dato("image_kind", tipo, image="1") for tipo in ("photo", "periapical", "panoramic", "cbct"))
MOTIVO = dato("no_images_reason", "Embarazo: se hará al llegar")


def test_en_cirugia_apical_se_pide_lo_que_pide_su_formulario() -> None:
    """Sondaje de seis puntos solo en la pieza, y una radiografía o por qué no la hay."""
    base = [dato("specialty", "apical_surgery"), dato("concern_teeth", ["36"]),
            dato("tooth_status", "missing", tooth="37"),
            dato("tooth_status", "present", tooth="35")]
    faltas = missing(ficha(*base), OPINION, HECHOS, HOY)
    [sondaje] = [x for x in faltas if x.fields == "probing_depth"]
    assert [(t.tooth, t.site) for t in sondaje.targets] == [
        ("36", x) for x in ("MB", "B", "DB", "ML", "L", "DL")]
    [vitalidad] = [x for x in faltas if x.fields == "pulp_vitality"]
    assert {t.tooth for t in vitalidad.targets} == {"35", "36"}  # la 37 no está
    assert _pide_radiografia(*base) and _pide_radiografia(*base, FOTO)
    for vale in (PERIAPICAL, PANORAMICA, CON_CBCT, MOTIVO):
        assert not _pide_radiografia(*base, vale)


def test_en_endodoncia_no_vale_decir_por_que_no_hay_radiografia() -> None:
    """Su formulario: «referrals WILL NOT be accepted without radiographs»."""
    endo = dato("specialty", "endodontics")
    for falta in (FOTO, PANORAMICA, MOTIVO):
        assert _pide_radiografia(endo, falta)
    assert not _pide_radiografia(endo, PERIAPICAL) and not _pide_radiografia(endo, CON_CBCT)


def test_ser_menor_es_tener_menos_de_dieciocho() -> None:
    """La edad es el año de hoy menos el de nacimiento, como dice la norma."""
    for anos, pide in ((18, False), (17, True)):
        faltas = missing(ficha(dato("birth_year", HOY.year - anos)), TRATAMIENTO, HECHOS, HOY)
        assert any(x.values == ("responsible_adult",) for x in faltas) is pide


def test_confirmar_el_plan_pide_el_plan() -> None:
    base = [dato("pending_decision", "confirm_plan"), dato("diagnosis", "Caries")]
    plan = "planned_procedure|planned_procedure_code"
    assert plan in lo_que(missing(ficha(*base), OPINION, HECHOS, HOY), "block")
    assert plan not in lo_que(missing(
        ficha(*base, dato("planned_procedure", "Corona")), OPINION, HECHOS, HOY), "block")


def test_un_inr_de_hace_dias_ya_no_vale() -> None:
    for dia, viejo in ((date(2026, 12, 26), False), (date(2026, 12, 20), True)):
        f = ficha(dato("bleeding_drug", ["vitamin_k_antagonist"]), dato("inr", 2.5, observed=dia))
        assert viejo is any(x.fields == "inr" and x.state == "outdated"
                            for x in missing(f, TRATAMIENTO, HECHOS, HOY))


# ── En el contenedor ───────────────────────────────────────────────────────────────────
def _bocas() -> list[str]:
    return [f"{c}{n}" for c in "1234" for n in "12345678"]


def _snapshot(*regional: RegionalObservation) -> TwinSnapshot:
    return TwinSnapshot(
        acquisition_id="acq-1", timestamp=datetime(2026, 12, 1, tzinfo=UTC),
        gaussian_field_ref="sha256:0", regional=list(regional),
        provenance=Provenance(source_file="x", modality=Modality.CBCT, agent="a@0"))


@pytest.fixture
def caso(tmp_path: Path) -> dict[str, Any]:
    """Un caso con escaneo, una foto y un informe, con nombres como los de una clínica."""
    malla = tmp_path / "Garcia UpperJawScan.stl"
    malla.write_bytes(b"UOS".ljust(80, b"\0") + struct.pack("<I", 1) + bytes(50))
    foto, informe = tmp_path / "Garcia frontal.jpg", tmp_path / "Garcia informe.pdf"
    foto.write_bytes(b"\xff\xd8\xff\xe0 foto")
    informe.write_bytes(b"%PDF-1.4 informe")
    return {"pseudonimo": "P-1", "malla": malla, "imagenes": [foto], "informes": [informe]}


def _obs(informe: Path, fdi: str, hallazgo: Hallazgo,
         derivation: Derivation = Derivation.DETERMINISTIC) -> RegionalObservation:
    """Un hallazgo del informe, leído por un patrón o por un modelo."""
    return RegionalObservation(
        region_id=fdi, attributes=ClinicalAttributes(hallazgos=[hallazgo]),
        timestamp=datetime(2026, 12, 1, tzinfo=UTC),
        provenance=Provenance(source_file=str(informe), modality=Modality.REPORT, agent="r@0",
                              derivation=derivation,
                              model="m" if derivation is Derivation.INFERRED else None))


def _uri(ruta: Path) -> str:
    return "sha256:" + hashlib.sha256(ruta.read_bytes()).hexdigest()


def _lee(uos: Path) -> dict[str, Any]:
    with zipfile.ZipFile(uos) as z:
        return json.loads(z.read(RECORD))


def _exporta(destino: Path, caso: dict[str, Any], f: Record | None, **kw: Any) -> Any:
    snapshot = kw.pop("snapshot", None) or _snapshot()
    salida = UOSExportAgent(None).export(snapshot, destino, ficha=f, **caso, **kw)
    assert salida.ok, salida.detail
    return salida


def test_sin_ficha_el_caso_sale_como_antes(tmp_path: Path, caso: dict[str, Any]) -> None:
    salida = _exporta(tmp_path / "caso", caso, None)
    m = read_manifest(salida.path)
    with zipfile.ZipFile(salida.path) as z:
        assert z.namelist() == ["manifest.json", "views.json", "provenance/chain.json",
                                "scene/scene.glb", "metadata/fidelity-provenance.json"]
    assert m.extensions_used == ["uos_fidelity_provenance", "uos_reversible"]
    assert m.purpose_of_use is None and m.subject.consent is None
    assert not any("ficha" in motivo for motivo in salida.hitl_reasons)


def test_ida_y_vuelta_por_el_contenedor(tmp_path: Path, caso: dict[str, Any]) -> None:
    f = completa(LABORATORIO, dato("work_type", "crown", order=1),
                 dato("work_teeth", ["16"], order=1))
    f.entries += [dato("upper_arch_file", caso["malla"].name),
                  dato("image_date", "2026-11-30", image=caso["imagenes"][0].name),
                  dato("diagnosis", "Fractura", source_ref=caso["informes"][0].name, tooth="16")]
    salida = _exporta(tmp_path / "caso", caso, f)

    informe = validate(salida.path)
    assert informe.valid and not [w for w in informe.warnings if w.check == "17p"]
    m = read_manifest(salida.path)
    assert (m.purpose_of_use, m.subject.consent and m.subject.consent.scope) == (
        LABORATORIO, [LABORATORIO])
    assert "uos_record" in m.extensions_used and m.extensions_required == []
    asset = next(a for a in m.assets if a.id == "asset.record")
    assert (asset.uri, asset.kind, asset.regulatory.layer) == (RECORD, AssetKind.DOCUMENT, 1)
    assert asset.derived_from == ["asset.doc_000"]

    doc = _lee(salida.path)
    vuelta = Record.model_validate(doc)
    assert (vuelta.purpose, vuelta.consent, vuelta.conventions) == (LABORATORIO, None, CONVENTIONS)
    ida = {(e.field, e.target.order, e.target.tooth): (e.status, e.value) for e in f.entries}
    traidas = {(e.field, e.target.order, e.target.tooth): (e.status, e.value)
               for e in vuelta.entries}
    # De un JPG no se sabe si es una foto o una radiografía, así que el programa no dice nada.
    assert ida.keys() == traidas.keys()
    assert traidas[("upper_arch_file", None, None)] == ("known", _uri(caso["malla"]))
    assert traidas[("work_teeth", 1, None)] == ("known", ["16"])
    # Lo que ya no falta no se avisa, y los códigos van con su atribución y como propuestos.
    assert doc["notices"] == []
    assert doc["vocabulary"]["mapping"].startswith("proposed")
    # Ningún nombre de fichero viaja: suelen llevar el del paciente.
    with zipfile.ZipFile(salida.path) as z:
        assert not any(b"Garcia" in z.read(n) for n in z.namelist())
    # El asistente que pregunta por el caso la lee, y cada cosa dice quién la apuntó y cuándo.
    caso_leido = Caso(salida.path)
    assert caso_leido.con_ficha and "ficha, dentista, 2026-12-27" in caso_leido.pieza("16").bloques
    # Si es de una versión que no entiende, abre el caso igual y sabe que hay algo que no lee: a
    # «¿es alérgico?» no puede contestar que no consta.
    leido = Caso(_cambia(salida.path, tmp_path / "otra.uos", manifiesto=lambda m: m["extensions"][
        "uos_record"].update(version="1.1")))
    assert not leido.con_ficha
    assert "extensiones" in leido.resumen().bloques["sin_leer"].indice
    assert all("no digas que no consta" in r.al_contestar
               for r in (leido.resumen(), leido.pieza("16")))
    # Una palabra de cada grupo del catálogo. A lo que el aviso no nombre, sea la caries que apuntó
    # el dentista o la movilidad, se contestaría que no consta.
    nombra = {"The visit": "motivo de la visita", "Health": "alergias", "Habits": "tabaco",
              "Teeth": "caries", "Implants": "implantes", "Gum and bone": "movilidad",
              "Pulp and root tip": "pulpa", "Diagnosis": "diagnóstico", "Treatment": "tratamientos",
              "Bite": "mordida", "Soft tissue": "lesiones", "Laboratory order": "laboratorio",
              "Request and images": "pruebas de imagen"}
    assert nombra.keys() == {c.group for c in CATALOG.values()} - {
        "Every entry", "Kept in the manifest"}
    assert all(palabra in leido.pieza("17").al_contestar for palabra in nombra.values())
    sin_ficha = Caso(_exporta(tmp_path / "sin", caso, None).path)
    assert "ficha" not in sin_ficha.resumen().al_contestar


def test_lo_que_bloquea_no_invalida_viaja_marcado_y_quita_el_perfil_distribuible(
        tmp_path: Path, caso: dict[str, Any]) -> None:
    f = ficha(dato("work_type", "crown", order=1), purpose=LABORATORIO, consent=[LABORATORIO])
    salida = _exporta(tmp_path / "caso", caso, f)
    informe = validate(salida.path)
    assert informe.valid and not informe.distributable
    assert any("signed_prescription" in x for x in informe.not_distributable_because)
    [bloquea] = [m for m in salida.hitl_reasons if m.startswith("a la ficha le falta")]
    assert "`signed_prescription`" in bloquea and "`delivery_date`" not in bloquea
    accion = {c: n["action"] for n in _lee(salida.path)["notices"] for c in n["fields"]}
    assert (accion["signed_prescription"], accion["delivery_date"]) == ("block", "warn")

    # Con todo puesto, o si solo queda un aviso, sí puede salir.
    completo = completa(
        LABORATORIO, dato("work_type", "crown", order=1), dato("work_teeth", ["16"], order=1),
        dato("work_design_standard", True, order=1))
    assert validate(_exporta(tmp_path / "completo", caso, completo).path).distributable
    completo.entries[:] = [e for e in completo.entries if e.field != "delivery_date"]
    con_aviso = _exporta(tmp_path / "aviso", caso, completo).path
    assert _lee(con_aviso)["notices"][0]["fields"] == ["delivery_date"]
    assert validate(con_aviso).distributable


def test_lo_que_nadie_pregunto_sale_por_la_compuerta_y_viaja(
        tmp_path: Path, caso: dict[str, Any]) -> None:
    """La medicación dice «Sintrom», y nadie contestó si toma algo que frene la coagulación."""
    f = ficha(dato("medication", "Sintrom 4 mg"), purpose=TRATAMIENTO, consent=[TRATAMIENTO])
    salida = _exporta(tmp_path / "caso", caso, f)
    [sin_comprobar] = [m for m in salida.hitl_reasons if "sin comprobar" in m]
    assert "Fármacos que frenan la coagulación" in sin_comprobar and "INR" in sin_comprobar
    avisos = {(c, n["state"]) for n in _lee(salida.path)["notices"] for c in n["fields"]}
    for campo in ("bleeding_drug", "bone_drug", "diabetes"):
        assert {(campo, "blank"), (campo, "unchecked")} <= avisos
    # En una segunda opinión, de la especialidad depende casi todo lo que bloquea.
    f = ficha(dato("diagnosis", "Periodontitis"), purpose=OPINION, consent=[OPINION])
    avisos = _lee(_exporta(tmp_path / "encias", caso, f).path)["notices"]
    assert ("block", ["specialty"], "blank") in [
        (n["action"], n["fields"], n["state"]) for n in avisos]


def test_una_imagen_que_nadie_dice_que_es_no_cuenta_como_radiografia(
        tmp_path: Path, caso: dict[str, Any]) -> None:
    """El caso lleva un JPG. Puede ser una foto, y con su fecha no basta."""
    [foto] = caso["imagenes"]
    f = ficha(dato("specialty", "endodontics"), dato("image_date", "2026-12", image=foto.name),
              purpose=OPINION, consent=[OPINION])
    avisos = [(n["action"], n["fields"], n.get("targets"))
              for n in _lee(_exporta(tmp_path / "caso", caso, f).path)["notices"]]
    assert ("block", ["image_kind"], None) in avisos
    assert ("warn", ["image_kind"], [{"image": _uri(foto)}]) in avisos
    # De la que viaja y la ficha no nombra se pide también la fecha.
    f = ficha(dato("specialty", "endodontics"), purpose=OPINION, consent=[OPINION])
    salida = _exporta(tmp_path / "otro", caso, f)
    avisos = [(n["action"], n["fields"], n.get("targets")) for n in _lee(salida.path)["notices"]]
    assert ("block", ["image_date"], [{"image": _uri(foto)}]) in avisos
    # La compuerta dice cuál es por su huella, y no por el nombre que le puso la clínica.
    [falta] = [m for m in salida.hitl_reasons if m.startswith("a la ficha le falta")]
    assert "imagen sha256:" in falta and "Garcia" not in falta


@pytest.mark.parametrize("campo", ["implant_serial", "implant_udi"])
def test_un_numero_de_serie_obliga_a_declarar_identificado(
        tmp_path: Path, caso: dict[str, Any], campo: str) -> None:
    f = ficha(dato("tooth_status", "implant", tooth="46"), dato(campo, "SN-00012345", tooth="46"),
              purpose=TRATAMIENTO, consent=[TRATAMIENTO])
    salida = _exporta(tmp_path / "caso", caso, f)
    assert read_manifest(salida.path).phi_state is PHIState.IDENTIFIED
    assert not validate(salida.path).distributable
    assert any("phi_state: identified" in m and f"`{campo}`" in m for m in salida.hitl_reasons)

    def miente(m: dict[str, Any]) -> None:
        m["phi_state"] = "pseudonymized"

    informe = validate(_cambia(salida.path, tmp_path / "b.uos", manifiesto=miente))
    assert [e.code for e in informe.errors] == ["UOS-E-017p"]
    # Con el nombre comercial y el lote basta, y así puede salir seudonimizado.
    lote = ficha(dato("implant_product", "X", tooth="46"), dato("implant_lot", "L1", tooth="46"))
    assert read_manifest(_exporta(tmp_path / "lote", caso, lote).path).phi_state is (
        PHIState.PSEUDONYMIZED)


@pytest.mark.parametrize("entrada", [
    dato("symptoms", "La paciente Ana, tel. 600 000 000", reviewed=False),
    dato("shade_stump", "ND3", order=1, scale="la del Dr. Pérez"),
])
def test_lo_escrito_a_mano_sin_revisar_no_sale_como_distribuible(
        tmp_path: Path, caso: dict[str, Any], entrada: RecordEntry) -> None:
    urgente = dato("priority", "urgent")  # para que no bloquee nada más
    for revisado in (False, True):
        f = ficha(urgente, entrada.model_copy(update={"reviewed": revisado}),
                  purpose=TRATAMIENTO, consent=[TRATAMIENTO])
        informe = validate(_exporta(tmp_path / f"caso{revisado}", caso, f).path)
        assert informe.distributable is revisado, informe.not_distributable_because


@pytest.mark.parametrize("entrada", [
    dato("shade_stump", "Ana García López, 600 000 000", order=1, scale="IPS"),
    dato("pain_intensity", "García", scale="EVA"),
    dato("diagnosis_code", "snomed|García-López"),
    dato("visit_reason", "La paciente Ana García " + "x" * 2000),
    dato("lesion_photo", "Garcia Lopez lesion.jpg", lesion=1),
    dato("image_date", "ayer", image="Garcia Lopez lesion.jpg"),
    dato("symptoms", "Dolor", source_ref="Garcia Lopez informe.pdf"),
])
def test_un_error_no_deja_nada_del_paciente_en_la_cuarentena(
        tmp_path: Path, caso: dict[str, Any], entrada: RecordEntry) -> None:
    cuarentena = tmp_path / "cuarentena"
    salida = UOSExportAgent(None, quarantine_dir=cuarentena).export(
        _snapshot(), tmp_path / "caso", ficha=ficha(entrada), **caso)
    assert not salida.ok and f"`{entrada.field}`" in salida.detail
    [guardado] = cuarentena.glob("*.json")
    assert "Garc" not in guardado.read_text(encoding="utf-8") + salida.detail


def test_sin_permiso_para_ese_uso_no_se_declara(tmp_path: Path, caso: dict[str, Any]) -> None:
    """El formato no deja emitir para lo que el paciente no permitió: se dice, no se inventa."""
    f = ficha(dato("terms_of_use", "Solo este estudio"), purpose=INVESTIGACION,
              consent=[TRATAMIENTO])
    salida = _exporta(tmp_path / "caso", caso, f)
    m = read_manifest(salida.path)
    assert m.purpose_of_use is None
    assert m.subject.consent is not None and m.subject.consent.scope == [TRATAMIENTO]
    assert any("`consent` no dice" in x for x in salida.hitl_reasons)
    assert any("`consent_scope`" in x for x in salida.hitl_reasons)


def test_cada_entrada_conserva_su_id_en_la_version_siguiente(
        tmp_path: Path, caso: dict[str, Any]) -> None:
    propia = "5f0c3f0e-0f3b-4b52-9d0e-2f3f0a7f2c11"
    v1 = ficha(dato("visit_reason", "Dolor"), dato("allergy", "Látex", id=propia))
    antes = _lee(_exporta(tmp_path / "caso", caso, v1).path)["entries"]
    v2 = ficha(dato("sex", "female"), dato("visit_reason", "Ya no duele"),
               dato("allergy", "Látex y penicilina", id=propia))
    segunda = _exporta(tmp_path / "caso", caso, v2)
    assert validate(segunda.path).version == 2
    ahora = {e["field"]: e for e in _lee(segunda.path)["entries"]}
    for vieja in antes:
        assert ahora[vieja["field"]]["id"] == vieja["id"]
    assert ahora["allergy"]["id"] == propia
    assert ahora["visit_reason"]["value"] == "Ya no duele"
    assert len({e["id"] for e in ahora.values()}) == len(ahora)


def test_lo_personal_no_viaja_y_el_texto_sin_revisar_se_dice(
        tmp_path: Path, caso: dict[str, Any]) -> None:
    f = ficha(dato("visit_reason", "Viene con su madre, Ana", personal=True),
              dato("symptoms", "Dolor", reviewed=None), dato("sex", "female"))
    salida = _exporta(tmp_path / "caso", caso, f)
    entradas = {e["field"]: e for e in _lee(salida.path)["entries"]}
    assert "visit_reason" not in entradas
    assert entradas["symptoms"]["reviewed"] is False
    assert "reviewed" not in entradas["sex"]
    [aviso] = [w for w in validate(salida.path).warnings if w.check == "17p"]
    assert "1 texto(s) libre(s) sin revisar" in aviso


def test_dos_fotos_iguales_no_pierden_respuestas(tmp_path: Path, caso: dict[str, Any]) -> None:
    """Se nombran por su contenido, así que las dos pasan a ser la misma."""
    copia = tmp_path / "copia.jpg"
    copia.write_bytes(caso["imagenes"][0].read_bytes())
    caso["imagenes"].append(copia)
    f = ficha(*(dato("image_date", f"2026-0{i}-10", image=x.name)
                for i, x in enumerate(caso["imagenes"], 1)))
    salida = UOSExportAgent(None).export(_snapshot(), tmp_path / "caso", ficha=f, **caso)
    assert not salida.ok and "el mismo contenido" in salida.detail


def test_el_cbct_del_caso_se_puede_nombrar_y_el_programa_dice_que_lo_es(
        tmp_path: Path, caso: dict[str, Any]) -> None:
    serie = synthetic.write_dicom_series(tmp_path / "ct", np.zeros((4, 4, 4)), (.5, .5, .5))
    for corte in serie.glob("*.dcm"):
        ds = pydicom.dcmread(corte)
        ds.PatientName = ""
        ds.save_as(corte)
    snapshot = _snapshot()
    snapshot.provenance.transform = RigidTransform(
        rotation=(1., 0., 0., 0.), translation=(0., 0., 0.), rms_mm=.4)
    f = ficha(dato("specialty", "endodontics"), dato("image_date", "2026-11", image="cbct"),
              dato("diagnosis", "Lesión en la punta", source_ref="cbct"),
              purpose=OPINION, consent=[OPINION])
    salida = _exporta(tmp_path / "caso", caso, f, snapshot=snapshot, cbct=serie)

    [volumen] = [a.uri for a in read_manifest(salida.path).assets if a.kind is AssetKind.VOLUME]
    doc = _lee(salida.path)
    entradas = {e["field"]: e for e in doc["entries"]}
    assert entradas["image_date"]["target"] == {"image": volumen}
    assert entradas["diagnosis"]["source_ref"] == volumen
    tipo = entradas["image_kind"]
    assert (tipo["value"], tipo["target"], tipo["author"]) == (
        "cbct", {"image": volumen}, "software")
    # En endodoncia vale como radiografía. De la foto falta que alguien diga qué es.
    [falta] = [n for n in doc["notices"] if n["fields"] == ["image_kind"]]
    assert (falta["action"], falta["targets"]) == ("warn", [{"image": _uri(caso["imagenes"][0])}])


def test_el_cbct_que_no_viaja_no_se_confunde_con_otra_imagen(
        tmp_path: Path, caso: dict[str, Any]) -> None:
    f = ficha(dato("image_kind", "photo", image="1"), dato("image_kind", "cbct", image="cbct"),
              dato("diagnosis", "Canino incluido", source_ref="cbct"))
    salida = _exporta(tmp_path / "caso", caso, f)
    entradas = _lee(salida.path)["entries"]
    assert {e["target"]["image"]: e["value"] for e in entradas if e["field"] == "image_kind"} == {
        "1": "photo", "2": "cbct"}
    # `source_ref` es la `uri` de un asset, y ese no está: no se puede escribir, y se avisa.
    assert not any("source_ref" in e for e in entradas)
    assert any("saca del CBCT `diagnosis`" in m for m in salida.hitl_reasons)


def test_una_imagen_que_no_va_en_el_caso_se_dice(tmp_path: Path, caso: dict[str, Any]) -> None:
    """La ficha puede hablar de una radiografía que no se adjunta, y quien lo envía lo ve."""
    foto = caso["imagenes"][0].name
    for entradas, cuantas in (((dato("image_kind", "cbct", image="cbct"),
                                dato("image_date", "2026-12-01", image="cbct"),
                                dato("image_kind", "panoramic", image="1")), 2),
                              ((dato("image_kind", "photo", image=foto),), 0)):
        motivos = _exporta(tmp_path / "caso", caso, ficha(*entradas)).hitl_reasons
        assert [m for m in motivos if "no van en el caso" in m] == [
            f"la ficha describe {cuantas} imagen(es) que no van en el caso: "
            "quien lo reciba sabrá que existen y no las tendrá"][:cuantas]


def test_el_manifiesto_dice_de_cada_imagen_lo_que_dice_la_ficha(
        tmp_path: Path, caso: dict[str, Any]) -> None:
    rx = tmp_path / "Garcia rx.jpg"
    rx.write_bytes(b"\xff\xd8\xff\xe0 radiografia")
    caso["imagenes"].append(rx)
    f = ficha(dato("image_kind", "periapical", image=rx.name),
              dato("image_teeth", ["16", "17"], image=rx.name),
              dato("image_kind", "photo", image=caso["imagenes"][0].name))
    salida = _exporta(tmp_path / "caso", caso, f)
    vistas = {a.uri: (a.projection.type, a.projection.fdi_targets)
              for a in read_manifest(salida.path).assets if a.projection}
    assert vistas == {_uri(caso["imagenes"][0]): ("intraoral_photo", []),
                      _uri(rx): ("periapical", ["16", "17"])}


def test_antes_de_empezar_se_dice_que_fichero_no_es_del_caso() -> None:
    """Lo que ya es la `uri` de un asset se mira al escribir. Una carpeta de la clínica no lo es."""
    f = ficha(dato("diagnosis", "Caries", source_ref="clinical/observations.json"),
              dato("symptoms", "Dolor", source_ref="sha256:" + "0" * 64),
              dato("image_kind", "cbct", image="cbct"), dato("image_kind", "photo", image="a.jpg"),
              dato("lesion_photo", "fotos/Ana Garcia.jpg", lesion=1))
    assert unknown_files(f, ["a.jpg"]) == ["`lesion_photo` (lesion 1)"]


def test_se_puede_nombrar_cualquier_asset_del_caso(tmp_path: Path, caso: dict[str, Any]) -> None:
    """La norma dice «la `uri` de un asset», y los que viajan dentro no se llaman por su huella."""
    snapshot = _snapshot(_obs(caso["informes"][0], "24", Hallazgo.CARIES))
    f = ficha(dato("diagnosis", "Caries", source_ref="clinical/observations.json"),
              dato("upper_arch_file", "scene/scene.glb"))
    salida = _exporta(tmp_path / "caso", caso, f, snapshot=snapshot)
    assert not [w for w in validate(salida.path).warnings if w.check == "17p"]

    # Otro programa puede llevar la foto dentro, y la ficha tiene que poder hablar de ella.
    foto = caso["imagenes"][0].read_bytes()

    def dentro(m: dict[str, Any]) -> None:
        [a] = [a for a in m["assets"] if a["id"] == "asset.img_000"]
        a |= {"uri": "images/img_000.jpg", "external": False}

    informe = validate(_cambia(
        salida.path, tmp_path / "b.uos", manifiesto=dentro, mas={"images/img_000.jpg": foto},
        registro=lambda doc: doc["entries"].append({
            "id": "5f0c3f0e-0f3b-4b52-9d0e-2f3f0a7f2c11", "field": "image_kind",
            "status": "known", "value": "photo", "target": {"image": "images/img_000.jpg"}})))
    assert informe.valid, informe.errors


def test_lo_que_ya_se_sabe_rellena_y_dice_de_donde_sale(
        tmp_path: Path, caso: dict[str, Any]) -> None:
    informe = caso["informes"][0]
    snapshot = _snapshot(
        _obs(informe, "24", Hallazgo.CARIES),
        _obs(informe, "25", Hallazgo.CARIES, Derivation.INFERRED),
        _obs(informe, "36", Hallazgo.AUSENTE))
    lista = {"source": "informe", "source_refs": [_uri(caso["informes"][0])],
             "states": {"14": "absent", "15": "present", "17": "not_examined", "46": "implant"}}
    f = ficha(dato("tooth_status", "present", tooth="36"), purpose=TRATAMIENTO)
    salida = _exporta(tmp_path / "caso", caso, f, snapshot=snapshot, denticion=lista)

    puesto = {(e["field"], (e.get("target") or {}).get("tooth")): e
              for e in _lee(salida.path)["entries"]}
    assert puesto[("tooth_status", "14")]["value"] == "missing"
    assert puesto[("tooth_status", "46")]["value"] == "implant"
    assert puesto[("tooth_status", "17")]["status"] == "not_asked"
    assert puesto[("caries", "24")]["author"] == "software"
    assert puesto[("caries", "24")]["source_ref"] == _uri(caso["informes"][0])
    # La fecha del informe viaja con su dato, en `observations.json`.
    assert "observed" not in puesto[("caries", "24")]
    # Lo que propuso un modelo se queda en `derived/`, y donde no coinciden viaja lo de la persona.
    assert ("caries", "25") not in puesto
    assert puesto[("tooth_status", "36")]["author"] == AuthorRole.DENTIST
    [choca] = [m for m in salida.hitl_reasons if " 36 " in m]
    assert "SÍ la ficha" in choca and "NO el informe" in choca


def test_lo_que_no_se_puede_comparar_se_avisa_como_antes(
        tmp_path: Path, caso: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Si la pieza está o no lo mira `uos.contradicciones` en el contenedor. Lo que ahí no llega, o
    lo que se queda sin mirar porque falla, no se puede callar."""
    snapshot = _snapshot(_obs(caso["informes"][0], "36", Hallazgo.AUSENTE),
                         _obs(caso["informes"][0], "37", Hallazgo.AUSENTE))
    # Sin las etiquetas del escaneo la lista no viaja: nadie la puede comparar después.
    lista = {"source": "persona", "source_refs": [], "states": {"46": "absent", "47": "implant"}}
    f = ficha(*(dato("tooth_status", "present", tooth=p) for p in ("36", "46", "47")),
              dato("tooth_status", status="not_asked", tooth="37"))

    def avisa(carpeta: str) -> list[str]:
        salida = _exporta(tmp_path / carpeta, caso, f, snapshot=snapshot, denticion=lista)
        return [p for p in ("36", "37", "46", "47")
                if any(f"`tooth_status` (tooth {p})" in m for m in salida.hitl_reasons)]

    assert avisa("normal") == ["37", "46", "47"]  # la 36 la dice la comparación

    def falla(_: Path) -> None:
        raise KeyError("x")

    monkeypatch.setattr("uos.agente.compare_sources", falla)
    assert avisa("falla") == ["36", "37", "46", "47"]


@pytest.mark.parametrize(("sitio", "choca"), [
    ({}, True), ({"arch": "upper"}, True), ({"sextant": "upper_right"}, True),
    ({"tooth": "16"}, True), ({"arch": "lower"}, False), ({"tooth": "16", "surface": "M"}, False),
])
def test_sin_caries_choca_con_la_del_informe_si_habla_de_esa_pieza(
        tmp_path: Path, caso: dict[str, Any], sitio: dict[str, Any], choca: bool) -> None:
    snapshot = _snapshot(_obs(caso["informes"][0], "16", Hallazgo.CARIES))
    f = ficha(dato("caries", status="absent", **sitio))
    salida = _exporta(tmp_path / "caso", caso, f, snapshot=snapshot)
    assert any("`caries` (tooth 16)" in m for m in salida.hitl_reasons) is choca
    # Donde chocan viaja lo de la persona, y no las dos cosas.
    caries = [e["status"] for e in _lee(salida.path)["entries"] if e["field"] == "caries"]
    assert caries == (["absent"] if choca else ["absent", "known"])


@pytest.mark.parametrize(("otro_informe", "lista", "persona", "hay_caries", "avisa"), [
    (True, None, None, False, False),
    (False, "absent", None, False, True), (False, "implant", None, False, True),
    (False, None, {"value": "missing"}, False, False),
    (False, None, {"value": "implant"}, False, False),
    (True, "present", None, False, False),                 # chocan: en la duda, no
    (True, None, {"status": "not_asked"}, False, False),   # la persona no lo ha mirado
    (True, "absent", {"value": "present"}, True, False),   # lo ha mirado: el diente está
    (True, None, {"value": "retained_root"}, True, False),  # en un resto de raíz cabe una caries
    (False, "present", None, True, False), (False, "not_examined", None, True, False),
])
def test_no_se_apunta_una_caries_donde_no_hay_diente(
        tmp_path: Path, caso: dict[str, Any], otro_informe: bool, lista: str | None,
        persona: dict[str, str] | None, hay_caries: bool, avisa: bool) -> None:
    """Un informe viejo ve la caries y uno nuevo da la pieza por perdida: la ficha salía con las dos
    cosas, y quien la lee trata un diente que no está."""
    viejo = caso["informes"][0]
    nuevo = tmp_path / "Garcia informe nuevo.pdf"
    nuevo.write_bytes(b"%PDF-1.4 otro")
    caso["informes"].append(nuevo)
    dicho = [_obs(viejo, "24", Hallazgo.CARIES), _obs(viejo, "25", Hallazgo.CARIES)]
    if otro_informe:
        dicho.append(_obs(nuevo, "24", Hallazgo.AUSENTE))
    piezas = lista and {"source": "persona", "source_refs": [], "states": {"24": lista}}
    f = ficha(*([dato("tooth_status", tooth="24", **persona)] if persona else []))
    for orden in (dicho, dicho[::-1]):
        salida = _exporta(tmp_path / f"caso-{orden is dicho}", caso, f,
                          snapshot=_snapshot(*orden), denticion=piezas)
        caries = {e["target"]["tooth"] for e in _lee(salida.path)["entries"]
                  if e["field"] == "caries"}
        assert caries == ({"24", "25"} if hay_caries else {"25"})
        # Sin las etiquetas del escaneo la lista no viaja y nadie la comparará: se dice aquí.
        assert any("`caries` (tooth 24)" in m for m in salida.hitl_reasons) is avisa


def test_una_nota_personal_no_calla_lo_que_dice_el_caso(
        tmp_path: Path, caso: dict[str, Any]) -> None:
    """No viaja, así que para quien recibe el caso no está: no contesta por el informe."""
    snapshot = _snapshot(_obs(caso["informes"][0], "16", Hallazgo.CARIES))
    f = ficha(dato("caries", status="absent", personal=True, source_ref="cbct"),
              dato("caries", status="absent", personal=True, tooth="16"))
    salida = _exporta(tmp_path / "caso", caso, f, snapshot=snapshot)
    [caries] = _lee(salida.path)["entries"]
    assert (caries["value"], caries["author"]) == (True, "software")
    assert not any("`caries`" in m for m in salida.hitl_reasons)


def test_quitar_la_inferencia_conserva_la_ficha(tmp_path: Path, caso: dict[str, Any]) -> None:
    salida = _exporta(tmp_path / "caso", caso, ficha(dato("sex", "female")))
    limpio = remove_inference(salida.path, tmp_path / "limpio.uos")
    assert _lee(limpio) == _lee(salida.path)


# ── El validador ───────────────────────────────────────────────────────────────────────
def _cambia(uos: Path, destino: Path, registro: Any = None, manifiesto: Any = None,
            mas: dict[str, bytes] | None = None) -> Path:
    """El contenedor con un cambio y las huellas al día: lo raro es solo lo que se cambia."""
    with zipfile.ZipFile(uos) as z:
        dentro = {n: z.read(n) for n in z.namelist() if not n.startswith("provenance/")}
    dentro |= mas or {}
    m = json.loads(dentro["manifest.json"])
    m["provenance"] = {"chain": None, "prev_manifest_sha256": None}
    if registro:
        doc = json.loads(dentro[RECORD])
        registro(doc)
        dentro[RECORD] = json.dumps(doc).encode()
        [asset] = [a for a in m["assets"] if a["uri"] == RECORD]
        asset |= {"sha256": hashlib.sha256(dentro[RECORD]).hexdigest(),
                  "bytes": len(dentro[RECORD])}
    if manifiesto:
        manifiesto(m)
    with zipfile.ZipFile(destino, "w") as z:
        for nombre, crudo in {"manifest.json": json.dumps(m).encode(), **dentro}.items():
            z.writestr(nombre, json.dumps(m).encode() if nombre == "manifest.json" else crudo)
    return destino


def _pone(**cambios: Any) -> Any:
    return lambda doc: doc["entries"][0].update(cambios)


@pytest.mark.parametrize(("registro", "porque"), [
    (_pone(value="desconocido"), "uno de: female"),
    (_pone(field="patient_name"), "no está en el catálogo"),
    (_pone(id=None), "no lleva `id`"),
    (_pone(personal=True), "lo personal no viaja"),
    (_pone(author="model"), "derived/"),
    (_pone(source_ref="Garcia informe.pdf"), "por la `uri` de su asset"),
    (_pone(field="image_kind", value="photo", target={"image": "sha256:" + "0" * 64}),
     "por la `uri` de su asset"),
    (_pone(field="lesion_photo", value="1", target={"lesion": 1}), "un fichero del caso"),
    (_pone(risk="high"), "no tiene la forma"),
    (lambda doc: doc.pop("conventions"), "en gingival_margin, overbite, overjet, tooth:"),
    (lambda doc: doc["conventions"].pop("tooth"), "en tooth:"),
    (lambda doc: doc["conventions"].update(gingival_margin="negative when the gum has receded"),
     "en gingival_margin:"),
    (lambda doc: doc.update(vocabulary={"patient": "x"}), "no tiene la forma"),
    (lambda doc: doc["notices"][0].update(fields=["patient_name"]), "no están en el catálogo"),
    (lambda doc: doc["notices"][0].update(source=["un libro"]), "no tiene la forma"),
    (_pone(value=None), "no tiene la forma"),
    (lambda doc: doc.update(consent=["treatment"]), "`consent` no viaja aquí"),
    (lambda doc: doc.update(purpose="research"), "sus avisos son de otro envío"),
])
def test_un_record_que_no_encaja_invalida_el_contenedor(
        tmp_path: Path, caso: dict[str, Any], registro: Any, porque: str) -> None:
    f = ficha(dato("sex", "female"), purpose=TRATAMIENTO, consent=[TRATAMIENTO])
    bueno = _exporta(tmp_path / "caso", caso, f).path
    assert validate(_cambia(bueno, tmp_path / "igual.uos", lambda doc: None)).valid
    informe = validate(_cambia(bueno, tmp_path / "malo.uos", registro))
    assert {e.code for e in informe.errors} == {"UOS-E-017p"}
    assert any(porque in e for e in informe.errors), informe.errors
    assert not any("Garcia" in x for x in (*informe.errors, *informe.warnings))


def test_el_fichero_y_la_extension_van_juntos(tmp_path: Path, caso: dict[str, Any]) -> None:
    bueno = _exporta(tmp_path / "caso", caso, ficha(dato("sex", "female"))).path

    def sin_extension(m: dict[str, Any]) -> None:
        del m["extensions"]["uos_record"]
        m["extensions_used"].remove("uos_record")

    informe = validate(_cambia(bueno, tmp_path / "a.uos", manifiesto=sin_extension))
    assert {e.code for e in informe.errors} == {"UOS-E-017p"}
    # Una versión que aquí no se conoce no se da ni por buena ni por mala.
    informe = validate(_cambia(
        bueno, tmp_path / "b.uos",
        manifiesto=lambda m: m["extensions"]["uos_record"].update(version="1.1")))
    assert informe.valid
    assert any("no se comprueba" in w for w in informe.warnings if w.check == "17p")


def test_el_esquema_generado_acepta_lo_que_escribimos(
        tmp_path: Path, caso: dict[str, Any]) -> None:
    """Se genera del código y no se publica todavía. Comprueba la forma, y que el campo exista."""
    esquema = esquema_de_la_ficha()
    f = ficha(dato("work_type", "crown", order=1), dato("allergy", status="absent"),
              dato("probing_depth", 5, tooth="16", site="B"), purpose=LABORATORIO)
    doc = _lee(_exporta(tmp_path / "caso", caso, f).path)
    jsonschema.validate(doc, esquema)
    doc["entries"][0]["field"] = "patient_name"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(doc, esquema)


def test_callar_los_avisos_no_es_decir_que_no_falta_nada(
        tmp_path: Path, caso: dict[str, Any]) -> None:
    """Un encargo sin receta firmada y sin `notices` salía listo para enviar."""
    encargo = ficha(dato("work_type", "crown", order=1), purpose=LABORATORIO,
                    consent=[LABORATORIO])
    bueno = _exporta(tmp_path / "caso", caso, encargo).path
    callada = validate(_cambia(bueno, tmp_path / "a.uos", registro=lambda d: d.pop("notices")))
    assert callada.valid and not callada.distributable
    assert any("nadie ha mirado qué le falta" in x for x in callada.not_distributable_because)
    # Con la lista vacía, quien la escribió dice que lo miró. Ningún control lo vuelve a mirar.
    vacia = validate(_cambia(bueno, tmp_path / "b.uos",
                             registro=lambda d: d.update(notices=[])))
    assert vacia.valid and vacia.distributable
    # Sin saber para qué es el envío no se mira, y el escritor no dice que no falte nada.
    sin_destino = _exporta(tmp_path / "c", caso, ficha(dato("sex", "female")))
    assert "notices" not in _lee(sin_destino.path)
    assert any("no se ha comprobado qué le falta" in x for x in sin_destino.hitl_reasons)


# ── El fichero que se rellena a mano ───────────────────────────────────────────────────
def test_una_ficha_a_mano_ignora_la_ayuda_y_los_huecos(tmp_path: Path) -> None:
    ruta = tmp_path / "ficha.json"
    doc = {"_ayuda": "x", "schema": "uos-record/1.0", "entries": [
        {"field": "sex", "_pregunta": "Sexo", "value": "female", "status": None},
        {"field": "allergy", "_pregunta": "Alergia", "value": None, "status": None,
         "reviewed": False},
        {"field": "medication", "value": None, "status": "absent", "reviewed": False}]}
    ruta.write_text(json.dumps(doc), encoding="utf-8")
    assert [(e.field, e.status) for e in read_record(ruta).entries] == [
        ("sex", "known"), ("medication", "absent")]
    doc["entries"][0]["value"] = "mujer"
    ruta.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="uno de: female"):
        read_record(ruta)
