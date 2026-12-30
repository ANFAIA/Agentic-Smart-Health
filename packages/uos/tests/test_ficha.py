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
    TwinSnapshot,
)
from uos import RECORD, Record, UOSExportAgent, missing, read_manifest, read_record, validate
from uos.auditoria import remove_inference
from uos.consulta import Caso
from uos.esquema import esquema_de_la_ficha
from uos.ficha import CONVENTIONS, problems
from uos.ficha.catalogo import CATALOG, CODES, LEVELS, RULES, SOURCES, SYSTEMS, _campo, cita
from uos.ficha.falta import Falta, facts, notices
from uos.manifiesto import AssetKind, PurposeOfUse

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
    base: dict[str, Any] = {"observed": date(2026, 12, 1), "author": "dentist"}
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
    elegidos = [v.split("|")[0] for v in valores] or list(c.options)[:1]
    return {"value": {
        "text": "un texto", "file": "1", "code": elegidos[0] if elegidos else None,
        "codes": elegidos, "teeth": ["16"], "coding": "snomed|80967001", "date": "2026-12-01",
        "flag": True, "number": c.min if c.min is not None else 1,
    }[c.type]}


#: Un sitio cualquiera de cada clase.
SITIO = {"tooth": "16", "surface": "M", "site": "MB", "root": "palatal", "arch": "upper",
         "sextant": "upper_right", "order": 1, "lesion": 1, "entrance": "B", "image": "1"}


def lo_que(faltas: list[Falta], accion: str) -> set[str]:
    return {f.fields for f in faltas if f.action == accion}


# ── Las tablas ─────────────────────────────────────────────────────────────────────────
def test_cada_fila_del_catalogo_tiene_tipo_nivel_y_fuente() -> None:
    tipos = {"text", "code", "codes", "coding", "number", "grade", "date", "flag", "teeth",
             "file", "attribute", "manifest"}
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
        assert c.type == "number" or not (c.unit or c.min or c.max), c.name
        if c.type == "attribute":
            assert c.name in RecordEntry.model_fields
        else:
            assert c.levels and set(c.levels) <= LEVELS.keys(), c.name
    # `facts` tiene que saber de cada dato que vive en el manifiesto, y de ninguno más.
    del_manifiesto = {c.name for c in CATALOG.values() if c.type == "manifest"}
    assert facts([], lambda _: "", declared=False, consent=[], purpose=LABORATORIO).keys() == (
        del_manifiesto | {"@scan", "@cbct"})


def test_cada_campo_admite_lo_que_dice_y_una_fila_nueva_basta(
        monkeypatch: pytest.MonkeyPatch) -> None:
    """Añadir un campo es añadir una fila en `campos.csv`, sin tocar el código."""
    monkeypatch.setitem(CATALOG, "gum_colour", _campo({
        "name": "gum_colour", "group": "Teeth", "levels": "tooth", "type": "code", "unit": "",
        "min": "", "max": "", "repeat": "", "es": "Color de la encía", "en": "Gum colour",
        "options": "pink: rosa | red: roja", "scales": "", "none": "", "source": "propia"}))
    for c in CATALOG.values():
        if c.type in ("attribute", "manifest"):
            continue
        for nivel in c.levels:
            sitio = {k: SITIO[k] for k in LEVELS[nivel]}
            assert problems(ficha(dato(c.name, **ejemplo(c.name), **sitio))) == [], c.name


def test_cada_regla_nombra_campos_y_valores_que_existen() -> None:
    each = {"tooth", "position", "sextant", "site", "image", "lesion", "neighbor"}
    for r in RULES:
        campos = [n for f in r.fields for n in f.split("|")]
        assert set(r.purposes) <= set(PurposeOfUse) and r.purposes
        assert r.action in ("block", "warn", "remind")
        assert set(campos) <= CATALOG.keys(), r
        assert r.source and all(s.split()[0] in SOURCES for s in r.source), r
        # Una regla sin campo solo dice algo, así que tiene que decirlo en los dos idiomas.
        assert bool(r.fields) != bool(r.es and r.en), r
        assert r.stale in ("", "9 months") or r.stale in CATALOG
        assert set(r.each) <= each or all(re.fullmatch(r"[1-4][1-8]", x) for x in r.each), r
        for n in r.needs:
            assert set(n.split("|")) <= CATALOG[campos[0]].options.keys(), r
        for c in r.when:
            if c.field in ("age", "@scan", "@cbct"):
                continue
            for n in c.field.split("|"):
                validos = {*CATALOG[n].options, "absent", "true"} | {
                    v for vs in CATALOG[n].scales.values() for v in vs}
                assert CATALOG[n].type == "teeth" or set(c.values) <= validos, (r, c)


def test_no_sobra_ninguna_fuente_y_todas_se_pueden_abrir() -> None:
    usadas = {s.split()[0] for x in (*CATALOG.values(), *RULES) for s in x.source}
    assert usadas == SOURCES.keys()
    assert all(re.match(r"https?://\S+$", s["url"]) and s["name"] for s in SOURCES.values())
    # La ley se dice, y de dónde es.
    assert cita("rd1594 art. 1")[0] == "Real Decreto 1594/1994, art. 1 (ley, España)"
    assert "ley" not in cita("bsrd")[0]


def _cuadra_snomed(codigo: str) -> bool:
    """El último dígito de un identificador SNOMED CT es de control (Verhoeff)."""
    f = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4]]
    for i in range(2, 8):
        f.append([f[i - 1][f[1][j]] for j in range(10)])
    c = 0
    for i, digito in enumerate(int(x) for x in reversed(codigo)):
        p = f[i % 8][digito]
        c = ((c + p) % 5 if p < 5 else (c + p - 5) % 5 + 5) if c < 5 else (
            (c - 5 - p) % 5 + 5 if p < 5 else (c - p) % 5)
    return c == 0


def test_cada_codigo_se_refiere_a_algo_del_catalogo() -> None:
    for c in CODES:
        assert c.system in SYSTEMS and c.display, c
        assert c.system != "snomed" or _cuadra_snomed(c.code), c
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
    assert any("se puede leer al revés" in p for p in problems(sin_convenio, container=True))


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


def test_lo_que_no_se_miro_se_puede_decir_de_una_vez() -> None:
    """«No se sondó» es del caso entero; un valor en milímetros, de un punto."""
    f = ficha(dato("gum_screening", "4", sextant="upper_right", scale="BPE"),
              dato("probing_depth", status="not_asked"))
    assert problems(f) == []
    [sondaje] = [x for x in missing(f, OPINION, HECHOS, HOY) if x.fields == "probing_depth"]
    assert (sondaje.action, sondaje.state) == ("warn", "not_asked")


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
            [previa] = [e for e in f.entries if (e.field, e.target) == (campo, t)] or [None]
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
    assert {x.fields: x.values for x in faltas if x.action == "block"} == {
        "work_purpose": (), "shade": (), "metal_ceramic_margin": (), "enclosure": ("lower_arch",)}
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
    assert lo_que(entrena, "block") == comun | {"tooth_status", "author", "terms_of_use"}
    assert lo_que(entrena, "warn") == {"cbct_model"}
    assert any("protección de datos" in str(x) for x in entrena if x.action == "remind")


def test_lo_que_depende_del_contenedor_no_se_da_por_bueno_sin_verlo() -> None:
    faltas = missing(ficha(), INVESTIGACION, None, HOY)
    assert "consent_scope" in lo_que(faltas, "unchecked")
    assert "consent_scope" not in lo_que(faltas, "block")


def test_una_imagen_anterior_al_ultimo_tratamiento_avisa() -> None:
    f = [dato("image_kind", "periapical", image="1"), dato("image_date", "2026-03", image="1"),
         dato("image_teeth", ["16"], image="1")]
    for cuando, avisa in (("2026-02-10", False), ("2026-05-10", True)):
        faltas = missing(ficha(*f, dato("procedure_date", cuando, tooth="16")), TRATAMIENTO,
                         HECHOS, HOY)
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


def test_solo_viajan_los_avisos() -> None:
    faltas = missing(ficha(dato("work_type", "crown", order=1)), LABORATORIO, HECHOS, HOY)
    viajan = notices(faltas)
    assert {"|".join(n.fields) for n in viajan} == lo_que(faltas, "warn")
    assert all(n.source and n.source[0].startswith("http") for n in viajan)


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
    assert ida.keys() < traidas.keys()  # la foto, además, la pone el programa
    assert traidas[("upper_arch_file", None, None)] == ("known", _uri(caso["malla"]))
    assert traidas[("work_teeth", 1, None)] == ("known", ["16"])
    # Lo que ya no falta no se avisa, y los códigos van con su atribución y como propuestos.
    assert doc["notices"] == []
    assert doc["vocabulary"]["mapping"].startswith("proposed")
    # Ningún nombre de fichero viaja: suelen llevar el del paciente.
    with zipfile.ZipFile(salida.path) as z:
        assert not any(b"Garcia" in z.read(n) for n in z.namelist())
    # Quien no conoce la ficha abre el caso igual, y sabe que hay algo que no lee.
    assert "extensiones" in Caso(salida.path).resumen().bloques["sin_leer"].indice


def test_un_hueco_no_invalida_el_bloqueo_sale_por_la_compuerta_y_el_aviso_viaja(
        tmp_path: Path, caso: dict[str, Any]) -> None:
    f = ficha(dato("work_type", "crown", order=1), purpose=LABORATORIO, consent=[LABORATORIO])
    salida = _exporta(tmp_path / "caso", caso, f)
    assert validate(salida.path).valid
    [bloquea] = [m for m in salida.hitl_reasons if m.startswith("a la ficha le falta")]
    assert "`signed_prescription`" in bloquea and "`delivery_date`" not in bloquea
    avisados = {c for n in _lee(salida.path)["notices"] for c in n["fields"]}
    assert "delivery_date" in avisados and "signed_prescription" not in avisados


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


def test_un_fichero_que_no_es_del_caso_para_la_escritura(
        tmp_path: Path, caso: dict[str, Any]) -> None:
    f = ficha(dato("lesion_photo", "otra.jpg", lesion=1))
    salida = UOSExportAgent(None).export(_snapshot(), tmp_path / "caso", ficha=f, **caso)
    assert not salida.ok and "otra.jpg" in salida.detail


def test_lo_que_ya_se_sabe_rellena_y_dice_de_donde_sale(
        tmp_path: Path, caso: dict[str, Any]) -> None:
    informe = str(caso["informes"][0])

    def obs(fdi: str, hallazgo: Hallazgo, derivation: Derivation) -> RegionalObservation:
        return RegionalObservation(
            region_id=fdi, attributes=ClinicalAttributes(hallazgos=[hallazgo]),
            timestamp=datetime(2026, 12, 1, tzinfo=UTC),
            provenance=Provenance(source_file=informe, modality=Modality.REPORT, agent="r@0",
                                  derivation=derivation,
                                  model="m" if derivation is Derivation.INFERRED else None))

    snapshot = _snapshot(
        obs("24", Hallazgo.CARIES, Derivation.DETERMINISTIC),
        obs("25", Hallazgo.CARIES, Derivation.INFERRED),
        obs("36", Hallazgo.AUSENTE, Derivation.DETERMINISTIC))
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
    # Nadie ha leído la fecha del informe, así que no se inventa ninguna.
    assert "observed" not in puesto[("caries", "24")]
    # Lo que propuso un modelo se queda en `derived/`, y donde no coinciden viaja lo de la persona.
    assert ("caries", "25") not in puesto
    assert puesto[("tooth_status", "36")]["author"] == AuthorRole.DENTIST
    [choca] = [m for m in salida.hitl_reasons if " 36 " in m]
    assert "SÍ la ficha" in choca and "NO el informe" in choca


def test_quitar_la_inferencia_conserva_la_ficha(tmp_path: Path, caso: dict[str, Any]) -> None:
    salida = _exporta(tmp_path / "caso", caso, ficha(dato("sex", "female")))
    limpio = remove_inference(salida.path, tmp_path / "limpio.uos")
    assert _lee(limpio) == _lee(salida.path)


# ── El validador ───────────────────────────────────────────────────────────────────────
def _cambia(uos: Path, destino: Path, registro: Any = None, manifiesto: Any = None) -> Path:
    """El contenedor con un cambio y las huellas al día: lo raro es solo lo que se cambia."""
    with zipfile.ZipFile(uos) as z:
        dentro = {n: z.read(n) for n in z.namelist() if not n.startswith("provenance/")}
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
    (_pone(source_ref="Garcia informe.pdf"), "por su contenido"),
    (_pone(field="image_kind", value="photo", target={"image": "sha256:" + "0" * 64}),
     "ningún asset lo declara"),
    (_pone(risk="high"), "no tiene la forma"),
    (lambda doc: doc.pop("conventions"), "se puede leer al revés"),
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
