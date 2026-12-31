"""Las contradicciones entre las fuentes de un caso, leídas de su `.uos`.

Bocas enteras, con el escritor de verdad, las prueba `scripts/benchmark_contradicciones.py`. Aquí
van las tablas, lo que cada regla dice y calla, y contenedores escritos a mano: así entran los que
nuestro escritor no hace, como uno con las dos arcadas escaneadas o con dos visitas.
"""

from __future__ import annotations

import re
import struct
from collections.abc import Iterable
from datetime import UTC, date, datetime
from itertools import product
from pathlib import Path
from typing import Any

import pytest
from core_schemas import (
    Hallazgo,
    Modality,
    Provenance,
    RecordEntry,
    RecordTarget,
    TwinSnapshot,
)
from uos import (
    Asset,
    Frame,
    Manifest,
    Record,
    Subject,
    UOSExportAgent,
    Visit,
    compare_sources,
    validate,
    write_uos,
)
from uos.contenedor import asset_de_bytes, json_de
from uos.contradicciones import RULES, Contradiction, _choque, _regla, review_reasons
from uos.contradicciones.fuentes import DICE, FUENTES, Statement
from uos.derivados import INVESTIGACIONAL, codifica_etiquetas, meta_segmentacion
from uos.ficha import RECORD, ready, to_json
from uos.ficha.catalogo import CATALOG
from uos.ficha.falta import ARCO
from uos.manifiesto import (
    AssetKind,
    Deidentification,
    Extension,
    PHIState,
    PurposeOfUse,
    Registration,
    Regulatory,
)

CASO = "urn:uuid:00000000-0000-4000-8000-000000000001"
INFORME, OTRO, ESCANEO = (f"sha256:{x * 64}" for x in "abc")
HOY = date(2026, 12, 20)
IOS, CBCT = "frame.ios_master", "frame.cbct"
ABAJO = {c: 20 for c in ARCO["lower"] if c[1] != "8"}


# ── Escribir un caso a mano ────────────────────────────────────────────────────────────
def dato(campo: str, valor: Any, **kw: Any) -> RecordEntry:
    c = CATALOG[campo]
    sitio = {k: kw.pop(k) for k in list(kw) if k in RecordTarget.model_fields}
    return RecordEntry(field=campo, value=valor, status="known", target=RecordTarget(**sitio),
                       **({"observed": HOY, "author": "dentist", "unit": c.unit or None,
                           "reviewed": True if c.type == "text" else None} | kw))


def dice(pieza: str, *hallazgos: str, ref: str = INFORME, el: str = "2026-12-01",
         modelo: bool = False, **valores: Any) -> dict[str, Any]:
    """Lo que un informe dice de una pieza."""
    marca = {"regulatory": {"layer": 3 if modelo else 1}, "source_ref": ref, "observed": el,
             "derivation": "inferred" if modelo else "deterministic"}
    return {"fdi": pieza, **{k: {"value": v, **marca} for k, v in valores.items()},
            "findings": {"value": [{"display": h, "provenance": marca} for h in hallazgos]}}


def lista(applied: bool = True, conflicts: Iterable[tuple[int, str]] = (),
          primary: dict[str, int] | None = None, **states: str) -> dict[str, Any]:
    """`lista(p36="absent")`."""
    return {"source": "persona", "source_refs": [], "reviewed": True, "applied": applied,
            "states": {k[1:]: v for k, v in states.items()}, "primary_teeth": primary or {},
            "conflicts": [{"fdi": f, "kind": k} for f, k in conflicts]}


def caso(carpeta: Path, *, informe: Iterable[dict[str, Any]] = (),
         modelo: Iterable[dict[str, Any]] = (), ficha: Iterable[RecordEntry] | None = None,
         denticion: dict[str, Any] | None = None, escaneos: Iterable[dict[str, int]] = (),
         cbct: dict[str, int] | None = None, visitas: tuple[str, ...] = ("2026-12-20",),
         ficha_en: str = "v1", destino: PurposeOfUse | None = None, foto: bool = False,
         esquema: str = "uos-clinical/2.0", **manifiesto: Any) -> Path:
    """Un `.uos` con lo que dice cada fuente. `escaneos` es `{código: vértices}`, uno por malla."""
    extras: dict[str, str | bytes] = {}
    assets: list[Asset] = []

    def fuera(uri: str, id_: str, media: str, kind: AssetKind = AssetKind.DOCUMENT) -> None:
        assets.append(Asset(id=id_, kind=kind, visit="v1", uri=uri, media_type=media, bytes=1,
                            sha256=uri.removeprefix("sha256:"), frame=IOS, external=True))

    def dentro(uri: str, crudo: str | bytes, id_: str, visit: str = "v1", frame: str = IOS,
               meta: dict[str, Any] | None = None, **kw: Any) -> None:
        extras[uri] = crudo
        if meta is not None:
            kw["sidecar_uri"] = re.sub(r"\.\w+$", ".meta.json", uri)
            extras[kw["sidecar_uri"]] = json_de(meta)
        assets.append(asset_de_bytes(
            crudo.encode() if isinstance(crudo, str) else crudo, uri, id_=id_, visit=visit,
            frame=frame, media_type="application/json", **kw))

    fuera(INFORME, "asset.doc_000", "application/pdf")
    fuera(OTRO, "asset.doc_001", "application/pdf")
    fuera(ESCANEO, "asset.ios", "model/stl")
    if foto:
        fuera(f"sha256:{'d' * 64}", "asset.img_000", "image/jpeg", AssetKind.IMAGE2D)
    doc = {"schema": esquema, "regulatory": {"layer": 1}}
    if informe := list(informe):
        dentro("clinical/observations.json", json_de({**doc, "teeth": informe}), "asset.clinical",
               kind=AssetKind.DOCUMENT)
    for i, x in enumerate(modelo):
        dentro(f"derived/clinical_{i:03d}.json", json_de({**doc, "teeth": [x]}),
               f"asset.inf_{i}", kind=AssetKind.DOCUMENT, regulatory=Regulatory(layer=3),
               derived_from=["asset.doc_000"], meta={
                   "schema": "uos-clinical-inference/1.0", "model": {"name": "m"},
                   "source_assets": ["asset.doc_000"], "encoding": {"format": "json"}})
    for i, (codigos, frame, bloque) in enumerate([
            *((x, IOS, denticion if k == 0 else None) for k, x in enumerate(escaneos)),
            *([(cbct, CBCT, None)] if cbct else [])]):
        etiquetas = [int(c) for c, n in codigos.items() for _ in range(n)] + [0] * 9
        dentro(f"derived/seg_{i}.bin", codifica_etiquetas(etiquetas), f"asset.seg_{i}",
               frame=frame, kind=AssetKind.DERIVED_SEG, regulatory=INVESTIGACIONAL,
               derived_from=["asset.ios"], meta=meta_segmentacion(
                   etiquetas, asset_origen="asset.ios", modelo="m", version=None,
                   denticion=bloque))
    extensiones = {}
    if ficha is not None:
        r = ready(Record(schema="uos-record/1.0", entries=list(ficha)),
                  CASO.removeprefix("urn:uuid:"))
        dentro(RECORD, to_json(r, []), "asset.record", visit=ficha_en, kind=AssetKind.DOCUMENT)
        extensiones["uos_record"] = Extension(name="uos_record", version="1.0", uri=RECORD)
    m = Manifest(**{
        "case_id": CASO, "generator": {"name": "prueba", "version": "0"},
        "created": datetime(2026, 12, 20, 12, tzinfo=UTC), "phi_state": PHIState.IDENTIFIED,
        "subject": Subject(pseudonym="P-1", consent=None if destino is None else {
            "scope": [destino]}), "purpose_of_use": destino,
        "canonical_frame": Frame(id=IOS), "frames": [Frame(id=CBCT)],
        "visits": [Visit(id=f"v{i}", date=v) for i, v in enumerate(visitas, 1)],
        "registrations": [Registration(
            id="reg.ct_to_ios", source_frame=CBCT, target_frame=IOS, method="manual",
            transform_4x4_row_major=[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
            regulatory=Regulatory(layer=2))],
        "assets": assets, "extensions": extensiones, "extensions_used": sorted(extensiones),
        **manifiesto})
    ruta = write_uos(carpeta / "caso.uos", m, [], extras=extras)
    informe_uos = validate(ruta)
    assert informe_uos.valid, informe_uos.errors
    return ruta


def halla(carpeta: Path, **kw: Any) -> list[Contradiction]:
    return compare_sources(caso(carpeta, **kw)).contradictions


def quien(c: Contradiction) -> dict[str, str]:
    """`{fuente: lo que contesta}`."""
    return {s.source: s.answer for s in c.statements}


# ── Las tablas ─────────────────────────────────────────────────────────────────────────
def _dichos() -> list[Statement]:
    """Todo lo que puede llegar a decir cada fuente, según `dice.csv` y las etiquetas."""
    s = Statement("", "", "36", "", "", "", 1)
    return [
        *(Statement(f, "", "36", says, "", "", 1, noted=f != "list" and campo not in (
            "ausente", "tooth_status"))
          for (fuente, campo), sus in DICE.items() for _, says, _ in sus if says
          for f in (("report", "model") if fuente == "report" else (fuente,))),
        *(Statement(f, "", s.tooth, says, "", "", 3)
          for f in ("scan", "cbct") for says in ("shown", "not_shown"))]


def test_cada_pareja_de_fuentes_tiene_una_regla_y_solo_una() -> None:
    """Con una pareja sin fila el programa se caería; con dos, valdría la primera que saliera."""
    parejas = {(q, a.source, b.source) for a, b in product(_dichos(), repeat=2)
               if (que := _choque(a, b)) for q in (que, "removed", "side")}
    parejas |= {("lost", a, b) for a, b in product(("report", "record", "list"), repeat=2)}
    parejas |= {("roots", a, b) for a, b in product(("report", "model", "record"), repeat=2)}
    for que, a, b in parejas:
        valen = [r.id for r in RULES.values() if r.question == que and (
            (a in r.a and b in r.b) or (b in r.a and a in r.b))]
        assert len(valen) == 1, (que, a, b, valen)


def test_las_reglas_nombran_fuentes_que_existen_y_se_leen_solas() -> None:
    for r in RULES.values():
        assert r.action in ("block", "warn"), r.id
        assert set(r.a) | set(r.b) <= FUENTES.keys() | {"manifest"}, r.id
        assert r.es[0].isupper() and r.es.endswith("."), r.id
        # Lo que solo dice un modelo avisa: nunca para un caso.
        assert r.action == "warn" or not {"model", "cbct"} & {*r.a, *r.b}, r.id


def test_lo_que_da_a_entender_cada_cosa_apuntada_existe_en_su_sitio() -> None:
    palabras = {"present", "natural", "any", "visible", "replaced", "implant", "missing", "hidden",
                "root"}
    for (fuente, campo), sus in DICE.items():
        for vale, says, es in sus:
            assert says in palabras or (says == "" and (vale or campo == "ph")), (campo, vale)
            assert es or fuente == "record", campo
            if fuente == "record" and CATALOG[campo].type == "text":
                assert vale == "" or re.compile(vale)
            elif fuente == "record" and vale:
                assert set(vale.split()) <= CATALOG[campo].options.keys(), campo
    # Un hallazgo nuevo sin fila no diría nada, y nadie se enteraría.
    assert {c for f, c in DICE if f == "report"} == {*Hallazgo, "ph", "n_roots", "n_canals"}
    assert {c for f, c in DICE if f == "list"} == {"present", "absent", "implant"}


# ── Lo que encuentra ───────────────────────────────────────────────────────────────────
def test_el_caso_del_encargo(tmp_path: Path) -> None:
    """El informe da la 36 por ausente, la ficha le apunta una endodoncia y el escaneo la enseña."""
    ruta = caso(tmp_path, informe=[dice("36", "ausente")], escaneos=[ABAJO],
                ficha=[dato("procedure", "Endodoncia del 36, la hizo Ana", tooth="36")])
    hallado = compare_sources(ruta)
    assert hallado.sources == {"report": 1, "record": 1, "scan": 14}
    [c] = hallado.contradictions
    assert (c.action, c.teeth, c.rules) == ("block", ("36",), ("needs-people", "presence-seen"))
    assert [(s.answer, str(s), s.path, s.layer) for s in c.statements] == [
        ("NO", "el informe (2026-12-01): ausente",
         "clinical/observations.json#/teeth/0/findings/value/0/display", 1),
        ("SÍ", "la ficha: apunta «Tratamiento ya hecho (endodoncia)»",
         "clinical/record.json#/entries/0/value", 1),
        ("SÍ", "el escaneo: la muestra", "derived/seg_0.meta.json#/labels/present/5", 3)]
    # De lo que alguien escribió a mano solo sale la palabra de la tabla.
    assert "Ana" not in str(c)
    # En la compuerta, en una línea, y con lo mismo: quién lo dice, dónde y con qué capa.
    [aviso] = review_reasons(hallado, [])
    assert aviso.startswith("contradicción que hay que aclarar antes de enviar el caso: 36 · ")
    assert ("NO el informe (2026-12-01): ausente "
            "[clinical/observations.json#/teeth/0/findings/value/0/display · capa 1]; ") in aviso


SI_EN_LA_LISTA = lista(p36="present")
NO_EN_LA_LISTA = lista(p36="absent", conflicts=[(36, "absent_but_found")])
SIN_36 = {c: n for c, n in ABAJO.items() if c != "36"}


@pytest.mark.parametrize(("regla", "accion", "dicen", "que"), [
    ("presence-people", "block", {"report": "NO", "record": "SÍ"},
     {"informe": [dice("36", "ausente")], "ficha": [dato("tooth_status", "present", tooth="36")]}),
    ("needs-people", "block", {"report": "NO", "record": "SÍ"},
     {"informe": [dice("36", "ausente")],
      "ficha": [dato("planned_procedure", "Extracción", tooth="36")]}),
    ("needs-people", "block", {"report": "NO", "record": "SÍ"},
     {"informe": [dice("36", "ausente")], "ficha": [
         dato("work_type", "crown", order=1), dato("work_teeth", ["35", "36"], order=1)]}),
    ("needs-model", "warn", {"model": "SÍ", "record": "NO"},
     {"modelo": [dice("36", modelo=True, n_roots=2)],
      "ficha": [dato("tooth_status", "missing", tooth="36")]}),
    ("presence-seen", "warn", {"list": "NO", "scan": "SÍ"},
     {"denticion": NO_EN_LA_LISTA, "escaneos": [SIN_36]}),
    ("presence-seen", "warn", {"list": "SÍ", "scan": "NO"},
     {"denticion": lista(p36="present", conflicts=[(36, "present_but_not_found")]),
      "escaneos": [SIN_36]}),
    ("presence-seen", "warn", {"record": "NO", "scan": "SÍ"},
     {"ficha": [dato("tooth_status", "unerupted", tooth="36")], "escaneos": [ABAJO]}),
    ("presence-models", "warn", {"scan": "SÍ", "cbct": "NO"},
     {"escaneos": [ABAJO], "cbct": SIN_36}),
    ("needs-people", "block", {"report": "SÍ", "record": "NO"},
     {"informe": [dice("36", "caries", el=str(HOY))],
      "ficha": [dato("tooth_status", "missing", tooth="36")]}),
    # Un informe de hace tiempo y un diente que ya no está: lo normal es que se perdiera.
    ("presence-lost", "warn", {"report": "SÍ", "record": "NO"},
     {"informe": [dice("36", "caries")], "ficha": [dato("tooth_status", "missing", tooth="36")]}),
    ("presence-lost", "warn", {"report": "DIENTE", "record": "IMPLANTE"},
     {"informe": [dice("36", n_roots=2)], "ficha": [dato("implant_diameter", 4.1, tooth="36")]}),
    ("implant-people", "block", {"report": "DIENTE", "record": "IMPLANTE"},
     {"informe": [dice("36", n_roots=2, el=str(HOY))], "escaneos": [ABAJO],
      "ficha": [dato("implant_diameter", 4.1, tooth="36")]}),
    ("implant-model", "warn", {"model": "DIENTE", "list": "IMPLANTE"},
     {"modelo": [dice("36", "caries", modelo=True)], "denticion": lista(p36="implant"),
      "escaneos": [ABAJO]}),
    ("presence-removed", "warn", {"report": "SÍ", "record": "NO"},
     {"informe": [dice("36", "caries")],
      "ficha": [dato("procedure", "Exodoncia", tooth="36")]}),
    ("presence-removed", "warn", {"scan": "SÍ", "cbct": "NO", "record": "NO"},
     {"escaneos": [ABAJO], "cbct": SIN_36,
      "ficha": [dato("procedure", "Exodoncia", tooth="36"),
                dato("procedure_date", "2026-12-10", tooth="36")]}),
    ("roots-people", "warn", {"report": "", "record": ""},
     {"informe": [dice("36", n_roots=1)],
      "ficha": [dato("furcation", "II", tooth="36", entrance="B", scale="Glickman")]}),
    ("roots-model", "warn", {"report": "", "model": ""},
     {"informe": [dice("36", n_canals=2)], "modelo": [dice("36", modelo=True, n_roots=3)]}),
])
def test_cada_regla_de_una_pieza(tmp_path: Path, regla: str, accion: str, dicen: dict[str, str],
                                 que: dict[str, Any]) -> None:
    [c] = halla(tmp_path, **que)
    assert (c.rules[0], c.action, c.teeth) == (regla, accion, ("36",))
    assert quien(c) == dicen


def test_un_lado_cambiado_es_un_solo_aviso(tmp_path: Path) -> None:
    """La ficha dice que falta la 36 y el informe que la 46: nadie ha perdido dos."""
    [c] = halla(tmp_path, informe=[dice("46", "ausente"), dice("36", "caries")], ficha=[
        dato("tooth_status", "missing", tooth="36"), dato("tooth_status", "present", tooth="46")])
    assert (c.rules[0], c.action, c.teeth) == ("side-people", "block", ("36", "46"))
    assert [c.said(s).split(":")[0] for s in c.statements] == [
        "36 SÍ el informe (2026-12-01)", "36 NO la ficha (2026-12-20)",
        "46 NO el informe (2026-12-01)", "46 SÍ la ficha (2026-12-20)"]


@pytest.mark.parametrize(("regla", "teeth", "que"), [
    ("area-order", ("16",), {"ficha": [
        dato("work_type", "crown", order=1), dato("work_teeth", ["16"], order=1)]}),
    ("area-order", (), {"ficha": [dato("splint_arch", "upper", order=1)]}),
    ("area-order", (), {"ficha": [dato("splint_arch", "both", order=1)]}),
    ("area-order", ("36",), {"ficha": [dato("work_teeth", ["36", "45"], order=1)],
                             "escaneos": [{c: 20 for c in ("47", "46", "45", "44", "43")}]}),
    ("area-file", (), {"ficha": [dato("upper_arch_file", ESCANEO),
                                 dato("work_teeth", ["16"], order=1)]}),
    ("area-concern", ("16", "26"), {"ficha": [dato("concern_teeth", ["16", "26", "36"])]}),
])
def test_lo_que_se_pide_y_no_esta_en_el_escaneo(tmp_path: Path, regla: str, teeth: tuple[str, ...],
                                                que: dict[str, Any]) -> None:
    [c] = halla(tmp_path, **{"escaneos": [ABAJO], **que})
    assert (c.rules, c.teeth) == ((regla,), teeth)
    assert "abajo" in c.statements[-1].text


@pytest.mark.parametrize(("regla", "que"), [
    ("date-future", {"ficha": [dato("allergy", "Látex", observed=date(2027, 12, 20)),
                               dato("problem_onset", "2027-02")]}),
    ("date-birth", {"ficha": [dato("birth_year", 2020)], "informe": [
        dice("36", "caries", el="2019-05-02"), dice("37", "caries", el="2021-05-02")]}),
    ("date-birth", {"ficha": [dato("birth_year", 2027)]}),
])
def test_fechas_que_no_pueden_ser(tmp_path: Path, regla: str, que: dict[str, Any]) -> None:
    [c] = halla(tmp_path, **que)
    assert c.rules == (regla,) and len(c.statements) == 2
    # Con las fechas movidas para no identificar a nadie, no se pueden mirar.
    hallado = compare_sources(caso(tmp_path, **que, deidentification=Deidentification(
        profile="x", date_shift_days=90)))
    assert hallado.contradictions == [] and "las fechas" in hallado.notes[0]


# ── Lo que parece una contradicción y no lo es ─────────────────────────────────────────
AUSENTE = {"informe": [dice("36", "ausente")]}


@pytest.mark.parametrize("que", [
    pytest.param({**AUSENTE, "escaneos": [ABAJO], "cbct": SIN_36, "ficha": [
        dato("tooth_status", "implant", tooth="36"),
        dato("restoration_type", "crown", tooth="36")]}, id="corona sobre implante"),
    pytest.param({**AUSENTE, "escaneos": [ABAJO], "cbct": SIN_36, "denticion": NO_EN_LA_LISTA,
                  "ficha": [dato("tooth_status", "missing", tooth="36"),
                            dato("restoration_type", "bridge_unit", tooth="36")]}, id="póntico"),
    pytest.param({**AUSENTE, "escaneos": [ABAJO], "denticion": SI_EN_LA_LISTA, "ficha": [
        dato("restoration_type", "partial_denture", tooth="36")]}, id="presente, pero postizo"),
    pytest.param({"informe": [dice("36", "caries")], "ficha": [
        dato("tooth_status", "missing", tooth="36"), dato("procedure", "Exodoncia", tooth="36"),
        dato("procedure_date", "2026-12-10", tooth="36")]}, id="extraída después del informe"),
    pytest.param({"informe": [dice("36", "caries")], "ficha": [
        dato("tooth_status", "missing", tooth="36"), dato("procedure", "Exodoncia", tooth="36"),
        dato("procedure_date", "2026-12-10", tooth="36", item=1)]}, id="la primera, con su número"),
    pytest.param({"informe": [dice("36", "caries")], "escaneos": [ABAJO],
                  "visitas": ("2026-06-01", "2026-12-19"), "ficha_en": "v2",
                  "ficha": [dato("tooth_status", "missing", tooth="36")]},
                 id="extraída entre dos visitas"),
    pytest.param({**AUSENTE, "ficha": [
        dato("procedure", "Endodoncia", tooth="36"), dato("procedure_date", "2019", tooth="36")]},
                 id="tratada hace años y perdida después"),
    pytest.param({"informe": [dice("35", "ausente")], "escaneos": [ABAJO], "cbct": ABAJO, "ficha": [
        dato("tooth_status", "present", tooth="75"), dato("tooth_status", "missing", tooth="35")]},
                 id="diente de leche en su sitio"),
    pytest.param({"escaneos": [ABAJO], "denticion": lista(p35="absent", primary={"75": 35})},
                 id="diente de leche en la lista"),
    pytest.param({"informe": [dice("33", "ausente")], "cbct": ABAJO, "escaneos": [
        {c: n for c, n in ABAJO.items() if c != "33"}], "ficha": [
            dato("tooth_status", "impacted", tooth="33")]}, id="canino sin salir"),
    pytest.param({**AUSENTE, "escaneos": [ABAJO], "ficha": [
        dato("tooth_status", "retained_root", tooth="36"), dato("caries", True, tooth="36")]},
                 id="resto de raíz"),
    pytest.param({**AUSENTE, "ficha": [
        dato("tooth_status", "present", tooth="36", supernumerary=True)]}, id="supernumerario"),
    pytest.param({"informe": [dice("36", ph=6.1)], "ficha": [
        dato("tooth_status", "missing", tooth="36")]}, id="pH donde falta la pieza"),
    pytest.param({**AUSENTE, "escaneos": [{**ABAJO, "36": 1}]}, id="mota"),
    pytest.param({"escaneos": [{**ABAJO, "38": 20}],
                  "ficha": [dato("tooth_status", "missing", tooth="38")]},
                 id="un 8 sobre la encía"),
    pytest.param({"escaneos": [{c: 20 for c in ("47", "46", "45", "44", "43")}],
                  "denticion": lista(p36="present", conflicts=[(36, "present_but_not_found")]),
                  "ficha": [dato("tooth_status", "present", tooth="36")]}, id="escaneo parcial"),
    pytest.param({"informe": [dice("36", "caries")], "ficha": [
        dato("procedure", "Limpieza, sin extracciones", tooth="36")]}, id="lo que no se hizo"),
    pytest.param({**AUSENTE, "denticion": lista(p36="not_examined"), "escaneos": [SIN_36]},
                 id="no examinada"),
    pytest.param({"informe": [dice("36", n_roots=2, n_canals=3)], "ficha": [
        dato("apical_status", "normal", tooth="36", root="distal")]}, id="tres conductos"),
    pytest.param({"escaneos": [ABAJO, {c: 20 for c in ARCO["upper"]}],
                  "ficha": [dato("work_teeth", ["16", "36"], order=1)]}, id="las dos arcadas"),
    pytest.param({"escaneos": [ABAJO], "ficha": [
        dato("upper_arch_file", OTRO), dato("work_teeth", ["16"], order=1)]},
                 id="la otra arcada, adjunta"),
    pytest.param({"escaneos": [{c: 20 for c in ("47", "46", "45", "44", "43")}], "ficha": [
        dato("tooth_status", "implant", tooth="36"), dato("work_teeth", ["36"], order=1)]},
                 id="un lado sin dientes"),
    pytest.param({"escaneos": [ABAJO], "foto": True, "ficha": [dato("concern_teeth", ["16"])]},
                 id="hay una foto"),
    pytest.param({"ficha": [dato("birth_year", 2026), dato("problem_onset", "2026")]},
                 id="un bebé"),
])
def test_lo_que_parece_una_contradiccion_y_no_lo_es(tmp_path: Path, que: dict[str, Any]) -> None:
    assert [str(c) for c in halla(tmp_path, **que)] == []


# ── Quién habla, y cuándo se calla ─────────────────────────────────────────────────────
def test_una_copia_del_programa_no_es_otra_fuente(tmp_path: Path) -> None:
    """La ficha se rellena con la lista. Cuenta como la lista, y solo si ella no viaja."""
    copia = dato("tooth_status", "missing", tooth="36", author="software", observed=None)
    caries = [dice("36", "caries")]
    [c] = halla(tmp_path, informe=caries, ficha=[copia])
    assert quien(c) == {"report": "SÍ", "list": "NO"}
    assert halla(tmp_path, informe=caries, ficha=[copia], escaneos=[ABAJO],
                 denticion=lista(p35="present")) == []
    assert halla(tmp_path, **AUSENTE, ficha=[copia]) == []


def test_dos_informes_se_distinguen(tmp_path: Path) -> None:
    [c] = halla(tmp_path, informe=[dice("36", "ausente"), dice("36", "caries", ref=OTRO)])
    assert [s.who for s in c.statements] == ["el informe 1", "el informe 2"]
    # Lo que un solo informe se contradice a sí mismo no se mira.
    assert halla(tmp_path, informe=[dice("36", "ausente"), dice("36", "caries")]) == []


def test_un_caso_urgente_no_se_bloquea(tmp_path: Path) -> None:
    choca = [dato("tooth_status", "present", tooth="36"), dato("priority", "urgent")]
    for destino, accion in ((PurposeOfUse.TRATAMIENTO, "warn"),
                            (PurposeOfUse.FABRICACION, "block"), (None, "block")):
        [c] = halla(tmp_path, **AUSENTE, ficha=choca, destino=destino)
        assert c.action == accion


def test_la_compuerta_no_repite_lo_que_otro_agente_ya_dijo(tmp_path: Path) -> None:
    fusion = "FDI 36: el informe lo da por AUSENTE y la segmentación sí lo encontró"
    numerar = "numeración del escáner, cuadrante 3: la lista de piezas da por ausente 36"
    hallado = compare_sources(caso(tmp_path, **AUSENTE, escaneos=[ABAJO]))
    assert review_reasons(hallado, [fusion]) == []
    # Que la confianza sea baja no es decir que se contradigan.
    assert len(review_reasons(hallado, ["FDI 36: confianza 0.50 bajo el umbral", numerar])) == 1
    hallado = compare_sources(caso(tmp_path, escaneos=[SIN_36], denticion=NO_EN_LA_LISTA))
    assert review_reasons(hallado, [numerar]) == []
    # Si choca otra fuente más, el aviso va entero.
    hallado = compare_sources(caso(tmp_path, **AUSENTE, escaneos=[ABAJO], ficha=[
        dato("tooth_status", "present", tooth="36")]))
    [aviso] = review_reasons(hallado, [fusion, numerar])
    assert aviso.startswith("contradicción que hay que aclarar") and "la ficha" in aviso


def test_si_la_comparacion_falla_el_contenedor_no_se_pierde(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ya está escrito y es válido. Lo que falta es haberlo mirado, y eso se dice."""
    def falla(_: Path) -> None:
        raise KeyError("Ana Garcia")

    monkeypatch.setattr("uos.agente.compare_sources", falla)
    malla = tmp_path / "escaneo.stl"
    malla.write_bytes(b"UOS".ljust(80, b"\0") + struct.pack("<I", 1) + bytes(50))
    salida = UOSExportAgent(None).export(
        TwinSnapshot(
            acquisition_id="acq-1", timestamp=datetime(2026, 12, 1, tzinfo=UTC),
            gaussian_field_ref="sha256:0",
            provenance=Provenance(source_file="x", modality=Modality.CBCT, agent="a@0")),
        tmp_path / "caso", pseudonimo="P-1", malla=malla)
    assert salida.ok and salida.path is not None and validate(salida.path).valid
    [motivo] = [m for m in salida.hitl_reasons if "comparar las fuentes" in m]
    assert "KeyError" in motivo and "Garcia" not in motivo


def test_lo_que_no_se_sabe_leer_se_dice(tmp_path: Path) -> None:
    hallado = compare_sources(caso(
        tmp_path, **AUSENTE, escaneos=[ABAJO], esquema="uos-clinical/9.0"))
    assert hallado.contradictions == [] and "report" not in hallado.sources
    assert "clinical/observations.json" in hallado.notes[0]


def test_la_regla_de_una_pareja_no_depende_del_orden() -> None:
    a, b = (Statement(f, "", "36", "", "", "", 1) for f in ("scan", "record"))
    assert _regla("presence", a, b) == _regla("presence", b, a) == "presence-seen"
