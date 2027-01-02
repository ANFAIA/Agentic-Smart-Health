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
from typing import Any, NamedTuple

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
    Acquisition,
    AssetKind,
    Deidentification,
    Extension,
    PHIState,
    PurposeOfUse,
    Registration,
    Regulatory,
)

CASO = "urn:uuid:00000000-0000-4000-8000-000000000001"
INFORME, OTRO, ESCANEO, TAC = (f"sha256:{x * 64}" for x in "abce")
HOY = date(2026, 12, 20)
IOS, CBCT = "frame.ios_master", "frame.cbct"
ARRIBA, ABAJO = ({c: 20 for c in ARCO[x] if c[1] != "8"} for x in ("upper", "lower"))


# ── Escribir un caso a mano ────────────────────────────────────────────────────────────
def dato(campo: str, valor: Any, **kw: Any) -> RecordEntry:
    c = CATALOG[campo]
    sitio = {k: kw.pop(k) for k in list(kw) if k in RecordTarget.model_fields}
    return RecordEntry(field=campo, value=valor, status="known", target=RecordTarget(**sitio),
                       **({"observed": HOY, "author": "dentist", "unit": c.unit or None,
                           "reviewed": True if c.type == "text" else None} | kw))


def dice(pieza: str, *hallazgos: str, ref: str = INFORME, el: str | None = "2026-12-01",
         modelo: bool = False, sin_capa: bool = False, **valores: Any) -> dict[str, Any]:
    """Lo que un informe dice de una pieza."""
    marca = {**({} if sin_capa else {"regulatory": {"layer": 3 if modelo else 1}}),
             "source_ref": ref, "observed": el,
             "derivation": "inferred" if modelo else "deterministic"}
    return {"fdi": pieza, **{k: {"value": v, **marca} for k, v in valores.items()},
            "findings": {"value": [{"display": h, "provenance": marca} for h in hallazgos]}}


def lista(applied: bool = True, conflicts: Iterable[tuple[int, str]] = (),
          primary: dict[str, int] | None = None, **states: str) -> dict[str, Any]:
    """`lista(p36="absent")`."""
    return {"source": "persona", "source_refs": [], "reviewed": True, "applied": applied,
            "states": {k[1:]: v for k, v in states.items()}, "primary_teeth": primary or {},
            "conflicts": [{"fdi": f, "kind": k} for f, k in conflicts]}


class Toma(NamedTuple):
    """Un escaneo con algo más que sus dientes: su visita, su marco, su lista."""

    codigos: dict[str, int]                         # {código: vértices}; vacío, sin numerar
    visita: str = "v1"
    marco: str = IOS
    lista: dict[str, Any] | None = None
    sin_decir: bool = False                         # el sidecar no dice qué códigos hay
    capa: int = 1                                   # 2, si su malla sale de la del primero


def caso(carpeta: Path, *, informe: Iterable[dict[str, Any]] = (),
         modelo: Iterable[dict[str, Any]] = (), ficha: Iterable[RecordEntry] | None = None,
         denticion: dict[str, Any] | None = None, escaneos: Iterable[dict[str, int] | Toma] = (),
         cbct: dict[str, int] | None = None, cbct_el: str | None = None,
         visitas: tuple[str, ...] = ("2026-12-20",),
         ficha_en: str = "v1", informe_en: str = "v1", destino: PurposeOfUse | None = None,
         foto: bool = False, esquema: str = "uos-clinical/2.0", valido: bool = True,
         **manifiesto: Any) -> Path:
    """Un `.uos` con lo que dice cada fuente. De un escaneo bastan sus `{código: vértices}`."""
    extras: dict[str, str | bytes] = {}
    assets: list[Asset] = []

    def fuera(uri: str, id_: str, media: str, kind: AssetKind = AssetKind.DOCUMENT,
              frame: str = IOS, visit: str = "v1", capa: int = 1, el: str | None = None) -> None:
        assets.append(Asset(id=id_, kind=kind, visit=visit, uri=uri, media_type=media, bytes=1,
                            sha256=uri.removeprefix("sha256:"), frame=frame, external=True,
                            acquisition=Acquisition(time=el), regulatory=Regulatory(layer=capa),
                            derived_from=[] if capa == 1 else ["asset.ios"]))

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
    if cbct:
        fuera(TAC, "asset.ct_001", "application/dicom", AssetKind.VOLUME, CBCT, el=cbct_el)
    doc = {"schema": esquema, "regulatory": {"layer": 1}}
    if informe := list(informe):
        dentro("clinical/observations.json", json_de({**doc, "teeth": informe}), "asset.clinical",
               informe_en, kind=AssetKind.DOCUMENT)
    for i, x in enumerate(modelo):
        suyo = json_de({**doc, "regulatory": {"layer": 3}, "teeth": [x]})
        dentro(f"derived/clinical_{i:03d}.json", suyo,
               f"asset.inf_{i}", kind=AssetKind.DOCUMENT, regulatory=Regulatory(layer=3),
               derived_from=["asset.doc_000"], meta={
                   "schema": "uos-clinical-inference/1.0", "model": {"name": "m"},
                   "source_assets": ["asset.doc_000"], "encoding": {"format": "json"}})
    tomas = [x if isinstance(x, Toma) else Toma(x, lista=denticion if k == 0 else None)
             for k, x in enumerate(escaneos)] + ([Toma(cbct, marco=CBCT)] if cbct else [])
    for i, x in enumerate(tomas):
        etiquetas = [int(c) for c, n in x.codigos.items() for _ in range(n)] + [0] * 9
        origen = "asset.ct_001" if x.marco == CBCT else f"asset.ios_{i}" if i else "asset.ios"
        if i and x.marco != CBCT:
            fuera(f"sha256:{i:064}", origen, "model/stl", frame=x.marco, visit=x.visita,
                  capa=x.capa)
        if not x.codigos:
            continue
        meta = meta_segmentacion(
            etiquetas, asset_origen=origen, modelo="m", version=None, denticion=x.lista)
        if x.sin_decir:
            del meta["labels"]
        dentro(f"derived/seg_{i}.bin", codifica_etiquetas(etiquetas), f"asset.seg_{i}", x.visita,
               x.marco, meta, kind=AssetKind.DERIVED_SEG, regulatory=INVESTIGACIONAL,
               derived_from=[origen])
    otros = sorted({x.marco for x in tomas} - {IOS, CBCT})
    extensiones = {}
    if ficha is not None:
        r = ready(Record(schema="uos-record/1.0", purpose=destino, entries=list(ficha)),
                  CASO.removeprefix("urn:uuid:"))
        dentro(RECORD, to_json(r, []), "asset.record", visit=ficha_en, kind=AssetKind.DOCUMENT)
        extensiones["uos_record"] = Extension(name="uos_record", version="1.0", uri=RECORD)
    m = Manifest(**{
        "case_id": CASO, "generator": {"name": "prueba", "version": "0"},
        "created": datetime(2026, 12, 20, 12, tzinfo=UTC), "phi_state": PHIState.IDENTIFIED,
        "subject": Subject(pseudonym="P-1", consent=None if destino is None else {
            "scope": [destino]}), "purpose_of_use": destino,
        "canonical_frame": Frame(id=IOS), "frames": [
            Frame(id=CBCT, anatomical="LPS", dicom_frame_of_reference_uid="2.25.1"),
            *(Frame(id=x) for x in otros)],
        "visits": [Visit(id=f"v{i}", date=v) for i, v in enumerate(visitas, 1)],
        "registrations": [Registration(
            id=f"reg.{x}", source_frame=x, target_frame=IOS, method="manual",
            transform_4x4_row_major=[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
            regulatory=Regulatory(layer=2)) for x in (CBCT, *otros)],
        "assets": assets, "extensions": extensiones, "extensions_used": sorted(extensiones),
        **manifiesto})
    ruta = write_uos(carpeta / "caso.uos", m, [], extras=extras)
    informe_uos = validate(ruta)
    assert informe_uos.valid is valido, informe_uos.errors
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
               if (que := _choque(a, b)) for q in (que, "removed", "side", "half")}
    parejas |= {("lost", a, b) for a, b in product(("report", "record", "list"), repeat=2)}
    parejas |= {("late", a, "report") for a in ("report", "record", "list")}
    parejas |= {("roots", a, b) for a, b in product(("report", "model", "record"), repeat=2)}
    for que, a, b in parejas:
        valen = [r.id for r in RULES.values() if r.question == que and (
            (a in r.a and b in r.b) or (b in r.a and a in r.b))]
        assert len(valen) == 1, (que, a, b, valen)


def test_las_reglas_nombran_fuentes_que_existen_y_se_leen_solas() -> None:
    # Lo que bloquea es una decisión del ADR 008: si cambia aquí, tiene que cambiar allí.
    assert {r.id for r in RULES.values() if r.action == "block"} == {
        "presence-people", "needs-people", "implant-people", "side-people", "area-order",
        "area-file", "date-birth"}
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
    # Una línea por fuente, aunque diga más cosas.
    [c] = halla(tmp_path, informe=[dice("36", "ausente")], ficha=[
        dato("caries", True, tooth="36"), dato("percussion_pain", True, tooth="36")])
    assert c.statements[1].text.endswith("», y 1 más")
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
    # Lo que el modelo ve sin la lista solo choca con ella, aunque un informe diga lo mismo.
    ("presence-seen", "warn", {"list": "NO", "scan": "SÍ"},
     {"informe": [dice("36", "ausente")], "denticion": NO_EN_LA_LISTA, "escaneos": [SIN_36]}),
    ("presence-seen", "warn", {"list": "SÍ", "scan": "NO"},
     {"denticion": lista(p36="present", conflicts=[(36, "present_but_not_found")]),
      "escaneos": [SIN_36]}),
    ("presence-seen", "warn", {"record": "NO", "scan": "SÍ"},
     {"ficha": [dato("tooth_status", "unerupted", tooth="36")], "escaneos": [ABAJO]}),
    ("presence-seen", "warn", {"report": "SÍ", "scan": "NO"},
     {"informe": [dice("36", "restauracion")], "escaneos": [SIN_36]}),
    # El implante que se quitó ya no explica que se vea algo.
    ("presence-seen", "warn", {"record": "NO", "scan": "SÍ"},
     {"escaneos": [ABAJO], "ficha": [dato("implant_diameter", 4.1, tooth="36"),
                                     dato("implant_removed", "2025-05-10", tooth="36")]}),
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
    *(("implant-people", "block", {"list": "IMPLANTE", "record": "DIENTE"},
       {"denticion": lista(p36="implant"), "escaneos": [ABAJO],
        "ficha": [dato("tooth_status", estado, tooth="36")]})
      for estado in ("retained_root", "unerupted")),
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
    # De una extracción y un implante, el diente falta desde la primera.
    ("presence-removed", "warn", {"report": "DIENTE", "record": "IMPLANTE"},
     {"informe": [dice("36", "caries", el="2020-12-01")], "ficha": [
         dato("procedure", "Exodoncia", tooth="36"),
         dato("procedure_date", "2020-05", tooth="36"),
         dato("implant_placed", "2021-03", tooth="36")]}),
    # Tampoco a un niño: la que se quitó no vuelve a salir.
    ("presence-removed", "warn", {"report": "SÍ", "record": "NO"},
     {"informe": [dice("36", "caries")], "ficha": [
         dato("birth_year", 2016), dato("procedure", "Exodoncia", tooth="36"),
         dato("procedure_date", "2025-05-10", tooth="36")]}),
    # Sin la fecha del escaneo, la lista es posterior al informe y anterior a la ficha.
    ("presence-lost", "warn", {"report": "SÍ", "list": "NO", "scan": "NO"},
     {"informe": [dice("36", "caries")], "denticion": lista(p36="absent"), "escaneos": [SIN_36]}),
    ("presence-lost", "warn", {"list": "SÍ", "record": "NO", "scan": "SÍ"},
     {"denticion": SI_EN_LA_LISTA, "escaneos": [ABAJO],
      "ficha": [dato("tooth_status", "missing", tooth="36")]}),
    ("presence-people", "block", {"record": "SÍ", "list": "NO", "scan": "NO"},
     {"denticion": lista(p36="absent"), "escaneos": [SIN_36],
      "ficha": [dato("tooth_status", "present", tooth="36")]}),
    ("presence-lost", "warn", {"record": "SÍ", "list": "NO", "scan": "NO"},
     {"denticion": lista(p36="absent"), "escaneos": [SIN_36], "ficha": [
         dato("procedure", "Endodoncia", tooth="36"), dato("procedure_date", "2019", tooth="36")]}),
    # El puente se apoya en ella: no explica que otro la dé por ausente.
    ("presence-people", "block", {"report": "NO", "record": "SÍ"},
     {"informe": [dice("36", "ausente")], "ficha": [
         dato("tooth_status", "present", tooth="36"),
         dato("restoration_type", "bridge_unit", tooth="36")]}),
    # A los 15 ya había salido, y a un niño no le sale el mismo día.
    ("presence-people", "block", {"report": "NO", "record": "SÍ"},
     {"informe": [dice("36", "ausente", el="2020-10-01")], "ficha": [
         dato("tooth_status", "present", tooth="36"), dato("birth_year", 2005)]}),
    ("presence-people", "block", {"report": "NO", "record": "SÍ"},
     {"informe": [dice("36", "ausente", el=str(HOY))], "ficha": [
         dato("tooth_status", "present", tooth="36"), dato("birth_year", 2020)]}),
    *(("roots-people", "warn", {"report": "", "record": ""},
       {"informe": [dice("36", **cuenta)],
        "ficha": [dato("furcation", "II", tooth="36", entrance="B", scale="Glickman")]})
      for cuenta in ({"n_roots": 1}, {"n_canals": 1})),
    ("roots-people", "warn", {"report": "", "record": ""},
     {"informe": [dice("36", n_roots=2)],
      "ficha": [dato("apical_status", "normal", tooth="36", root="single")]}),
    ("roots-model", "warn", {"report": "", "model": ""},
     {"informe": [dice("36", n_canals=2)], "modelo": [dice("36", modelo=True, n_roots=3)]}),
])
def test_cada_regla_de_una_pieza(tmp_path: Path, regla: str, accion: str, dicen: dict[str, str],
                                 que: dict[str, Any]) -> None:
    [c] = halla(tmp_path, **que)
    assert (c.rules[0], c.action, c.teeth) == (regla, accion, ("36",))
    assert quien(c) == dicen


@pytest.mark.parametrize(("pieza", "regla", "que"), [
    ("13", "presence-late", {"ficha": [
        dato("tooth_status", "present", tooth="13"), dato("birth_year", 1990)]}),
    ("38", "presence-late", {"ficha": [dato("tooth_status", "partially_erupted", tooth="38")]}),
    # El día del escaneo no consta, que es lo normal.
    ("13", "presence-late", {"denticion": lista(p13="present"), "escaneos": [ARRIBA]}),
    # Lo dice otro informe, y ese no se puede corregir.
    ("13", "presence-late", {"informe": [dice("13", "ausente", el="2023-02-01"),
                                         dice("13", "caries", ref=OTRO, el="2025-02-01")]}),
    # La ficha apunta algo y no dice cómo está la pieza: eso sí se puede apuntar.
    ("48", "needs-people", {"ficha": [dato("planned_procedure", "Extracción", tooth="48")]}),
    ("13", "needs-people", {"ficha": [dato("caries", True, tooth="13")]}),
    # El mismo día no ha salido. Un canino de leche tampoco sale tarde, ni las demás.
    ("13", "presence-people", {"informe": [dice("13", "ausente", el=str(HOY))],
                               "ficha": [dato("tooth_status", "present", tooth="13")]}),
    ("53", "presence-people", {"ficha": [dato("tooth_status", "present", tooth="53")]}),
    *((p, "presence-people", {"ficha": [dato("tooth_status", "present", tooth=p)]})
      for p in ("11", "12", "14", "15", "16", "17")),
    # La lista de piezas no es un informe viejo: es de ahora.
    ("13", "presence-people", {"informe": [], "denticion": lista(p13="absent"), "escaneos": [
        {c: n for c, n in ARRIBA.items() if c != "13"}], "ficha": [
            dato("tooth_status", "present", tooth="13")]}),
])
def test_un_canino_o_una_muela_del_juicio_pueden_salir_tarde(
        tmp_path: Path, pieza: str, regla: str, que: dict[str, Any]) -> None:
    """No hay dónde apuntar que ha salido, así que con lo que dice un informe viejo solo avisa."""
    [c] = halla(tmp_path, **{"informe": [dice(pieza, "ausente", el="2023-02-01")], **que})
    assert (c.rules[0], c.action, c.teeth) == (regla, RULES[regla].action, (pieza,))


def test_de_una_extraccion_prevista_se_dice_como_se_aclara(tmp_path: Path) -> None:
    """El informe la da por ausente, y puede quedar la raíz o estar incluida."""
    pide = {"informe": [dice("48", "ausente")]}
    prevista = dato("planned_procedure", "Extracción", tooth="48")
    [c] = halla(tmp_path, **pide, ficha=[prevista])
    assert c.action == "block" and "apuntando en la ficha el estado de la pieza" in c.title
    for estado in ("retained_root", "impacted", "unerupted"):
        ficha = [prevista, dato("tooth_status", estado, tooth="48")]
        assert halla(tmp_path, **pide, ficha=ficha) == []


def test_un_lado_cambiado_es_un_solo_aviso(tmp_path: Path) -> None:
    """La ficha dice que falta la 36 y el informe que la 46: nadie ha perdido dos."""
    [c] = halla(tmp_path, informe=[dice("46", "ausente"), dice("36", "caries")], ficha=[
        dato("tooth_status", "missing", tooth="36"), dato("tooth_status", "present", tooth="46")])
    assert (c.rules[0], c.action, c.teeth) == ("side-people", "block", ("36", "46"))
    assert [c.said(s).split(":")[0] for s in c.statements] == [
        "36 SÍ el informe (2026-12-01)", "36 NO la ficha (2026-12-20)",
        "46 NO el informe (2026-12-01)", "46 SÍ la ficha (2026-12-20)"]


@pytest.mark.parametrize(("ficha", "regla", "dicen"), [
    ([], "side-half", ["36 NO el informe", "46 SÍ el informe", "46 NO la ficha"]),
    # La ficha también habla de la 36, y dice lo mismo que el informe: faltan las dos.
    ([dato("tooth_status", "missing", tooth="36")], "presence-lost",
     ["SÍ el informe", "NO la ficha"]),
], ids=["calla de la 36", "también falta la 36"])
def test_el_lado_puede_estar_cambiado_aunque_la_ficha_calle_de_la_otra(
        tmp_path: Path, ficha: list[RecordEntry], regla: str, dicen: list[str]) -> None:
    """Falta la 36 y en la ficha se apunta la 46: pedir que se apunte una extracción sería peor."""
    [c] = halla(tmp_path, informe=[dice("36", "ausente"), dice("46", "caries")],
                ficha=[dato("tooth_status", "missing", tooth="46"), *ficha])
    assert (c.rules[0], c.action, c.teeth) == (regla, "warn", ("46",))
    assert [c.said(s).split(" (")[0] for s in c.statements] == dicen


@pytest.mark.parametrize(("regla", "teeth", "que"), [
    ("area-order", ("16",), {"ficha": [
        dato("work_type", "crown", order=1), dato("work_teeth", ["16"], order=1)]}),
    ("area-order", (), {"ficha": [dato("splint_arch", "upper", order=1)]}),
    ("area-order", (), {"ficha": [dato("splint_arch", "both", order=1)]}),
    # El 38 suele ser encía: no dice que ese lado esté.
    ("area-order", ("36",), {"ficha": [dato("work_teeth", ["36", "45"], order=1)], "escaneos": [
        {c: 20 for c in ("47", "46", "45", "44", "43", "38")}]}),
    # Una prótesis va donde no hay dientes, pero la arcada tiene que estar.
    ("area-order", ("16", "17"), {"ficha": [dato("work_type", "partial_denture", order=1),
                                            dato("work_teeth", ["16", "17"], order=1)]}),
    # Y solo vale para su encargo: en ese lado también se pide una corona, y no se ve.
    ("area-order", ("34",), {"ficha": [dato("work_type", "partial_denture", order=1),
                                       dato("work_teeth", ["36", "37"], order=1),
                                       dato("work_type", "crown", order=2),
                                       dato("work_teeth", ["34"], order=2)],
                             "escaneos": [{c: 20 for c in ("47", "46", "45", "44", "43")}]}),
    ("area-file", (), {"ficha": [dato("upper_arch_file", ESCANEO),
                                 dato("work_teeth", ["16"], order=1)]}),
    ("area-concern", ("16", "26"), {"ficha": [dato("concern_teeth", ["16", "26", "36"])]}),
    # La otra arcada puede ir aparte. Consta, así que avisa y no bloquea.
    ("area-enclosed", ("16",), {"ficha": [dato("work_teeth", ["16"], order=1),
                                          dato("enclosure", ["upper_arch", "bite"], order=1)]}),
    ("area-enclosed", (), {"ficha": [dato("splint_arch", "both", order=1),
                                     dato("enclosure", ["upper_arch", "lower_arch"], order=1)]}),
    # De la escaneada no dice nada: que se adjunte puede ser este mismo escaneo.
    ("area-order", ("36",), {"ficha": [dato("work_teeth", ["36", "45"], order=1),
                                       dato("enclosure", ["lower_arch"], order=1)],
                             "escaneos": [{c: 20 for c in ("47", "46", "45", "44", "43")}]}),
    ("area-order", ("16", "36"), {"ficha": [dato("work_teeth", ["16", "36"], order=1),
                                            dato("enclosure", ["upper_arch"], order=1)],
                                  "escaneos": [{c: 20 for c in ("47", "46", "45", "44", "43")}]}),
])
def test_lo_que_se_pide_y_no_esta_en_el_escaneo(tmp_path: Path, regla: str, teeth: tuple[str, ...],
                                                que: dict[str, Any]) -> None:
    [c] = halla(tmp_path, **{"escaneos": [ABAJO], **que})
    assert (c.rules, c.teeth, c.action) == ((regla,), teeth, RULES[regla].action)
    assert "abajo" in c.statements[-1].text


def test_de_un_escaneo_sin_numerar_no_se_sabe_la_zona(tmp_path: Path) -> None:
    """Puede ser la otra arcada. Decir que no está escaneada bloquearía un caso que la lleva."""
    pide = [dato("work_teeth", ["16"], order=1)]
    hallado = compare_sources(caso(
        tmp_path, escaneos=[ABAJO, Toma({}, marco="frame.arriba")], ficha=pide))
    assert hallado.contradictions == [] and "sin numerar" in hallado.notes[0]
    # Otra versión de la misma malla no es otro escaneo.
    [c] = halla(tmp_path, escaneos=[ABAJO, Toma({}, capa=2)], ficha=pide)
    assert c.rules == ("area-order",)


@pytest.mark.parametrize(("regla", "que"), [
    ("date-future", {"ficha": [dato("allergy", "Látex", observed=date(2027, 12, 20)),
                               dato("problem_onset", "2027-02")]}),
    ("date-birth", {"ficha": [dato("birth_year", 2020)], "informe": [
        dice("36", "caries", el="2019-05-02"), dice("37", "caries", el="2021-05-02")]}),
    ("date-birth", {"ficha": [dato("birth_year", 2027)]}),
    ("date-future", {"informe": [dice("36", "caries", el="2027-05-02")]}),
    ("date-image", {"cbct": ABAJO, "cbct_el": "2026-11-30T00:00:00Z",
                    "ficha": [dato("image_date", "2026-12-05", image=TAC)]}),
    # El escaneo no trae cuándo se tomó, pero no pudo ser después de escribir el caso.
    ("date-image", {"ficha": [dato("image_date", "2026-12-25", image=ESCANEO)]}),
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
CON_LA_75 = {"75" if c == "35" else c: n for c, n in ABAJO.items()}


@pytest.mark.parametrize("que", [
    pytest.param({**AUSENTE, "escaneos": [ABAJO], "cbct": SIN_36, "ficha": [
        dato("tooth_status", "implant", tooth="36"),
        dato("restoration_type", "crown", tooth="36")]}, id="corona sobre implante"),
    pytest.param({**AUSENTE, "escaneos": [ABAJO], "cbct": SIN_36, "denticion": NO_EN_LA_LISTA,
                  "ficha": [dato("tooth_status", "missing", tooth="36"),
                            dato("restoration_type", "bridge_unit", tooth="36")]}, id="póntico"),
    pytest.param({"escaneos": [ABAJO], "ficha": [
        dato("tooth_status", "missing", tooth="36"), dato("implant_diameter", 4.1, tooth="36")]},
                 id="falta, y hay un implante"),
    pytest.param({"escaneos": [ABAJO], "ficha": [
        dato("procedure", "Exodoncia", tooth="36"), dato("procedure_date", "2020", tooth="36"),
        dato("implant_placed", "2021", tooth="36")]}, id="extraída, y luego un implante"),
    pytest.param({**AUSENTE, "escaneos": [ABAJO], "denticion": SI_EN_LA_LISTA, "ficha": [
        dato("restoration_type", "partial_denture", tooth="36")]}, id="presente, pero postizo"),
    pytest.param({"informe": [dice("36", "restauracion")], "escaneos": [SIN_36], "ficha": [
        dato("restoration_type", "partial_denture", tooth="36")]},
                 id="una prótesis, quitada para escanear"),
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
    pytest.param({"informe": [dice("35", n_roots=1)], "escaneos": [ABAJO], "ficha": [
        dato("tooth_status", "unerupted", tooth="35"),
        dato("tooth_status", "present", tooth="75")]}, id="diente de leche, y el que viene debajo"),
    pytest.param({"escaneos": [CON_LA_75], "ficha": [dato("tooth_status", "present", tooth="75")]},
                 id="diente de leche en las etiquetas"),
    pytest.param({"informe": [dice("75", "caries")], "escaneos": [ABAJO],
                  "ficha": [dato("tooth_status", "missing", tooth="75")]},
                 id="diente de leche que se cayó"),
    pytest.param({"informe": [dice("35", "ausente", el="2025-10-01")], "escaneos": [ABAJO],
                  "ficha": [dato("tooth_status", "present", tooth="35"), dato("birth_year", 2011),
                            dato("image_date", "2026-12-01", image=ESCANEO)]},
                 id="tenía 14 años, y ya ha salido"),
    pytest.param({"informe": [dice("18", "ausente", el="2020-10-01")], "ficha": [
        dato("tooth_status", "present", tooth="18"), dato("birth_year", 2003)]},
                 id="una muela del juicio, después"),
    # Sin alguna fecha, el informe es lo primero: lo normal es que nadie sepa el día del escaneo.
    pytest.param({"informe": [dice("36", "ausente", el="2023-02-01")], "escaneos": [ABAJO],
                  "denticion": lista(p36="present"), "ficha": [dato("birth_year", 2017)]},
                 id="un niño, ya ha salido, y no consta el día del escaneo"),
    pytest.param({"informe": [dice("36", "ausente", el="2026-12-20T09:30:00+00:00")], "ficha": [
        dato("tooth_status", "present", tooth="36", observed=None), dato("birth_year", 2017)]},
                 id="un niño, ya ha salido, y no hay ninguna fecha"),
    pytest.param({"informe": [dice("75", "caries")], "ficha": [
        dato("tooth_status", "missing", tooth="75", observed=None)]},
                 id="diente de leche que se cayó, sin decir cuándo"),
    pytest.param({**AUSENTE, "ficha": [
        dato("planned_procedure", "Endodoncia", tooth="36"),
        dato("planned_procedure_status", "cancelled", tooth="36")]},
                 id="lo que se iba a hacer y se canceló"),
    pytest.param({"escaneos": [ABAJO], "ficha": [dato("tooth_status", "unerupted", tooth="35")]},
                 id="sin salir, y se ve algo: puede ser el de leche"),
    pytest.param({"informe": [dice("33", "ausente")], "cbct": ABAJO, "escaneos": [
        {c: n for c, n in ABAJO.items() if c != "33"}], "ficha": [
            dato("tooth_status", "impacted", tooth="33")]}, id="canino sin salir"),
    pytest.param({**AUSENTE, "escaneos": [ABAJO], "ficha": [
        dato("tooth_status", "retained_root", tooth="36"), dato("caries", True, tooth="36")]},
                 id="resto de raíz"),
    pytest.param({**AUSENTE, "ficha": [
        dato("tooth_status", "present", tooth="36", supernumerary=True)]}, id="supernumerario"),
    pytest.param({**AUSENTE, "ficha": [RecordEntry(
        field="caries", status="absent", target=RecordTarget(tooth="36"))]}, id="sin caries"),
    pytest.param({"cbct": ABAJO, "cbct_el": "2026-11-30T00:00:00Z", "visitas": ("2026-11-30",),
                  "ficha": [dato("image_date", "2026-12-05", image=ESCANEO)]},
                 id="un escaneo de días después del CBCT, que es el que fecha la visita"),
    pytest.param({"ficha": [dato("allergy", "Látex", observed=date(2026, 12, 21))]},
                 id="apuntado pasada la medianoche"),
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
    pytest.param({**AUSENTE, "ficha": [
        dato("planned_procedure", "Extracción de los puntos", tooth="36")]}, id="unos puntos"),
    pytest.param({"informe": [dice("11", n_roots=1)], "ficha": [
        dato("procedure", "Reimplante del 11 tras el golpe", tooth="11")]}, id="reimplante"),
    pytest.param({**AUSENTE, "denticion": lista(p36="not_examined"), "escaneos": [SIN_36]},
                 id="no examinada"),
    pytest.param({"informe": [dice("36", n_roots=2, n_canals=3)], "ficha": [
        dato("apical_status", "normal", tooth="36", root="distal")]}, id="tres conductos"),
    pytest.param({"escaneos": [ABAJO, {c: 20 for c in ARCO["upper"]}],
                  "ficha": [dato("work_teeth", ["16", "36", "75"], order=1)]},
                 id="las dos arcadas"),
    pytest.param({"escaneos": [ABAJO], "ficha": [
        dato("upper_arch_file", OTRO), dato("work_teeth", ["16"], order=1)]},
                 id="la otra arcada, adjunta"),
    pytest.param({"escaneos": [{c: 20 for c in ("47", "46", "45", "44", "43")}], "ficha": [
        dato("tooth_status", "implant", tooth="36"), dato("work_teeth", ["36"], order=1)]},
                 id="un lado sin dientes"),
    pytest.param({"escaneos": [{c: 20 for c in ("47", "46", "45", "44", "43")}], "ficha": [
        dato("work_type", "partial_denture", order=1),
        dato("work_teeth", ["35", "36"], order=1)]}, id="una prótesis para un lado sin dientes"),
    pytest.param({"escaneos": [ABAJO], "foto": True, "ficha": [dato("concern_teeth", ["16"])]},
                 id="hay una foto"),
    pytest.param({"ficha": [dato("birth_year", 2026), dato("problem_onset", "2026")]},
                 id="un bebé"),
])
def test_lo_que_parece_una_contradiccion_y_no_lo_es(tmp_path: Path, que: dict[str, Any]) -> None:
    assert [str(c) for c in halla(tmp_path, **que)] == []


COPIADO_HOY = f"{HOY}T09:30:15.123456+00:00"  # así va en los casos de antes: la del fichero


@pytest.mark.parametrize(("que", "accion"), [
    # Un informe de hace años, copiado hoy: la ficha es posterior aunque el fichero no lo diga.
    ({"informe": [dice("36", "caries", el=COPIADO_HOY)],
      "ficha": [dato("tooth_status", "missing", tooth="36", observed=date(2026, 12, 17))]}, "warn"),
    ({"informe": [dice("36", "caries", el=COPIADO_HOY),
                  dice("36", "ausente", ref=OTRO, el=COPIADO_HOY)]}, "warn"),
    ({"informe": [dice("36", "caries", el=None)], "ficha": [
        dato("tooth_status", "missing", tooth="36", observed=date(2026, 12, 17))]}, "warn"),
    # Con una fecha que aún no ha llegado tampoco se ordena nada.
    ({"informe": [dice("36", "caries", el="2027-06-01")],
      "ficha": [dato("tooth_status", "missing", tooth="36")]}, "warn"),
    # La que trae escrita sí vale, y a un adulto no le salen dientes.
    ({"informe": [dice("36", "caries", el=f"{HOY}T00:00:00+00:00")],
      "ficha": [dato("tooth_status", "missing", tooth="36")]}, "block"),
    ({"informe": [dice("36", "ausente", el=COPIADO_HOY)],
      "ficha": [dato("tooth_status", "present", tooth="36")]}, "block"),
    ({"informe": [dice("36", "ausente", el=None)],
      "ficha": [dato("tooth_status", "present", tooth="36")]}, "block"),
    # Ni aunque el informe lleve su fecha de nacimiento, si era la primera del texto.
    ({"informe": [dice("36", "ausente", el="1986-05-01")], "ficha": [
        dato("tooth_status", "present", tooth="36"), dato("birth_year", 1986)]}, "block"),
    # A un niño le sale lo que faltaba en un informe, no lo que falta en la lista de ahora.
    ({"denticion": lista(p36="absent"), "escaneos": [SIN_36], "ficha": [
        dato("tooth_status", "present", tooth="36"), dato("birth_year", 2017)]}, "block"),
])
def test_la_fecha_del_fichero_no_es_la_del_informe(
        tmp_path: Path, que: dict[str, Any], accion: str) -> None:
    [c] = [c for c in halla(tmp_path, **que) if c.teeth]
    assert (c.action, c.teeth) == (accion, ("36",))


def test_un_fichero_de_1980_no_es_un_informe_de_antes_de_nacer(tmp_path: Path) -> None:
    """Es la fecha que ponen muchos programas de compresión cuando no saben otra."""
    assert halla(tmp_path, ficha=[dato("birth_year", 1995)], informe=[
        dice("36", "caries", el="1979-12-31T23:00:00+00:00")]) == []


# ── Quién habla, y cuándo se calla ─────────────────────────────────────────────────────
def test_una_copia_del_programa_no_es_otra_fuente(tmp_path: Path) -> None:
    """La ficha se rellena con la lista. Cuenta como la lista, y solo si ella no viaja."""
    copia = dato("tooth_status", "missing", tooth="36", author="software", observed=None)
    caries = [dice("36", "caries")]
    [c] = halla(tmp_path, informe=caries, ficha=[copia])
    assert quien(c) == {"report": "SÍ", "list": "NO"}
    assert halla(tmp_path, informe=caries, ficha=[copia], escaneos=[ABAJO],
                 denticion=lista(p35="present")) == []
    [c] = halla(tmp_path, **AUSENTE, ficha=[copia], escaneos=[ABAJO])
    assert quien(c) == {"report": "NO", "scan": "SÍ"}


def test_cada_toma_va_en_su_marco_y_el_escaner_es_el_escaner(tmp_path: Path) -> None:
    """La norma da un marco a cada toma: ni la otra arcada ni la otra visita van en el canónico."""
    [c] = halla(tmp_path, **AUSENTE, escaneos=[ARRIBA, Toma(ABAJO, marco="frame.abajo")],
                ficha=[dato("work_teeth", ["37"], order=1)])
    assert [s.who for s in c.statements] == ["el informe", "el escaneo"]
    assert c.statements[1].path == "derived/seg_1.meta.json#/labels/present/5"
    # La 36 se quitó entre las dos visitas, y cada una trae su escaneo.
    ficha = {"visitas": ("2026-06-01", "2026-12-19"), "ficha_en": "v2",
             "ficha": [dato("tooth_status", "missing", tooth="36")]}
    assert halla(tmp_path, escaneos=[ABAJO, Toma(SIN_36, "v2", "frame.v2")], **ficha) == []
    [c] = halla(tmp_path, escaneos=[ABAJO, Toma(ABAJO, "v2", "frame.v2")], **ficha)
    assert quien(c) == {"record": "NO", "scan": "SÍ"}


def test_un_informe_es_de_su_dia_y_no_de_la_visita_de_su_fichero(tmp_path: Path) -> None:
    """Es de antes de la primera visita, y el fichero que lo cuenta va con la segunda."""
    visitas = {"visitas": ("2026-06-01", "2026-12-19"), "informe_en": "v2", "ficha_en": "v2"}
    [c] = halla(tmp_path, informe=[dice("36", "ausente", el="2026-05-01")], escaneos=[ABAJO],
                **visitas)
    assert quien(c) == {"report": "NO", "scan": "SÍ"}
    # Y si contaba algo de un diente que se quitó entre las dos, no choca con la ficha.
    assert halla(tmp_path, informe=[dice("36", "caries", el="2026-05-01")],
                 ficha=[dato("tooth_status", "missing", tooth="36")], **visitas) == []


def test_cada_arcada_trae_su_lista(tmp_path: Path) -> None:
    [c] = halla(tmp_path, ficha=[dato("tooth_status", "present", tooth="36")], escaneos=[
        Toma(ARRIBA, lista=lista(p16="present")), Toma(SIN_36, lista=lista(p36="absent"))])
    # Y de lo que no enseña se cita el fichero que sí enseña las de los lados.
    assert [s.path for s in c.statements[1:]] == [
        "derived/seg_1.meta.json#/dentition/states/36", "derived/seg_1.meta.json#/labels/present"]


def test_de_la_que_quito_la_lista_no_se_dice_que_no_este(tmp_path: Path) -> None:
    [c] = halla(tmp_path, escaneos=[SIN_36], denticion=NO_EN_LA_LISTA,
                ficha=[dato("tooth_status", "present", tooth="36")])
    assert [c.said(s) for s in c.statements] == [
        "SÍ la ficha (2026-12-20): presente", "NO la lista de piezas: ausente",
        "SÍ el escaneo, sin la lista: el modelo ve ahí un diente"]


def test_unas_etiquetas_de_otro_programa(tmp_path: Path) -> None:
    """La norma deja no repetir los códigos en el sidecar y usar los de los dientes de leche."""
    [c] = halla(tmp_path, informe=[dice("75", "ausente")],
                escaneos=[Toma(CON_LA_75, sin_decir=True)])
    assert quien(c) == {"report": "NO", "scan": "SÍ"}
    assert c.statements[1].path == "derived/seg_0.bin"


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
    # Sin permiso para ese uso, el destino solo consta en la ficha.
    [c] = halla(tmp_path, **AUSENTE, ficha=choca, destino=PurposeOfUse.TRATAMIENTO,
                purpose_of_use=None)
    assert c.action == "warn"


def test_la_compuerta_no_repite_lo_que_otro_agente_ya_dijo(tmp_path: Path) -> None:
    fusion = "FDI 36: el informe lo da por AUSENTE y la segmentación sí lo encontró"
    numerar = "numeración del escáner, cuadrante 3: la lista de piezas da por ausente 36"
    hallado = compare_sources(caso(tmp_path, **AUSENTE, escaneos=[ABAJO]))
    assert review_reasons(hallado, [fusion]) == []
    # Que la confianza sea baja no es decir que se contradigan.
    assert len(review_reasons(hallado, ["FDI 36: confianza 0.50 bajo el umbral", numerar])) == 1
    hallado = compare_sources(caso(tmp_path, escaneos=[SIN_36], denticion=NO_EN_LA_LISTA))
    assert review_reasons(hallado, [numerar]) == []
    # Con el lado cambiado son dos piezas, y tiene que estar dicho de las dos.
    hallado = compare_sources(caso(tmp_path, informe=[dice("46", "ausente"), dice("36", "caries")],
                                   escaneos=[SIN_36]))
    otra = fusion.replace("36", "46")
    assert [len(review_reasons(hallado, x)) for x in ([fusion], [fusion, otra])] == [1, 0]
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


def test_lo_que_se_dedujo_es_de_un_modelo_aunque_venga_con_lo_del_informe(tmp_path: Path) -> None:
    """Ese contenedor no es válido, y aun así no se le atribuye a quien firmó el informe."""
    [hallada] = halla(tmp_path, informe=[dice("36", "ausente", modelo=True, sin_capa=True)],
                      ficha=[dato("tooth_status", "present", tooth="36")], valido=False)
    assert quien(hallada) == {"model": "NO", "record": "SÍ"}


SIN_CAPA = dice("36", "ausente")
SIN_CAPA["findings"]["value"][0]["provenance"]["regulatory"] = {"layer": "Garcia"}


@pytest.mark.parametrize(("salen", "que"), [
    pytest.param(1, {"informe": [SIN_CAPA], "escaneos": [ABAJO]}, id="la capa"),
    pytest.param(0, {"escaneos": [ABAJO], "denticion": lista(
        pGarcia="absent", conflicts=[("Garcia", "absent_but_found")])}, id="una pieza de la lista"),
    pytest.param(0, {"informe": [dice("Garcia", "ausente")], "modelo": [
        dice("Garcia", "caries", modelo=True)]}, id="una pieza del informe"),
])
def test_un_texto_donde_va_otra_cosa_no_sale(
        tmp_path: Path, salen: int, que: dict[str, Any]) -> None:
    """El caso lo pudo escribir otro programa, y ahí puede haber cualquier cosa."""
    hallado = compare_sources(caso(tmp_path, **que))
    assert len(hallado.contradictions) == salen
    assert "Garcia" not in "".join(review_reasons(hallado, []))


def test_lo_que_no_se_sabe_leer_se_dice(tmp_path: Path) -> None:
    hallado = compare_sources(caso(
        tmp_path, **AUSENTE, escaneos=[ABAJO], esquema="uos-clinical/9.0"))
    assert hallado.contradictions == [] and "report" not in hallado.sources
    assert "clinical/observations.json" in hallado.notes[0]


def test_la_regla_de_una_pareja_no_depende_del_orden() -> None:
    a, b = (Statement(f, "", "36", "", "", "", 1) for f in ("scan", "record"))
    assert _regla("presence", a, b) == _regla("presence", b, a) == "presence-seen"
