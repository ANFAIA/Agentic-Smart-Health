"""El error de una medida y el borde de un diente que corrigió una persona.

Qué escribe el exportador, qué rechaza el validador y qué contesta `uos.consulta`.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from core_schemas import (
    AuthorRole,
    Derivation,
    MeasurementError,
    Medida,
    Modality,
    Provenance,
    TwinSnapshot,
)
from uos import UOSExportAgent, read_manifest, remove_inference, validate
from uos.clinico import OBSERVATIONS
from uos.consulta import Caso
from uos.derivados import SEGMENTACION_META, LabelCorrection, ModelOutput, meta_segmentacion

BANCO = Path(__file__).parents[3] / "fixtures" / "uos-0.4"
INFERIDA = "derived/clinical_003.json"
REPETIDA = "Se midió tres veces"
ERRORES = {
    "TORS": MeasurementError(kind="accuracy", value=1.5, method="Contra un patrón calibrado"),
    "ASIM": MeasurementError(kind="precision", value=None, method="Solo se pudo medir una vez"),
    "POC": None,
    "resalte (overjet)": MeasurementError(kind="precision", value=0.42, method=REPETIDA),
}
CORRECCIONES: dict[str, dict[str, Any]] = {
    "17": {"by": "dentist", "date": "2026-11-04", "vertices_changed": 9,
           "source": "Curvas trazadas sobre el escaneo"},
    "27": {"by": "technician", "date": "2026-11-05", "vertices_changed": 4,
           "source": "Repintado en /home/clinica/Nombre Apellido/bordes.json"},
}


class _Almacen:
    """La malla que habría dejado la ingesta, con seis vértices por diente."""

    etiquetas = np.repeat([0, 16, 17, 27], 6)

    def load(self, _ref: str) -> dict[str, np.ndarray]:
        n = len(self.etiquetas)
        puntos = np.random.default_rng(0).normal(0, 5, (n, 3))
        return {"positions": puntos, "faces": np.arange(n, dtype="int32").reshape(-1, 3)}


def _medida(nombre: str, error: MeasurementError | None) -> Medida:
    modelo = ({"derivation": Derivation.INFERRED, "model": "c3"} if "resalte" in nombre
              else {"derivation": Derivation.DETERMINISTIC})
    return Medida(nombre=nombre, valor=2.5, unidad="mm", error=error, provenance=Provenance(
        source_file="x", modality=Modality.REPORT, agent="a@1", confidence=0.9, **modelo))


def _exporta(carpeta: Path, medidas: list[Medida] | None = None, **mas: Any) -> Path:
    malla = carpeta / "scan.stl"
    malla.write_bytes(b"solid sintetico")
    salida = UOSExportAgent(_Almacen()).export(
        TwinSnapshot(
            acquisition_id="a1", timestamp=datetime(2026, 12, 1, tzinfo=UTC),
            gaussian_field_ref="sha256:0", surface_ref="sha256:1",
            medidas=medidas or [_medida(*m) for m in ERRORES.items()],
            provenance=Provenance(source_file="x", modality=Modality.MESH, agent="a@0")),
        carpeta / "caso", pseudonimo="P-1", malla=malla, etiquetas_ios=_Almacen.etiquetas, **mas)
    assert salida.ok, salida.detail
    return salida.path


@pytest.fixture(scope="module")
def caso(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _exporta(tmp_path_factory.mktemp("caso"), estado_etiquetas="changed",
                    correcciones=CORRECCIONES)


def _lee(ruta: Path, nombre: str) -> Any:
    with zipfile.ZipFile(ruta) as z:
        return json.loads(z.read(nombre))


def _con(origen: Path, destino: Path, nombre: str, cambia: Callable[[Any], Any]) -> Path:
    """El mismo contenedor con otro contenido en uno de sus JSON, y el manifiesto al día."""
    with zipfile.ZipFile(origen) as z:
        entradas = {n: z.read(n) for n in z.namelist() if not n.startswith("provenance/")}
    doc, m = json.loads(entradas[nombre]), json.loads(entradas["manifest.json"])
    cambia(doc)
    entradas[nombre] = json.dumps(doc).encode()
    m["provenance"] = {"chain": None, "prev_manifest_sha256": None}
    for asset in m["assets"]:
        if asset["uri"] == nombre:
            asset.update(sha256=hashlib.sha256(entradas[nombre]).hexdigest(),
                         bytes=len(entradas[nombre]))
    entradas["manifest.json"] = json.dumps(m).encode()
    with zipfile.ZipFile(destino, "w") as z:
        for n, crudo in entradas.items():
            z.writestr(n, crudo)
    return destino


def _errores(ruta: Path) -> list[tuple[str, str]]:
    return [(e.code, str(e)) for e in validate(ruta).errors]


# --- Lo que se escribe ------------------------------------------------------------------------ #
def test_el_error_viaja_en_los_tres_casos_y_el_que_nadie_declaro_no_lleva_nada(caso: Path) -> None:
    medidas = [*_lee(caso, OBSERVATIONS)["measurements"], *_lee(caso, INFERIDA)["measurements"]]
    assert {m["name"]: m.get("error", "sin declarar") for m in medidas} == {
        "TORS": {"kind": "accuracy", "value": 1.5, "method": "Contra un patrón calibrado"},
        "ASIM": {"kind": "precision", "value": None, "method": "Solo se pudo medir una vez"},
        "POC": "sin declarar",
        "resalte (overjet)": {"kind": "precision", "value": 0.42, "method": REPETIDA}}
    assert _errores(caso) == []


@pytest.mark.parametrize("con_la_de_abajo", [True, False])
def test_una_medida_hecha_en_los_escaneos_nombra_los_que_estan_en_el_caso(
    con_la_de_abajo: bool, tmp_path: Path,
) -> None:
    """La mordida sale de dos arcadas y el caso puede llevar una. No se nombraba ninguna."""
    from analysis_agents.mordida import Mordida, como_medidas

    (informe := tmp_path / "informe.txt").write_text("sin hallazgos")
    (abajo := tmp_path / "scan_lower.obj").write_bytes(b"v 0 0 0")
    escaneos = tuple(hashlib.sha256(x).hexdigest() for x in (b"solid sintetico", b"v 0 0 0"))
    ruta = _exporta(tmp_path, como_medidas(
        Mordida(resalte_mm=2.5, solapamiento_mm=2.0, error_resalte_mm=0.4,
                error_solapamiento_mm=0.3, por_incisivo={11: (2.1, 2.0), 21: (2.9, 2.0)}),
        escaneos=escaneos, modelo="c3", confianza=0.9),
        informes=[informe, abajo] if con_la_de_abajo else [informe])

    assets = {a.id: a for a in read_manifest(ruta).assets}
    [medida] = [a for a in assets.values() if a.uri.startswith("derived/clinical_")]
    meta = _lee(ruta, medida.sidecar_uri)
    suyas = ["asset.ios", "asset.doc_001"] if con_la_de_abajo else ["asset.ios"]
    assert meta["source_assets"] == medida.derived_from == suyas
    assert meta["source_status"] == ("resolved" if con_la_de_abajo else "unresolved")
    # Y de cada fichero se dice lo que es: uno de texto salía como PDF.
    assert assets["asset.doc_000"].media_type == "text/plain"
    if con_la_de_abajo:
        assert assets["asset.doc_001"].media_type == "model/obj"


def test_la_correccion_viaja_con_las_etiquetas_y_sigue_siendo_capa_3(caso: Path,
                                                                     tmp_path: Path) -> None:
    meta = _lee(caso, SEGMENTACION_META)
    assert meta["model_output"] == "changed" and meta["regulatory"]["layer"] == 3
    assert meta["corrections"]["17"] == CORRECCIONES["17"]
    # Lo escribe una persona, y una ruta puede llevar el nombre del paciente.
    assert meta["corrections"]["27"]["source"] == "Repintado en (ruta omitida)"
    [asset] = [a for a in read_manifest(caso).assets if a.sidecar_uri == SEGMENTACION_META]
    assert asset.regulatory.layer == 3
    # Quitar la inferencia se la lleva entera, también lo que corrigió la persona. El error de lo
    # transcrito sigue en la versión siguiente.
    sin = remove_inference(caso, tmp_path / "sin.uos")
    with zipfile.ZipFile(sin) as z:
        assert not any(n.startswith("derived/") for n in z.namelist())
    assert _lee(sin, OBSERVATIONS) == _lee(caso, OBSERVATIONS)


def test_sin_declarar_nada_el_sidecar_es_el_de_siempre() -> None:
    def meta(**mas: Any) -> dict[str, Any]:
        return meta_segmentacion(np.array([0, 11, 11]), asset_origen="asset.scene", modelo="m",
                                 version=None, **mas)

    for nada in ({}, {"estado": None, "correcciones": None}, {"correcciones": {}}):
        assert not {"model_output", "corrections"} & meta(**nada).keys()
    assert meta(estado="unverifiable")["model_output"] == "unverifiable"


def test_quien_corrige_es_un_papel_de_los_que_ya_tiene_el_formato_y_es_una_persona() -> None:
    papeles = set(LabelCorrection.model_fields["by"].annotation.__args__)
    assert papeles == set(AuthorRole) - {AuthorRole.SOFTWARE, AuthorRole.MODEL}


# --- Lo que se rechaza ------------------------------------------------------------------------ #
@pytest.mark.parametrize("error", [
    {"kind": "precision", "value": -0.1, "method": "x"},
    {"kind": "trueness", "value": 0.1, "method": "x"},
    {"kind": "precision", "value": "0.1", "method": "x"},
    {"kind": "precision", "value": True, "method": "x"},
    {"kind": "precision", "value": 0.1, "method": " "},
    {"kind": "precision", "value": 0.1},
    {"kind": "precision", "method": "x"},
    {"value": 0.1, "method": "x"},
    {"kind": "precision", "value": 0.1, "method": "x", "unit": "cm"},
    0.1, None, [], {}])
@pytest.mark.parametrize("donde", [OBSERVATIONS, INFERIDA])
def test_un_error_que_no_lo_es_invalida_el_caso(caso: Path, tmp_path: Path, donde: str,
                                                error: Any) -> None:
    """También vacío: `null` no dice si se intentó. Para no declararlo, no se escribe."""
    def rompe(doc: dict) -> None:
        doc["measurements"][0]["error"] = error

    [(codigo, mensaje)] = _errores(_con(caso, tmp_path / "roto.uos", donde, rompe))
    assert codigo == "UOS-E-017r"
    assert donde in mensaje and "measurements/0" in mensaje


def test_el_error_de_otra_version_de_la_capa_clinica_no_se_juzga(caso: Path,
                                                                 tmp_path: Path) -> None:
    def cambia(doc: dict) -> None:
        doc["schema"] = "uos-clinical/3.0"
        doc["measurements"][0]["error"] = {"kind": "otra cosa"}

    assert _errores(_con(caso, tmp_path / "otra.uos", OBSERVATIONS, cambia)) == []


@pytest.mark.parametrize(("cambio", "dice"), [
    ({"16": {**CORRECCIONES["17"], "by": "model"}}, "16 no vale: by"),
    ({"16": {**CORRECCIONES["17"], "by": "Dra. Nombre Apellido"}}, "16 no vale: by"),
    ({"16": {**CORRECCIONES["17"], "date": "04/11/2026"}}, "16 no vale: date"),
    ({"16": {**CORRECCIONES["17"], "source": ""}}, "16 no vale: source"),
    ({"16": {**CORRECCIONES["17"], "vertices_changed": 0}}, "16 no vale: vertices_changed"),
    ({"16": {**CORRECCIONES["17"], "vertices_changed": 25}}, "más vértices de los que hay"),
    ({"16": {**CORRECCIONES["17"], "name": "x"}}, "16 no vale: name"),
    ({"16": {"by": "dentist"}}, "16 no vale: date"),
    ({"16": "un dentista"}, "16 no vale"),
    ({"38": CORRECCIONES["17"]}, "corrige 38, que no está en sus etiquetas"),
    ({"0": CORRECCIONES["17"]}, "corrige 0, que no está en sus etiquetas"),
    ({"Nombre Apellido": CORRECCIONES["17"]}, "corrige algo que no es un código FDI"),
    ({}, "al menos uno"), ([], "al menos uno"), (None, "al menos uno")])
def test_una_correccion_que_no_encaja_con_sus_etiquetas_invalida_el_caso(
        caso: Path, tmp_path: Path, cambio: Any, dice: str) -> None:
    roto = _con(caso, tmp_path / "roto.uos", SEGMENTACION_META,
                lambda doc: doc.update(corrections=cambio))
    [(codigo, mensaje)] = _errores(roto)
    assert codigo == "UOS-E-017s" and dice in mensaje
    assert "Apellido" not in mensaje


@pytest.mark.parametrize(("estado", "dice"), [
    ("unchanged", "son las que escribió el modelo"), ("touched", "`model_output` no es"),
    (None, "`model_output` no es")])
def test_el_estado_de_las_etiquetas_tiene_que_existir_y_cuadrar(
        caso: Path, tmp_path: Path, estado: str | None, dice: str) -> None:
    roto = _con(caso, tmp_path / "roto.uos", SEGMENTACION_META,
                lambda doc: doc.update(model_output=estado))
    [(codigo, mensaje)] = _errores(roto)
    assert codigo == "UOS-E-017s" and dice in mensaje


def test_unas_etiquetas_en_otro_formato_se_comprueban_con_lo_que_dice_su_sidecar(
        caso: Path, tmp_path: Path) -> None:
    def con(corregida: str) -> Path:
        def cambia(doc: dict) -> None:
            doc["encoding"] = {"dtype": "nrrd"}
            doc["corrections"] = {corregida: CORRECCIONES["17"] | {"vertices_changed": 10**6}}

        return _con(caso, tmp_path / f"{corregida}.uos", SEGMENTACION_META, cambia)

    # De un volumen con etiquetas no se sabe cuántas hay; que la 38 no está, sí.
    assert "UOS-E-017s" not in {c for c, _ in _errores(con("17"))}
    assert "UOS-E-017s" in {c for c, _ in _errores(con("38"))}


# --- Lo que se contesta ----------------------------------------------------------------------- #
def _medidas(caso_: Caso) -> dict[str, Any]:
    respuesta = caso_.resumen()
    return {respuesta.texto_de_terceros.textos[d.textos["name"]]: d
            for b in respuesta.bloques.values() for d in b.datos if d.campo == "medida"}


def test_una_medida_se_da_con_su_error_y_dice_de_que_clase_es(caso: Path) -> None:
    abierto = Caso(caso)
    medidas = _medidas(abierto)
    assert {n: d.valor.get("error", "nada") for n, d in medidas.items()} == {
        "TORS": {"value": 1.5, "kind": "accuracy"}, "ASIM": {"value": None, "kind": "precision"},
        "POC": "nada", "resalte (overjet)": {"value": 0.42, "kind": "precision"}}
    assert "exactitud" in medidas["TORS"].avisos[0]
    assert "no se conoce" in medidas["ASIM"].avisos[0]
    assert medidas["POC"].avisos == []
    assert "precisión" in medidas["resalte (overjet)"].avisos[0]
    assert "di de qué clase es" in abierto.resumen().al_contestar

    # Con su identificador se vuelve a la medida, y ahí sí va cómo se calculó, como texto ajeno.
    resalte = medidas["resalte (overjet)"]
    entera = abierto.valor(resalte.id)
    [dato] = entera.bloques["informe_inferido"].datos
    assert dato.valor == resalte.valor
    assert entera.texto_de_terceros.textos[dato.textos["error"]] == REPETIDA
    assert REPETIDA not in abierto.resumen().model_dump_json()


def test_de_un_diente_se_dice_si_una_persona_corrigio_su_borde(caso: Path) -> None:
    abierto = Caso(caso)
    p17 = abierto.pieza("17")
    [dato] = [d for d in p17.bloques["segmentacion"].datos if d.campo == "borde corregido"]
    assert dato.valor == {"by": "dentist", "date": "2026-11-04", "vertices_changed": 9}
    assert dato.id.endswith("#/corrections/17") and dato.capa == 3
    assert "una persona (dentista)" in dato.avisos[0]
    assert p17.texto_de_terceros.textos[dato.textos["source"]] == CORRECCIONES["17"]["source"]
    [otra_vez] = abierto.valor(dato.id).bloques["segmentacion"].datos
    assert otra_vez == dato

    # Los demás son del modelo, y no hay nada que decir de ellos.
    p16 = abierto.pieza("16").bloques["segmentacion"].datos
    assert [(d.campo, d.avisos) for d in p16 if d.campo != "recorte"] == [("etiqueta", [])]
    resumen = abierto.resumen().bloques["segmentacion"]
    # En el resumen, con quién lo corrigió al lado: sin eso, un modelo dijo que otro modelo.
    assert {que: [p[:2] for p in piezas] for que, piezas in resumen.piezas.items()} == {
        "borde corregido (lo corrigió el dentista el 4 de noviembre de 2026)": ["17"],
        "borde corregido (lo corrigió el técnico el 5 de noviembre de 2026)": ["27"]}
    assert resumen.motivo == ""


@pytest.mark.parametrize(("estado", "dice"), [
    ("changed", "Alguien cambió estas etiquetas"), ("unverifiable", "No se puede comprobar"),
    ("unchanged", None), (None, None)])
def test_sin_correccion_declarada_se_dice_lo_que_se_sabe_de_las_etiquetas(
        tmp_path: Path, estado: str | None, dice: str | None) -> None:
    abierto = Caso(_exporta(tmp_path, estado_etiquetas=estado))
    resumen = abierto.resumen().bloques["segmentacion"]
    [etiqueta] = [d for d in abierto.pieza("17").bloques["segmentacion"].datos
                  if d.campo == "etiqueta"]
    if dice is None:
        assert resumen.motivo == "" and etiqueta.avisos == []
        assert etiqueta.quien_lo_dice.endswith("no consta que nadie lo revisara")
    else:
        assert resumen.motivo.startswith(dice) and etiqueta.avisos == [resumen.motivo]
        assert etiqueta.quien_lo_dice == "lo vio un modelo en el escaneo"
    assert resumen.piezas == {}


def test_si_no_se_puede_comprobar_lo_corregido_consta_y_lo_demas_no(tmp_path: Path) -> None:
    abierto = Caso(_exporta(tmp_path, estado_etiquetas="unverifiable", correcciones=CORRECCIONES))
    avisos = {p: [d.avisos for d in abierto.pieza(p).bloques["segmentacion"].datos
                  if d.campo == "etiqueta"] for p in ("16", "17")}
    assert avisos["17"] == [[]] and "No se puede comprobar" in avisos["16"][0][0]


def test_los_estados_del_formato_son_los_que_escribe_la_comprobacion() -> None:
    from analysis_agents import correccion

    assert set(ModelOutput.__args__) == {
        correccion.IGUALES, correccion.CAMBIADAS, correccion.SIN_COMPROBAR}


def test_un_contenedor_de_antes_contesta_sin_nombrar_nada_de_esto() -> None:
    abierto = Caso(BANCO / "valid.uos")
    dicho = abierto.resumen().model_dump_json() + abierto.pieza("16").model_dump_json()
    assert not any(x in dicho for x in ("`error`", "su error", "corregi", "estas etiquetas"))
