"""Lo que depende de los números de diente que puso un modelo.

El color de cada pieza va en `derived/` y se va con la inferencia, y la confianza de lo que dice el
informe de cada una se queda sin declarar. Algunos registros los usaron y se quedan, así que el
contenedor sin inferencia lo dice.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from core_schemas import (
    ClinicalAttributes,
    ColorCorona,
    Derivation,
    Hallazgo,
    Medida,
    Modality,
    Provenance,
    RegionalObservation,
    RigidTransform,
    TwinSnapshot,
)
from uos import UOSExportAgent, read_fidelity, read_manifest, remove_inference, validate
from uos.auditoria import open_for_rewrite, rewrite_audit, write_successor
from uos.clinico import OBSERVATIONS, tooth_colours
from uos.consulta import Caso
from uos.procedencia import CHAIN

DEL_COLOR = "derived/clinical_002.json"  # la 000 y la 001 serían de las dos observaciones
PESOS = "b" * 64


class _Almacen:
    """La malla y el campo que habría dejado la ingesta, con seis vértices por diente."""

    etiquetas = np.repeat([0, 16, 17, 27], 6)

    def __init__(self, apariencia: dict[str, Any] | None = None) -> None:
        self.apariencia = apariencia

    def load(self, ref: str) -> dict[str, Any]:
        if self.apariencia is not None and ref == "sha256:2":
            return self.apariencia
        n = len(self.etiquetas)
        return {"positions": np.random.default_rng(0).normal(0, 5, (n, 3)),
                "faces": np.arange(n, dtype="int32").reshape(-1, 3), "origin": np.ones(3)}


def _exporta(carpeta: Path, *, con_informe: bool = True, con_foto: bool = True,
             metodo: str = "crown_edge", otras: Sequence[RegionalObservation] = (),
             medidas: Sequence[Medida] = (), apariencia: dict[str, Any] | None = None,
             **mas: Any) -> Any:
    """Un caso con el pH de la 16 en un informe, y el color de la 16 y de la 17 en una foto."""
    (malla := carpeta / "scan.stl").write_bytes(b"solid sintetico")
    (informe := carpeta / "informe.txt").write_text("Diente 16: pH 5,4")
    (foto := carpeta / "foto.jpg").write_bytes(b"foto")
    color = ColorCorona(
        cervical=(70, 1, 2), medio=(71, 1, 2), incisal=(72, 1, 2), n_pixeles=900,
        foto_sha256=hashlib.sha256(foto.read_bytes()).hexdigest(),
        correccion_iluminacion=(0.6, 0.5, 0.7))

    def obs(pieza: str, **datos: Any) -> RegionalObservation:
        return RegionalObservation(
            region_id=pieza, attributes=ClinicalAttributes(color=color, **datos),
            timestamp=None, provenance=Provenance(
                source_file=str(informe), modality=Modality.REPORT, agent="a@1",
                derivation=Derivation.DETERMINISTIC))

    return UOSExportAgent(_Almacen(apariencia)).export(
        TwinSnapshot(
            acquisition_id="a1", timestamp=datetime(2026, 12, 1, tzinfo=UTC),
            gaussian_field_ref="sha256:0", surface_ref="sha256:1",
            apariencia_ref=None if apariencia is None else "sha256:2",
            regional=[obs("16", **({"ph": 5.4} if con_informe else {})), obs("17"), *otras],
            medidas=list(medidas),
            provenance=Provenance(
                source_file="x", modality=Modality.MESH, agent="a@0", transform=RigidTransform(
                    rotation=(1, 0, 0, 0), translation=(1.0, 2.0, 3.0), rms_mm=0.45))),
        carpeta / "caso", pseudonimo="P-1", malla=malla, informes=[informe],
        imagenes=[foto] if con_foto else [], metodo_registro=metodo,
        **{"etiquetas_ios": _Almacen.etiquetas, "version_segmentador": "c3",
           "pesos_segmentacion_sha256": PESOS, **mas})


@pytest.fixture(scope="module")
def caso(tmp_path_factory: pytest.TempPathFactory) -> Path:
    salida = _exporta(tmp_path_factory.mktemp("caso"))
    assert salida.ok, salida.detail
    return salida.path


@pytest.fixture(scope="module")
def caso_viejo(caso: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """El mismo caso como se escribía antes: el color entre lo del informe, como capa 2."""
    manifiesto, contenido = open_for_rewrite(caso)
    clinico = json.loads(contenido[OBSERVATIONS])
    dientes = {d["fdi"]: d for d in clinico["teeth"]}
    for diente in json.loads(contenido.pop(DEL_COLOR))["teeth"]:
        diente["color"] |= {"regulatory": {"layer": 2},
                            "derived_from": [diente["color"]["value"]["from_photo"]]}
        dientes.setdefault(diente["fdi"], diente)["color"] = diente["color"]
    clinico["teeth"] = list(dientes.values())
    clinico["regulatory"]["note"] = "el `color` es capa 2, computado por el pipeline"
    contenido[OBSERVATIONS] = crudo = json.dumps(clinico).encode()
    [viejo] = [a for a in manifiesto.assets if a.uri == OBSERVATIONS]
    viejo.sha256, viejo.bytes = hashlib.sha256(crudo).hexdigest(), len(crudo)
    viejo.derived_from = ["asset.doc_000", "asset.img_000"]
    [nuevo] = [a for a in manifiesto.assets if a.uri == DEL_COLOR]
    contenido.pop(nuevo.sidecar_uri)
    manifiesto.assets.remove(nuevo)
    del manifiesto.extensions["uos_clinical_inference"]
    manifiesto.extensions_used.remove("uos_clinical_inference")
    manifiesto.fhir_map.pop(nuevo.id)
    fidelidad = read_fidelity(caso)
    del fidelidad.assets[nuevo.id]
    fidelidad.assets[viejo.id].sources = list(viejo.derived_from)
    rewrite_audit(fidelidad, manifiesto, contenido)
    return write_successor(caso, tmp_path_factory.mktemp("viejo") / "viejo.uos", manifiesto,
                           contenido, note="como antes")


def _lee(ruta: Path, nombre: str) -> Any:
    with zipfile.ZipFile(ruta) as z:
        return json.loads(z.read(nombre))


def _colores(ruta: Path) -> dict[str, dict[str, Any]]:
    with zipfile.ZipFile(ruta) as z:
        return tooth_colours(z)


def test_el_color_de_las_fotos_puestas_en_el_escaneo_nombra_la_red_que_las_leyo(
        tmp_path: Path) -> None:
    proceso = {"operation": "photo-projection", "agent": "gaussian-engine.apariencia_foto",
               "weights_sha256": "f" * 64}
    salida = _exporta(tmp_path, apariencia={
        "means": np.eye(3, dtype=np.float32), "quats": np.tile([1.0, 0, 0, 0], (3, 1)),
        "scales": np.full((3, 3), -1.0), "opacities": np.zeros(3), "colors": np.full((3, 3), 0.5),
        "region_id": np.array([16, 17, 27], np.int16), "scan_scale": np.array(1.0),
        "scan_offset": np.zeros(3), "fotos_proyectadas": np.array(1), "fotos_leidas": np.array(1),
        "uses_inferred_labels": np.array(True),
        "processing_json": np.frombuffer(json.dumps(proceso).encode(), np.uint8)})
    assert salida.ok, salida.detail
    assert validate(salida.path).valid
    assets = {a.uri: a for a in read_manifest(salida.path).assets}
    color = assets[DEL_COLOR]
    ficha = _lee(salida.path, color.sidecar_uri)
    assert ficha["model"] == {"name": "ash-photo-teeth", "version": None,
                              "weights_sha256": "f" * 64}
    # Al modelo que numeró el escaneo lo nombra una de sus fuentes.
    assert "asset.seg_teeth" in ficha["source_assets"]
    assert _lee(salida.path, "derived/seg_teeth.meta.json")["model"]["weights_sha256"] == PESOS
    proceso_ = read_fidelity(salida.path).assets[color.id].process
    assert (proceso_.model, proceso_.weights_sha256) == ("ash-photo-teeth", "f" * 64)


def _claves(nodo: Any) -> set[str]:
    """Todas las claves de un JSON, estén donde estén."""
    hijos = nodo.values() if isinstance(nodo, dict) else nodo if isinstance(nodo, list) else ()
    return set(nodo if isinstance(nodo, dict) else ()).union(*map(_claves, hijos))


# --- El color --------------------------------------------------------------------------------- #
def test_el_color_viaja_en_derived_con_sus_fuentes_y_con_el_modelo_que_numero(caso: Path) -> None:
    assert validate(caso).errors == []
    assert "color" not in _claves(_lee(caso, OBSERVATIONS))
    [asset] = [a for a in read_manifest(caso).assets if a.uri == DEL_COLOR]
    assert asset.regulatory.layer == 3
    assert asset.derived_from == ["asset.img_000", "asset.seg_teeth"]
    meta = _lee(caso, asset.sidecar_uri)
    assert meta["schema"] == "uos-clinical-inference/1.0"
    assert meta["source_assets"] == asset.derived_from and meta["source_status"] == "resolved"
    assert meta["model"] == {"name": "ash-seg-teeth", "version": "c3", "weights_sha256": PESOS}

    doc = _lee(caso, DEL_COLOR)
    assert [d["fdi"] for d in doc["teeth"]] == ["16", "17"]
    color = doc["teeth"][0]["color"]
    assert color["regulatory"] == {"layer": 3}
    assert color["derived_from"] == [color["value"]["from_photo"], "asset.seg_teeth"]
    assert color["value"]["cervical"] == [70, 1, 2]
    # La cuenta no la hace un modelo, y la procedencia no lo dice.
    proceso = read_fidelity(caso).assets[asset.id].process
    assert proceso.operation == "median-colour-per-tooth"
    assert proceso.model == "ash-seg-teeth" and proceso.weights_sha256 == PESOS


@pytest.mark.parametrize("cual", ["caso", "caso_viejo"])
def test_al_quitar_la_inferencia_no_queda_ningun_color(
    cual: str, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    con = request.getfixturevalue(cual)
    assert set(_colores(con)) == {"16", "17"}
    sin = remove_inference(con, tmp_path / "sin.uos")
    assert validate(sin).errors == []
    with zipfile.ZipFile(sin) as z:
        assert tooth_colours(z) == {}
        for nombre in z.namelist():
            assert not nombre.startswith("derived/")
            if nombre.endswith(".json"):
                assert not {"color", "from_photo"} & _claves(json.loads(z.read(nombre))), nombre
    # Lo del informe sigue ahí, y solo cita el informe. De la 17 no se sabía nada más.
    clinico = _lee(sin, OBSERVATIONS)
    assert [(d["fdi"], d["ph"]["value"]) for d in clinico["teeth"]] == [("16", 5.4)]
    assert "color" not in clinico["regulatory"]["note"]
    [asset] = [a for a in read_manifest(sin).assets if a.uri == OBSERVATIONS]
    assert asset.derived_from == ["asset.doc_000"] == read_fidelity(sin).assets[asset.id].sources
    nota = _lee(sin, CHAIN)["links"][-1]["note"]
    assert ("tooth colours removed" in nota) is (cual == "caso_viejo")


def test_al_quitar_la_inferencia_la_confianza_de_cada_diente_queda_sin_declarar(
    tmp_path: Path
) -> None:
    """La marca el modelo que numera. La de una medida es la de su lectura y los motivos son texto
    para una persona, así que esos se quedan."""
    def del_informe(confianza: float) -> Provenance:
        return Provenance(source_file="x", modality=Modality.REPORT, agent="a@1",
                          confidence=confianza, derivation=Derivation.DETERMINISTIC)

    salida = _exporta(
        tmp_path, motivos=["algo que mirar"],
        otras=[RegionalObservation(region_id="16", attributes=ClinicalAttributes(**datos),
                                   timestamp=None, provenance=del_informe(0.745))
               for datos in ({"ph": 6.1}, {"hallazgos": [Hallazgo.CARIES]})],
        medidas=[Medida(nombre="TORS", valor=89, provenance=del_informe(0.9))])
    assert salida.ok, salida.detail
    sin = remove_inference(salida.path, tmp_path / "sin.uos")
    assert validate(sin).errors == []
    antes, despues = (_lee(ruta, OBSERVATIONS) for ruta in (salida.path, sin))

    def callada(nodo: Any) -> Any:
        if isinstance(nodo, dict):
            return {k: None if k == "confidence" else callada(v) for k, v in nodo.items()}
        return [callada(x) for x in nodo] if isinstance(nodo, list) else nodo

    [dieciseis] = antes["teeth"]
    assert dieciseis["ph"]["alternatives"] and dieciseis["findings"]["value"][0]["provenance"]
    assert despues == {**antes, "teeth": callada(antes["teeth"])}  # y nada más cambia
    assert despues["measurements"][0]["provenance"]["confidence"] == 0.9
    assert "algo que mirar" in despues["review"]["reasons"]
    assert "confidence of each tooth" in _lee(sin, CHAIN)["links"][-1]["note"]
    [dato, *_] = Caso(sin).pieza("16").bloques["informe"].datos
    assert dato.firmeza_de_la_atribucion is None
    assert "firmeza_de_la_atribucion" in dato.no_declarado


def test_cada_sidecar_de_derived_lleva_lo_que_pide_la_norma(caso: Path) -> None:
    """Lo que no se sabe, a `null`. El de un color no decía su capa ni cuándo se escribió."""
    de_modelo = [a for a in read_manifest(caso).assets if a.regulatory.layer == 3]
    assert {a.uri for a in de_modelo} == {DEL_COLOR, "derived/seg_teeth.bin"}
    for a in de_modelo:
        meta = _lee(caso, a.sidecar_uri)
        assert {"name", "version", "weights_sha256"} <= meta["model"].keys()
        assert meta["regulatory"] == a.regulatory.model_dump(mode="json")
        assert datetime.fromisoformat(meta["generated"]).tzinfo is not None
    assert not [w for w in validate(caso).warnings if w.check == "17f"]


def test_la_consulta_encuentra_el_color_en_los_dos_sitios(caso: Path, caso_viejo: Path) -> None:
    datos = [Caso(ruta).pieza("17").bloques["color"].datos[0] for ruta in (caso, caso_viejo)]
    assert datos[0].valor == datos[1].valor and datos[0].valor["cervical"] == [70, 1, 2]
    assert [d.capa for d in datos] == [3, 2]
    assert [d.fuente.fichero for d in datos] == [DEL_COLOR, OBSERVATIONS]
    assert all(d.fuente.huella_declarada for d in datos)


def test_los_primeros_contenedores_no_separaban_el_valor(tmp_path: Path) -> None:
    with zipfile.ZipFile(tmp_path / "a.uos", "w") as z:
        z.writestr(OBSERVATIONS, json.dumps({"teeth": [
            {"fdi": "11", "color": {"n_pixels": 9}}, {"fdi": "12", "ph": {"value": 6}}]}))
    assert _colores(tmp_path / "a.uos") == {"11": {"n_pixels": 9}}


def test_un_caso_con_color_y_sin_informe_conserva_sus_motivos(tmp_path: Path) -> None:
    """Viajan en la capa clínica, que sin el color se queda sin ningún diente."""
    salida = _exporta(tmp_path, con_informe=False, motivos=["algo que mirar"])
    assert salida.ok, salida.detail
    clinico = _lee(salida.path, OBSERVATIONS)
    assert clinico["teeth"] == [] and "algo que mirar" in clinico["review"]["reasons"]
    assert set(_colores(salida.path)) == {"16", "17"}


@pytest.mark.parametrize("falta", ["las etiquetas", "la foto"])
def test_si_una_fuente_del_color_no_va_en_el_caso_se_dice(tmp_path: Path, falta: str) -> None:
    salida = _exporta(tmp_path, **({"etiquetas_ios": None} if falta == "las etiquetas"
                                   else {"con_foto": False}))
    assert salida.ok, salida.detail
    meta = _lee(salida.path, DEL_COLOR.replace(".json", ".meta.json"))
    assert meta["source_status"] == "unresolved"
    assert meta["source_assets"] == (
        ["asset.img_000"] if falta == "las etiquetas" else ["asset.seg_teeth"])
    assert any(DEL_COLOR in m and "no resuelta" in m for m in salida.hitl_reasons)


# --- Los registros ---------------------------------------------------------------------------- #
@pytest.mark.parametrize(("metodo", "uso_numeros"), [
    ("crown_edge", True), ("icp_slices", True), ("icp_anatomical", True),
    ("icp_surface", False), ("manual", False)])
def test_sin_inferencia_la_cadena_dice_que_registros_usaron_los_numeros_de_diente(
    tmp_path: Path, metodo: str, uso_numeros: bool
) -> None:
    """La transformada se queda: sin ella el CBCT no tiene sitio. Pero eligió sus puntos con unos
    números que ya no están, y quien reciba el caso no tiene otra forma de saberlo."""
    salida = _exporta(tmp_path, metodo=metodo)
    assert salida.ok, salida.detail
    sin = remove_inference(salida.path, tmp_path / "sin.uos")
    antes, despues = read_manifest(salida.path).registrations, read_manifest(sin).registrations
    assert antes == despues and len(despues) == 2
    nota = _lee(sin, CHAIN)["links"][-1]["note"]
    assert nota.startswith("inference removed")
    dicho = (f"reg.ct_to_ios ({metodo}), "
             f"reg.ct_centered_to_ios (recorded_origin_then_{metodo})")
    assert (dicho in nota) is uso_numeros and ("reg." in nota) is uso_numeros
