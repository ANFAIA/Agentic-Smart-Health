"""Cómo se leen los valores de una capa de gaussianas, y qué columnas son una medida."""

from __future__ import annotations

import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from core_schemas import Modality, Provenance, RigidTransform, TwinSnapshot
from export_agents.field import FieldExportAgent
from gaussian_engine import descriptor
from uos import UOSExportAgent, read_fidelity, read_manifest, validate

N = 8


class _Almacen:
    """Una malla, la semilla del CBCT y un campo ajustado, con dientes si se piden."""

    def __init__(self, con_dientes: bool) -> None:
        dientes = {"region_id": np.full(N, 16, np.int16)} if con_dientes else {}
        campo = {"centers": np.random.default_rng(0).normal(0, 5, (N, 3)),
                 "scales": np.full((N, 3), 0.15, np.float32),
                 "rotations": np.tile(np.float32([1, 0, 0, 0]), (N, 1)),
                 "density": np.linspace(0.1, 1, N, dtype=np.float32), "origin": np.ones(3),
                 "hu_range": np.array([300.0, 2000.0]), **dientes}
        self.arrays = {
            "malla": {"positions": np.eye(3), "faces": np.array([[0, 1, 2]])},
            "semilla": {**campo, "paso": np.array([1, 1, 1]), "n_origen": np.array(N)},
            "ajustado": campo}

    def load(self, ref: str) -> dict[str, np.ndarray]:
        return self.arrays[ref]


def _exporta(carpeta: Path, con_dientes: bool = True, **mas: Any) -> Path:
    almacen = _Almacen(con_dientes)
    (malla := carpeta / "scan.stl").write_bytes(b"solid sintetico")
    snapshot = TwinSnapshot(
        acquisition_id="a1", timestamp=datetime(2026, 12, 1, tzinfo=UTC),
        gaussian_field_ref="semilla", surface_ref="malla", provenance=Provenance(
            source_file="x", modality=Modality.MESH, agent="a@0", transform=RigidTransform(
                rotation=(1, 0, 0, 0), translation=(1.0, 2.0, 3.0), rms_mm=0.45)))
    campo = FieldExportAgent(almacen).export(snapshot, carpeta / "campo.ply")
    assert campo.ok, campo.detail
    ajuste = SimpleNamespace(centers=range(N), rmse=0.05, rmse_hu=85.0, compresion=10.0,
                             iteraciones=400, iteraciones_finas=100)
    salida = UOSExportAgent(almacen).export(
        snapshot, carpeta / "caso", pseudonimo="P-1", malla=malla, campo=campo.path,
        campo_ajustado="ajustado", campo_ajustado_descriptor=descriptor(
            ajuste, semilla=0, compresion=10.0, compresion_region=3.0), **mas)
    assert salida.ok, salida.detail
    return salida.path


@pytest.fixture(scope="module")
def caso(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _exporta(tmp_path_factory.mktemp("lectura"))


def _descriptor(ruta: Path, id_: str) -> dict[str, Any]:
    [asset] = [a for a in read_manifest(ruta).assets if a.id == id_]
    with zipfile.ZipFile(ruta) as z:
        return json.loads(z.read(asset.sidecar_uri))


def _con(origen: Path, destino: Path, id_: str, **cambios: Any) -> Path:
    """El mismo contenedor con otro descriptor. Los descriptores no llevan huella."""
    [asset] = [a for a in read_manifest(origen).assets if a.id == id_]
    with zipfile.ZipFile(origen) as z, zipfile.ZipFile(destino, "w") as nuevo:
        for n in z.namelist():
            crudo = z.read(n)
            if n == asset.sidecar_uri:
                crudo = json.dumps({**json.loads(crudo), **cambios}).encode()
            nuevo.writestr(n, crudo)
    return destino


@pytest.mark.parametrize("con_dientes", [True, False])
def test_cada_capa_dice_como_se_lee_su_densidad_y_cuales_son_medidas(
    tmp_path: Path, con_dientes: bool
) -> None:
    """En la semilla el valor de un vóxel es el de su gaussiana, y en el campo ajustado, lo que
    suman todas. La columna se llama igual en las dos, y nada decía cuál era cuál."""
    caso = _exporta(tmp_path, con_dientes)
    semilla, ajustado = (_descriptor(caso, f"asset.{x}") for x in ("field", "field_fit"))
    rango = {"grey_range": [300.0, 2000.0]}
    assert semilla["density"] == {"reading": "sample", **rango}
    assert ajustado["density"] == {"reading": "sum", **rango}
    assert all(c["measured"] for c in semilla["columns"])
    assert not ajustado["measured"] and not any(c["measured"] for c in ajustado["columns"])
    assert ("region_id" in {c["name"] for c in ajustado["columns"]}) is con_dientes
    assert ajustado["profile"] == "uos-twin-fitted/1.0"
    if con_dientes:
        assert ajustado["encoding"] == {"format": "PLY", "profile": "uos-twin-fitted/1.0"}
    [error] = read_fidelity(caso).assets["asset.field_fit"].metrics
    assert (error.value, error.unit) == (85.0, "source_grey_value")
    # De la densidad sale la cara, también de la que no es una medida.
    manifiesto, informe = read_manifest(caso), validate(caso)
    assert manifiesto.phi_state.value == "identified"
    assert informe.errors == [] and not [w for w in informe.warnings if w.code.endswith("17u")]


@pytest.mark.parametrize("con_escaneo", [True, False])
def test_los_numeros_del_cbct_dicen_de_que_modelo_y_de_que_escaneo_salen(
    tmp_path: Path, con_escaneo: bool
) -> None:
    """Un modelo dice qué puntos son diente, y cada uno lleva el número de la corona de al lado."""
    etiquetas = {"etiquetas_ios": np.full(3, 16)} if con_escaneo else {}
    caso = _exporta(tmp_path, pesos_campo_sha256="c" * 64, campo_con_numeros_del_escaner=True,
                    **etiquetas)
    fuentes = ["asset.field", *(["asset.seg_teeth"] if con_escaneo else [])]
    [asset] = [a for a in read_manifest(caso).assets if a.id == "asset.seg_field"]
    meta = _descriptor(caso, asset.id)
    assert meta["model"]["weights_sha256"] == "c" * 64
    assert meta["source_assets"] == asset.derived_from == fuentes
    registro = read_fidelity(caso).assets[asset.id]
    assert registro.sources == fuentes and registro.process.weights_sha256 == "c" * 64
    assert validate(caso).errors == []


@pytest.mark.parametrize("bloque", [
    None, {}, {"reading": "media"}, {"reading": "sum"}, {"reading": "sample", "unidad": "HU"},
    {"reading": "sample", "grey_range": [300.0]}, {"reading": "sample", "grey_range": [2000, 300]},
    {"reading": "sample", "grey_range": [300.0, float("inf")]},
])
def test_un_bloque_de_densidad_que_no_encaja_invalida(
    caso: Path, tmp_path: Path, bloque: Any
) -> None:
    informe = validate(_con(caso, tmp_path / "mal.uos", "asset.field", density=bloque))
    assert [e.code for e in informe.errors] == ["UOS-E-017t"], informe.errors


def test_sin_el_bloque_manda_el_perfil(caso: Path, tmp_path: Path) -> None:
    """Los contenedores de antes del 2027-01-01 no lo llevan, y tampoco es obligatorio el rango."""
    d = _descriptor(caso, "asset.field")
    with zipfile.ZipFile(caso) as z, zipfile.ZipFile(viejo := tmp_path / "viejo.uos", "w") as nuevo:
        for n in z.namelist():
            nuevo.writestr(n, json.dumps({k: v for k, v in d.items() if k != "density"})
                           if n == "scene/field.gs.json" else z.read(n))
    sin_rango = _con(caso, tmp_path / "sin.uos", "asset.field", density={"reading": "sample"})
    assert validate(viejo).errors == [] == validate(sin_rango).errors


def test_el_bloque_habla_de_una_columna_que_la_capa_tiene(caso: Path, tmp_path: Path) -> None:
    columnas = [c for c in _descriptor(caso, "asset.field")["columns"] if c["name"] != "density"]
    informe = validate(_con(caso, tmp_path / "mal.uos", "asset.field", columns=columnas))
    assert [e.code for e in informe.errors] == ["UOS-E-017t"]


@pytest.mark.parametrize("ganancia", [0, -1.2, float("nan"), float("inf"), "1.37", True, None])
def test_un_color_gain_que_no_vale_invalida(caso: Path, tmp_path: Path, ganancia: Any) -> None:
    bien = validate(_con(caso, tmp_path / "bien.uos", "asset.field_fit", color_gain=1.37))
    mal = validate(_con(caso, tmp_path / "mal.uos", "asset.field_fit", color_gain=ganancia))
    assert bien.errors == [] and [e.code for e in mal.errors] == ["UOS-E-017t"]


def test_una_capa_que_no_es_medida_con_columnas_medidas_avisa(caso: Path, tmp_path: Path) -> None:
    """Hay contenedores así escritos, y por eso no los rechaza."""
    columnas = _descriptor(caso, "asset.field_fit")["columns"]
    for columna in columnas[:3]:
        columna["measured"] = True
    informe = validate(_con(caso, tmp_path / "viejo.uos", "asset.field_fit", columns=columnas))
    assert informe.errors == []
    [aviso] = [w for w in informe.warnings if w.code == "UOS-W-017u"]
    assert "3 de sus columnas" in aviso
