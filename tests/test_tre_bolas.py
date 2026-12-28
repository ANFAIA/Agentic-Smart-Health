"""El error que mide `scripts/tre_bolas.py` es el que comete el pipeline.

Todo sintético: un modelo con bolas en una pose conocida, escrito como STL y como serie DICOM, y
pasado por el script de principio a fin.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from export_agents.stl import write_binary_stl
from ingestion_agents.mesh_agent import read_mesh
from ingestion_agents.synthetic import write_dicom_series
from scipy.spatial import cKDTree

CI_MISMO_TROZO = ("modelo",)

RAIZ = Path(__file__).resolve().parents[1]


def _carga(nombre: str, ruta: Path) -> ModuleType:
    if nombre not in sys.modules:
        spec = importlib.util.spec_from_file_location(nombre, ruta)
        assert spec and spec.loader
        sys.modules[nombre] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[nombre])
    return sys.modules[nombre]


tb = _carga("tre_bolas", RAIZ / "scripts" / "tre_bolas.py")
fa = _carga("fantasma_arcada", RAIZ / "packages/fusion-agents/tests/fantasma_arcada.py")

# Del escáner al CBCT. El camino clásico arranca de la identidad: la pose verdadera está cerca.
POSE = fa.rotacion(np.array([1.0, 2.0, 0.5]), 6.0), np.array([3.0, -2.0, 1.5])


@pytest.fixture(scope="module")
def modelo(tmp_path_factory) -> Path:
    """Las dos arcadas en el CBCT y la superior escaneada. Bolas densas: más que el esmalte."""
    carpeta = tmp_path_factory.mktemp("modelo")
    bolas = fa.centros_bolas()
    volumen, esquina = fa.volumen_con_bolas(bolas, hu_bola=2200.0, arcadas=2)
    write_dicom_series(carpeta / "serie", volumen, (0.4, 0.4, 0.4))
    V, F, fdi = fa.escaneo_con_bolas(bolas)
    V = (V - esquina - POSE[1]) @ POSE[0]
    write_binary_stl(carpeta / "superior-1.stl", V, F)
    np.savez(carpeta / "verdad.npz", V=V, fdi=fdi)
    return carpeta


def corre(modelo: Path, salida: Path, *extra: str, stl: str = "superior-1.stl") -> tuple[int, dict]:
    codigo = tb.main(["--stl", str(modelo / stl), "--cbct", str(modelo / "serie"), "--diametro",
                      "6", "--bolas", "10", "--arcadas", "2", "--salida", str(salida), *extra])
    return codigo, json.loads((salida / "tre-bolas.json").read_text())


def comprueba(r: dict, puntos: np.ndarray) -> dict[str, float]:
    """Que lo medido contra las bolas es lo medido contra la verdad, que es lo que devuelve."""
    g = r["registration"]
    pose = np.array(g["rotation"]), np.array(g["translation"])
    verdad = tb.fb.error_de_pose(puntos, pose, POSE, np.array([0.0, 0.0, 1.0]))
    for k in ("median_mm", "p95_mm", "max_mm", "rotation_deg"):
        assert g["error"][k] == pytest.approx(verdad[k], abs=0.05), k
    return verdad


def test_primero_solo_se_mira_la_referencia(modelo, tmp_path) -> None:
    codigo, r = corre(modelo, tmp_path)
    assert codigo == 0 and r["reference"]["reasons"] == [] and "registration" not in r
    assert r["reference"]["uncertainty_mm"] < 0.1
    assert (tmp_path / "superior-1-sin-bolas.stl").is_file()
    assert json.loads((tmp_path / "run-record.json").read_text())["finished_at"]


def test_mide_el_error_verdadero_del_registro_por_cortes(modelo, tmp_path) -> None:
    antes = tb._digesto_serie(modelo / "serie")
    corre(modelo, tmp_path)
    V = read_mesh(tmp_path / "superior-1-sin-bolas.stl")["positions"]
    entero = np.load(modelo / "verdad.npz")
    fdi = entero["fdi"][cKDTree(entero["V"]).query(V)[1]]
    np.save(tmp_path / "fdi.npy", fdi)

    _, r = corre(modelo, tmp_path, "--registro", "auto", "--huecos", "--fdi",
                 str(tmp_path / "fdi.npy"))
    g = r["registration"]
    assert g["method"] == "fusion_agents.por_cortes" and g["population"] == "crown"
    verdad = comprueba(r, V[fdi > 0])
    assert g["error"]["vertical_mm"] == pytest.approx(verdad["vertical_mm"], abs=0.1)
    assert set(g["per_tooth"]) == {str(p) for p in np.unique(fdi[fdi > 0])}
    assert g["declared_covers"] == (g["error"]["median_mm"] <= g["declared_mm"])
    assert tb._digesto_serie(modelo / "serie") == antes  # los DICOM siguen como estaban


def test_con_las_bolas_a_la_vista_el_error_sale_mas_bajo(modelo, tmp_path, monkeypatch) -> None:
    """Por eso se tapan: el ICP clásico encaja las bolas y su error deja de ser el de una boca."""
    _, r = corre(modelo, tmp_path, "--registro", "auto", "--huecos")
    tapadas = comprueba(r, read_mesh(tmp_path / "superior-1-sin-bolas.stl")["positions"])

    monkeypatch.setattr(tb.fb, "tapa_malla", lambda V, F, *_: (V, F))
    monkeypatch.setattr(tb.fb, "tapa_volumen", lambda *_: None)
    _, r = corre(modelo, tmp_path, "--registro", "auto", "--huecos")
    a_la_vista = comprueba(r, read_mesh(tmp_path / "superior-1-sin-bolas.stl")["positions"])
    assert a_la_vista["median_mm"] < 0.85 * tapadas["median_mm"]


def test_contra_una_referencia_que_no_vale_no_se_mide(modelo, tmp_path) -> None:
    malla = read_mesh(modelo / "superior-1.stl")
    write_binary_stl(modelo / "superior-espejo.stl", malla["positions"] * [-1.0, 1.0, 1.0],
                     malla["faces"])
    codigo, r = corre(modelo, tmp_path, "--registro", "auto", stl="superior-espejo.stl")
    assert codigo == 1 and "espejo" in r["reference"]["reasons"][0]
    assert "registration" not in r and "no se mide nada" in (tmp_path / "tre-bolas.md").read_text()


def test_sin_arcada_en_el_nombre_no_registra(modelo, tmp_path) -> None:
    with pytest.raises(SystemExit):
        corre(modelo, tmp_path, "--registro", "auto", stl="escaneo.stl")


def test_la_lectura_de_a1_cuenta_la_incertidumbre() -> None:
    assert [tb.lectura_a1(m, 0.2) for m in (1.2, 1.4, 1.8)] == ["cumple", "indeterminado", "falla"]


def test_la_dispersion_declarada_es_la_del_registrador_que_se_uso() -> None:
    assert tb.dispersion_declarada({"threshold_spread_mm": {"median": 3.0},
                                    "start_spread_mm": {"median": 4.0}}) == 5.0
    assert tb.dispersion_declarada({"seed_spread_mm": {"median": 0.4}}) == 0.4
    assert tb.dispersion_declarada({"uncertainty": {"U_median_mm": 1.3}}) == 1.3
    assert tb.dispersion_declarada({}) is None
