"""La medida del error sobre los simulados: que diga la distancia que hay, ni más ni menos."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import registro_simulado as rs  # noqa: E402
from export_agents.stl import write_binary_stl  # noqa: E402
from fusion_agents.registration import matrix_to_quaternion, rotacion_de_vector  # noqa: E402
from ingestion_agents.cbct_agent import Serie  # noqa: E402
from ingestion_agents.mesh_agent import read_mesh  # noqa: E402


def serie(cortes=100, paso=0.3):
    return Serie(volume=np.zeros((cortes, 4, 4), np.float32), spacing=(0.3, 0.3, paso),
                 patient_id="", z=-30.0 + np.arange(cortes) * paso, huecos=0, z_es_superior=True)


def test_con_huecos_deja_un_tercio_de_los_cortes_sueltos():
    s = rs.con_huecos(serie(), 0)
    assert len(s.z) / 100 == pytest.approx(1 / 3, abs=0.1)
    assert s.huecos > 0 and np.diff(s.z).max() > 1.2 and len(s.volume) == len(s.z)
    assert set(np.round(s.z, 3)) <= set(np.round(serie().z, 3))
    assert not np.array_equal(s.z, rs.con_huecos(serie(), 1).z)  # cada paciente, los suyos


def test_el_error_vertical_es_positivo_hacia_la_raiz():
    sitio = np.random.default_rng(0).normal(size=(500, 3)) * 20
    raiz = np.array([0.0, 0.0, 1.0])
    e = rs.error_de(sitio + 1.2 * raiz, sitio, raiz)
    assert e == pytest.approx({"median_mm": 1.2, "p95_mm": 1.2, "max_mm": 1.2, "vertical_mm": 1.2})
    assert rs.error_de(sitio - 0.5 * raiz, sitio, raiz)["vertical_mm"] == pytest.approx(-0.5)


def arcada():
    """Una rejilla ondulada con dos «piezas»: basta para leer un STL y contar vértices."""
    x, y = np.meshgrid(np.arange(30.0), np.arange(20.0), indexing="ij")
    V = np.c_[x.ravel(), y.ravel(), np.sin(x.ravel() / 4) * 2]
    i = np.arange(600).reshape(30, 20)
    F = np.vstack([np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:]], -1).reshape(-1, 3),
                   np.stack([i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 3)])
    fdi = np.where(x.ravel() < 10, 16, np.where(x.ravel() < 20, 11, 0))
    return V, F, fdi


def paciente(carpeta: Path, R: np.ndarray, t: np.ndarray) -> None:
    V, F, fdi = arcada()
    (carpeta / "fdi-superior").mkdir(parents=True)
    write_binary_stl(carpeta / "escaneo-superior.stl", V, F)
    leido = read_mesh(carpeta / "escaneo-superior.stl")["positions"]
    orden = np.array([np.argmin(np.linalg.norm(V - v, axis=1)) for v in leido])
    np.savez(carpeta / "verdad.npz", superior_sitio=(V @ R.T + t)[orden],
             superior_fdi=fdi[orden], boca_a_cbct=np.c_[np.eye(3), np.zeros(3)])
    np.save(carpeta / "fdi-superior" / "etiquetas_upper.npy", fdi[orden])


def test_mide_la_distancia_a_la_verdad_y_no_repite_lo_hecho(tmp_path, monkeypatch):
    R, t = rotacion_de_vector(np.array([0.1, 0.4, -0.2])), np.array([3.0, -40.0, 12.0])
    paciente(tmp_path / "diseno" / "0", R, t)
    llamadas = []

    class Falso:
        """Un pipeline que registra bien salvo 0,8 mm hacia la raíz."""

        def __init__(self, *_, **kw):
            assert kw["cbct_recorte_dental"] is True  # como en `caso_completo.py`

        def run(self, caso):
            return caso

        def fuse(self, r, *, registro, dos_arcadas, etiquetas_origen, malla):
            llamadas.append(registro)
            assert dos_arcadas and (etiquetas_origen > 0).any() and malla.name.startswith("escaneo")
            tr = SimpleNamespace(rotation=matrix_to_quaternion(R),
                                 translation=t + np.array([0.0, 0.0, 0.8]))
            return SimpleNamespace(
                registration_report={"seed_spread_mm": {"median": 0.3}}, hitl_reasons=[],
                snapshot=SimpleNamespace(provenance=SimpleNamespace(transform=tr, confidence=0.9)))

    monkeypatch.setattr(rs, "IngestionPipeline", Falso)
    monkeypatch.setattr(rs.cbct_agent, "_read_series", lambda _: serie())
    monkeypatch.setattr(rs, "limpia", lambda V, e: (e, {}))
    salida = tmp_path / "medida"
    salida.mkdir()
    rs.mide_escaneo(tmp_path / "diseno" / "0", "superior", salida)
    assert llamadas == ["auto", "anatomico"] * 2
    filas = [json.loads(p.read_text()) for p in sorted(salida.glob("*.json"))]
    assert len(filas) == 4
    for f in filas:
        assert f["error"]["median_mm"] == pytest.approx(0.8, abs=1e-3)
        assert f["error"]["vertical_mm"] == pytest.approx(0.8, abs=1e-3)
        assert f["floor"]["max_mm"] < 1e-3 and f["rotation_deg"] < 0.01
        assert set(f["per_tooth"]) == {"16", "11"} and f["declared_mm"] == 0.3
    rs.mide_escaneo(tmp_path / "diseno" / "0", "superior", salida)
    assert len(llamadas) == 4  # lo ya medido no se repite

    r = rs.resume(filas)
    assert set(r) == {"auto, completa", "auto, con huecos", "anatomico, completa",
                      "anatomico, con huecos"}
    assert r["auto, completa"]["within_limit"] == 1 and r["auto, completa"]["declared_covers"] == 0
    assert "| `auto, completa` | 1 de 1 | 0.80" in rs.tabla_md(r)


def test_un_registro_sin_pose_cuenta_como_fallo_y_un_malo_confiado_se_ve():
    base = {"mode": "auto", "slices_removed": False, "seconds": 1.0}

    def fila(maximo, confianza):
        return base | {"error": {"median_mm": maximo / 2, "max_mm": maximo, "vertical_mm": 0.1},
                       "confidence": confianza, "declared_mm": None}

    r = rs.resume([fila(1.0, 0.8), fila(4.0, 0.9), fila(5.0, 0.2), base])["auto, completa"]
    assert (r["n"], r["without_pose"], r["within_limit"]) == (4, 1, 1)
    assert r["bad_sent_to_review"] == [1, 2]
