"""El CBCT simulado pone cada cosa en su sitio. Necesita RTK, que va en su propio entorno:

    uv run --with itk-rtk==3.0.0 --with xraydb --with spekpy pytest tests/test_cbct_simulado.py

En CI no está y estos tests se saltan.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("itk")
pytest.importorskip("spekpy")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import cbct_simulado as cs  # noqa: E402

CENTROS = np.array([[-20.13, -30.4, -8.2], [12.31, -48.77, -10.9]])
RADIO, PASO = 4.0, 0.5


@pytest.fixture(scope="module")
def paciente():
    """Dos bolas de esmalte en un cilindro de agua; la caja basta va vacía."""
    origen = np.array([-40.0, -80.0, -30.0]) + PASO / 2
    z, y, x = (origen[k] + np.arange(n) * PASO for k, n in ((2, 80), (1, 140), (0, 160)))
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    ha = np.zeros(X.shape, np.float32)
    for c in CENTROS:
        d = np.sqrt((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) - RADIO
        ha += np.clip(0.5 - d / PASO, 0, 1).astype(np.float32) * 2
    agua = (np.hypot(X, Y + 45) < 33).astype(np.float32)
    nada = np.zeros((4, 4, 4), np.float32)
    return {"agua": agua, "ha": ha, "origen": origen, "paso": PASO, "agua_basta": nada,
            "ha_basta": nada, "origen_basta": np.zeros(3), "paso_basto": 1.0, "metal_tipo": ""}


def reconstruido(paciente, vaiven):
    giros = np.arange(120) * 3.0
    origen, filas, columnas = (-120.0, -45.0), 170, 601
    g = cs.grosores(paciente, giros, (filas, columnas, origen), np.tile(vaiven, (120, 1)))
    radios = cs.radiografias(g, "", np.random.default_rng(0))
    return cs.reconstruye(radios, giros, origen, -20.0, 80)


def centro(vol, c):
    """El centro de masa de lo que pasa de la mitad del salto, a menos de 7 mm de `c`."""
    x0, y0 = cs.primer_voxel()
    z, y, x = np.meshgrid(-20.0 + np.arange(vol.shape[0]) * cs.VOXEL,
                          y0 + np.arange(vol.shape[1]) * cs.VOXEL,
                          x0 + np.arange(vol.shape[2]) * cs.VOXEL, indexing="ij")
    cerca = (x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2 < 49
    peso = np.clip(vol[cerca] - np.percentile(vol[cerca], 30) - 0.5, 0, None)
    return np.array([np.sum(q[cerca] * peso) for q in (x, y, z)]) / peso.sum()


def test_cada_bola_sale_en_su_centro_y_si_el_paciente_se_mueve_la_sigue(paciente):
    for vaiven in (np.zeros(3), np.array([0.6, 0.4, -0.5])):
        vol = reconstruido(paciente, vaiven)
        for c in CENTROS:
            assert np.abs(centro(vol, c) - c - vaiven).max() < 0.06


def test_el_haz_se_endurece_y_el_metal_atenua_mas_que_el_esmalte():
    peso, mu = cs.atenuaciones("amalgama")
    assert peso.sum() == pytest.approx(1.0) and (peso >= 0).all()
    assert (mu["metal"] > 5 * mu["ha"]).all() and (mu["ha"] > mu["agua"]).all()
    # Con el doble de agua, menos del doble de atenuación aparente: eso es el endurecimiento.
    una, dos = (-np.log(np.exp(-mu["agua"] * t) @ peso) for t in (15.0, 30.0))
    assert dos < 2 * una


def test_las_versiones_del_entorno_estan_fijadas():
    cabecera = Path(cs.__file__).read_text(encoding="utf-8").split("# ///")[1]
    assert "itk-rtk==" in cabecera and "exclude-newer" in cabecera
