"""`fantasma_arcada.campo_cbct(cortes_z=...)`: los cortes a alturas dadas una a una.

Lo usa `scripts/sesgo_vertical.py` para darle al fantasma el muestreo de una serie real. El
camino de siempre (`cortes_z=None`) no cambia; con `cortes_z` igual a la rejilla regular menos
un hueco, el campo tiene que ser el mismo que con `quita`, sin desenfoque bit a bit y con él
salvo el redondeo de la rejilla y los bordes del volumen.
"""

from __future__ import annotations

import numpy as np
import pytest
from fantasma_arcada import campo_cbct
from fusion_agents.por_cortes import cortes

# Una serie barata: rejilla de 0,8 mm en planta, cortes cada 0,45 mm con un hueco.
PASO = 0.8
PASO_Z = 0.45
QUITA = (2.2, 3.9)


def _rejilla_sin_hueco() -> np.ndarray:
    zs = np.arange(-24, 24, PASO_Z)
    return zs[(zs < QUITA[0]) | (zs > QUITA[1])]


def _absolutas(campo: dict) -> np.ndarray:
    return np.asarray(campo["centers"]) + np.asarray(campo["origin"])


def test_sin_desenfoque_es_el_campo_de_quita_bit_a_bit() -> None:
    a, hu_a = campo_cbct(paso=PASO, paso_z=PASO_Z, quita=QUITA, raices="realistas",
                         esmalte="cascara", dentina=1200.0)
    b, hu_b = campo_cbct(paso=PASO, cortes_z=_rejilla_sin_hueco(), raices="realistas",
                         esmalte="cascara", dentina=1200.0)
    assert np.array_equal(a["centers"], b["centers"]) and np.array_equal(hu_a, hu_b)
    assert np.array_equal(a["origin"], b["origin"])


def test_con_desenfoque_es_el_campo_de_quita_lejos_de_los_bordes() -> None:
    """Con desenfoque, `quita` desenfoca la rejilla entera de −24 a 24 (reflejando en sus
    bordes) y `cortes_z` una rejilla ampliada con el radio del filtro: lejos de esos bordes
    los dos son el mismo volumen."""
    argumentos = {"paso": PASO, "paso_z": PASO_Z, "esmalte": "capa", "desenfoque_mm": 0.18,
                  "raices": "realistas"}
    a, hu_a = campo_cbct(quita=QUITA, **argumentos)
    b, hu_b = campo_cbct(cortes_z=_rejilla_sin_hueco(), **argumentos)
    za, zb = _absolutas(a)[:, 2], _absolutas(b)[:, 2]
    lejos_a, lejos_b = np.abs(za) < 20, np.abs(zb) < 20
    assert lejos_a.sum() == lejos_b.sum() > 0
    assert np.allclose(a["centers"][lejos_a], b["centers"][lejos_b], rtol=0, atol=1e-9)
    assert np.allclose(hu_a[lejos_a], hu_b[lejos_b], rtol=0, atol=1e-9)


def test_los_cortes_del_campo_son_los_pedidos() -> None:
    # Alturas sin rejilla común (sin desenfoque no hace falta), en desorden y repetidas.
    pedidos = [5.316, 1.866, -3.1, 2.616, 4.566, 1.866, 0.07, 12.25]
    campo, _ = campo_cbct(paso=PASO, cortes_z=pedidos, raices="realistas")
    vistos = cortes(_absolutas(campo))
    assert set(vistos) <= set(np.round(pedidos, 3))
    # En la banda de las coronas superiores hay tejido en todos.
    assert {1.866, 2.616, 4.566, 5.316} <= set(vistos)
    # Con desenfoque, los pedidos sobre una rejilla de 0,15 anclada en el primero.
    rejilla = 1.866 + 0.15 * np.array([0, 5, 18, 23])
    campo, hu = campo_cbct(paso=PASO, paso_z=0.15, cortes_z=rejilla, esmalte="capa",
                           desenfoque_mm=0.18)
    assert set(cortes(_absolutas(campo))) == set(np.round(rejilla, 3))
    assert hu.min() >= 300.0


def test_cortes_z_se_niega_a_lo_que_no_puede_hacer() -> None:
    with pytest.raises(ValueError, match="quita"):
        campo_cbct(paso=PASO, cortes_z=[1.0, 2.0], quita=(1.5, 1.7))
    with pytest.raises(ValueError, match="rejilla"):
        campo_cbct(paso=PASO, paso_z=0.15, cortes_z=[1.0, 1.2], desenfoque_mm=0.18)
    with pytest.raises(ValueError, match="vacío"):
        campo_cbct(paso=PASO, cortes_z=[])
