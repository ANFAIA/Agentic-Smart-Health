"""El fantasma con que se prueban los registros (`fantasma_arcada`) tiene que ser lo que dice."""

from __future__ import annotations

import numpy as np
import pytest
from fantasma_arcada import campo_cbct, centros_coronas, escaneo_superior, semiejes

# Una serie barata: rejilla de 0,8 mm en planta, cortes cada 0,45 mm.
PASO = 0.8
PASO_Z = 0.45
HUECO = (2.2, 3.9)


def _rejilla_con_hueco() -> np.ndarray:
    zs = np.arange(-24, 24, PASO_Z)
    return zs[(zs < HUECO[0]) | (zs > HUECO[1])]


def _alturas(campo: dict) -> np.ndarray:
    return np.asarray(campo["centers"])[:, 2] + campo["origin"][2]


def _fuera_del_hueco(z: np.ndarray) -> np.ndarray:
    return (z < HUECO[0]) | (z > HUECO[1])


# --- los cortes uno a uno (`cortes_z`) --------------------------------------- #
def test_sin_desenfoque_es_el_campo_regular_bit_a_bit() -> None:
    argumentos = {"paso": PASO, "raices": "realistas", "esmalte": "cascara", "dentina": 1200.0}
    a, hu_a = campo_cbct(paso_z=PASO_Z, **argumentos)
    b, hu_b = campo_cbct(cortes_z=_rejilla_con_hueco(), **argumentos)
    quedan = _fuera_del_hueco(_alturas(a))
    assert np.array_equal(a["centers"][quedan], b["centers"])
    assert np.array_equal(hu_a[quedan], hu_b) and np.array_equal(a["origin"], b["origin"])


def test_con_desenfoque_es_el_campo_regular_lejos_de_los_bordes() -> None:
    """La rejilla regular se desenfoca de −24 a 24, reflejando en sus bordes, y `cortes_z` en una
    ampliada con el radio del filtro: lejos de esos bordes los dos son el mismo volumen."""
    argumentos = {"paso": PASO, "paso_z": PASO_Z, "esmalte": "capa", "desenfoque_mm": 0.18,
                  "raices": "realistas"}
    a, hu_a = campo_cbct(**argumentos)
    b, hu_b = campo_cbct(cortes_z=_rejilla_con_hueco(), **argumentos)
    za, zb = _alturas(a), _alturas(b)
    de_a, de_b = (np.abs(za) < 20) & _fuera_del_hueco(za), np.abs(zb) < 20
    assert de_a.sum() == de_b.sum() > 0
    assert np.allclose(a["centers"][de_a], b["centers"][de_b], rtol=0, atol=1e-9)
    assert np.allclose(hu_a[de_a], hu_b[de_b], rtol=0, atol=1e-9)


def test_los_cortes_del_campo_son_los_pedidos() -> None:
    def cortes(campo: dict) -> set[float]:
        return set(np.unique(np.round(_alturas(campo), 3)))

    # Alturas sin rejilla común (sin desenfoque no hace falta), en desorden y repetidas.
    pedidos = [5.316, 1.866, -3.1, 2.616, 4.566, 1.866, 0.07, 12.25]
    campo, _ = campo_cbct(paso=PASO, cortes_z=pedidos, raices="realistas")
    assert cortes(campo) <= set(np.round(pedidos, 3))
    # A la altura de las coronas superiores hay tejido en todos.
    assert {1.866, 2.616, 4.566, 5.316} <= cortes(campo)
    # Con desenfoque, los pedidos sobre una rejilla de 0,15 anclada en el primero.
    rejilla = 1.866 + 0.15 * np.array([0, 5, 18, 23])
    campo, hu = campo_cbct(paso=PASO, paso_z=0.15, cortes_z=rejilla, esmalte="capa",
                           desenfoque_mm=0.18)
    assert cortes(campo) == set(np.round(rejilla, 3))
    assert hu.min() >= 300.0


def test_cortes_z_se_niega_a_lo_que_no_puede_hacer() -> None:
    with pytest.raises(ValueError, match="rejilla"):
        campo_cbct(paso=PASO, paso_z=0.15, cortes_z=[1.0, 1.2], desenfoque_mm=0.18)
    with pytest.raises(ValueError, match="vacío"):
        campo_cbct(paso=PASO, cortes_z=[])


# --- la mordida y la encía --------------------------------------------------- #
def test_la_sobremordida_del_fantasma_es_la_de_una_mordida_normal() -> None:
    """La opción `oclusion="sobremordida"` es anatomía de libro, no un valor buscado.

    Incisivos inferiores 2–3 mm por lingual de los superiores y solapados 2–4 mm en altura;
    cúspides inferiores posteriores 1–2 mm por encima de las puntas superiores. Por defecto
    la arcada inferior es la de siempre.
    """
    sup, f_sup = centros_coronas("upper")
    plana, f_inf = centros_coronas("lower")
    np.testing.assert_array_equal(plana, centros_coronas("lower", "plana")[0])
    inf, _ = centros_coronas("lower", "sobremordida")
    alto = np.array([semiejes(int(f))[2] for f in f_inf])
    punta_inf = inf[:, 2] + alto
    punta_sup = sup[:, 2] - np.array([semiejes(int(f))[2] for f in f_sup])
    for i, f in enumerate(f_inf):
        j = int(np.argmin(np.linalg.norm(sup[:, :2] - inf[i, :2], axis=1)))
        solape = punta_inf[i] - punta_sup[j]
        if f % 10 in (1, 2):
            assert 2.0 <= solape <= 4.0
            assert 2.0 <= float(np.linalg.norm(inf[i, :2] - sup[j, :2])) <= 3.0
            assert inf[i, 1] > sup[j, 1]  # lingual: hacia +y, que en LPS es posterior
        elif f % 10 >= 4:
            assert 1.0 <= solape <= 2.0
    with pytest.raises(ValueError, match="oclusión"):
        centros_coronas("lower", "abierta")


def test_el_desborde_etiqueta_encia_como_diente_y_no_mueve_el_escaneo() -> None:
    for de_siempre, cinta in zip(escaneo_superior(), escaneo_superior(encia="cinta"),
                                 strict=True):
        np.testing.assert_array_equal(de_siempre, cinta)
    V0, F0, sin = escaneo_superior(encia="cuello", corona="corta")
    V3, F3, con = escaneo_superior(encia="cuello", corona="corta", desborde_mm=3.0)
    np.testing.assert_array_equal(V0, V3)
    np.testing.assert_array_equal(F0, F3)
    assert (con > 0).sum() > (sin > 0).sum() and (con[sin > 0] == sin[sin > 0]).all()
    with pytest.raises(ValueError, match="encia='cuello'"):
        escaneo_superior(desborde_mm=1.0)
    with pytest.raises(ValueError, match="encía"):
        escaneo_superior(encia="otra")
