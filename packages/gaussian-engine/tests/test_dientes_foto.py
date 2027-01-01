"""De lo que dice la red a los dientes de la foto: contornos, números y espejo."""

from __future__ import annotations

import numpy as np
import pytest
from gaussian_engine.dientes_foto import (
    CLASES,
    CODIGOS,
    DEL_OTRO_LADO,
    VOLTEADAS,
    DienteFoto,
    contorno_de,
    en_espejo,
    separa_dientes,
    simplifica,
)


def _area(c: np.ndarray) -> float:
    x, y = c.T
    return float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()) / 2


def _dicho(mapa: np.ndarray, seguro: float = 0.9) -> np.ndarray:
    """Lo que diría la red si viera ese número en cada píxel."""
    p = np.full((CLASES, *mapa.shape), (1 - seguro) / (CLASES - 1))
    clase = np.zeros(100, dtype=int)
    clase[list(CODIGOS)] = 1 + np.arange(len(CODIGOS))
    np.put_along_axis(p, clase[mapa][None], seguro, 0)
    return np.log(p)


def test_el_contorno_rodea_la_mascara_por_fuera() -> None:
    yy, xx = np.mgrid[:80, :120]
    circulo = np.hypot(xx - 50.5, yy - 40.5) < 25
    c = contorno_de(circulo)
    assert c is not None
    assert abs(_area(c)) == pytest.approx(circulo.sum(), rel=0.02)
    assert np.abs(np.hypot(*(c - [51, 41]).T) - 25).max() < 1.5


def test_de_dos_manchas_se_queda_el_contorno_de_la_mayor() -> None:
    m = np.zeros((60, 60), bool)
    m[5:10, 5:10] = m[20:50, 20:50] = True
    c = contorno_de(m)
    assert c is not None
    assert (c.min(0) == [20, 20]).all() and (c.max(0) == [50, 50]).all()
    assert contorno_de(np.zeros((5, 5), bool)) is None


def test_simplificar_no_aparta_el_borde_mas_de_lo_dicho() -> None:
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    c = np.column_stack([100 * np.cos(t), 60 * np.sin(t)])
    s = simplifica(c, 0.5)
    assert len(s) < 60
    a, b = s, np.roll(s, -1, 0)
    d = b - a
    u = np.clip(((c[:, None] - a) * d).sum(2) / (d * d).sum(1), 0, 1)
    assert np.linalg.norm(c[:, None] - a - u[..., None] * d, axis=2).min(1).max() <= 0.5 + 1e-9


def test_en_el_espejo_cada_diente_pasa_al_otro_lado_y_dos_veces_es_lo_mismo() -> None:
    d = [DienteFoto(16, 0.8, np.array([[10.0, 0], [20, 0], [20, 30]]))]
    e = en_espejo(d, 200)
    assert e[0].fdi == 26 and e[0].contorno[:, 0].tolist() == [180, 180, 190]
    # Sigue dando la vuelta hacia el mismo lado.
    assert np.sign(_area(e[0].contorno)) == np.sign(_area(d[0].contorno))
    assert np.allclose(en_espejo(e, 200)[0].contorno, d[0].contorno)
    assert DEL_OTRO_LADO[38] == 48 and (VOLTEADAS[VOLTEADAS] == np.arange(CLASES)).all()


def test_dos_dientes_que_se_tocan_son_dos_si_la_red_ve_el_borde() -> None:
    mapa = np.zeros((100, 100), int)
    mapa[20:80, 10:45], mapa[20:80, 45:90] = 11, 21
    borde = np.zeros((100, 100))
    borde[20:80, 43:47] = 1.0
    assert [d.fdi for d in separa_dientes(_dicho(mapa), borde)] == [11, 21]


def test_un_diente_con_dos_numeros_se_queda_con_el_que_mas_apoyan() -> None:
    mapa = np.zeros((100, 100), int)
    mapa[20:80, 10:70], mapa[20:80, 70:90] = 16, 17
    dientes = separa_dientes(_dicho(mapa), np.zeros((100, 100)))
    assert [d.fdi for d in dientes] == [16]
    assert dientes[0].contorno[:, 0].max() == 90
    assert 0.5 < dientes[0].confianza < 0.9


def test_un_numero_no_sale_dos_veces_y_las_migas_no_son_dientes() -> None:
    mapa = np.zeros((100, 200), int)
    mapa[10:60, 10:60] = mapa[10:40, 90:120] = 14
    mapa[10:50, 140:180], mapa[90:93, 5:8] = 15, 24
    dientes = separa_dientes(_dicho(mapa), np.zeros((100, 200)))
    assert [d.fdi for d in dientes] == [14, 15]
    assert dientes[0].contorno[:, 0].max() == 60
    assert separa_dientes(_dicho(np.zeros((50, 50), int)), np.zeros((50, 50))) == []


def test_la_foto_volteada_da_la_misma_lectura_volteada() -> None:
    torch = pytest.importorskip("torch")
    from gaussian_engine.dientes_foto import Lector, red

    torch.manual_seed(0)
    lector = Lector(red().eval(), "cpu", "")
    rgb = np.random.default_rng(0).integers(0, 255, (96, 128, 3), dtype=np.uint8)
    a, borde_a, _ = lector._mapas(rgb)
    b, borde_b, _ = lector._mapas(rgb[:, ::-1])
    assert np.allclose(a, b[VOLTEADAS][..., ::-1], atol=1e-4)
    assert np.allclose(borde_a, borde_b[:, ::-1], atol=1e-5)
