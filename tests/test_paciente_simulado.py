"""El paciente simulado: que cada pieza salga entera y que la verdad sea la verdad.

Las arcadas de Poseidon3D no están en el repositorio, así que aquí la corona es un casquete
fabricado. Lo que se comprueba no depende de cuál sea.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import paciente_simulado as ps  # noqa: E402


def corona(centro=(0.0, -24.0, 0.0), semi=(4.2, 3.6, 8.0), n=90):
    """Media elipse abierta por arriba: la corona de un incisivo superior, con la normal fuera."""
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(0.02, 1.0, n))
    a = v * np.pi / 2
    P = np.stack([np.sin(a) * np.cos(u), np.sin(a) * np.sin(u), -np.cos(a)], -1)
    V = (P * semi).reshape(-1, 3) + centro + np.array([0.0, 0.0, semi[2]])
    N = (P / semi).reshape(-1, 3)
    borde = np.zeros((n, n), bool)
    borde[-1] = True
    return V, N / np.linalg.norm(N, axis=1, keepdims=True), borde.ravel()


@pytest.fixture
def incisivo():
    V, N, borde = corona()
    return ps.Pieza(V, N, borde, np.array([1.0, 0.0, 0.0]), 11, np.random.default_rng(0))


def test_la_corona_del_solido_es_la_del_escaneo(incisivo):
    V, N, _ = corona()
    baja = V[:, 2] < 5.0  # lejos del margen, donde manda el escaneo
    for fuera in (-0.3, 0.0, 0.3):
        d = incisivo.solido(V[baja] + fuera * N[baja])[0]
        assert np.abs(d - fuera).max() < 0.08


def test_debajo_hay_una_raiz_del_largo_de_los_libros(incisivo):
    eje = incisivo.c + incisivo.a * np.arange(0.0, 40.0, 0.1)[:, None]
    dentro = incisivo.solido(eje)[0] < 0
    fin = np.flatnonzero(dentro).max() * 0.1
    assert fin - incisivo.cuello == pytest.approx(incisivo.largo, abs=0.3)
    assert 10.0 < incisivo.largo < 16.0
    assert dentro[: np.flatnonzero(dentro).max()].all()  # y sin cortes por el camino


def test_el_esmalte_se_acaba_en_el_cuello_y_la_pulpa_queda_dentro(incisivo):
    g = np.stack(np.meshgrid(np.arange(-6, 6, 0.25), np.arange(-30, -18, 0.25),
                             np.arange(-1, 26, 0.25), indexing="ij"), -1).reshape(-1, 3)
    d, esmalte, pulpa = incisivo.solido(g)
    h = incisivo.local(g)[2]
    assert esmalte[d < 0].any() and not esmalte[(d < 0) & (h > incisivo.cuello)].any()
    assert (d[pulpa] < -0.3).all() and not (esmalte & pulpa).any()


def test_un_molar_se_parte_en_raices_y_un_incisivo_no():
    V, N, borde = corona(semi=(5.0, 5.5, 7.0))
    muela = ps.Pieza(V, N, borde, np.array([1.0, 0.0, 0.0]), 16, np.random.default_rng(0))
    g = np.stack(np.meshgrid(np.arange(-8, 8, 0.25), np.arange(-32, -16, 0.25), indexing="ij"),
                 -1).reshape(-1, 2)

    def trozos(p):
        from scipy import ndimage as ndi

        z = p.c[2] + p.a[2] * (p.cuello + 0.65 * p.largo)
        d = p.solido(np.c_[g, np.full(len(g), z)])[0].reshape(64, 64)
        return ndi.label(d < 0)[1]

    assert trozos(muela) == 3
    V, N, borde = corona()
    assert trozos(ps.Pieza(V, N, borde, np.array([1.0, 0, 0]), 11, np.random.default_rng(0))) == 1


def arcada():
    """Los centros de catorce piezas en su arco, con unos pocos vértices cada una."""
    codigos = np.array([17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27])
    x = np.array([-29, -26, -23, -20, -16, -10, -4, 4, 10, 16, 20, 23, 26, 29.0])
    centros = np.c_[x, -24 + 48 * (np.abs(x) / 29) ** 2.4, np.zeros(14)]
    rng = np.random.default_rng(0)
    V = (centros[:, None] + rng.normal(0, 1.0, (14, 30, 3))).reshape(-1, 3)
    return V, np.repeat(codigos, 30)


def test_el_escaneo_se_deforma_lo_que_dice_la_bibliografia():
    """Kwon et al. 2021: 76,6 µm de error medio en las distancias entre caninos y molares."""
    V, fdi = arcada()
    puntos = np.array([V[fdi == q].mean(0) for q in (16, 13, 23, 26)])
    i, j = np.triu_indices(4, 1)
    largo = np.linalg.norm(puntos[i] - puntos[j], axis=1)
    errores = []
    for semilla in range(400):
        W = V + ps.deformacion(V, fdi, np.random.default_rng(semilla))
        q = np.array([W[fdi == c].mean(0) for c in (16, 13, 23, 26)])
        errores.append(np.abs(np.linalg.norm(q[i] - q[j], axis=1) - largo))
    assert np.mean(errores) == pytest.approx(ps.ERROR_DISTANCIAS_MM, rel=0.1)


def test_la_boca_va_por_delante_del_eje_e_inclinada_hacia_delante():
    for semilla in range(20):
        R, t = ps.postura(np.random.default_rng(semilla))
        assert np.linalg.det(R) == pytest.approx(1.0)
        normal = R @ np.array([0.0, 0.0, 1.0])
        assert normal[1] < 0 < normal[2]  # la parte de delante del plano oclusal, más baja
        assert -48 < t[1] < -26 and (t == np.round(t)).all()


def test_los_grupos_no_comparten_arcadas(monkeypatch):
    monkeypatch.setattr(ps, "candidatas", lambda: {"upper": [f"s{i}" for i in range(40)],
                                                   "lower": [f"i{i}" for i in range(60)]})
    monkeypatch.setattr(ps, "en_boca", lambda caso, arcada: caso)
    monkeypatch.setattr(ps, "desajuste", lambda s, i: (hash((s, i)) % 97) / 97)
    r = ps.reparto()
    assert {g: len(v) for g, v in r.items()} == ps.GRUPOS
    for k in (0, 1):
        usadas = [par[k] for v in r.values() for par in v]
        assert len(usadas) == len(set(usadas))
