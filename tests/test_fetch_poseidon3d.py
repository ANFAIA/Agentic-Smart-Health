"""`fetch_poseidon3d.py`: la numeración, el cargador seguro y el zócalo. Sin red ni datos."""

from __future__ import annotations

import importlib.util
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

RUTA = Path(__file__).resolve().parent.parent / "scripts/fetch_poseidon3d.py"
_spec = importlib.util.spec_from_file_location("fetch_poseidon3d", RUTA)
assert _spec and _spec.loader
fp = importlib.util.module_from_spec(_spec)
sys.modules["fetch_poseidon3d"] = fp
_spec.loader.exec_module(fp)


def test_las_posiciones_van_del_ultimo_molar_derecho_al_izquierdo() -> None:
    superior = [fp.codigo_de_posicion(p, "upper") for p in range(1, 17)]
    inferior = [fp.codigo_de_posicion(p, "lower") for p in range(1, 17)]
    assert superior == [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28]
    assert inferior == [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38]
    with pytest.raises(ValueError, match="fuera de 1-16"):
        fp.codigo_de_posicion(0, "upper")


def test_una_pieza_ausente_no_corre_los_numeros() -> None:
    """El mapa dice qué región ocupa cada posición; donde falta un diente hay un -1."""
    mapa = [-1] * 17
    mapa[4], mapa[6], mapa[7] = 0, 1, 2  # 45, (44 ausente), 43, 42
    cara = fp.fdi_por_cara([0, 1, 2, 17, 17], mapa, "lower")
    assert cara.tolist() == [45, 43, 42, 0, 0]


def test_sin_numero_de_pieza_falla_en_vez_de_inventarlo() -> None:
    with pytest.raises(ValueError, match="no tienen número"):
        fp.fdi_por_cara([0, 1, 17], [-1] * 17, "lower")


def test_el_vertice_lleva_el_codigo_que_mas_caras_le_dan() -> None:
    tri = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]])
    v = fp.fdi_por_vertice(5, tri, np.array([11, 11, 0], dtype=np.int16))
    assert v[0] == 11 and v[1] == 11 and v[4] == 0


def test_un_pickle_que_pide_codigo_no_se_abre() -> None:
    assert fp.carga_pickle(pickle.dumps([1, (2, 3), {"a": 4.0}])) == [1, (2, 3), {"a": 4.0}]
    with pytest.raises(pickle.UnpicklingError, match="solo trae números"):
        fp.carga_pickle(pickle.dumps(Path("/tmp")))


def _colina(n: int = 41, lado: float = 20.0) -> tuple[np.ndarray, np.ndarray]:
    """Una superficie abierta, con relieve: hace de escaneo."""
    g = np.linspace(-lado / 2, lado / 2, n)
    x, y = np.meshgrid(g, g, indexing="ij")
    z = 6.0 + 3.0 * np.cos(x / 4) * np.cos(y / 5) + 0.3 * np.sin(3 * x)
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    return np.c_[x.ravel(), y.ravel(), z.ravel()], np.r_[np.c_[a, b, c], np.c_[a, c, d]]


def _con_zocalo(filas: int = 12, fondo: float = -8.0) -> tuple[np.ndarray, np.ndarray, int]:
    """La colina prolongada en una falda vertical, en varias filas, hasta una base plana."""
    pos, tri = _colina()
    n = 41
    i = np.arange(n * n).reshape(n, n)
    borde = np.r_[i[:-1, 0], i[-1, :-1], i[:0:-1, -1], i[0, :0:-1]]
    vertices, caras, arriba = [pos], [tri], borde
    total = len(pos)
    for k in range(1, filas + 1):
        t = k / filas
        anillo = pos[borde].copy()
        anillo[:, 2] = (1 - t) * pos[borde, 2] + t * fondo
        abajo = np.arange(total, total + len(borde))
        vertices.append(anillo)
        total += len(borde)
        sig = np.roll(np.arange(len(borde)), -1)
        caras += [np.c_[arriba, abajo, abajo[sig]], np.c_[arriba, abajo[sig], arriba[sig]]]
        arriba = abajo
    vertices.append(np.array([[0.0, 0.0, fondo]]))
    sig = np.roll(np.arange(len(borde)), -1)
    caras.append(np.c_[arriba, np.full(len(borde), total), arriba[sig]])
    return np.concatenate(vertices), np.concatenate(caras).astype(np.int64), len(tri)


def test_el_zocalo_se_quita_y_el_escaneo_se_queda_entero() -> None:
    pos, tri, n_escaneo = _con_zocalo()
    fuera = fp.zocalo(pos, tri)
    assert fuera[n_escaneo:].all(), "queda falda o base"
    # Solo puede faltar una franja junto al canto, nunca la superficie de arriba.
    assert fuera[:n_escaneo].mean() < 0.02


def test_el_zocalo_se_encuentra_en_cualquier_orientacion() -> None:
    pos, tri, n_escaneo = _con_zocalo()
    c, s = np.cos(0.7), np.sin(0.7)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    fuera = fp.zocalo(pos @ R.T + 30.0, tri)
    assert fuera[n_escaneo:].all() and fuera[:n_escaneo].mean() < 0.02


def test_un_escaneo_abierto_se_queda_como_esta() -> None:
    pos, tri = _colina()
    assert not fp.zocalo(pos, tri).any()


def test_carga_devuelve_solo_el_escaneo(tmp_path: Path) -> None:
    pos, tri, n_escaneo = _con_zocalo()
    cara = np.zeros(len(tri), dtype=np.int16)
    cara[:50] = 36
    np.savez(tmp_path / "x.npz", pos=pos.astype(np.float32), tri=tri.astype(np.int32), cara=cara,
             labels=fp.fdi_por_vertice(len(pos), tri, cara), zocalo=fp.zocalo(pos, tri))
    abierta, entera = fp.carga(tmp_path / "x.npz"), fp.carga(tmp_path / "x.npz", con_zocalo=True)
    assert len(entera["tri"]) == len(tri) and len(abierta["tri"]) <= n_escaneo
    assert abierta["tri"].max() == len(abierta["pos"]) - 1
    assert len(abierta["labels"]) == len(abierta["pos"]) and 36 in abierta["labels"]


def _arcada(arcada: str, faltan: tuple[int, ...] = ()) -> tuple[np.ndarray, np.ndarray]:
    """Puntos de una arcada de paciente, en LPS: x a su izquierda, y hacia atrás, z hacia arriba."""
    derecha, izquierda = fp.CUADRANTES[arcada]
    orden = [10 * derecha + p for p in range(7, 0, -1)] + [10 * izquierda + p for p in range(1, 8)]
    muerde = -1.0 if arcada == "upper" else 1.0
    pos, labels = [], []
    for t, c in zip(np.linspace(0.0, np.pi, len(orden)), orden, strict=True):
        base = np.array([-30 * np.cos(t), -40 * np.sin(t), 0.0])
        pos.append(base)
        labels.append(0)
        if c not in faltan:
            pos += [base + [dx, 0.0, 6 * muerde] for dx in (-1.0, 1.0)]
            labels += [c, c]
    return np.array(pos), np.array(labels, dtype=np.int16)


@pytest.mark.parametrize("arcada", ["upper", "lower"])
def test_una_boca_y_su_espejo_se_distinguen_y_el_numero_cambia_de_lado(arcada: str) -> None:
    pos, labels = _arcada(arcada, faltan=(16, 24, 36, 44))
    assert not fp.en_espejo(pos, labels, arcada)
    otro_lado = fp.cambia_de_lado(labels)
    assert fp.en_espejo(pos, otro_lado, arcada)
    assert fp.en_espejo(pos * [-1, 1, 1], labels, arcada)          # o la malla, que es lo mismo
    np.testing.assert_array_equal(fp.cambia_de_lado(otro_lado), labels)
    giro = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    giro *= np.linalg.det(giro)
    assert not fp.en_espejo(pos @ giro.T + 5.0, labels, arcada)    # da igual cómo esté puesta


def test_cambiar_de_lado_no_toca_la_encia_ni_la_posicion() -> None:
    codigos = np.array([0, 11, 28, 36, 45], dtype=np.int16)
    assert fp.cambia_de_lado(codigos).tolist() == [0, 21, 18, 46, 35]
    assert fp.cambia_de_lado(codigos).dtype == np.int16


@pytest.mark.parametrize(("ocupa", "imposibles"), [
    ({35: 55, 36: 100, 37: 95, 44: 50, 46: 100, 47: 95}, []),    # falta el 45 y el hueco se cerró
    ({35: 55, 36: 100, 37: 95, 44: 50, 45: 100, 46: 95}, [45]),  # … y quien numera sigue contando
    ({35: 55, 36: 100, 44: 100, 45: 95}, [44, 45]),              # lo mismo sin los dos premolares
    ({44: 50, 45: 80, 46: 100, 47: 95}, []),                     # una muela de leche en su sitio
    ({44: 50, 46: 70, 47: 100, 48: 95}, [46]),                   # … y con el número del molar
    ({35: 52, 36: 50, 37: 100, 45: 50, 46: 100}, [35]),          # a un premolar le han puesto el 6
    ({36: 60, 37: 100}, [36]), ({35: 50, 36: 60, 37: 100}, []),  # un 6 a medio ver no es un error
    ({44: 50, 45: 52}, []),                                      # sin ningún 6 no se sabe
])
def test_el_tamano_dice_si_un_numero_es_imposible(ocupa: dict, imposibles: list) -> None:
    assert fp.numeros_imposibles(ocupa) == imposibles
