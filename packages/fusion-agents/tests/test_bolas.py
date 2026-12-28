"""Bolas pegadas a un modelo: encontrarlas, emparejarlas y taparlas, con un maniquí sintético."""

from __future__ import annotations

import numpy as np
import pytest
from fantasma_arcada import (
    RADIO_BOLA,
    centros_bolas,
    escaneo_con_bolas,
    rotacion,
    volumen_con_bolas,
)
from fusion_agents import bolas as fb
from fusion_agents.registration import apply

CI_MISMO_TROZO = ("cbct",)

BOLAS = centros_bolas()
N = len(BOLAS)
PASO = 0.4
# Del escáner al CBCT. Media vuelta larga: emparejar no puede depender de que estén cerca.
R, T = rotacion(np.array([1.0, 2.0, 0.5]), 130.0), np.array([12.0, -7.0, 30.0])
POSE = R, T


def al_escaner(X: np.ndarray) -> np.ndarray:
    return (X - T) @ R


@pytest.fixture(scope="module")
def cbct() -> tuple[np.ndarray, tuple]:
    volumen, esquina = volumen_con_bolas(BOLAS)
    return volumen, tuple(esquina)


@pytest.fixture(scope="module")
def escaneo() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    V, F, fdi = escaneo_con_bolas(BOLAS)
    return al_escaner(V), F, fdi


def errores(bolas: list[fb.Bola], verdad: np.ndarray) -> np.ndarray:
    """A cuánto está cada bola encontrada de la verdadera, comprobando que no se repite ninguna."""
    d = np.linalg.norm(np.array([b.centro for b in bolas])[:, None] - verdad[None], axis=2)
    assert len(set(d.argmin(axis=1))) == len(bolas)
    return d.min(axis=1)


def lista(centros: np.ndarray, radio: float = RADIO_BOLA) -> list[fb.Bola]:
    """Bolas ya encontradas, con un error de centro de 0,02 mm por eje."""
    ruido = np.random.default_rng(0).normal(0.0, 0.02, centros.shape)
    return [fb.Bola(c, radio, 0.02, 0.8) for c in centros + ruido]


# --- Encontrarlas ----------------------------------------------------------- #
def test_en_la_malla_salen_todas_y_ninguna_de_mas(escaneo) -> None:
    V, F, _ = escaneo
    for caras in (F, F[:, ::-1]):  # las normales pueden mirar hacia fuera o hacia dentro
        bolas = fb.bolas_en_malla(V, caras, RADIO_BOLA, N + 3)
        assert len(bolas) == N
        assert errores(bolas, al_escaner(BOLAS)).max() < 0.02
        assert all(abs(b.radio - RADIO_BOLA) < 0.02 for b in bolas)


def test_en_el_cbct_salen_todas_con_decimas_de_voxel(cbct) -> None:
    volumen, esquina = cbct
    bolas = fb.bolas_en_volumen(volumen, (PASO,) * 3, esquina, RADIO_BOLA, N + 3)
    assert len(bolas) == N
    assert errores(bolas, BOLAS).max() < 0.1 * PASO
    assert all(abs(b.radio - RADIO_BOLA) < 0.1 for b in bolas)


def test_un_gris_mal_calibrado_no_mueve_los_centros(cbct) -> None:
    """Media ganancia, un desfase y una rampa de lado a lado: el borde es a media altura."""
    volumen, esquina = cbct
    rampa = np.linspace(-300.0, 300.0, volumen.shape[2], dtype=np.float32)
    bolas = fb.bolas_en_volumen(0.5 * volumen + 400.0 + rampa, (PASO,) * 3, esquina, RADIO_BOLA, N)
    assert len(bolas) == N
    assert errores(bolas, BOLAS).max() < 0.1 * PASO


# --- La referencia ----------------------------------------------------------- #
def test_la_referencia_es_la_transformacion_verdadera(cbct, escaneo) -> None:
    (volumen, esquina), (V, F, fdi) = cbct, escaneo
    ref = fb.referencia(fb.bolas_en_malla(V, F, RADIO_BOLA, N),
                        fb.bolas_en_volumen(volumen, (PASO,) * 3, esquina, RADIO_BOLA, N),
                        RADIO_BOLA, N)
    assert ref["reasons"] == [] and len(ref["pairs"]) == N
    error = fb.error_de_pose(V[fdi > 0], (ref["rotation"], ref["translation"]), POSE,
                             np.array([0.0, 0.0, 1.0]))
    # Lo que la referencia dice que puede fallar cubre lo que falla.
    assert error["max_mm"] < ref["uncertainty_mm"] < 0.1


def test_un_fichero_en_espejo_se_detecta() -> None:
    ref = fb.referencia(lista(al_escaner(BOLAS) * [1.0, -1.0, 1.0]), lista(BOLAS), RADIO_BOLA, N)
    assert "espejo" in ref["reasons"][0] and "rotation" not in ref


@pytest.mark.parametrize("espejo", [1.0, -1.0])
def test_una_colocacion_simetrica_no_vale(espejo: float) -> None:
    """Con un lado igual que el otro, un fichero en espejo casaría como si no lo estuviera."""
    lado = BOLAS[BOLAS[:, 0] > 0]
    bolas = np.vstack([lado, lado * [-1.0, 1.0, 1.0]])
    escaner = al_escaner(bolas) * [1.0, espejo, 1.0]
    ref = fb.referencia(lista(escaner), lista(bolas), RADIO_BOLA, len(bolas))
    assert "simétrica" in ref["reasons"][0]


@pytest.mark.parametrize(("escaner", "cbct_", "radio", "motivo"), [
    (BOLAS[:5], BOLAS, 3.0, "solo casan 5"),
    (BOLAS, BOLAS, 3.3, "radio"),
    (BOLAS, BOLAS * 1.01, 3.0, "escala"),
    (BOLAS, BOLAS + 0.8 * np.eye(1, 3) * (np.arange(N)[:, None] == 2), 3.0, "se movió"),
    (BOLAS[1:], BOLAS[1:], 3.0, "sin tapar"),
])
def test_lo_que_invalida_la_referencia_se_dice(escaner, cbct_, radio, motivo) -> None:
    ref = fb.referencia(lista(al_escaner(escaner)), lista(cbct_), radio, N)
    assert ref["reasons"] and all(motivo in m for m in ref["reasons"])


def test_una_bola_que_un_aparato_no_vio_no_estorba() -> None:
    ref = fb.referencia(lista(al_escaner(BOLAS[1:])), lista(BOLAS), RADIO_BOLA, N)
    assert ref["reasons"] == [] and len(ref["pairs"]) == N - 1


# --- Taparlas ---------------------------------------------------------------- #
def test_tapadas_no_queda_nada_de_ninguna(cbct, escaneo) -> None:
    """Tampoco de la que el programa no encontró en el escaneo: se tapa donde debería estar."""
    (volumen, esquina), (V, F, _) = cbct, escaneo
    en_malla, en_cbct = fb.centros_a_tapar(lista(al_escaner(BOLAS[1:])), lista(BOLAS), POSE)
    borde = RADIO_BOLA + fb.MARGEN_TAPADO_MM

    def a_la_bola(X: np.ndarray, centros: np.ndarray) -> np.ndarray:
        return np.linalg.norm(X[:, None] - centros[None], axis=2).min(axis=1)

    V2, F2 = fb.tapa_malla(V, F, en_malla, RADIO_BOLA)
    assert a_la_bola(V2, al_escaner(BOLAS)).min() > borde - 0.1
    assert len(V2) > (a_la_bola(V, al_escaner(BOLAS)) > borde + 0.1).sum()  # y nada más
    assert F2.max() < len(V2)

    tapado = volumen.copy()
    fb.tapa_volumen(tapado, (PASO,) * 3, esquina, en_cbct, RADIO_BOLA)
    voxeles = np.argwhere(tapado != volumen)[:, ::-1] * PASO + esquina
    assert a_la_bola(voxeles, BOLAS).max() < borde + 0.1
    assert fb.bolas_en_volumen(tapado, (PASO,) * 3, esquina, RADIO_BOLA, N) == []


def test_el_error_vertical_lleva_signo() -> None:
    raiz = np.array([0.0, 0.0, 1.0])
    movida = R, T + 0.5 * raiz
    e = fb.error_de_pose(al_escaner(BOLAS), movida, POSE, raiz)
    assert e["median_mm"] == pytest.approx(0.5) and e["vertical_mm"] == pytest.approx(0.5)
    assert e["rotation_deg"] == pytest.approx(0.0, abs=1e-5)
    assert apply(*movida, al_escaner(BOLAS)) == pytest.approx(BOLAS + 0.5 * raiz)
