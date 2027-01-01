"""Registrar un CBCT sobre otro (`scripts/registro_entre_cbct.py`), con dos CBCT del fantasma."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]


def _carga(nombre: str, ruta: Path):
    if nombre in sys.modules:
        return sys.modules[nombre]
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    assert spec and spec.loader
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = modulo
    spec.loader.exec_module(modulo)
    return modulo


e3 = _carga("registro_entre_cbct", RAIZ / "scripts/registro_entre_cbct.py")
fa = _carga("fantasma_arcada", RAIZ / "packages/fusion-agents/tests/fantasma_arcada.py")

# La segunda toma: la cabeza girada 6° y en otro sitio, otro vóxel y un hueco de dos milímetros.
GIRO, LLEVA = fa.rotacion(np.array([1.0, 0.3, -0.2]), 6.0), np.array([7.0, -4.0, 11.0])


@pytest.fixture(scope="module")
def tomas() -> list[tuple[np.ndarray, np.ndarray]]:
    """`[(centros, hu) de cada CBCT]`, la misma boca en los dos."""
    boca = {"raices": "realistas", "oclusion": "sobremordida"}
    cortes = np.arange(-20.0, 20.0, 0.45)
    uno, hu1 = fa.campo_cbct(paso=0.5, cortes_z=cortes, **boca)
    dos, hu2 = fa.campo_cbct(paso=0.45, inclinacion=GIRO,
                             cortes_z=cortes[(cortes < 2.0) | (cortes > 4.0)], **boca)
    return [(e3.centros_de(uno), hu1), (e3.centros_de(dos) + LLEVA, hu2)]


@pytest.fixture(scope="module")
def preparados(tomas):
    return [e3.prepara(c, hu, "upper") for c, hu in tomas]


@pytest.fixture(scope="module")
def registrado(preparados):
    return e3.registra_entre_cbct(*preparados)


def _error(r: dict) -> float:
    """A qué distancia deja cada corona de la primera toma, como mucho."""
    coronas, _ = fa.centros_coronas("upper")
    en_dos = coronas @ GIRO.T + LLEVA
    return float(np.linalg.norm(en_dos @ r["R"].T + r["t"] - coronas, axis=1).max())


def test_lleva_una_toma_sobre_la_otra(registrado) -> None:
    informe = registrado["informe"]
    assert _error(registrado) < 0.2  # con vóxeles de medio milímetro
    assert informe["veto"] is None and informe["coverage"] > 0.9
    assert informe["axis_angles_deg"] == pytest.approx(
        np.degrees(np.arccos(np.diag(GIRO))), abs=0.3)


def test_al_dejar_fuera_un_sextante_casi_no_se_mueve(registrado) -> None:
    fuera = registrado["informe"]["leave_one_out"]
    assert set(fuera["groups"]) == {"1", "2", "3"} and fuera["jackknife"]["n_groups"] == 3
    assert fuera["jackknife"]["sigma_p95_mm"] < 0.3


def test_con_normales_de_un_corte_la_altura_no_se_mide(preparados, registrado) -> None:
    """La traslación vertical se queda donde la puso el arranque, y el informe lo enseña."""
    plano = e3.registra_entre_cbct(*preparados, normales="plano")
    dice, bien = (r["informe"]["conditioning"] for r in (plano, registrado))
    assert dice["worst_axis"] == "superior" and dice["translation_eigenvalues"][0] < 1e-6
    assert bien["translation_eigenvalues"][0] > 100
    assert _error(plano) > 3 * _error(registrado)


def test_si_sale_girado_de_mas_hay_veto(preparados, monkeypatch) -> None:
    monkeypatch.setattr(e3, "ANGULO_MAX_GRADOS", 3.0)
    assert "máximo 3°" in e3.registra_entre_cbct(*preparados)["informe"]["veto"]


def test_sin_esmalte_lo_dice(tomas) -> None:
    centros, hu = tomas[0]
    with pytest.raises(ValueError, match="gaussianas de esmalte"):
        e3.prepara(centros, np.minimum(hu, 1500.0), "upper")


# --- el contorno de las coronas ---------------------------------------------- #
def test_el_contorno_es_el_borde_de_la_corona_y_no_el_de_la_raiz(tomas) -> None:
    P, N2 = e3.contorno_de_corona(*tomas[0], 0.0, "upper")
    # La raíz empieza 3 mm por encima del centro de la corona, es igual de ancha y llega a 25 mm.
    assert P[:, 2].max() < fa.CENTRO_Z + fa.CUELLO_MM + 1e-9
    coronas, fdi = fa.centros_coronas("upper")
    semi = np.stack([fa.semiejes(int(f)) for f in fdi])
    en_corona = ((P[:, None] - coronas) / semi) ** 2
    rho = np.sqrt(en_corona.sum(-1).min(axis=1))  # 1 es la superficie de la corona
    arriba = P[:, 2] > 4.0  # más abajo se mezclan las cúspides de la otra arcada
    assert arriba.sum() > 1000 and abs(float(np.median(rho[arriba])) - 1.0) < 0.03
    hacia_fuera = P - coronas[en_corona.sum(-1).argmin(axis=1)]
    assert np.mean(np.einsum("ij,ij->i", hacia_fuera[arriba, :2], N2[arriba]) > 0) > 0.98


def test_un_pico_de_ruido_en_el_perfil_no_es_la_otra_arcada() -> None:
    """Unas pocas gaussianas sueltas dan un máximo, y el valle hasta él no es la mordida."""
    cortes = np.round(np.arange(-10.0, 20.0, 0.4), 3)

    def perfil(alturas: dict[float, int]) -> dict:
        return e3.perfil_de_esmalte(
            np.concatenate([cortes, *(np.full(n, z) for z, n in alturas.items())]))

    una = {float(z): 400 for z in cortes if abs(z) <= 3}
    ruido = perfil(una | {float(z): 2 for z in cortes if abs(z - 13) <= 0.5})
    assert not ruido["bimodal"]
    assert ruido["second_peak_ignored_mm"] == pytest.approx(13.0, abs=0.6)
    dos = perfil(una | {float(z): 300 for z in cortes if abs(z - 12) <= 3})
    assert dos["bimodal"] and 3 < dos["valley_mm"] < 9
