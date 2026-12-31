"""De quién es cada punto con número: las cuentas y los criterios, sin fabricar ningún paciente."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import numero_simulado as ns  # noqa: E402


def test_el_numero_bueno_es_el_que_le_puso_el_escaneo():
    """Donde falta un diente el escaneo puede correr los números. Eso se mide en otro sitio."""
    reales = np.array([36, 36, 36, 37, 37, 38, 0])
    tabla = ns.del_escaneo(reales, np.array([35, 35, 36, 36, 0, 0, 0]))
    assert (tabla[36], tabla[37], tabla[38]) == (35, 36, 0)


def test_cuenta_de_quien_es_cada_punto():
    #      suyo, del vecino, de enfrente, de nadie, suyo sin número, de enfrente y también suyo
    numero = np.array([36, 36, 36, 36, 0, 36])
    esperado = np.array([36, 37, 17, 36, 36, 17])
    dentro = np.array([True, True, True, False, True, True])
    misma = np.array([True, True, False, True, True, False])
    r = ns.cuenta(numero, esperado, dentro, misma, np.arange(6) == 5)
    assert r["numbered"] == 5
    assert [r[k] for k in ("own", "neighbour", "other_arch", "none")] == [0.2, 0.2, 0.4, 0.2]
    assert r["shared"] == 0.2, "el último cuenta como colado, y se da aparte"
    assert r["kept"] == pytest.approx(1 / 3)


def test_lo_que_la_regla_le_quita_a_cada_diente():
    """En la media de la arcada, un diente que pierde la mitad apenas se ve."""
    fdi = esperado = np.array([36, 36, 37, 37, 37, 37, 17])
    sin = np.array([36, 36, 37, 37, 37, 0, 36])
    con = np.array([36, 0, 37, 37, 37, 0, 0])
    r = ns.quita(sin, con, esperado, fdi, fdi != 17)
    assert r == {"all": pytest.approx(1 / 6), "teeth": {"36": 0.5, "37": 0.0}}


def test_una_punta_puede_quedar_fuera_por_un_lado():
    caja = np.zeros(3), np.array([60.0, 50.0, 40.0])
    puntas = {13: np.array([30.0, 20.0, 41.5]), 48: np.array([-2.0, 20.0, 20.0]),
              36: np.array([30.0, 20.0, 20.0])}
    assert ns.cortadas(puntas, *caja) == {"13": 1.5, "48": 2.0}


def fila(k: int, **cambios) -> dict:
    lado = {"own": 0.8, "other_arch": 0.01, "shared": 0.004, "neighbour": 0.1, "none": 0.09,
            "kept": 0.8, "too_long": []}
    return {"patient": f"apartados-1/{k // 2}", "vetoed": False, "stride": [1, 1, 1],
            "registration": {"median_mm": 0.1, "max_mm": 0.4}, "tips_cut_mm": {},
            "tips_cut_before_mm": {"13": 3.2}, "now": lado | cambios.pop("con", {}),
            "lost": {"all": 0.001, "teeth": {"36": 0.02}},
            "before": lado | {"other_arch": 0.2}} | cambios


def cumple(filas: list[dict]) -> list[bool | None]:
    return [c["met"] for c in ns.resume(filas)["criteria"].values()]


def test_un_solo_escaneo_malo_basta_para_no_cumplir():
    buenas = [fila(k) for k in range(23)]
    assert cumple([*buenas, fila(23)]) == [True] * 4
    assert cumple([*buenas, fila(23, con={"other_arch": 0.031})]) == [False, True, True, True]
    for quita in ({"all": 0.006, "teeth": {"36": 0.02}}, {"all": 0.001, "teeth": {"36": 0.12}}):
        assert cumple([*buenas, fila(23, lost=quita)]) == [True, False, True, True]
    assert cumple([*buenas, fila(23, tips_cut_mm={"23": 0.4})]) == [True, True, False, True]
    lejos = {"median_mm": 0.1, "max_mm": 1.6}
    assert cumple([*buenas, fila(23, registration=lejos)]) == [True, True, True, False]
    assert cumple(buenas) == [None] * 4, "si falta un escaneo no se dice ni sí ni no"
