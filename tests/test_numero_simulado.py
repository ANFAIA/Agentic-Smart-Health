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
    #                    suyo, del vecino, de enfrente, de nadie, suyo sin número, asoma
    numero = np.array([36, 36, 36, 36, 0, 0])
    esperado = np.array([36, 37, 17, 36, 36, 36])
    dentro = np.array([True, True, True, False, True, True])
    misma = np.array([True, True, False, True, True, True])
    asoma = np.array([False, False, False, False, False, True])
    r = ns.cuenta(numero, esperado, dentro, misma, asoma)
    assert r["numbered"] == 4
    assert [r[k] for k in ("own", "neighbour", "other_arch", "none")] == [0.25] * 4
    assert r["kept"] == pytest.approx(1 / 3) and r["kept_all"] == pytest.approx(1 / 4)


def fila(k: int, **cambios) -> dict:
    lado = {"own": 0.8, "other_arch": 0.01, "neighbour": 0.1, "none": 0.09, "kept": 0.8,
            "kept_all": 0.79, "too_long": []}
    return {"patient": f"apartados-2/{k // 2}", "vetoed": False, "stride": [1, 1, 1],
            "registration": {"median_mm": 0.1, "max_mm": 0.4}, "tips_cut_mm": {},
            "tips_cut_before_mm": {"13": 3.2}, "now": lado | cambios.pop("con", {}),
            "before": lado | {"other_arch": 0.2}} | cambios


def cumple(filas: list[dict]) -> list[bool | None]:
    return [c["met"] for c in ns.resume(filas)["criteria"].values()]


def test_un_solo_escaneo_malo_basta_para_no_cumplir():
    buenas = [fila(k) for k in range(23)]
    assert cumple([*buenas, fila(23)]) == [True] * 4
    assert cumple([*buenas, fila(23, con={"other_arch": 0.031})]) == [False, True, True, True]
    assert cumple([*buenas, fila(23, con={"kept": 0.794})]) == [True, False, True, True]
    assert cumple([*buenas, fila(23, tips_cut_mm={"23": 0.4})]) == [True, True, False, True]
    lejos = {"median_mm": 0.1, "max_mm": 1.6}
    assert cumple([*buenas, fila(23, registration=lejos)]) == [True, True, True, False]
    assert cumple(buenas) == [None] * 4, "si falta un escaneo no se dice ni sí ni no"
