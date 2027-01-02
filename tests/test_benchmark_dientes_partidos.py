"""Cómo cuenta `scripts/benchmark_dientes_partidos.py` lo que avisa `desiguales`."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
import benchmark_dientes_partidos as bd  # noqa: E402


def _arcada(experto: list[int], etiquetas: list[int]) -> dict[str, Any]:
    """Diez puntos por número, todos con la misma superficie."""
    e, n = (np.repeat(np.array(x), 10) for x in (experto, etiquetas))
    return bd.que_esta_mal(n, e, np.ones(len(e)))


def test_una_arcada_bien_numerada_no_tiene_nada_mal() -> None:
    assert _arcada([0, 11, 12, 13], [0, 11, 12, 13]) == {"split": [], "wrong": False}


def test_una_corona_repartida_sale_con_sus_dos_numeros() -> None:
    mal = _arcada([0, 11, 12, 12, 12, 12], [0, 11, 11, 12, 12, 12])

    assert mal == {"split": [[12, 11, 12]], "wrong": True}


def test_tambien_esta_mal_lo_que_no_parte_ninguna_corona() -> None:
    corrido = _arcada([0, 16, 17], [0, 15, 16])
    perdido = _arcada([0, 16, 17], [0, 16, 0])
    en_la_encia = _arcada([0, 0, 16], [0, 18, 16])
    abarca_dos = _arcada([0, 16, 17], [0, 16, 16])

    for mal in (corrido, perdido, en_la_encia, abarca_dos):
        assert mal == {"split": [], "wrong": True}


def _fila(mal: bool = False, partidas: tuple[tuple[int, int], ...] = (),
          old: tuple[tuple[int, int], ...] = (), new: tuple[tuple[int, int], ...] = ()
          ) -> dict[str, Any]:
    return {"split": [[a, a, b] for a, b in partidas], "wrong": mal or bool(partidas),
            "old": [list(p) for p in old], "new": [list(p) for p in new]}


def test_el_aviso_se_cuenta_por_corona_y_por_arcada() -> None:
    r = bd.resume_aviso([
        _fila(partidas=((16, 17),), old=((16, 17),)),       # ya se decía
        _fila(partidas=((26, 27),), new=((26, 27),)),       # ahora sí
        _fila(partidas=((36, 37),), new=((34, 35),)),       # avisa de otra pareja: no cuenta
        _fila(partidas=((46, 47),)),                        # sigue callada
        _fila(), _fila(old=((11, 12),)), _fila(new=((11, 12),)),
    ])

    assert (r["split"], r["named_before"], r["named_now"]) == (4, 1, 2)
    assert (r["only_new"], r["only_new_and_wrong"]) == (3, 2)
    assert (r["fine"], r["fine_flagged"]) == (3, {"old": 1, "new": 1})
    assert r["arches_flagged"] == {"old": 2, "new": 3, "either": 5}
    assert r["criteria"] == {"V1": False, "V2": False, "V3": False}


def test_los_criterios_se_cumplen_justo_en_su_limite() -> None:
    filas = [_fila(partidas=((16, 17),), new=((16, 17),))] * 4 + [_fila(partidas=((16, 17),))]
    filas += [_fila(new=((11, 12),))] + [_fila()] * 9

    assert bd.resume_aviso(filas)["criteria"] == {"V1": True, "V2": True, "V3": True}
