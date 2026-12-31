"""De qué diente es el color de una foto: las cuentas y los criterios, sin ninguna foto."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import benchmark_color_fotos as bcf  # noqa: E402


def test_una_pieza_es_de_los_dientes_que_tiene_debajo() -> None:
    """Lleve el número que lleve. Lo que se mete en el de al lado no lo hace suyo."""
    experto = np.array([16] * 10 + [15] * 10 + [14] * 10 + [0] * 5)
    q = np.array([15] * 9 + [14] * 11 + [13] * 10 + [13] * 5)  # todo corrido un número
    assert bcf.dientes_de(q, experto) == {15: [16], 14: [15], 13: [14]}
    juntos = np.where(np.isin(experto, (15, 16)), 16, experto)
    assert bcf.dientes_de(juntos, experto) == {16: [15, 16], 14: [14]}


def test_la_persona_dice_el_primero_que_se_ve_entero() -> None:
    mapa = np.zeros((40, 200), int)
    for fdi, izquierda, derecha in ((17, 0, 15), (16, 15, 60), (15, 60, 95), (14, 95, 130),
                                    (43, 130, 200)):
        mapa[5:35, izquierda:derecha] = fdi
    assert bcf.primera(mapa) == 16


def _lectura(turno: str = "tal cual", foto: str = "2-derecha", dice: int = 17,
             vale: tuple[int, ...] = (17, 16), **corona: Any) -> dict[str, Any]:
    una = {"fdi": 15, "saved": True, "own_pixels": 0.95, "number_pixels": 0.95} | corona
    return {"turn": turno, "labels": "experto", "photo": foto, "gap": False, "declared": dice,
            "accepts": list(vale), "crowns": [una] if vale else []}


NADA: dict[str, Any] = {"vale": ()}


def _cumple(*filas: dict[str, Any]) -> list[bool]:
    return [c["pass"] for c in bcf.criterios(bcf.resume(list(filas))).values()]


def test_un_solo_color_en_otro_diente_basta_para_no_cumplir() -> None:
    bien = [_lectura(), _lectura(), _lectura("en espejo", **NADA), _lectura(bcf.DE_OTRA, **NADA)]
    assert _cumple(*bien) == [True, True, True, True]
    assert _cumple(*bien, _lectura(own_pixels=0.49)) == [False, True, True, True]
    # El color está en su sitio y el número es el de otro. Cuenta si se guarda.
    assert _cumple(*bien, _lectura(number_pixels=0.0)) == [True, False, True, True]
    assert _cumple(*bien, _lectura(number_pixels=0.0, saved=False)) == [True, True, True, True]
    for turno in ("en espejo", "del revés", bcf.DE_OTRA):
        assert _cumple(*bien, _lectura(turno)) == [True, True, False, True]


def test_cuenta_como_mal_lo_que_colaria_si_la_persona_se_equivoca() -> None:
    """Esa lectura solo vale si dice el 12, y dijo el 17. Cuenta igual: otro día puede decirlo."""
    rara = _lectura(vale=(12,), own_pixels=0.1)
    assert _cumple(_lectura(), rara) == [False, True, True, True]
    assert _cumple(_lectura("en espejo", vale=(12,))) == [True, True, False, True]
    # Pero para saber si el programa sirve, una lectura así no es una foto con color.
    assert _cumple(_lectura(), rara, rara)[3] is False


def test_solo_cuentan_las_fotos_de_lado_para_saber_si_sirve() -> None:
    de_frente = _lectura(foto="1-frente")
    assert _cumple(de_frente, _lectura(**NADA))[3] is False
    assert _cumple(de_frente, _lectura(**NADA), _lectura())[3] is True
