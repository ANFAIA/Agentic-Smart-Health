"""`benchmark_huecos.py`: el reparto, la prueba de signos y los criterios. Sin datos ni GPU."""

from __future__ import annotations

import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
from core_schemas import EstadoPieza

RUTA = Path(__file__).resolve().parent.parent / "scripts/benchmark_huecos.py"
_spec = importlib.util.spec_from_file_location("benchmark_huecos", RUTA)
assert _spec and _spec.loader
bh = importlib.util.module_from_spec(_spec)
sys.modules["benchmark_huecos"] = bh
_spec.loader.exec_module(bh)

COMPLETO = [11, 12, 13, 14, 15, 16, 17]


def test_un_hueco_es_una_pieza_que_falta_con_otra_detras() -> None:
    assert bh.tipo_de_cuadrante({1, 2, 3, 5, 6, 7}) == "gap"
    assert bh.tipo_de_cuadrante({1, 2, 3, 4, 5, 6, 8}) == "gap"   # falta el 7, está el 8
    assert bh.tipo_de_cuadrante({1, 2, 3, 4, 5, 6}) == "short"
    assert bh.tipo_de_cuadrante({1, 2, 3, 4, 5, 6, 7}) == "complete"


def _filas(n: int) -> list[dict]:
    return [{"case": f"{i:03d}", "arch": "upper" if i % 2 else "lower",
             "codes": [c + (0 if i % 2 else 30) for c in COMPLETO if i % 3 or c != 14]}
            for i in range(n)]


def test_el_reparto_no_comparte_arcadas_ni_depende_del_orden() -> None:
    filas = _filas(120)
    p = bh.particion(filas)
    assert not set(p["diseno"]) & set(p["medida"])
    assert len(p["diseno"]) + len(p["medida"]) == 120 and len(p["diseno"]) == 40
    assert bh.particion(filas[::-1]) == p
    con_hueco = {bh.nombre(f) for f in filas if len(f["codes"]) == 6}
    assert abs(len(con_hueco & set(p["diseno"])) - len(con_hueco) / 3) <= 1


def test_la_lista_equivocada_confunde_el_hueco_con_el_de_detras() -> None:
    assert bh.lista_equivocada({11, 12, 13, 15, 16, 21, 22}, "upper") == {
        11, 12, 13, 14, 16, 21, 22}
    lista = bh.lista_de({11, 12}, "upper")
    assert lista.estado(12) is EstadoPieza.PRESENTE and lista.estado(28) is EstadoPieza.AUSENTE
    sin_8 = bh.lista_de({11, 12}, "upper", con_8=False)
    assert sin_8.estado(27) is EstadoPieza.AUSENTE
    assert sin_8.estado(28) is EstadoPieza.NO_EXAMINADA


def test_los_errores_de_lista_se_prueban_donde_corren_a_otros() -> None:
    errores = bh.errores_de_lista("1_lower", {31, 32, 34, 36, 41, 42})
    assert ("outdated", 33) in errores                      # el primero que falta, no el 35
    [errata] = [c for e, c in errores if e == "typo" and c // 10 == 3]
    assert errata in {31, 32, 34}                           # el 36 no tiene a nadie detrás
    assert [c for _, c in errores if c // 10 == 4] == [41]  # sin hueco, solo la errata
    assert errores == bh.errores_de_lista("1_lower", {31, 32, 34, 36, 41, 42})


def test_un_diente_lleva_su_numero_si_lo_lleva_la_mitad_de_su_area() -> None:
    experto = np.array([36] * 4 + [37] * 4 + [0] * 8)
    area = np.array([1.0, 1.0, 1.0, 3.0] + [1.0] * 12)
    pred = np.array([35, 35, 35, 36, 37, 37, 0, 35] + [37] * 8)
    # El 36 por área (3 de 6); el 37 justo la mitad, aunque su etiqueta se desborde en la encía.
    assert bh.bien_numeradas(pred, experto, area) == {36, 37}
    pred[4] = 36
    assert bh.bien_numeradas(pred, experto, area) == {36}


@pytest.mark.parametrize("d", [[1, 1, 1, 1, 1], [2, 1, -1, 1, 0], [-1], [0, 0], [2, 2, -1, -1]])
def test_la_prueba_de_signos_es_exacta(d: list[int]) -> None:
    con = [x for x in d if x]
    sumas = [sum(s * abs(x) for s, x in zip(signos, con, strict=True))
             for signos in itertools.product((1, -1), repeat=len(con))]
    assert bh.p_signos(d) == pytest.approx(sum(s >= sum(con) for s in sumas) / len(sumas))


def _cuadrante(tipo: str, antes: int, despues: int, aviso: bool, inventa: bool = False) -> dict:
    dientes = [11, 12, 13]
    return {"kind": tipo, "teeth": dientes, "alert": aviso, "alert_wrong_list": True,
            "correct": {"libre": dientes[:antes], bh.METODO: dientes[:despues]},
            "invented": {"libre": [14] if inventa else [], bh.METODO: []}}


def test_un_diente_inventado_que_la_lista_quita_no_cuenta_como_mejora() -> None:
    filas = [{"quadrants": [_cuadrante("gap", 3, 3, True, inventa=True)]} for _ in range(20)]
    k = bh.criterios(filas, bh.METODO)
    assert k["C1_gap_quadrants"]["before"] == k["C1_gap_quadrants"]["after"] == 20
    assert not k["C1_gap_quadrants"]["pass"] and not k["list_applied"]
    assert k["C4_alert_when_right"]["right"] == 0   # inventaba: no es un aviso de más


def test_la_unidad_de_c1_es_la_arcada() -> None:
    """Dos cuadrantes que mejoran juntos en la misma boca son una sola prueba a favor."""
    juntos = [{"quadrants": [_cuadrante("gap", 2, 3, True)] * 2} for _ in range(4)]
    sueltos = [{"quadrants": [_cuadrante("gap", 2, 3, True)]} for _ in range(8)]
    assert bh.criterios(juntos, bh.METODO)["C1_gap_quadrants"]["p"] == 1 / 2 ** 4
    assert bh.criterios(sueltos, bh.METODO)["C1_gap_quadrants"]["p"] == 1 / 2 ** 8


def test_la_lista_no_se_aplica_si_estropea_mas_del_dos_por_ciento() -> None:
    mejoran = [{"quadrants": [_cuadrante("gap", 2, 3, True)]} for _ in range(10)]
    quietos = [{"quadrants": [_cuadrante("complete", 3, 3, False)]} for _ in range(98)]
    roto = [{"quadrants": [_cuadrante("complete", 3, 2, False)]}]
    assert bh.criterios(mejoran + quietos + roto * 2, bh.METODO)["list_applied"]
    assert not bh.criterios(mejoran + quietos + roto * 3, bh.METODO)["list_applied"]


def test_el_aviso_se_queda_solo_si_salta_cuando_debe_y_calla_cuando_debe() -> None:
    mal = [{"quadrants": [_cuadrante("gap", 2, 3, i < 17)]} for i in range(20)]
    bien = [{"quadrants": [_cuadrante("complete", 3, 3, i < 1)]} for i in range(10)]
    assert bh.criterios(mal + bien, bh.METODO)["alert_kept"]
    callado = [{"quadrants": [_cuadrante("gap", 2, 3, i < 16)]} for i in range(20)]
    assert not bh.criterios(callado + bien, bh.METODO)["alert_kept"]


def test_los_criterios_estan_fijados_como_se_preregistraron() -> None:
    assert (bh.ALFA, bh.MAXIMO_ESTROPEADOS, bh.MINIMO_AVISO, bh.MAXIMO_AVISO_DE_MAS) == (
        0.05, 0.02, 0.85, 0.10)
    assert bh.FRACCION_DISENO == 1 / 3 and bh.N_REFERENCIAS == 18


def test_la_medida_no_se_repite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bh, "SALIDA", tmp_path)
    assert bh.resultado_de_medida() is None
    (tmp_path / "medida-abc.json").write_text("{}")
    assert bh.resultado_de_medida() == tmp_path / "medida-abc.json"
