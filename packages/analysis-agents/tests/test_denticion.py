"""Numerar sabiendo qué piezas faltan: la prohibición, el aviso y lo que llega a revisión."""

from __future__ import annotations

import numpy as np
import pytest
from analysis_agents.denticion import (
    AUSENTE_ENCONTRADA,
    COMO_DOS,
    MEDIO_DIENTE,
    NUMERO_DUDOSO,
    PRESENTE_NO_ENCONTRADA,
    Limites,
    Seguridad,
    anula_codigos,
    area_normal,
    avisos,
    avisos_de_duda,
    codigos_de_arcada,
    codigos_prohibidos,
    compara,
    dudas,
    motivos,
    registro,
)
from core_schemas import Denticion


def _lista(revisada: bool = True, **piezas: str) -> Denticion:
    return Denticion(origen="odontograma", revisada=revisada,
                     piezas={k.lstrip("d"): v for k, v in piezas.items()})


def _completa(arcada: str, ausentes: tuple[int, ...] = ()) -> Denticion:
    return Denticion(origen="odontograma", revisada=True, piezas={
        str(c): "ausente" if c in ausentes or c % 10 == 8 else "presente"
        for c in codigos_de_arcada(arcada)})


def _areas(arcada: str, sin: tuple[int, ...] = (), **otras: float) -> dict[int, float]:
    a = {c: area_normal(c) for c in codigos_de_arcada(arcada) if c % 10 < 8 and c not in sin}
    return a | {int(k.lstrip("d")): v for k, v in otras.items()}


# --- la prohibición --------------------------------------------------------- #
def test_solo_se_prohibe_lo_que_la_lista_da_por_ausente():
    d = _lista(d14="ausente", d15="no_examinada", d16="implante", d17="presente", d34="ausente")
    assert codigos_prohibidos(d, "upper") == [14]
    assert codigos_prohibidos(d, "lower") == [34]


def test_un_diente_de_leche_en_su_sitio_impide_prohibir_el_numero():
    """El modelo pone 15 al 55: prohibir el 15 le quitaría el número a un diente que está."""
    d = _lista(d15="ausente", d55="presente", d25="ausente")
    assert codigos_prohibidos(d, "upper") == [25]


def test_sin_nada_que_prohibir_la_salida_es_la_misma_y_no_una_copia():
    logp = np.log(np.full((4, 3), 1 / 3))
    assert anula_codigos(logp, [0, 14, 15], []) is logp


def test_un_numero_prohibido_pasa_a_la_siguiente_opcion_y_sigue_siendo_probabilidad():
    codigos = [0, 14, 15]
    logp = np.log(np.array([[.1, .7, .2], [.5, .4, .1], [.05, .05, .9]], dtype=np.float32))
    m = anula_codigos(logp, codigos, [14])
    assert list(np.asarray(codigos)[m.argmax(axis=1)]) == [15, 0, 15]
    np.testing.assert_allclose(np.exp(m).sum(axis=1), 1.0, atol=1e-6)
    assert m.dtype == logp.dtype
    assert logp[0, 1] == pytest.approx(np.log(.7))   # la entrada no se toca


# --- el aviso --------------------------------------------------------------- #
def test_si_todo_cuadra_no_hay_aviso():
    d = _completa("upper", ausentes=(14,))
    assert compara(_areas("upper", sin=(14,)), d, "upper") == []


def test_un_diente_entero_donde_falta_uno_es_un_conflicto_y_un_trozo_no():
    d = _completa("upper", ausentes=(14,))
    entero, trozo = area_normal(14) * MEDIO_DIENTE, area_normal(14) * (MEDIO_DIENTE - .01)
    [c] = compara(_areas("upper", sin=(14,), d14=entero), d, "upper")
    assert (c.fdi, c.tipo) == (14, AUSENTE_ENCONTRADA)
    assert compara(_areas("upper", sin=(14,), d14=trozo), d, "upper") == []


def test_una_pieza_presente_que_el_modelo_no_encuentra_es_un_conflicto():
    [c] = compara(_areas("lower", sin=(37,)), _completa("lower"), "lower")
    assert (c.fdi, c.tipo, c.area_mm2) == (37, PRESENTE_NO_ENCONTRADA, 0.0)


def test_lo_no_examinado_y_los_implantes_ni_faltan_ni_sobran():
    d = _lista(d14="ausente", d16="implante")
    assert compara(_areas("upper", sin=(14, 16, 17)), d, "upper") == []


def test_los_terceros_molares_no_se_comparan_pero_si_se_prohiben():
    d = _completa("lower")
    assert compara(_areas("lower", d38=200.0, d48=200.0), d, "lower") == []
    assert codigos_prohibidos(d, "lower") == [48, 38]


def test_un_diente_de_leche_no_encontrado_se_nombra_con_su_numero():
    d = _lista(d15="ausente", d55="presente")
    [c] = compara({}, d, "upper")
    assert (c.fdi, c.tipo) == (55, PRESENTE_NO_ENCONTRADA)
    assert compara({15: area_normal(15)}, d, "upper") == []


# --- lo que llega a la persona ---------------------------------------------- #
def test_hay_un_motivo_por_cuadrante_y_no_elige_quien_tiene_razon():
    d = _completa("upper", ausentes=(14, 24))
    areas = _areas("upper", sin=(17,))
    m = motivos(registro(d, "upper", areas, compara(areas, d, "upper"), aplicada=False))
    assert len(m) == 2
    assert "cuadrante 1" in m[0] and "14" in m[0] and "17" in m[0]
    assert "cuadrante 2" in m[1] and "24" in m[1]
    assert all("la lista está mal o los números están corridos" in x for x in m)


def test_una_lista_sin_revisar_y_los_dientes_de_leche_se_declaran():
    d = _lista(revisada=False, d15="ausente", d55="presente")
    areas = {15: area_normal(15)}
    m = motivos(registro(d, "upper", areas, compara(areas, d, "upper"), aplicada=False))
    assert any("55 lleva 15" in x for x in m)
    assert any("no la ha revisado nadie" in x for x in m)


def test_el_registro_va_en_ingles_y_guarda_lo_que_permite_auditar():
    d = _completa("upper", ausentes=(14,))
    areas = _areas("upper")
    r = registro(d, "upper", areas, compara(areas, d, "upper"), aplicada=False)
    assert r["states"]["14"] == "absent" and r["states"]["15"] == "present"
    assert r["absent_codes"] == [18, 14, 28]
    assert r["conflicts"][0]["kind"] == "absent_but_found"
    assert r["model_areas_mm2"]["14"] == area_normal(14) and r["placement"] is None


def _puesta(**campos: list[int]) -> dict:
    return {"quadrants": [], "renumbered_from": {}, "not_found": [], "contradicted": [],
            "not_countable": [], "tooth_scale": 1.0} | campos


def test_el_aviso_dice_si_se_siguio_la_lista_y_donde_no():
    d = _completa("lower", ausentes=(35, 45))
    areas = _areas("lower", sin=(37, 47))              # corridos los dos lados
    conflictos = compara(areas, d, "lower")

    def dice(aplicada: bool, **campos: list[int]) -> dict[int, str]:
        return avisos(registro(d, "lower", areas, conflictos, aplicada=aplicada,
                               colocacion=_puesta(**campos)))

    seguida = dice(True, quadrants=[3, 4], not_found=[47])
    assert "Se ha seguido la lista:" in seguida[3] and "sitio para 47" in seguida[4]
    contradicha = dice(True, quadrants=[3], contradicted=[4])
    assert "sobra un diente entero" in contradicha[4] and "seguido" not in contradicha[4]
    assert "la lista está mal o los números" in dice(False, quadrants=[3, 4])[3]


def test_un_cuadrante_donde_no_se_siguio_la_lista_avisa_aunque_no_haya_conflicto():
    """Un 38 de más no es un conflicto, pero si por él no se siguió la lista hay que decirlo."""
    d = _completa("lower")
    [aviso] = motivos(registro(d, "lower", _areas("lower", d38=150.0), [], aplicada=True,
                               colocacion=_puesta(contradicted=[3])))
    assert "cuadrante 3" in aviso and "no cuadra" in aviso


def test_un_diente_de_leche_avisa_en_el_cuadrante_del_que_le_sucede():
    d = _lista(d15="ausente", d55="presente")
    areas: dict[int, float] = {}
    r = registro(d, "upper", areas, compara(areas, d, "upper"), aplicada=True,
                 colocacion=_puesta(not_countable=[1]))
    assert list(avisos(r)) == [1] and "55" in avisos(r)[1]


def test_cuadra_por_igual_en_los_cuatro_cuadrantes():
    for arcada in ("upper", "lower"):
        for c in codigos_de_arcada(arcada):
            if c % 10 == 8:
                continue
            assert [x.fdi for x in compara(_areas(arcada), _completa(arcada, (c,)), arcada)] == [c]


# --- de qué duda el modelo, diga lo que diga la lista ------------------------ #
def _boca(talla: float = 1.0, **otras: float) -> tuple[np.ndarray, np.ndarray, Seguridad]:
    """`(etiquetas, área, seguridad)`: un vértice por diente, a la talla que se diga."""
    areas = {c: a * talla for c, a in _areas("lower").items()} | {
        int(k.lstrip("d")): a * talla for k, a in otras.items()}
    codigos = (0, *codigos_de_arcada("lower"))
    prob = np.full((len(areas), len(codigos)), 0.01)
    prob[np.arange(len(areas)), [codigos.index(c) for c in areas]] = 0.85
    return (np.array(list(areas)), np.array(list(areas.values())),
            Seguridad(prob, codigos, Limites(encia=0.12, numero=0.6, tamano=1.8)))


def test_un_modelo_seguro_con_dientes_normales_no_duda_de_nada():
    for talla in (0.8, 1.0, 1.5):
        assert dudas(*_boca(talla)) == []


def test_duda_del_numero_y_del_que_mide_como_dos():
    etiquetas, area, seguridad = _boca(1.4, d37=2.2 * area_normal(37))
    seguridad.prob[etiquetas == 34, seguridad.codigos.index(34)] = 0.45
    d = dudas(etiquetas, area, seguridad)
    assert [(x.fdi, x.tipo) for x in d] == [(34, NUMERO_DUDOSO), (37, COMO_DOS)]
    assert d[0].valor == pytest.approx(0.45) and d[1].valor == pytest.approx(2.2)


def test_de_un_trozo_de_diente_no_se_avisa():
    etiquetas, area, seguridad = _boca(d48=20.0)
    seguridad.prob[etiquetas == 48] = 0.05
    assert dudas(etiquetas, area, seguridad) == []


def test_las_dudas_se_cuentan_por_cuadrante_y_sin_repetir_el_de_la_lista():
    bloque = [{"fdi": 34, "kind": NUMERO_DUDOSO, "value": 0.45},
              {"fdi": 35, "kind": NUMERO_DUDOSO, "value": 0.5},
              {"fdi": 37, "kind": COMO_DOS, "value": 2.2},
              {"fdi": 46, "kind": COMO_DOS, "value": 1.9}]
    a = avisos_de_duda(bloque)
    assert "duda de qué número llevan 34 y 35; 37 mide como dos dientes" in a[3]
    assert list(a) == [3, 4] and list(avisos_de_duda(bloque, {3})) == [4]
    assert avisos_de_duda([]) == {}
