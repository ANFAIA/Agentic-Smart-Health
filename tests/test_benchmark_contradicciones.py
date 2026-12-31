"""El banco de las contradicciones: siembra lo que dice, y se daría cuenta si algo fallase."""

from __future__ import annotations

import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "scripts"))

import benchmark_contradicciones as banco  # noqa: E402
from uos.contradicciones import RULES, compare_sources  # noqa: E402

#: Lejos de las semillas de `medida`, que no se pueden gastar aquí.
SEMILLA = 5_000_000


def _variante(nombre: str) -> int:
    return next(k for k in range(len(banco.VARIANTES)) if banco.nombre_de(k) == nombre)


def _mal(f: dict[str, Any]) -> bool:
    return bool(f["de_mas"] or f["rutas_malas"] or f["compuerta_mal"]
                or (f["variante"] is not None and not f["encontrada"]))


@pytest.mark.parametrize("k", range(len(banco.VARIANTES)), ids=banco.nombre_de)
def test_cada_variante_siembra_su_contradiccion_y_nada_mas(k: int) -> None:
    f = banco.evalua((SEMILLA + k, k))
    assert not _mal(f), f


def test_se_siembra_cada_regla_de_la_tabla() -> None:
    assert {argumentos[0] for _, argumentos in banco.VARIANTES} == RULES.keys()


def test_los_casos_limpios_callan_y_ponen_a_prueba_las_excepciones() -> None:
    filas = [banco.evalua((SEMILLA + i, None)) for i in range(30)]
    assert not any(_mal(f) for f in filas)
    for excepcion in banco.EXCEPCIONES:
        assert any(f["avisa_sin"][excepcion] for f in filas), excepcion


@pytest.mark.parametrize("variante", [
    "presence-seen escaneo:hay informe:falta", "presence-seen escaneo:hay lista:falta"])
def test_se_calla_lo_que_otro_agente_ya_dijo_con_sus_palabras_de_ahora(variante: str) -> None:
    """La compuerta reconoce sus avisos por el texto: si cambiara, saldrían dos veces."""
    k = _variante(variante)
    assert any(banco.evalua((SEMILLA + i, k))["calladas"] for i in range(12))


def test_si_el_programa_no_encontrara_nada_el_banco_lo_diria(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(banco.contradicciones, "_choque", lambda _a, _b: "")
    assert _mal(banco.evalua((SEMILLA, 0)))


def test_si_saliera_con_otra_gravedad_el_banco_lo_diria(monkeypatch: pytest.MonkeyPatch) -> None:
    """Se compara con la de la regla que se sembró, aunque salga con otra que bloquea."""
    def con_otra(uos: Path) -> Any:
        h = compare_sources(uos)
        return replace(h, contradictions=[replace(
            c, rules=(*c.rules, "presence-people"), action="block") for c in h.contradictions])

    monkeypatch.setattr(banco, "compare_sources", con_otra)
    k = _variante("presence-lost informe:apunta ficha:falta")
    # Un caso urgente no se bloquea nunca.
    semilla = next(s for s in range(SEMILLA, SEMILLA + 50) if banco.siembra_par(
        random.Random(s), *banco.VARIANTES[k][1])[0].destino is None)
    assert not banco.evalua((semilla, k))["encontrada"]


def test_si_una_ruta_no_llevara_a_lo_que_dice_el_banco_lo_diria(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(banco.HALLAZGOS, "ausente", "caries")
    f = banco.evalua((SEMILLA, 0))
    assert f["encontrada"] and f["rutas_malas"]


def test_la_medida_no_se_repite_ni_sale_de_un_arbol_sucio(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["benchmark_contradicciones.py", "medida"])
    monkeypatch.setattr(banco, "SALIDA", tmp_path)

    class Sucio:
        revision_de_codigo = staticmethod(lambda: {"git_head": "x", "git_dirty": True})
        entorno_de_software = staticmethod(dict)

    monkeypatch.setattr(banco, "_carga", lambda _: Sucio)
    with pytest.raises(SystemExit, match="commit limpio"):
        banco.main()
    (tmp_path / f"medida-{banco.SEMILLAS['medida']}.json").write_text("{}")
    with pytest.raises(SystemExit, match="una sola vez"):
        banco.main()
