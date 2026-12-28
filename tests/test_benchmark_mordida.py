"""`benchmark_mordida.py`: el reparto, la palabra del informe y el criterio. Sin datos ni GPU."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

RUTA = Path(__file__).resolve().parent.parent / "scripts/benchmark_mordida.py"
_spec = importlib.util.spec_from_file_location("benchmark_mordida", RUTA)
assert _spec and _spec.loader
bm = importlib.util.module_from_spec(_spec)
sys.modules["benchmark_mordida"] = bm
_spec.loader.exec_module(bm)

R, N, A = bm.NIVELES


# Frases inventadas: ninguna sale de Bite2Text, que no permite redistribuir sus textos.
@pytest.mark.parametrize(("informe", "resalte", "solapamiento"), [
    ("Overjet nella norma, overbite aumentato.", N, A),
    ("Overjet e overbite ridotti.", R, R),
    ("L'over-jet è aumentato. Lo stesso vale per l'over bite, anch'esso aumentato.", A, A),
    ("Overjet aumentato così come l'overbite.", A, A),
    ("Overjet normale o appena ridotto.", N, None),          # manda la primera palabra
    ("Overjet negativo. Rapporti verticali corretti.", R, N),
    ("Overjet corretto; morso profondo anteriore.", N, A),
    ("Morso aperto anteriore.", None, R),
    ("Morso aperto posteriore.", None, None),                # no dice nada de los incisivos
    ("Overjet e overbite non valutabili.", None, None),
    ("Prima classe molare e canina, linee mediane centrate.", None, None),
])
def test_lee_la_palabra_del_informe(informe: str, resalte: str | None,
                                    solapamiento: str | None) -> None:
    assert bm.lee_palabras(informe) == {"resalte": resalte, "solapamiento": solapamiento}


def _bite2text(raiz: Path, firmas: dict[str, list[str]]) -> None:
    for caso, clinicos in firmas.items():
        for carpeta in ("ios", "reports_ios_en", "reports_ios_it"):
            (raiz / caso / carpeta).mkdir(parents=True)
        for arcada in bm.ARCADAS:
            (raiz / caso / f"ios/ios_{arcada}.stl").touch()
        for i, clinico in enumerate(clinicos):
            (raiz / caso / f"reports_ios_it/{clinico}_{i}.txt").touch()


def test_la_medida_solo_lleva_pares_que_no_se_han_mirado(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    firmas = [["12", "18"], ["12", "12"], ["12"], ["12", "18", "18"], ["12", "18"]]
    _bite2text(tmp_path, {f"F{i:03d}": firmas[i % 5] for i in range(200)})
    monkeypatch.setattr(bm, "BITE2TEXT", tmp_path)
    monkeypatch.setattr(bm, "N_MEDIDA", 1000)
    p = bm.particion()
    pares = {f"F{i:03d}" for i in range(200) if i % 5 in (0, 4)}
    assert len(p["diseno"]) == 80 and set(p["medida"]) == pares - set(p["diseno"])
    monkeypatch.setattr(bm, "N_MEDIDA", 20)
    assert len(bm.particion()["medida"]) == 20 and set(bm.particion()["medida"]) <= pares
    with pytest.raises(SystemExit, match="reparto"):
        bm.casos_de("medida")


def test_el_reparto_y_el_criterio_estan_fijados_como_se_preregistraron() -> None:
    assert (bm.MARGEN, bm.ALFA, bm.REMUESTRAS, bm.CLINICOS) == (0.10, 0.05, 10_000, ("12", "18"))
    assert bm.MEDIDAS == ("resalte", "solapamiento") and bm.N_REFERENCIAS == 18


def _kappa(x: list[int], y: list[int]) -> float:
    """κ de Cohen a mano, desde la tabla de confusión."""
    tabla = np.zeros((4, 4))
    for a, b in zip(x, y, strict=True):
        tabla[a, b] += 1
    tabla /= tabla.sum()
    azar = tabla.sum(0) @ tabla.sum(1)
    return (np.trace(tabla) - azar) / (1 - azar)


def test_kappa_sale_igual_que_a_mano() -> None:
    T = np.random.default_rng(1).integers(0, 4, (5, 60, 3))
    k = bm.kappas(T)
    for r in range(5):
        for j, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
            assert k[r, j] == pytest.approx(_kappa(T[r, :, a].tolist(), T[r, :, b].tolist()))


def _ternas(n: int, ruido_sistema: float, sin_medir: float = 0.0) -> list[tuple[str, str, str]]:
    """Dos clínicos que aciertan el 85 % de las veces y un sistema que falla lo que se le diga."""
    rng = np.random.default_rng(0)
    verdad = rng.integers(0, 3, n)

    def lee(falla: float) -> np.ndarray:
        return np.where(rng.random(n) < falla, rng.integers(0, 3, n), verdad)

    sistema = [bm.NO_MEDIDO if rng.random() < sin_medir else bm.NIVELES[i]
               for i in lee(ruido_sistema)]
    uno, otro = ([bm.NIVELES[i] for i in lee(0.15)] for _ in range(2))
    return list(zip(sistema, uno, otro, strict=True))


def test_pasa_si_coincide_como_otro_clinico_y_no_pasa_si_coincide_menos() -> None:
    como_ellos = bm.criterio(_ternas(1500, 0.15))
    assert como_ellos["pass"] and abs(como_ellos["delta"]) < 0.05
    assert como_ellos["lower_limit"] < como_ellos["delta"]
    assert not bm.criterio(_ternas(1500, 0.40))["pass"]


def test_con_pocos_casos_no_se_puede_saber_y_no_saberlo_es_no_pasar() -> None:
    pocos = _ternas(40, 0.15)
    a, b = bm.criterio(pocos), bm.criterio(pocos * 40)
    assert a["delta"] == pytest.approx(b["delta"])
    assert b["pass"] and not a["pass"]


def test_no_medir_cuenta_como_no_coincidir() -> None:
    todos, faltan = bm.criterio(_ternas(1500, 0.05)), bm.criterio(_ternas(1500, 0.05, 0.3))
    assert todos["pass"] and not faltan["pass"]
    assert faltan["cases"] == todos["cases"]


def _fila(sistema: str, uno: str | None, otro: str | None) -> dict:
    dicho = lambda p: {"resalte": p, "solapamiento": None}  # noqa: E731
    fila = {"case": "F000", "words": {"12": dicho(uno), "18": dicho(otro)},
            "system": {"resalte": sistema}}
    if sistema == bm.NO_MEDIDO:
        return {**fila, "reason": "no se tocan"}
    return {**fila, "mm": {"resalte": 2.0}, "error_mm": {"resalte": 0.3}}


def test_solo_cuentan_los_casos_en_que_se_pronuncian_los_dos() -> None:
    filas = [_fila(N, N, N)] * 6 + [_fila(A, A, N)] * 2 + [_fila(R, A, A), _fila(R, A, N)] + [
        _fila(bm.NO_MEDIDO, R, R), _fila(N, None, A), _fila(N, N, None)]
    r = bm.resume(filas, "resalte")
    assert r["cases"] == 11 and r["not_measured"] == 1
    assert r["agree"] == {"system_1": 8, "system_2": 6, "clinicians": 8}
    assert (r["both_clinicians_agree"], r["system_agrees_with_both"], r["opposite"]) == (8, 6, 1)


@pytest.fixture
def salida(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    codigo = {"git_head": "abc", "git_dirty": False}
    monkeypatch.setattr(bm, "_carga", lambda _: SimpleNamespace(
        revision_de_codigo=lambda: codigo, entorno_de_software=dict))
    monkeypatch.setattr(bm, "SALIDA", tmp_path)
    monkeypatch.setattr(bm, "CODIGO", codigo, raising=False)
    (tmp_path / "medida").mkdir()
    return tmp_path


def test_la_medida_sale_una_vez_y_de_un_solo_commit_limpio(salida: Path) -> None:
    assert bm._registro("medida")["code"]["git_head"] == "abc"
    bm.CODIGO["git_dirty"] = True
    with pytest.raises(SystemExit, match="sin confirmar"):
        bm._registro("medida")
    assert bm._registro("diseno")["code"]["git_dirty"]        # diseñar sí se puede
    bm.CODIGO["git_dirty"] = False
    (salida / "medida/run-record-0-2.json").write_text(json.dumps({"code": {"git_head": "def"}}))
    with pytest.raises(SystemExit, match="otro commit"):
        bm._registro("medida")
    (salida / "medida.json").write_text("{}")
    with pytest.raises(SystemExit, match="una sola vez"):
        bm._registro("medida")
