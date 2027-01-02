"""`benchmark_mordida.py`: el reparto, la palabra del informe, el criterio y la evaluación entera
con un Bite2Text inventado. Sin datos ni GPU."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parent.parent


def _carga(nombre: str, ruta: str):  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / ruta)
    assert spec and spec.loader
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = modulo
    spec.loader.exec_module(modulo)
    return modulo


bm = _carga("benchmark_mordida", "scripts/benchmark_mordida.py")
_boca = _carga("boca_de_cajas", "packages/analysis-agents/tests/test_mordida.py")._boca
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
    # Una palabra negada o comparada con la norma no dice eso, y no se adivina qué dice.
    ("L'overjet non è nella norma, l'overbite è nella norma.", None, N),
    ("L'overjet non è aumentato mentre l'overbite è ridotto.", None, R),
    ("L'overjet è superiore alla norma mentre l'overbite è nella norma.", None, N),
    ("L'overjet è nella norma, mentre l'overbite non appare corretto.", N, None),
    ("I rapporti verticali non sono corretti.", None, None),
    # Ni se toma la palabra de la otra medida si la suya no se entiende.
    ("L'overjet è invertito mentre l'overbite è nella norma.", None, N),
    ("L'overjet non è valutabile, l'overbite è aumentato.", None, A),
    ("L'overjet non è valutabile con certezza, sembra aumentato.", None, None),
    ("L'overjet è aumentato, l'overbite non si può misurare.", A, None),
    ("L'overjet è nella norma sui centrali. L'overjet è ridotto sui laterali.", N, None),
    ("Non si rileva l'overjet; aumentato l'affollamento.", None, None),
    ("Rapporti trasversali aumentati mentre i rapporti verticali sono corretti.", None, N),
    ("Dimensione verticale ridotta.", None, None),           # la de la cara, no la mordida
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
    p = bm.particion()
    pares = {f"F{i:03d}" for i in range(200) if i % 5 in (0, 4)}
    assert len(p["diseno"]) == 80 and set(p["medida"]) == pares - set(p["diseno"])
    with pytest.raises(SystemExit, match="reparto"):
        bm.casos_de("medida")


def test_los_nuevos_estan_sin_mirar_y_se_parecen_a_los_pares(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Un caso de cada cinco es un par. De los demás, unos los firma el `12` y otros no, y uno de
    cada cuatro es de la otra serie."""
    firmas = [["12", "18"], ["12"], ["18"], ["12", "12"], ["12"]]
    casos = [f"F{2 if i % 5 and i % 4 == 0 else 4}{i:03d}" for i in range(800)]
    _bite2text(tmp_path, {c: firmas[i % 5] for i, c in enumerate(casos)})
    dice: dict[str, str | None] = {}
    for i, c in enumerate(casos):
        # En los pares, la mitad «aumentado»; en los demás, sobre todo «reducido» o nada.
        dice[c] = [R, N, A, A][i // 5 % 4] if i % 5 == 0 else [R, R, N, A, R, None, A][i % 7]
        for f in (tmp_path / c / "reports_ios_it").iterdir():
            # Lo que escriba el `18`, o el `12` la segunda vez, no cuenta.
            f.write_text({R: "Overbite ridotto.", N: "Overbite normale.", A: "Overbite aumentato.",
                          None: "Linee mediane centrate."}[dice[c] if f.stem == "12_0" else N])
    monkeypatch.setattr(bm, "BITE2TEXT", tmp_path)
    p = bm.particion()
    monkeypatch.setitem(bm.HUELLAS, "medida", bm.huella(p["medida"]))
    suyos = [c for i, c in enumerate(casos) if dice[c] and i % 5 in (1, 3, 4) and c > "F4"
             and c not in p["diseno"]]
    medidos = suyos[::3]
    monkeypatch.setattr(bm, "YA_MEDIDOS", medidos)

    nuevos = bm.sorteo()
    assert nuevos == bm.sorteo() == sorted(set(nuevos))
    quedan = set(suyos) - set(medidos)
    assert set(nuevos) <= quedan
    pares, salen, hay = (Counter(dice[c] for c in x) for x in (p["medida"], nuevos, quedan))
    for n in bm.NIVELES:
        assert salen[n] / len(nuevos) == pytest.approx(pares[n] / len(p["medida"]), abs=0.01)
    assert any(salen[n] == hay[n] for n in bm.NIVELES)          # no caben más
    with pytest.raises(SystemExit, match="reparto"):
        bm.casos_de("nuevos")


def test_el_reparto_y_el_criterio_estan_fijados_como_se_preregistraron() -> None:
    assert (bm.MARGEN, bm.ALFA, bm.REMUESTRAS, bm.CLINICOS) == (0.10, 0.05, 10_000, ("12", "18"))
    assert bm.MEDIDAS == ("resalte", "solapamiento") and bm.N_REFERENCIAS == 18
    assert (bm.DECIDE, bm.UNA_VEZ) == ("solapamiento", ("medida", "nuevos"))
    assert {k: v[:8] for k, v in bm.HUELLAS.items()} == {
        "diseno": "f77d3149", "medida": "4b831791", "nuevos": "08c3a302"}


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


def test_el_limite_es_el_percentil_5_de_los_remuestreos(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bm, "REMUESTRAS", 300)
    ternas = _ternas(40, 0.3, 0.1)
    codigo = {n: i for i, n in enumerate((*bm.NIVELES, bm.NO_MEDIDO))}
    T = np.array([[codigo[x] for x in t] for t in ternas])

    def delta(filas: np.ndarray) -> float:
        sistema, uno, otro = filas.T.tolist()
        return (_kappa(sistema, uno) + _kappa(sistema, otro)) / 2 - _kappa(uno, otro)

    azar = np.random.default_rng(0).integers(0, 40, (300, 40))
    r = bm.criterio(ternas)
    assert r["delta"] == pytest.approx(delta(T))
    assert r["lower_limit"] == pytest.approx(np.percentile([delta(T[i]) for i in azar], 5))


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


def test_en_el_segundo_intento_cada_grupo_se_remuestrea_por_su_lado(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bm, "REMUESTRAS", 300)
    nuevos = [(sistema, uno) for sistema, uno, _ in _ternas(50, 0.3, 0.1)]
    pares = [(otro, uno) for _, uno, otro in _ternas(40, 0.3)]
    codigo = {n: i for i, n in enumerate((*bm.NIVELES, bm.NO_MEDIDO))}
    S, P = (np.array([[codigo[x] for x in par] for par in grupo]) for grupo in (nuevos, pares))

    def delta(s: np.ndarray, p: np.ndarray) -> float:
        return _kappa(*s.T.tolist()) - _kappa(*p.T.tolist())

    azar = np.random.default_rng(0)
    de_nuevos, de_pares = azar.integers(0, 50, (300, 50)), azar.integers(0, 40, (300, 40))
    r = bm.criterio_nuevos(nuevos, pares)
    assert (r["cases"], r["pairs"]) == (50, 40)
    assert r["delta"] == pytest.approx(delta(S, P))
    assert r["lower_limit"] == pytest.approx(np.percentile(
        [delta(S[i], P[j]) for i, j in zip(de_nuevos, de_pares, strict=True)], 5))


def test_el_segundo_intento_pasa_si_el_programa_coincide_como_el_otro_clinico() -> None:
    pares = [(otro, uno) for _, uno, otro in _ternas(1500, 0.0)]

    def intento(ruido: float, sin_medir: float = 0.0) -> dict:
        return bm.criterio_nuevos([(s, u) for s, u, _ in _ternas(1500, ruido, sin_medir)], pares)

    como_el = intento(0.15)
    assert como_el["pass"] and abs(como_el["delta"]) < 0.05
    assert como_el["lower_limit"] < como_el["delta"]
    assert not intento(0.40)["pass"]
    assert intento(0.05)["pass"] and not intento(0.05, 0.3)["pass"]      # no medir cuenta en contra
    # Con pocos casos no se puede saber, y no saberlo es no pasar.
    pocos = [(s, u) for s, u, _ in _ternas(60, 0.15)]
    assert bm.criterio_nuevos(pocos * 25, pares)["pass"]
    assert not bm.criterio_nuevos(pocos, pares)["pass"]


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


# ── La evaluación entera, con un Bite2Text inventado ────────────────────────────

# El resalte y el solapamiento de cada boca, y lo que escribe de ellos cada clínico. Los valores
# rozan los límites por los dos lados.
BOCAS = {"F1": ((0.8, 1.2), ("ridotto", "nella norma"), ("ridotto", "nella norma")),
         "F2": ((4.0, 3.8), ("aumentato", "aumentato"), ("aumentato", "nella norma")),
         "F3": ((1.2, 0.8), ("nella norma", "ridotto"), ("nella norma", "ridotto")),
         "F4": ((3.3, 3.3), ("nella norma", "nella norma"), ("nella norma", "nella norma")),
         "F5": ((2.5, 2.0), ("nella norma", "nella norma"), ("nella norma", "nella norma")),
         "F6": ((2.5, 2.0), ("nella norma", "nella norma"), ("nella norma", "nella norma"))}


@pytest.fixture
def salida(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """La carpeta de salida, con los informes escritos y nada numerado."""
    codigo = {"git_head": "abc", "git_dirty": False}
    monkeypatch.setattr(bm, "_carga", lambda _: SimpleNamespace(
        revision_de_codigo=lambda: codigo, entorno_de_software=dict))
    monkeypatch.setattr(bm, "CODIGO", codigo, raising=False)
    monkeypatch.setattr(bm, "SALIDA", tmp_path / "salida")
    monkeypatch.setattr(bm, "BITE2TEXT", tmp_path / "b2t")
    monkeypatch.setattr(bm, "particion", lambda: {"medida": list(BOCAS)})
    monkeypatch.setitem(bm.HUELLAS, "medida", bm.huella(list(BOCAS)))
    _bite2text(bm.BITE2TEXT, dict.fromkeys(BOCAS, list(bm.CLINICOS)))
    for caso, (_, *dicen) in BOCAS.items():
        for i, (clinico, (resalte, solape)) in enumerate(zip(bm.CLINICOS, dicen, strict=True)):
            (bm.BITE2TEXT / caso / f"reports_ios_it/{clinico}_{i}.txt").write_text(
                f"L'overjet è {resalte} mentre l'overbite è {solape}.")
    (tmp_path / "salida/medida").mkdir(parents=True)
    return tmp_path / "salida"


def _numerada(caso: str, arcada: str, pesos: str = "", parte: str = "medida",
              **malla: np.ndarray) -> None:
    """Lo que `numera` deja de una arcada."""
    carpeta = bm.SALIDA / parte / caso
    carpeta.mkdir(parents=True, exist_ok=True)
    np.savez(carpeta / f"segmentacion_{arcada}.npz", **malla)
    (carpeta / f"fdi_{arcada}.json").write_text(
        json.dumps({"checkpoint": {"sha256": pesos or bm.PESOS}}))


EVALUA = SimpleNamespace(parte="medida", trabajos=2)


def test_evalua_mide_compara_y_escribe_lo_que_hay(salida: Path) -> None:
    for caso, (mm, *_) in BOCAS.items():
        for arcada, a in zip(bm.ARCADAS, _boca(*mm), strict=True):
            lejos = [0.0, 0.0, -8.0] if (caso, arcada) == ("F6", "lower") else [0.0, 0.0, 0.0]
            _numerada(caso, arcada, V=a.V + lejos, F=a.F, etiquetas=0 * a.etiquetas,
                      limpias=a.etiquetas)
    (salida / "medida/F5/fdi_upper.json").unlink()
    (salida / "medida/F5/error_upper.txt").write_text("ValueError: la malla está vacía\n")

    assert bm.evalua(EVALUA) == 0
    r = json.loads((salida / "medida.json").read_text())
    por_caso = {f["case"]: f for f in r["per_case"]}
    assert {c: tuple(f["system"].values()) for c, f in por_caso.items()} == {
        "F1": (R, N), "F2": (A, A), "F3": (N, R), "F4": (N, N),
        "F5": (bm.NO_MEDIDO,) * 2, "F6": (bm.NO_MEDIDO,) * 2}
    for caso in ("F1", "F2", "F3", "F4"):
        assert tuple(por_caso[caso]["mm"].values()) == pytest.approx(BOCAS[caso][0], abs=0.05)
    assert "la malla está vacía" in por_caso["F5"]["reason"]
    assert "no se tocan" in por_caso["F6"]["reason"]
    # Los dos sin medida cuentan, y en contra.
    resalte, solapamiento = r["measures"]["resalte"], r["measures"]["solapamiento"]
    assert r["cases"] == resalte["cases"] == 6
    assert r["not_measured"] == resalte["not_measured"] == 2
    assert resalte["agree"] == {"system_1": 4, "system_2": 4, "clinicians": 6}
    assert solapamiento["agree"] == {"system_1": 4, "system_2": 3, "clinicians": 5}
    assert not resalte["pass"] and not solapamiento["pass"]
    texto = (salida / "medida.md").read_text()
    assert texto.count("**no cumple**") == 2 and "F6: las arcadas no se tocan" in texto
    # Solo una vez.
    with pytest.raises(SystemExit, match="una sola vez"):
        bm.evalua(EVALUA)


def test_evalua_los_nuevos_contra_el_12_y_solo_decide_el_solapamiento(
        salida: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Las mismas bocas hacen aquí de casos nuevos y de pares. La F6 no se pudo numerar."""
    monkeypatch.setattr(bm, "sorteo", lambda: list(BOCAS))
    monkeypatch.setitem(bm.HUELLAS, "nuevos", bm.huella(list(BOCAS)))
    for caso, (mm, *_) in BOCAS.items():
        for arcada, a in zip(bm.ARCADAS, _boca(*mm), strict=True):
            _numerada(caso, arcada, parte="nuevos", V=a.V, F=a.F, limpias=a.etiquetas)
    (salida / "nuevos/F6/fdi_upper.json").unlink()
    (salida / "nuevos/F6/error_upper.txt").write_text("ValueError: la malla está vacía\n")

    nuevos = SimpleNamespace(parte="nuevos", trabajos=2)
    assert bm.evalua(nuevos) == 0
    r = json.loads((salida / "nuevos.json").read_text())
    resalte, solapamiento = r["measures"]["resalte"], r["measures"]["solapamiento"]
    assert (r["cases"], r["not_measured"], solapamiento["cases"], solapamiento["pairs"]) == (
        6, 1, 6, 6)
    assert (resalte["decides"], solapamiento["decides"]) == (False, True)
    # El programa dice N A R N N y nada; el `12`, N A R N N N; el `18`, N N R N N N.
    doce = [1, 2, 0, 1, 1, 1]
    assert solapamiento["kappa_system_12"] == pytest.approx(_kappa([1, 2, 0, 1, 1, 3], doce))
    assert solapamiento["kappa_18_12"] == pytest.approx(_kappa([1, 1, 0, 1, 1, 1], doce))
    assert (solapamiento["agree"], solapamiento["agree_18_12"]) == (5, 5)
    assert (solapamiento["not_measured"], solapamiento["opposite"]) == (1, 0)
    filas = [x for x in (salida / "nuevos.md").read_text().splitlines() if "| 6 |" in x]
    assert "solo se informa" in filas[0] and "cumple" not in filas[0]
    assert "**no cumple**" in filas[1]
    with pytest.raises(SystemExit, match="`nuevos` ya se evaluó"):
        bm.evalua(nuevos)
    with pytest.raises(SystemExit, match="`nuevos` ya se evaluó"):
        bm.numera(SimpleNamespace(parte="nuevos", trozo="0/1", minutos=0))


@pytest.mark.parametrize(("que", "motivo"), [
    ("falta una arcada", "faltan por numerar 1 de 6"), ("sin confirmar", "sin confirmar"),
    ("OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB", "por la máquina"),
    ("RuntimeError: cuDNN error: CUDNN_STATUS_INTERNAL_ERROR", "por la máquina"),
    ("otros pesos", "otros pesos")])
def test_evalua_se_niega_antes_de_medir_y_no_escribe_nada(
        salida: Path, monkeypatch: pytest.MonkeyPatch, que: str, motivo: str) -> None:
    for caso in BOCAS:
        for arcada in bm.ARCADAS:
            _numerada(caso, arcada)
    if que == "sin confirmar":
        bm.CODIGO["git_dirty"] = True
    elif que == "otros pesos":
        _numerada("F2", "lower", pesos="de otro modelo")
    else:
        (salida / "medida/F3/fdi_upper.json").unlink()
        if que != "falta una arcada":
            (salida / "medida/F3/error_upper.txt").write_text(que)
    monkeypatch.setattr(bm, "mide_caso", None)
    with pytest.raises(SystemExit, match=motivo):
        bm.evalua(EVALUA)
    assert [p.name for p in salida.iterdir()] == ["medida"]


def test_con_un_solo_incisivo_el_error_no_entra_en_el_resumen() -> None:
    sin_error = {**_fila(N, N, N), "error_mm": {"resalte": None}}
    r = bm.resume([_fila(N, N, N), _fila(A, A, A), sin_error], "resalte")
    assert r["error_mm"] == [0.3, 0.3] and r["unknown_error"] == 1


def test_el_informe_dice_si_cumple_cada_medida_y_desde_donde_se_numero() -> None:
    x = bm.resume([_fila(N, N, N)] * 3 + [_fila(A, A, A)] * 3, "resalte")
    r = {"part": "medida", "commit": "nuevo", "cases": 6, "not_measured": 0, "per_case": [],
         "run_record": {"numbered_from": {"commits": ["viejo"]}},
         "measures": {"resalte": {**x, "pass": True}, "solapamiento": {**x, "pass": False}}}
    resalte, solapamiento = (linea for linea in bm.informe_md(r).splitlines() if "| 6 |" in linea)
    assert "| cumple" in resalte and "**no cumple**" in solapamiento
    assert "numeradas desde `viejo`" in bm.informe_md(r)


def test_numera_sigue_si_falla_una_arcada_y_al_relanzar_repite_solo_esa(
        salida: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pedidas: list[dict[str, str]] = []
    rota = {("F2", "upper")}

    def main() -> None:
        pide = dict(zip(sys.argv[1::2], sys.argv[2::2], strict=True))
        pedidas.append(pide)
        destino, arcada = Path(pide["--salida"]), pide["--arcada"]
        if (destino.name, arcada) in rota:
            raise ValueError("la malla está vacía")
        (destino / "_store").mkdir(parents=True)
        for f in (f"logprob_{arcada}.npy", f"etiquetas_{arcada}.npy", f"fdi_{arcada}.json"):
            (destino / f).touch()

    base = bm._carga("")
    monkeypatch.setattr(bm, "_carga", lambda _: SimpleNamespace(**vars(base), main=main))
    monkeypatch.setattr(sys, "argv", [])
    args = SimpleNamespace(parte="medida", trozo="1/2", minutos=0)
    assert bm.numera(args) == 0
    # La mitad que le toca, las dos arcadas de cada caso y con C3, que es con el que se midió.
    assert [(Path(p["--salida"]).name, p["--arcada"]) for p in pedidas] == [
        (c, a) for c in ("F2", "F4", "F6") for a in ("upper", "lower")]
    assert pedidas[0] == {"--arcada": "upper", "--salida": str(salida / "medida/F2"),
                          "--escaneo": str(bm.BITE2TEXT / "F2/ios/ios_upper.stl"),
                          "--checkpoint": str(bm.CHECKPOINT),
                          "--referencias-entrenamiento": "18"}
    f2 = salida / "medida/F2"
    assert sorted(p.name for p in f2.iterdir()) == ["error_upper.txt", "fdi_lower.json"]
    assert (f2 / "error_upper.txt").read_text() == "ValueError: la malla está vacía\n"

    rota.clear()
    pedidas.clear()
    assert bm.numera(args) == 0
    assert [(Path(p["--salida"]).name, p["--arcada"]) for p in pedidas] == [("F2", "upper")]
    assert sorted(p.name for p in f2.iterdir()) == ["fdi_lower.json", "fdi_upper.json"]


def test_numera_por_tandas_suelta_la_grafica_y_sigue_donde_se_quedo(
        salida: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Un minuto por arcada y tandas de minuto y medio: dos arcadas en cada una."""
    ahora, hechas = [0.0], []

    def main() -> None:
        pide = dict(zip(sys.argv[1::2], sys.argv[2::2], strict=True))
        destino, arcada = Path(pide["--salida"]), pide["--arcada"]
        (destino / "_store").mkdir(parents=True)
        for f in (f"logprob_{arcada}.npy", f"etiquetas_{arcada}.npy", f"fdi_{arcada}.json"):
            (destino / f).touch()
        hechas.append((destino.name, arcada))
        ahora[0] += 60

    base = bm._carga("")
    monkeypatch.setattr(bm, "_carga", lambda _: SimpleNamespace(**vars(base), main=main))
    monkeypatch.setattr(bm, "time", SimpleNamespace(monotonic=lambda: ahora[0]))
    monkeypatch.setattr(sys, "argv", [])
    tanda = SimpleNamespace(parte="medida", trozo="0/3", minutos=1.5)
    todas = [(c, a) for c in ("F1", "F4") for a in bm.ARCADAS]
    assert bm.numera(tanda) == 75 and hechas == todas[:2]
    assert bm.numera(tanda) == 0 and hechas == todas
    assert bm.numera(tanda) == 0 and hechas == todas


# ── Numerar desde un commit y evaluar desde otro ────────────────────────────────

def test_la_medida_sale_una_vez_de_un_commit_limpio_y_numerada_con_el_mismo_codigo(
        salida: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert "numbered_from" not in bm._registro("medida")
    bm.CODIGO["git_dirty"] = True
    with pytest.raises(SystemExit, match="sin confirmar"):
        bm._registro("medida")
    assert bm._registro("diseno")["code"]["git_dirty"]        # diseñar sí se puede
    bm.CODIGO["git_dirty"] = False
    (salida / "medida/run-record-0-2.json").write_text(json.dumps({"code": {"git_head": "def"}}))
    monkeypatch.setattr(bm, "codigo_que_numera", lambda: ["a.py"])
    monkeypatch.setattr(bm, "cambios_al_numerar", lambda antes, ahora: [f"{antes}→{ahora}"])
    with pytest.raises(SystemExit, match="ha cambiado lo que numera.*def→abc"):
        bm._registro("medida")
    monkeypatch.setattr(bm, "cambios_al_numerar", lambda antes, ahora: [])
    r = bm._registro("medida")
    assert r["code"]["git_head"] == "abc"
    assert r["numbered_from"] == {"commits": ["def"], "weights_sha256": bm.PESOS,
                                  "identical_files": ["a.py"]}
    (salida / "medida.json").write_text("{}")
    with pytest.raises(SystemExit, match="una sola vez"):
        bm._registro("medida")


def test_se_nota_cualquier_cambio_en_lo_que_se_ejecuta_al_numerar_y_solo_eso(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Un repositorio en miniatura, con el banco de verdad y un numerador inventado."""
    banco, paquete = tmp_path / "scripts/benchmark_mordida.py", tmp_path / "packages/p/src/paquete"
    paquete.mkdir(parents=True)
    banco.parent.mkdir()
    shutil.copy(RAIZ / "scripts/benchmark_mordida.py", banco)
    (banco.parent / "segmentar_fdi.py").write_text(
        "import torch\nimport paquete.modelo\n\n\ndef main():\n    from paquete import tarde\n"
        '    abre(RAIZ / "scripts/limpia.py")\n')
    (banco.parent / "limpia.py").write_text("import paquete.limpieza\n")
    for nombre in ("__init__", "modelo", "tarde", "limpieza", "ajeno"):
        (paquete / f"{nombre}.py").write_text("X = 1\n")
    monkeypatch.setattr(bm, "RAIZ", tmp_path)

    def git(*orden: str) -> str:
        return subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=x", "-c",
                               "user.email=x@x", *orden], check=True, capture_output=True,
                              text=True).stdout.strip()

    def confirma() -> str:
        git("add", "-A")
        git("commit", "-qm", "x", "--no-verify")
        return git("rev-parse", "HEAD")

    git("init", "-q")
    antes = confirma()
    assert bm.codigo_que_numera() == [
        *(f"packages/p/src/paquete/{n}.py" for n in ("__init__", "limpieza", "modelo", "tarde")),
        "scripts/limpia.py", "scripts/segmentar_fdi.py"]
    # Lo que no se ejecuta al numerar puede cambiar: otro módulo, o cómo se evalúa.
    (paquete / "ajeno.py").write_text("X = 2\n")
    banco.write_text(banco.read_text().replace("MARGEN = 0.10", "MARGEN = 0.20"))
    assert bm.cambios_al_numerar(antes, confirma()) == []
    (paquete / "tarde.py").write_text("X = 2\n")
    assert bm.cambios_al_numerar(antes, confirma()) == ["packages/p/src/paquete/tarde.py"]
    (paquete / "tarde.py").write_text("X = 1\n")
    banco.write_text(banco.read_text().replace("N_REFERENCIAS = 18", "N_REFERENCIAS = 17"))
    assert bm.cambios_al_numerar(antes, confirma()) == [
        "scripts/benchmark_mordida.py: N_REFERENCIAS"]


def test_el_codigo_que_numera_de_verdad_no_incluye_como_se_mide() -> None:
    ficheros = bm.codigo_que_numera()
    assert {"scripts/segmentar_fdi.py", "scripts/benchmark_margen.py",
            "packages/analysis-agents/src/analysis_agents/pose_votada.py",
            "packages/tooth-aggregation/src/tooth_aggregation/aggregate.py"} <= set(ficheros)
    assert not [f for f in ficheros if "mordida" in f]


# ── Los límites nuevos y cuántos casos hacen falta ──────────────────────────────

def _dichas(n: int, cada: int) -> list[tuple[float, dict[str, list[str]]]]:
    """El `12` escribe «normal» de 1,3 a 3,1 mm, y el `18`, de 0,5 a 3,7. Los dos bailan un poco, y
    el `18` solo mira uno de cada `cada` casos."""
    azar = np.random.default_rng(0)

    def dice(mm: float, de: float, a: float) -> str:
        x = mm + azar.normal(0, 0.3)
        return bm.NIVELES[int(x >= de) + int(x > a)]

    return [(mm, {"12": [dice(mm, 1.3, 3.1)], "18": [] if i % cada else [dice(mm, 0.5, 3.7)]})
            for i, mm in enumerate(azar.uniform(-2, 7, n).tolist())]


def test_los_limites_quedan_a_medio_camino_de_los_dos_clinicos_firmen_lo_que_firmen() -> None:
    for cada in (1, 6):
        assert bm.limites_de(_dichas(4000, cada)) == pytest.approx((0.9, 3.4), abs=0.1)


def test_limites_sale_de_todos_los_informes_de_los_casos_gastados_que_se_midieron(
        salida: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dice = {R: "ridotto", N: "normale", A: "aumentato"}
    filas = []
    for i, (mm, dicho) in enumerate([*_dichas(300, 1), (9.0, {"12": [R], "18": [R]})]):
        carpeta = bm.BITE2TEXT / f"G{i:03d}/reports_ios_it"
        carpeta.mkdir(parents=True)
        # El primer informe del `12` no lo dice: cuenta el segundo. Lo que escriba un tercero, no.
        (carpeta / "12_0.txt").write_text("Linee mediane centrate.")
        (carpeta / "1_0.txt").write_text("Overbite ridotto.")
        for clinico, [palabra] in dicho.items():
            (carpeta / f"{clinico}_1.txt").write_text(f"Overbite {dice[palabra]}.")
        filas.append({"case": f"G{i:03d}", "mm": {"solapamiento": mm}} if i < 300 else
                     {"case": f"G{i:03d}", "reason": "no se tocan"})
    # Y otra vez con todas las bocas medidas 0,4 mm por debajo: bajan los dos límites.
    for menos, redondeado in ((0.0, "de 1 a 3.5"), (0.4, "de 0.5 a 3")):
        for f in filas[:300]:
            f["mm"]["solapamiento"] -= menos
        for parte, suyas in (("diseno", filas[:100]), ("medida", filas[100:])):
            (salida / f"{parte}.json").write_text(json.dumps({"per_case": suyas}))
        assert bm.limites(SimpleNamespace(parte=("diseno", "medida"))) == 0
        dicho = capsys.readouterr().out
        assert "300 casos medidos" in dicho and f"redondeado, {redondeado}.\n" in dicho


def test_cuantos_casos_hacen_falta_depende_de_cuanto_coinciden_los_dos_clinicos(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(bm, "REMUESTRAS", 500)
    monkeypatch.setattr(bm, "casos_de", lambda _: ["F4000"] * 280)
    monkeypatch.setattr(bm, "los_pares", lambda _: [(n, n) for n in bm.NIVELES for _ in range(50)])
    bm.cuantos(SimpleNamespace(veces=2))
    dicho = capsys.readouterr().out
    assert dicho.count("100%") == 5 and "280 casos" in dicho
    monkeypatch.setattr(bm, "los_pares",
                        lambda _: [(otro, uno) for _, uno, otro in _ternas(60, 0.0)])
    bm.cuantos(SimpleNamespace(veces=20))
    assert "100%" not in capsys.readouterr().out
