"""El banco de informes en prosa: el reparto, la anotación y la puntuación, sin ningún modelo."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]


def _carga():
    spec = importlib.util.spec_from_file_location(
        "benchmark_informes", RAIZ / "scripts/benchmark_informes.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


b = _carga()


def test_el_reparto_es_por_paciente_y_uno_de_cada_cinco_es_de_diseno() -> None:
    partes = [b.parte_de(f"caso-{i}") for i in range(2000)]
    assert 0.17 < partes.count("diseno") / 2000 < 0.23
    assert b.parte_de("caso-7") == partes[7]


def test_cada_cosa_puntua_donde_toca() -> None:
    texto = "Caries en el 16. Posible caries en el 26. Implante en el 36. Falta el 46. Sano el 11."
    verdad = {"afirmado": [["16", "caries"], ["46", "ausente"]], "dudoso": [["26", "caries"]],
              "no_puntua": [["36", "ausente"]]}
    respuestas = {"T1: 16": ["caries"], "T2: 26": ["caries"], "T3: 36": ["falta"],
                  "T4: 46": ["nada"], "T5: 11": ["restaurada"]}
    una = respuestas | {"T4: 46": ["falta"]}
    lectura = {"respuestas": {"lista": [respuestas], "resumen": [una], "rejilla": [respuestas]}}
    r = b.compara(texto, verdad, lectura)
    assert r["aciertos"] == {("16", "caries")}
    assert r["dudosos_como_hechos"] == {("26", "caries")}
    assert r["inventados"] == {("11", "restauracion")}
    assert r["perdidos"] == r["perdidos_a_revision"] == {("46", "ausente")}
    assert ("36", "ausente") not in r["leidos"]


def test_un_informe_que_no_se_pudo_leer_cuenta_como_perdido() -> None:
    r = b.compara("Caries en el 16.", {"afirmado": [["16", "caries"]]}, {"error": "x"})
    assert r["perdidos"] == {("16", "caries")} and not r["leidos"]


def test_lo_que_un_anotador_ve_discutible_no_puntua(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(b, "SALIDA", tmp_path)
    a_dice = {"afirmado": [["16", "caries"], ["26", "ausente"], ["36", "caries"]]}
    b_dice = {"afirmado": [["16", "caries"]], "no_puntua": [["26", "ausente"]],
              "dudoso": [["36", "caries"]]}
    b.guarda("textos-x", [{"id": "r", "texto": "…"}])
    b.guarda("anotacion-x-a", {"r": a_dice})
    b.guarda("anotacion-x-b", {"r": b_dice})
    assert b.acuerdo("x") == 1  # del 36 uno afirma y el otro duda: lo decide un tercero
    b.guarda("arbitraje-x", {"r": {"36 caries": "dudoso"}})
    assert b.acuerdo("x") == 0
    assert b.carga("verdad-x")["r"] == {
        "afirmado": [["16", "caries"]], "dudoso": [["36", "caries"]],
        "no_puntua": [["26", "ausente"]]}


def test_cada_expresion_de_diseno_llega_a_la_casilla_de_su_pieza() -> None:
    filas, verdad = b.textos_y_verdad("tablas-diseno2", "")
    for fila in filas:
        casillas = [c for q in b._preguntas(fila["texto"]) for c in q.casillas]
        assert [f"{c.pieza}:" for c in casillas] == [c.trozo[:3] for c in casillas]
        assert {p for p, _ in verdad[fila["id"]]["afirmado"]} <= {c.pieza for c in casillas}


@pytest.mark.parametrize("parte", ["diseno", "prueba"])
def test_en_las_tablas_todas_las_piezas_llegan_a_una_casilla(parte: str) -> None:
    filas, verdad = b.de_tablas(parte)
    assert set(verdad) == {f["id"] for f in filas}
    for fila in filas:
        assert len({c.pieza for q in b._preguntas(fila["texto"]) for c in q.casillas}) == 32


@pytest.mark.parametrize("parte", ["diseno", "prueba", "diseno2"])
def test_las_frases_traen_una_respuesta_posible(parte: str) -> None:
    """Cada pieza de la respuesta está escrita en el texto, y ningún valor en dos listas."""
    filas = json.loads((RAIZ / f"fixtures/informes/frases-{parte}.json").read_text("utf-8"))
    assert len({f["id"] for f in filas}) == len(filas)
    for fila in filas:
        valores = [v for e in b.ETIQUETAS for v in fila.get(e, [])]
        assert len(valores) == len(set(valores)), fila["id"]
        piezas = {c.pieza for q in b._preguntas(fila["texto"]) for c in q.casillas}
        assert {v.split()[0] for v in valores} <= piezas, fila["id"]
        assert {v.split()[1] for v in valores} <= {h.value for h in b.lector_local.Hallazgo}


@pytest.mark.parametrize(("conjunto", "cuantos", "huella"), [
    ("frases-prueba2", 60, "0e67fccfa7c8"), ("tablas-prueba2", 20, "91e74ef1cc4d")])
def test_los_textos_de_la_segunda_prueba_son_los_que_se_fijaron(
    conjunto: str, cuantos: int, huella: str
) -> None:
    """Sin pasarlos por el lector: se escribieron para medirlo una sola vez."""
    ruta = b.FRASES / f"{conjunto}.json"
    assert hashlib.sha256(ruta.read_bytes()).hexdigest().startswith(huella)
    filas, verdad = b.textos_y_verdad(conjunto, "")
    assert len({f["id"] for f in filas}) == len(verdad) == cuantos
    for fila in filas:
        valores = [tuple(v) for e in b.ETIQUETAS for v in verdad[fila["id"]][e]]
        assert len(valores) == len(set(valores)), fila["id"]
        mal = [v for v in valores if not b.lector_local.ontology.is_valid_fdi(v[0])
               or v[1] not in {h.value for h in b.lector_local.Hallazgo}]
        assert not mal, fila["id"]
