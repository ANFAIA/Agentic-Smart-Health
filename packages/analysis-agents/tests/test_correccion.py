"""Que un cambio en las etiquetas del modelo se note, y que conste quién lo hizo si lo declara."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from analysis_agents.correccion import (
    cambiados,
    comprueba,
    declara,
    guarda,
    huella,
    las_que_llegan,
    registro_de,
)

#: Dos dientes y encía: 16, 17 y nada.
MODELO = np.array([0, 0, 0, 16, 16, 16, 16, 17, 17, 17, 17, 0], dtype=np.int16)
DENTISTA = {"by": "dentist", "date": "2026-11-04", "source": "Curvas sobre el escaneo"}
HIGIENISTA = {"by": "hygienist", "date": "2026-11-20", "source": "Repintado a mano"}


def _con(cambios: dict[int, int], base: np.ndarray = MODELO) -> np.ndarray:
    nuevas = base.copy()
    nuevas[list(cambios)] = list(cambios.values())
    return nuevas


#: El 17 pierde dos vértices, uno de ellos a favor del 16, y gana uno de encía.
CORREGIDAS = _con({7: 16, 10: 0, 11: 17})


def _carpeta(raiz: Path, nombre: str, etiquetas: np.ndarray, registro: dict | None = None) -> Path:
    (raiz / nombre).mkdir()
    ruta = raiz / nombre / "etiquetas_upper.npy"
    np.save(ruta, etiquetas)
    if registro is not None:
        (raiz / nombre / "fdi_upper.json").write_text(json.dumps(registro), encoding="utf-8")
    return ruta


@pytest.fixture
def del_modelo(tmp_path: Path) -> Path:
    (tmp_path / "modelo").mkdir()
    guarda(tmp_path / "modelo", "upper", MODELO, {"arcada": "upper", "modelo": "c3"})
    return tmp_path / "modelo/etiquetas_upper.npy"


# --- La huella --------------------------------------------------------------------------------- #
def test_la_huella_es_de_los_codigos_y_no_del_tipo_con_que_se_guardan() -> None:
    assert huella(MODELO) == huella(MODELO.astype(np.int64)) == huella(MODELO.astype(">i4"))
    assert huella(MODELO) != huella(CORREGIDAS) != huella(CORREGIDAS[::-1])
    for no_son in (np.array([16.5]), np.array([70000]), np.array([np.nan])):
        with pytest.raises(ValueError, match="no son el código"), np.errstate(invalid="ignore"):
            huella(no_son)


def test_lo_que_escribe_el_modelo_se_reconoce_sin_que_nadie_diga_nada(del_modelo: Path) -> None:
    assert registro_de(del_modelo) == {
        "arcada": "upper", "modelo": "c3", "labels_sha256": huella(MODELO)}
    origen = comprueba(del_modelo, np.load(del_modelo).astype(np.int64))
    assert (origen.estado, origen.correcciones, origen.motivos) == ("unchanged", {}, [])


def test_si_alguien_las_cambia_y_no_lo_dice_se_nota(tmp_path: Path, del_modelo: Path) -> None:
    """Es lo que se hacía a mano: otra carpeta con el JSON del modelo copiado."""
    ruta = _carpeta(tmp_path, "corregida", CORREGIDAS, registro_de(del_modelo))
    origen = comprueba(ruta, CORREGIDAS)
    assert origen.estado == "changed" and origen.correcciones == {}
    [motivo] = origen.motivos
    assert "nadie ha declarado" in motivo and "declara_correccion.py" in motivo


@pytest.mark.parametrize("registro", [None, {"arcada": "upper"}])
def test_de_las_viejas_se_dice_que_no_se_sabe_y_no_que_alguien_las_cambiara(
        tmp_path: Path, registro: dict | None) -> None:
    origen = comprueba(_carpeta(tmp_path, "viejas", MODELO, registro), MODELO)
    assert origen.estado == "unverifiable"
    [motivo] = origen.motivos
    assert "no se puede comprobar si alguien las ha cambiado" in motivo


# --- La declaración ---------------------------------------------------------------------------- #
def test_un_vertice_que_pasa_de_un_diente_a_otro_cuenta_en_los_dos() -> None:
    assert cambiados(MODELO, CORREGIDAS) == {16: 1, 17: 3}
    assert cambiados(MODELO, MODELO) == {}


def test_lo_declarado_acompana_a_las_etiquetas(tmp_path: Path, del_modelo: Path) -> None:
    ruta = _carpeta(tmp_path, "corregida", CORREGIDAS)
    declaradas = declara(del_modelo, ruta, DENTISTA)
    assert declaradas == {"16": {**DENTISTA, "vertices_changed": 1},
                          "17": {**DENTISTA, "vertices_changed": 3}}
    np.testing.assert_array_equal(np.load(ruta), CORREGIDAS)  # no las toca
    assert registro_de(ruta)["modelo"] == "c3"  # y el resto del registro sigue ahí

    origen = comprueba(ruta, CORREGIDAS.astype(np.int64))
    assert (origen.estado, origen.correcciones, origen.motivos) == ("changed", declaradas, [])
    assert origen.modelo is not None
    np.testing.assert_array_equal(origen.modelo, MODELO)


def test_lo_que_no_toca_la_segunda_persona_sigue_a_nombre_de_la_primera(
        tmp_path: Path, del_modelo: Path) -> None:
    primera = _carpeta(tmp_path, "primera", _con({10: 0}))
    declara(del_modelo, primera, DENTISTA)
    segunda = _carpeta(tmp_path, "segunda", _con({10: 0, 3: 0, 4: 0}))
    assert declara(primera, segunda, HIGIENISTA) == {
        "16": {**HIGIENISTA, "vertices_changed": 2}, "17": {**DENTISTA, "vertices_changed": 1}}
    assert comprueba(segunda, np.load(segunda)).motivos == []

    # Y si deja uno como lo puso el modelo, de ese ya no hay corrección que contar.
    vuelta = _carpeta(tmp_path, "vuelta", _con({3: 0}))
    assert declara(primera, vuelta, HIGIENISTA) == {"16": {**HIGIENISTA, "vertices_changed": 1}}


def test_sobre_unas_viejas_se_puede_declarar_y_sigue_sin_poder_comprobarse(tmp_path: Path) -> None:
    viejas = _carpeta(tmp_path, "viejas", MODELO, {"arcada": "upper"})
    ruta = _carpeta(tmp_path, "corregida", CORREGIDAS)
    declara(viejas, ruta, DENTISTA)
    origen = comprueba(ruta, CORREGIDAS)
    assert origen.estado == "unverifiable" and set(origen.correcciones) == {"16", "17"}
    [motivo] = origen.motivos
    assert "si hay más cambios que los declarados" in motivo


def test_una_declaracion_que_no_es_de_esas_etiquetas_no_se_guarda(
        tmp_path: Path, del_modelo: Path) -> None:
    ruta = _carpeta(tmp_path, "corregida", CORREGIDAS)
    declara(del_modelo, ruta, DENTISTA)

    def dice(etiquetas: np.ndarray) -> str:
        origen = comprueba(ruta, etiquetas)
        assert origen.estado == "changed" and origen.correcciones == {} and origen.modelo is None
        [motivo] = origen.motivos
        return motivo

    despues = _con({3: 0}, CORREGIDAS)  # alguien siguió tocándolas
    assert "no es de estas" in dice(despues)

    registro = registro_de(ruta)
    json_, copia = ruta.with_name("fdi_upper.json"), ruta.with_name("etiquetas_modelo_upper.npy")
    sin_el_16 = {**registro, "corrections": {"17": registro["corrections"]["17"]}}
    json_.write_text(json.dumps(sin_el_16), encoding="utf-8")
    assert "no es de estas" in dice(CORREGIDAS)  # escrita a mano, y se dejó un diente
    json_.write_text(json.dumps(registro), encoding="utf-8")
    np.save(copia, _con({0: 16}))  # esas no son las del modelo
    assert "no es de estas" in dice(CORREGIDAS)
    copia.unlink()
    assert "falta al lado la copia" in dice(CORREGIDAS)

    # Con las del modelo no hay corrección ninguna, diga lo que diga el JSON.
    assert comprueba(ruta, MODELO).estado == "unchanged"
    assert comprueba(ruta, MODELO).motivos == []


@pytest.mark.parametrize(("corregidas", "dice"), [
    (MODELO, "iguales"), (MODELO[:-1], "no son del mismo escaneo"),
    (np.where(MODELO == 17, 0, MODELO), "ya no está el 17"),
    (np.where(MODELO == 17, 18, MODELO), "ya no está el 17")])
def test_no_declara_lo_que_no_es_corregir_un_borde(
        tmp_path: Path, del_modelo: Path, corregidas: np.ndarray, dice: str) -> None:
    ruta = _carpeta(tmp_path, "corregida", corregidas)
    with pytest.raises(ValueError, match=dice):
        declara(del_modelo, ruta, DENTISTA)
    assert [f.name for f in ruta.parent.iterdir()] == ["etiquetas_upper.npy"]


def test_no_declara_si_no_se_sabe_de_donde_se_parte(tmp_path: Path, del_modelo: Path) -> None:
    def falla(partida: Path, corregidas: Path, dice: str) -> None:
        with pytest.raises(ValueError, match=dice):
            declara(partida, corregidas, DENTISTA)

    ruta = _carpeta(tmp_path, "corregida", CORREGIDAS)
    falla(_carpeta(tmp_path, "sueltas", MODELO), ruta, "no está el JSON")
    de_abajo = ruta.rename(ruta.with_name("etiquetas_lower.npy"))
    falla(del_modelo, de_abajo, "tienen que llamarse etiquetas_upper.npy")
    de_abajo.rename(ruta)
    # Partir de unas que ya cambió alguien se las apuntaría todas a quien declara ahora.
    a_mano = _carpeta(tmp_path, "a-mano", _con({3: 0}), registro_de(del_modelo))
    falla(a_mano, ruta, "no consta quién")
    declara(del_modelo, ruta, DENTISTA)
    falla(del_modelo, ruta, "ya llevan una declaración")
    otra = _carpeta(tmp_path, "otra", _con({4: 0}))
    np.save(ruta, _con({3: 0}, CORREGIDAS))  # tocadas después de declararlas
    falla(ruta, otra, "no consta quién")


# --- Lo que llega al contenedor ---------------------------------------------------------------- #
def test_solo_cuentan_los_vertices_que_la_limpieza_deja_como_los_puso_la_persona(
        tmp_path: Path, del_modelo: Path) -> None:
    ruta = _carpeta(tmp_path, "corregida", CORREGIDAS)
    declara(del_modelo, ruta, DENTISTA)
    origen = comprueba(ruta, CORREGIDAS)
    assert las_que_llegan(origen, CORREGIDAS, CORREGIDAS) == (origen.correcciones, [])

    # La limpieza devuelve al 17 uno de los que perdió, y deja el que se llevó el 16.
    llegan, [motivo] = las_que_llegan(origen, CORREGIDAS, _con({10: 17}, CORREGIDAS))
    assert {c: x["vertices_changed"] for c, x in llegan.items()} == {"16": 1, "17": 2}
    assert motivo.endswith("1 de 3 vértices en la 17")

    # Si deshace todo lo de un diente, o el diente no llega, de él no se dice nada.
    llegan, _ = las_que_llegan(origen, CORREGIDAS, _con({7: 17}, CORREGIDAS))
    assert set(llegan) == {"17"}
    llegan, [motivo] = las_que_llegan(origen, CORREGIDAS,
                                      np.where(CORREGIDAS == 17, 16, CORREGIDAS))
    assert set(llegan) == {"16"} and "en la 17" in motivo


def test_sin_correccion_no_hay_nada_que_llevar(del_modelo: Path) -> None:
    assert las_que_llegan(comprueba(del_modelo, MODELO), MODELO, CORREGIDAS) == ({}, [])
