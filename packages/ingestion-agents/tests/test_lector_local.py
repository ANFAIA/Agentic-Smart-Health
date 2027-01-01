"""El modelo contesta casillas y el código decide: aquí se prueba el código, sin ningún modelo."""

from __future__ import annotations

import json
import time
from http.client import IncompleteRead, RemoteDisconnected
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from threading import Thread
from typing import Any
from urllib.error import HTTPError, URLError

import pytest
from core_schemas import Derivation, Hallazgo, ModalityStatus
from ingestion_agents import ReportAgent, lector_local
from ingestion_agents.lector_local import (
    Lectura,
    Rechazo,
    bloques,
    en_limpio,
    junta,
    lee,
    servidor,
    trozos,
    valida,
)


def _piezas(frase: str) -> list[str]:
    """Las piezas de una frase por las que se le pregunta al modelo."""
    return [c.pieza for b in bloques(frase) for c in b.casillas]


def _lee(texto: str, *respuestas: list[str]) -> Lectura:
    """La lectura de un informe de un solo bloque, con lo que el modelo pone en cada casilla."""
    (bloque,) = bloques(texto)
    assert len(bloque.casillas) == len(respuestas), [c.clave for c in bloque.casillas]
    return valida([(bloque, {c.clave: r for c, r in zip(bloque.casillas, respuestas,
                                                        strict=True)})])


# --- cómo se parte el informe ----------------------------------------------- #
@pytest.mark.parametrize("texto", [
    "36 " + "y. " * 24 + "z 37", "36 al " + "elemento " * 30 + "z 37",
    "elemento " * 30 + "z 36\n\n37",
])
def test_un_texto_hecho_para_eso_no_cuelga_la_busqueda_de_piezas(texto: str) -> None:
    """Estos tardaban más de diez segundos, y el doble con cada palabra de más."""
    empieza = time.perf_counter()
    assert _piezas(texto) == ["36", "37"]
    assert time.perf_counter() - empieza < 1


@pytest.mark.parametrize(("texto", "esperado"), [
    # Lo que sigue a una pieza sin nombrar otra es suyo, vaya donde vaya.
    ("Pieza 1.6 - Caries; Corona.\nPieza 1.7 - Sana.",
     ["Pieza 1.6 - Caries; Corona.", "Pieza 1.7 - Sana."]),
    ("Diente 16\n- Caries\n- Corona\nDiente 17\n- Sano",
     ["Diente 16 - Caries - Corona", "Diente 17 - Sano"]),
    ("El 16 tiene caries. También lleva una corona. Falta el 26.",
     ["El 16 tiene caries. También lleva una corona.", "Falta el 26."]),
    # Un párrafo nuevo es otro tema, salvo que el de encima sea solo el nombre de la pieza.
    ("Falta el 26.\n\nHigiene deficiente.", ["Falta el 26.", "Higiene deficiente."]),
    ("PIEZA 16\n\nCaries.\nCorona.\n\n17 · segundo molar\n\nSano.\n\nHigiene deficiente.",
     ["PIEZA 16 Caries. Corona.", "17 · segundo molar Sano.", "Higiene deficiente."]),
    # Un PDF parte las líneas a mitad de frase.
    ("Diente 46, Signos de caries (Dentina,\noclusal). Retenedor del 33\nal 43.",
     ["Diente 46, Signos de caries (Dentina, oclusal).", "Retenedor del 33 al 43."]),
    ("16: caries\n17: sana", ["16: caries", "17: sana"]),
    # Y en una tabla cada fila es de su pieza, aunque acabe en un guion o vaya en minúsculas.
    ("16 -\n17 Caries\n18:\n21: sana", ["16 -", "17 Caries", "18:", "21: sana"]),
    ("la 1.6, caries\nla 1.7, sana,\nla 1.8", ["la 1.6, caries", "la 1.7, sana,", "la 1.8"]),
    ("caries (16)\ncorona (17)", ["caries (16)", "corona (17)"]),
    ("e.d. 16 cariato\ne.d. 17 sano", ["e.d. 16 cariato", "e.d. 17 sano"]),
    ("16, 17,\n18 ausentes. Férula 33-\n43.", ["16, 17, 18 ausentes.", "Férula 33- 43."]),
    ("El 16 lleva empaste en\nel 17 no. Caries en 24,\n25 y 26",
     ["El 16 lleva empaste en el 17 no.", "Caries en 24, 25 y 26"]),
    ("Ausencias:\n18 y 28.", ["Ausencias: 18 y 28."]),
    ("L'el. 3.6 è sano. E.d. 46 assente.", ["L'el. 3.6 è sano.", "E.d. 46 assente."]),
])
def test_cada_pieza_va_con_lo_que_se_dice_de_ella(texto: str, esperado: list[str]) -> None:
    assert trozos(texto) == esperado


# --- qué piezas nombra una frase ------------------------------------------- #
@pytest.mark.parametrize(("frase", "piezas"), [
    ("restauraciones en 16-15-24", ["16", "15", "24"]),
    ("ricostruzioni in 16/15.25,26", ["16", "15", "25", "26"]),
    ("El diente 1.6 y el 2.4", ["16", "24"]),
    ("en 1.6,1.7", ["16", "17"]),
    ("recessioni 14-1322-23", ["14", "13", "22", "23"]),
    ("caries en 1322", ["13", "22"]),
    ("dente n.16 e e.d.4.6", ["16", "46"]),
    ("molar deciduo 85", ["85"]),
    ("caries en el 16 y corona en el 26", ["16", "26"]),
    ("el 16 tiene caries y el 16 una corona", ["16"]),
    ("cura in sede 16 mesi-occlusale, da rivedere fra 12 mesi", ["16"]),
])
def test_se_pregunta_por_cada_pieza_que_nombra_la_frase(frase: str, piezas: list[str]) -> None:
    assert _piezas(frase) == piezas


@pytest.mark.parametrize("frase", [
    "férula del 33 al 43", "splintaggio dall'elemento 33 all'elemento 43", "da 3.3 a 4.3",
    "retenedor del diente 33 hasta el 43", "retenedor 33-43", "caries en 16, férula 33-43",
    "contenzione dal 33 fino a 43",
])
def test_un_tramo_son_todas_sus_piezas(frase: str) -> None:
    assert [p for p in _piezas(frase) if p != "16"] == ["33", "32", "31", "41", "42", "43"]


def test_un_tramo_se_lee_en_el_orden_en_que_se_dice() -> None:
    """«Las dos últimas» del 43 al 33 no son las del 33 al 43."""
    assert _piezas("del 43 al 41") == ["43", "42", "41"]


@pytest.mark.parametrize(("frase", "piezas"), [
    ("empastes en 15-14-24-25", ["15", "14", "24", "25"]),  # entre 14 y 24 hay seis más
    ("empastes en 14-24", ["14", "24"]),
    ("del 16 al 46", ["16", "46"]),
])
def test_un_guion_en_una_lista_no_es_un_tramo(frase: str, piezas: list[str]) -> None:
    assert _piezas(frase) == piezas


@pytest.mark.parametrize("fila", ["{n}) {p}: sana", "{n:02}   {p}   -", "{n}. Pieza {p}, sana"])
def test_el_numero_de_la_fila_no_es_una_pieza(fila: str) -> None:
    """«11   26   caries» es la fila 11, y el modelo le ponía la caries también a la 11."""
    piezas = [f"{q}{p}" for q in (4, 3, 2, 1) for p in range(1, 9)]
    texto = "\n".join(fila.format(n=n, p=p) for n, p in enumerate(piezas, 1))
    assert _piezas(texto) == piezas


def test_una_lista_corta_o_de_piezas_no_son_filas_numeradas() -> None:
    assert _piezas("1. Caries en 16\n2. Falta la 26") == ["16", "26"]
    de_once = "\n".join(f"{p} sana" for p in range(11, 19))
    assert _piezas(de_once) == [str(p) for p in range(11, 19)]


@pytest.mark.parametrize(("trozo", "limpio"), [
    ("Férula de 3.3 a 4.1.", "Férula de 33 a 41 (33, 32, 31, 41)."),
    ("Caries en 1.6 y 2.6", "Caries en 16 y 26"),
    ("recessioni 14-1322-23", "recessioni 14-13 22-23"),
    ("Pieza 1322 y n.16", "Pieza 13 22 y n.16"),
    ("Bolsa de 4.5 mm, pH 5.2", "Bolsa de 4.5 mm, pH 5.2"),
])
def test_el_modelo_ve_las_piezas_escritas_como_en_sus_casillas(trozo: str, limpio: str) -> None:
    assert en_limpio(trozo) == limpio


@pytest.mark.parametrize("frase", [
    "bolsa de 4 mm", "bolsa de 4,5 mm", "un 35 % de hueso", "el 19 no existe", "informe de 2024",
    "Informe del 12/03/2024", "hace 160 días", "hace 14 años", "un pH de 5,2", "pH cercano a 6.8",
])
def test_un_numero_que_no_es_una_pieza_no_se_pregunta(frase: str) -> None:
    assert _piezas(frase) == []


def test_un_informe_largo_se_pregunta_en_varias_veces() -> None:
    """Con las 32 piezas de una vez, el modelo le pone a una lo de la de al lado."""
    texto = "\n".join(f"Caries en {q}{p}." for q in (1, 2, 3, 4) for p in range(1, 9))
    preguntas = bloques(texto)
    assert [len(b.casillas) for b in preguntas] == [10, 10, 10, 2]
    for bloque in preguntas:
        assert bloque.informe == texto  # una frase puede aclarar otra que no está en su pregunta
        for casilla in bloque.casillas:  # «T3: 26» es la 26 del tercer trozo de esa pregunta
            assert bloque.trozos[int(casilla.clave[1:].split(":")[0]) - 1] == casilla.trozo


def test_una_frase_con_muchas_piezas_se_reparte() -> None:
    preguntas = bloques("Brackets del 17 al 27.")
    assert [len(b.casillas) for b in preguntas] == [10, 4]
    assert [c.pieza for b in preguntas for c in b.casillas] == [
        *(f"1{p}" for p in range(7, 0, -1)), *(f"2{p}" for p in range(1, 8))]


def test_un_informe_que_no_cabe_entero_se_pregunta_por_partes() -> None:
    """Cada pregunta lleva solo sus frases, y juntas son todas."""
    texto = "\n\n".join(f"Caries en {q}{p}. {'Higiene correcta. ' * 15}"
                        for q in (1, 2, 3, 4) for p in range(1, 9))
    preguntas = bloques(texto)
    for bloque in preguntas:
        assert bloque.informe == ""
        assert sum(map(len, bloque.trozos)) <= lector_local.LETRAS_POR_VEZ
    assert len({c.pieza for b in preguntas for c in b.casillas}) == 32


def test_un_informe_sin_piezas_no_se_pregunta() -> None:
    assert bloques("Higiene correcta. Volver en un año.") == []


# --- qué entra -------------------------------------------------------------- #
def test_lo_que_el_informe_afirma_entra_con_su_frase() -> None:
    texto = "Restauraciones en 16-15. Se nota la ausencia del 26."
    hallazgos, rechazos = _lee(texto, ["restaurada"], ["restaurada"], ["falta"])
    assert hallazgos == {
        ("16", Hallazgo.RESTAURACION): "Restauraciones en 16-15.",
        ("15", Hallazgo.RESTAURACION): "Restauraciones en 16-15.",
        ("26", Hallazgo.AUSENTE): "Se nota la ausencia del 26."}
    assert rechazos == []


def test_lo_que_el_informe_sospecha_no_entra_y_lo_ve_alguien() -> None:
    hallazgos, (rechazo,) = _lee("Posible caries en el 37.", ["posible caries"])
    assert hallazgos == {}
    assert rechazo == ("37: caries", "el informe no lo afirma", "Posible caries en el 37.")


def test_una_sospecha_que_el_informe_confirma_despues_no_se_repite() -> None:
    hallazgos, rechazos = _lee(
        "Posible caries en el 37. El 37 tiene caries.", ["posible caries"], ["caries"])
    assert set(hallazgos) == {("37", Hallazgo.CARIES)} and rechazos == []


@pytest.mark.parametrize("respuesta", [
    ["nada", "caries"], ["posible caries", "caries"], ["caries", "posible caries"],
])
def test_una_casilla_que_se_contradice_no_afirma_nada(respuesta: list[str]) -> None:
    hallazgos, (rechazo,) = _lee("Diente 16 con posible caries distal.", respuesta)
    assert hallazgos == {}
    assert rechazo[:2] == ("16: caries", "el modelo se contradice")


def test_una_pieza_que_falta_no_tiene_nada_mas() -> None:
    hallazgos, (rechazo,) = _lee("El 74 se perdió por caries.", ["falta", "caries"])
    assert set(hallazgos) == {("74", Hallazgo.AUSENTE)}
    assert rechazo[:2] == ("74: caries", "el mismo informe da la pieza por ausente")


CARIES_16 = {("16", Hallazgo.CARIES): "Caries en el 16."}


def test_entra_lo_que_dicen_dos_de_las_tres_lecturas() -> None:
    de_acuerdo, callada = Lectura(CARIES_16, []), Lectura({}, [])
    assert junta([de_acuerdo, callada, de_acuerdo]) == Lectura(CARIES_16, [])


def test_lo_que_solo_ve_una_lectura_lo_decide_alguien() -> None:
    hallazgos, (rechazo,) = junta([Lectura({}, []), Lectura(CARIES_16, []), Lectura({}, [])])
    assert hallazgos == {}
    assert rechazo == ("16: caries", "de tres veces, el modelo lo lee una", "Caries en el 16.")


def test_una_duda_no_se_repite_ni_tapa_lo_que_dicen_dos() -> None:
    duda = Lectura({}, [Rechazo("16: caries", "el informe no lo afirma", "Caries en el 16.")])
    una = Lectura(CARIES_16, [])
    assert junta([duda, una, una]) == Lectura(CARIES_16, [])
    assert junta([duda, una, duda]) == Lectura({}, duda.rechazos)


@pytest.mark.parametrize("respuesta", [None, [], ["fractura"], "caries"])
def test_una_ficha_a_medio_rellenar_es_un_error(respuesta: Any) -> None:
    """Si faltara una casilla, parecería que el informe no dice nada de esa pieza."""
    with pytest.raises(RuntimeError, match="no ha rellenado la ficha"):
        _lee("Caries en el 16.", respuesta)


@pytest.mark.parametrize(("forma", "contestado"), [
    ("lista", ["falta", "posible caries"]),
    ("resumen", {"dice": "no está, quizá por caries", "es": ["falta", "posible caries"]}),
    ("rejilla", {**dict.fromkeys(lector_local.PALABRAS, "no"), "falta": "sí",
                 "caries": "posible"}),
])
def test_las_tres_formas_dicen_lo_mismo(
    forma: str, contestado: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    (bloque,) = bloques("Falta el 16.")
    monkeypatch.setattr(lector_local, "_pide", lambda *_: {
        "message": {"content": json.dumps({"T1: 16": contestado})}})
    assert lector_local.pregunta(bloque, "m", forma) == {"T1: 16": ["falta", "posible caries"]}


def test_un_ph_pegado_a_su_numero_no_se_lee_como_una_pieza() -> None:
    assert _piezas("Diente 16: pH5,4") == ["16"]


def test_la_numeracion_americana_no_se_lee(monkeypatch: pytest.MonkeyPatch) -> None:
    """«#14» es allí la 26 de FDI, y la 14 de FDI también existe: el error no se vería."""
    monkeypatch.setattr(lector_local, "pregunta", lambda *_: pytest.fail("no se pregunta"))
    hallazgos, (rechazo,) = lee("Caries on #14 and #3.", "m")
    assert hallazgos == {} and "a la americana" in rechazo.motivo
    assert not lector_local.otra_numeracion("Caries en #14 y #36.")
    assert lector_local.otra_numeracion("Numeración universal. Diente 14 con caries.")
    assert lector_local.otra_numeracion("Sistema universal. Diente 14 con caries.")
    assert not lector_local.otra_numeracion("Sistema universal de adhesión en la 14.")


def test_una_tabla_del_1_al_32_es_la_numeracion_americana(monkeypatch: pytest.MonkeyPatch) -> None:
    """La fila 14 es allí la 26 de FDI. Callarse parecería que el informe no dice nada."""
    monkeypatch.setattr(lector_local, "pregunta", lambda *_: pytest.fail("no se pregunta"))
    tabla = "\n".join(f"{n}  {'caries' if n == 14 else 'sana'}" for n in range(1, 33))
    hallazgos, (rechazo,) = lee(tabla, "m")
    assert hallazgos == {} and "a la americana" in rechazo.motivo
    assert lee("\n".join(f"{n}. Cepillarse bien." for n in range(1, 15)), "m") == ({}, [])


def test_una_pieza_que_no_existe_se_avisa() -> None:
    (rechazo,) = lee("Caries en el diente 19.", "m").rechazos
    assert rechazo[:2] == ("pieza 19", "no existe en la numeración FDI")


def test_los_ejemplos_del_modelo_son_validos() -> None:
    for texto, respuestas in lector_local.EJEMPLOS:
        (bloque,) = bloques(texto)
        assert [c.clave for c in bloque.casillas] == list(respuestas)
        valida([(bloque, {clave: es for clave, (_, es) in respuestas.items()})])


# --- el servidor --------------------------------------------------------------- #
@pytest.mark.parametrize("url", [
    "http://10.0.0.5:11434", "https://modelos.example.com", "192.168.1.4:11434",
])
def test_un_informe_no_sale_de_la_maquina(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_HOST", url)
    with pytest.raises(RuntimeError, match="fuera de esta máquina"):
        servidor()


@pytest.mark.parametrize(("valor", "url"), [
    ("", lector_local.SERVIDOR),
    ("localhost:9999", "http://localhost:9999"),
    ("127.0.0.1", "http://127.0.0.1:11434"),
    ("http://127.0.0.1:1/", "http://127.0.0.1:1"),
])
def test_el_servidor_de_esta_maquina_vale(
    valor: str, url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OLLAMA_HOST", valor)
    assert servidor() == url


class _Respuesta:
    def __init__(self, cuerpo: dict[str, Any]) -> None:
        self.cuerpo = json.dumps(cuerpo).encode()

    def __enter__(self) -> _Respuesta:
        return self

    def __exit__(self, *_: object) -> None: ...

    def read(self) -> bytes:
        return self.cuerpo


def test_el_modelo_se_nombra_con_la_huella_de_sus_pesos(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    modelos = {"models": [{"name": "m:9b", "digest": "abcdef0123456789"}]}
    monkeypatch.setattr(
        lector_local, "_abre", lambda *a, **k: _Respuesta(modelos))
    assert lector_local.version("m:9b") == "m:9b@abcdef012345"
    with pytest.raises(RuntimeError, match="ollama pull otro"):
        lector_local.version("otro")


@pytest.mark.parametrize(("nombre", "mas"), [
    ("gpt-oss:120b-cloud", {}), ("kimi:cloud", {}),
    ("cualquiera:9b", {"remote_host": "https://ollama.com:443", "remote_model": "x"}),
])
def test_un_modelo_en_la_nube_no_lee_informes(
    nombre: str, mas: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sale en la lista del servidor local como los demás, y Ollama le reenvía cada pregunta."""
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    modelos = {"models": [{"name": nombre, "digest": "abcdef0123456789", **mas}]}
    monkeypatch.setattr(lector_local, "_abre", lambda *a, **k: _Respuesta(modelos))
    with pytest.raises(RuntimeError, match="no corre en esta máquina"):
        lector_local.version(nombre)


def test_el_informe_no_pasa_por_un_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Con `HTTP_PROXY` en el entorno, `urllib` le manda al proxy hasta lo que va a 127.0.0.1."""
    visto = []

    class Proxy(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            visto.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"models": [{"name": "m", "digest": "0123456789ab"}]}')

        def log_message(self, *_: object) -> None: ...

    with HTTPServer(("127.0.0.1", 0), Proxy) as proxy:
        Thread(target=proxy.serve_forever, daemon=True).start()
        for variable in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
            monkeypatch.setenv(variable, f"http://127.0.0.1:{proxy.server_port}")
        for variable in ("no_proxy", "NO_PROXY"):
            monkeypatch.delenv(variable, raising=False)
        monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:1")
        with pytest.raises(RuntimeError, match="No hay un servidor"):
            lector_local.version("m")
        proxy.shutdown()
    assert visto == []


@pytest.mark.parametrize(("fallo", "dice"), [
    (ConnectionRefusedError(), "No hay un servidor"),
    (URLError(ConnectionRefusedError()), "No hay un servidor"),
    (TimeoutError(), "no ha contestado en"),
    (URLError(TimeoutError()), "no ha contestado en"),
    (RemoteDisconnected(), "Se ha cortado la conexión"),
    (IncompleteRead(b""), "Se ha cortado la conexión"),
])
def test_cada_fallo_del_servidor_dice_lo_que_ha_pasado(
    fallo: Exception, dice: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Con la tarjeta ocupada tardaba, y se decía que no había servidor."""
    monkeypatch.delenv("OLLAMA_HOST", raising=False)

    def falla(*_: object, **__: object) -> None:
        raise fallo

    monkeypatch.setattr(lector_local, "_abre", falla)
    with pytest.raises(RuntimeError, match=dice):
        lector_local.version("m")


def test_una_frase_que_no_cabe_no_se_lee_recortada(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lo que se quedara fuera parecería que el informe no lo dice."""
    monkeypatch.setattr(lector_local, "_pide", lambda *_: pytest.fail("no se pregunta"))
    with pytest.raises(RuntimeError, match="demasiado larga"):
        lee("Caries en el 16 " + "y más cosas del caso sin ningún punto " * 200, "m")


def test_al_servidor_se_le_pide_que_falle_si_algo_no_cabe(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """Por su cuenta quitaba una parte de la pregunta y contestaba como si nada."""
    pedido: dict[str, Any] = {}

    def pide(_: str, cuerpo: dict[str, Any]) -> Any:
        pedido.update(cuerpo)
        return {"message": {"content": '{"T1: 26": ["falta"]}'}}

    monkeypatch.setattr(lector_local, "_pide", pide)
    lector_local.pregunta(bloques("Falta el 26.")[0], "m", "lista")
    assert pedido["truncate"] is False and pedido["shift"] is False


def test_un_error_del_servidor_no_repite_el_informe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLLAMA_HOST", raising=False)

    def falla(codigo: int) -> Any:
        def abre(*_: object, **__: object) -> None:
            raise HTTPError("", codigo, "", None, BytesIO(b"A Ana Ejemplo le falta el 26"))
        return abre

    for codigo in (400, 500):
        monkeypatch.setattr(lector_local, "_abre", falla(codigo))
        with pytest.raises(RuntimeError, match=f"error {codigo}") as fallo:
            lee("Falta el 26.", "m")
        assert "Ana" not in str(fallo.value)


@pytest.mark.parametrize("contenido", ["", "Claro, aquí tienes", '["caries"]', "null"])
def test_una_respuesta_que_no_es_una_ficha_es_un_error(
    contenido: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        lector_local, "_pide", lambda *_: {"message": {"content": contenido}})
    with pytest.raises(RuntimeError, match="ficha"):
        lee("Falta el 26.", "m")


def test_una_lectura_a_medias_es_un_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Si el modelo se queda sin sitio, lo que falta parecería que el informe no lo dice."""
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    cortada = {"done_reason": "length", "message": {"content": "{}"}}
    monkeypatch.setattr(
        lector_local, "_abre", lambda *a, **k: _Respuesta(cortada))
    with pytest.raises(RuntimeError, match="no terminó"):
        lee("Caries en el 16.", "modelo")


# --- las reglas y el modelo leen el mismo informe -------------------------------- #
def _ingiere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, texto: str,
             **respuestas: list[str]) -> Any:
    """Ingiere un informe con un modelo de mentira: `_26=["falta"]`, y nada en lo demás."""
    monkeypatch.setattr(lector_local, "pregunta", lambda bloque, *_: {
        c.clave: respuestas.get(f"_{c.pieza}", ["nada"]) for c in bloque.casillas})
    monkeypatch.setattr(lector_local, "version", lambda m: f"{m}@0123")
    ruta = tmp_path / "informe.txt"
    ruta.write_text(texto, encoding="utf-8")
    return ReportAgent(backend="local", model="m").ingest(ruta)


@pytest.mark.parametrize("texto", [
    "Diente 16 Diente, Signos de caries (Dentina).", "Diente 16  Caries",
])
def test_lo_que_leen_los_dos_sigue_siendo_una_transcripcion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, texto: str
) -> None:
    salida = _ingiere(tmp_path, monkeypatch, texto, _16=["caries"])
    (obs,) = salida.regional
    assert obs.attributes.hallazgos == [Hallazgo.CARIES]
    assert obs.provenance.derivation is Derivation.DETERMINISTIC
    assert salida.provenance.confidence == 0.9


@pytest.mark.parametrize(("texto", "respuestas"), [
    ("Diente 14 ausente en el informe anterior. La que falta es la 1.5; la 1.4 está sana.",
     {"_14": ["falta"]}),
    ("Diente 35 con caries distal. Perdón, corrijo: la caries está en el 36, el 35 está sano.",
     {"_35": ["caries"]}),
    ("Diente 45 sin caries ni restauración.", {"_45": ["caries"]}),
    ("Diente 36 Diente, antecedentes: caries. Hoy sano.", {"_36": ["caries"]}),
])
def test_que_coincidan_dentro_de_una_frase_no_confirma_nada(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, texto: str, respuestas: dict[str, list[str]]
) -> None:
    """Las reglas no ven negaciones ni correcciones: si el modelo falla ahí, le daban la razón."""
    salida = _ingiere(tmp_path, monkeypatch, texto, **respuestas)
    assert {o.provenance.derivation for o in salida.regional} == {Derivation.INFERRED}
    assert salida.provenance.confidence < 0.7 and salida.para_revisar


def test_los_numeros_los_leen_las_reglas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    salida = _ingiere(
        tmp_path, monkeypatch, "Diente 16 Diente, 3 raíces, 4 conductos. pH 5,2 en el 16")
    (obs,) = salida.regional
    assert obs.attributes.model_dump(exclude_none=True) == {
        "ph": 5.2, "n_raices": 3, "n_conductos": 4, "hallazgos": []}
    assert obs.provenance.derivation is Derivation.DETERMINISTIC


def test_lo_que_solo_lee_el_modelo_se_declara_inferido_y_va_a_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    salida = _ingiere(tmp_path, monkeypatch, "Se nota la ausencia del 26.", _26=["falta"])
    (obs,) = salida.regional
    assert obs.attributes.hallazgos == [Hallazgo.AUSENTE]
    assert obs.provenance.derivation is Derivation.INFERRED
    assert obs.provenance.model == "local:m@0123"
    assert salida.provenance.confidence < 0.7  # el umbral de la revisión humana
    assert salida.para_revisar == ["26: ausente — «Se nota la ausencia del 26.»"]


def test_la_frase_se_ensena_y_no_se_guarda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """La frase puede llevar el nombre del paciente."""
    salida = _ingiere(tmp_path, monkeypatch, "A Ana Ejemplo le falta el 26 y duele el 37.",
                      _26=["falta"], _37=["posible caries"])
    assert len(salida.para_revisar) == 2 and all("Ana" in t for t in salida.para_revisar)
    assert "37: caries" in salida.detail
    assert "Ana" not in salida.model_dump_json() + repr(salida)


@pytest.mark.parametrize("texto", [
    "Diente 26 Diente, caries.", "Diente 26 Diente, antecedente de caries.",
])
def test_lo_que_solo_leen_las_reglas_no_entra_y_lo_decide_alguien(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, texto: str
) -> None:
    salida = _ingiere(tmp_path, monkeypatch, texto)
    assert salida.regional == []
    assert "26: caries" in salida.detail and "el modelo no" in salida.detail


def test_de_una_tabla_del_1_al_32_tampoco_leen_las_reglas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tabla = "\n".join(f"{n}: {'pH 5,4' if n == 14 else 'sana'}" for n in range(1, 33))
    salida = _ingiere(tmp_path, monkeypatch, tabla)
    assert salida.regional == [] and "a la americana" in salida.detail


def test_de_un_mismo_valor_se_avisa_una_vez(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    salida = _ingiere(tmp_path, monkeypatch, "Diente 26 Diente, caries.", _26=["posible caries"])
    assert salida.detail.count("26: caries") == 1 and "no lo afirma" in salida.detail


def test_lo_que_el_informe_niega_no_hace_falta_revisarlo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    salida = _ingiere(tmp_path, monkeypatch, "Diente 26 Diente, 3 raíces, sin signos de caries.")
    assert salida.provenance.confidence == 0.9 and salida.para_revisar == []


def test_un_numero_dentro_de_una_frase_tampoco_entra_con_el_modelo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    salida = _ingiere(tmp_path, monkeypatch, "Diente 26 Diente, lesión en dos raíces.")
    assert salida.regional == [] and "26: dos raíces" in salida.detail


def test_lo_que_lee_en_un_plan_se_ensena_con_ese_aviso(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """«Diente 26, restauración» suena a ya hecha, y el modelo puede no fijarse en el título."""
    salida = _ingiere(tmp_path, monkeypatch, "Plan de tratamiento\nDiente 26, restauración.",
                      _26=["restaurada"])
    (obs,) = salida.regional
    assert obs.provenance.derivation is Derivation.INFERRED
    assert salida.para_revisar == [
        "26: restauracion — «Diente 26, restauración.» "
        "(puede no ser lo que hay hoy: mira el título o la fecha que lleva encima)"]


def test_un_informe_a_medias_entre_los_dos_da_dos_procedencias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    salida = _ingiere(tmp_path, monkeypatch,
                      "Diente 46 Diente, 2 raíces, 3 conductos, obturación de amalgama.",
                      _46=["restaurada"])
    assert [(o.region_id, o.provenance.derivation.value) for o in salida.regional] == [
        ("46", "deterministic"), ("46", "inferred")]
    assert salida.regional[1].attributes.hallazgos == [Hallazgo.RESTAURACION]


def test_sin_servidor_el_informe_falla_y_se_dice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:1")
    ruta = tmp_path / "informe.txt"
    ruta.write_text("Diente 16: pH 5.4", encoding="utf-8")
    salida = ReportAgent(backend="local").ingest(ruta)
    assert salida.status is ModalityStatus.FAILED
    assert "ollama" in salida.detail.lower()
