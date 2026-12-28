"""El modelo propone y el código decide: aquí se prueba lo que decide el código, sin modelo."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from core_schemas import Derivation, Hallazgo, ModalityStatus
from ingestion_agents import ReportAgent, lector_local
from ingestion_agents.lector_local import Lectura, piezas_nombradas, servidor, valida_lectura

LIMITES = {"n_raices": (1, 5), "n_conductos": (1, 8)}


def _valida(texto: str, *hallazgos: dict[str, Any]) -> Lectura:
    return valida_lectura(texto, {"hallazgos": list(hallazgos)}, LIMITES)


def _h(cita: str, hallazgo: str, *piezas: str, certeza: str = "afirmado") -> dict[str, Any]:
    return {"cita": cita, "hallazgo": hallazgo, "piezas": list(piezas), "certeza": certeza}


# --- qué piezas nombra una frase ------------------------------------------- #
@pytest.mark.parametrize(("frase", "piezas"), [
    ("restauraciones en 16-15-24", {"16", "15", "24"}),
    ("ricostruzioni sugli elementi 16-15.25-26-36-46.", {"16", "15", "25", "26", "36", "46"}),
    ("El diente 1.6 y el 2.4", {"16", "24"}),
    ("recessioni 16-14-1322-23", {"16", "14", "13", "22", "23"}),
    ("splintaggio dall'elemento 33 all'elemento 43", {"33", "32", "31", "41", "42", "43"}),
    ("férula del 13 al 23", {"13", "12", "11", "21", "22", "23"}),
    ("Dientes 16-18 ausentes", {"16", "17", "18"}),
    ("un ponte tra 13-11", {"13", "12", "11"}),
    ("dientes 26 y 27", {"26", "27"}),
    ("molar deciduo 85", {"85"}),
])
def test_las_piezas_que_nombra_una_frase(frase: str, piezas: set[str]) -> None:
    assert piezas_nombradas(frase) == piezas


@pytest.mark.parametrize("frase", [
    "bolsa de 4 mm", "el 19 no existe", "pH 7.4 en boca", "informe de 2024", "los molares",
    "hace 160 días",
])
def test_un_numero_que_no_es_una_pieza_no_se_toma_por_una(frase: str) -> None:
    assert "19" not in piezas_nombradas(frase)
    assert piezas_nombradas(frase) <= {"74"}  # «7.4» solo, sin contexto, no se puede distinguir


def test_un_guion_de_una_lista_no_abre_un_tramo() -> None:
    """«15-14-24»: entre el 14 y el 24 hay seis piezas que nadie ha nombrado."""
    nombradas = piezas_nombradas("empastes en 16-15-14-24-25")
    assert nombradas == {"16", "15", "14", "24", "25"}


def test_un_tramo_entre_arcadas_distintas_no_se_rellena() -> None:
    assert piezas_nombradas("del 16 al 46") == {"16", "46"}


# --- la cita ---------------------------------------------------------------- #
def test_lo_que_dice_el_informe_entra() -> None:
    texto = "Presenta restauraciones en 16-15 y se nota la ausencia del 26."
    _, clinicos, rechazos, _ = _valida(
        texto, _h("restauraciones en 16-15", "restauracion", "16", "15"),
        _h("ausencia del 26", "ausente", "26"))
    assert clinicos == {"16": {"hallazgos": [Hallazgo.RESTAURACION]},
                        "15": {"hallazgos": [Hallazgo.RESTAURACION]},
                        "26": {"hallazgos": [Hallazgo.AUSENTE]}}
    assert rechazos == []


def test_una_cita_inventada_se_rechaza_y_se_cuenta() -> None:
    _, clinicos, rechazos, _ = _valida("Sin hallazgos.", _h("caries en el 16", "caries", "16"))
    assert clinicos == {}
    assert "no está en el informe" in rechazos[0][1]


def test_una_cita_vacia_no_es_una_cita() -> None:
    assert _valida("Caries en el 16.", _h("  ", "caries", "16"))[1] == {}


def test_la_cita_real_no_sirve_para_otra_pieza() -> None:
    """La frase existe, pero habla del 16: el 17 se lo ha añadido el modelo."""
    fila = _h("Caries en el 16", "caries", "16", "17")
    _, clinicos, rechazos, _ = _valida("Caries en el 16.", fila)
    assert set(clinicos) == {"16"}
    assert "no nombra la pieza 17" in rechazos[0][1]


def test_mayusculas_espacios_y_comillas_no_tumban_una_cita_buena() -> None:
    texto = "Si nota\n  l’assenza  dell’elemento 26."
    fila = _h("SI NOTA l'assenza dell'elemento 26", "ausente", "26")
    assert set(_valida(texto, fila)[1]) == {"26"}


# --- lo que el informe no afirma -------------------------------------------- #
@pytest.mark.parametrize("certeza", ["dudoso", None, "quizá"])
def test_solo_entra_lo_que_el_modelo_da_por_afirmado(certeza: str | None) -> None:
    fila = _h("posible caries en el 37", "caries", "37") | {"certeza": certeza}
    _, clinicos, rechazos, _ = _valida("Se aprecia posible caries en el 37.", fila)
    assert clinicos == {}
    assert "lo decide una persona" in rechazos[0][1]


def test_una_pieza_ausente_no_tiene_nada_mas() -> None:
    frase = "Perdió por caries el 74"
    _, clinicos, rechazos, _ = _valida(
        frase, _h(frase, "caries", "74"), _h(frase, "ausente", "74"))
    assert clinicos == {"74": {"hallazgos": [Hallazgo.AUSENTE]}}
    assert [r.motivo for r in rechazos] == ["el mismo informe da la pieza por ausente"]


def test_un_rechazo_no_arrastra_la_frase_del_informe() -> None:
    """Lo que se guarda con el caso es `que` y `motivo`, y la frase puede llevar un nombre."""
    frase = "La paciente Ana Ejemplo podría tener caries en el 37"
    rechazo = _valida(frase, _h(frase, "caries", "37", certeza="dudoso")).rechazos[0]
    assert rechazo.que == "37: caries" and "Ana" not in rechazo.que + rechazo.motivo
    assert rechazo.cita == frase


# --- vocabulario y rangos ---------------------------------------------------- #
def test_un_hallazgo_que_no_existe_cae_y_los_demas_siguen() -> None:
    frase = "Fractura y caries en el 21"
    _, clinicos, rechazos, _ = _valida(
        frase, _h(frase, "fractura", "21"), _h(frase, "caries", "21"))
    assert clinicos == {"21": {"hallazgos": [Hallazgo.CARIES]}}
    assert rechazos[0][1] == "hallazgo fuera del vocabulario"


def test_raices_y_conductos_dentro_del_contrato() -> None:
    frase = "La pieza 16 tiene tres raíces y 4 conductos"
    fila = {"cita": frase, "pieza": "16", "n_raices": 3, "n_conductos": 40}
    _, clinicos, rechazos, _ = valida_lectura(frase, {"anatomia": [fila]}, LIMITES)
    assert clinicos == {"16": {"n_raices": 3}}
    assert "fuera del rango del contrato (1–8)" in rechazos[0][1]


def test_dos_valores_distintos_para_lo_mismo_se_avisan() -> None:
    texto = "El 16 tiene 3 raíces. El 16 tiene 2 raíces. pH 5.1 en el 16. pH 6.0 en el 16."
    fila = {"pieza": "16", "n_conductos": None}
    ph, clinicos, rechazos, _ = valida_lectura(texto, {
        "anatomia": [fila | {"cita": "El 16 tiene 3 raíces", "n_raices": 3},
                     fila | {"cita": "El 16 tiene 2 raíces", "n_raices": 2}],
        "ph": [{"cita": "pH 5.1 en el 16", "pieza": "16", "ph": 5.1},
               {"cita": "pH 6.0 en el 16", "pieza": "16", "ph": 6.0}]}, LIMITES)
    assert clinicos == {"16": {"n_raices": 3}} and ph == {"16": 5.1}
    assert [r.motivo for r in rechazos] == [
        "el informe da dos valores distintos de n_raices", "el informe da dos pH distintos"]


def test_un_ph_imposible_no_entra() -> None:
    fila = {"cita": "pH 74 en el 47", "pieza": "47", "ph": 74}
    ph, _, rechazos, _ = valida_lectura("pH 74 en el 47", {"ph": [fila]}, LIMITES)
    assert ph == {} and "rango plausible" in rechazos[0][1]


@pytest.mark.parametrize("lectura", [{}, {"hallazgos": None}, {"hallazgos": ["texto suelto"]}])
def test_una_respuesta_rara_no_rompe_nada(lectura: dict[str, Any]) -> None:
    assert valida_lectura("Informe.", lectura, LIMITES) == ({}, {}, [], {})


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
        lector_local.urllib.request, "urlopen", lambda *a, **k: _Respuesta(modelos))
    assert lector_local.version("m:9b") == "m:9b@abcdef012345"
    with pytest.raises(RuntimeError, match="ollama pull otro"):
        lector_local.version("otro")


def test_una_lectura_a_medias_es_un_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Si el modelo se queda sin sitio, lo que falta parecería que el informe no lo dice."""
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    cortada = {"done_reason": "length", "message": {"content": "{}"}}
    monkeypatch.setattr(
        lector_local.urllib.request, "urlopen", lambda *a, **k: _Respuesta(cortada))
    with pytest.raises(RuntimeError, match="no terminó"):
        lector_local.lee("Informe", "modelo")


# --- las reglas y el modelo leen el mismo informe -------------------------------- #
def _ingiere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, texto: str,
             *hallazgos: dict[str, Any], anatomia: tuple[dict[str, Any], ...] = ()) -> Any:
    monkeypatch.setattr(lector_local, "lee", lambda *_: {
        "hallazgos": list(hallazgos), "anatomia": list(anatomia)})
    monkeypatch.setattr(lector_local, "version", lambda m: f"{m}@0123")
    ruta = tmp_path / "informe.txt"
    ruta.write_text(texto, encoding="utf-8")
    return ReportAgent(backend="local", model="m").ingest(ruta)


def test_lo_que_leen_los_dos_sigue_siendo_una_transcripcion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    texto = "Diente 16 Diente, 3 raíces, 4 canales, Signos de caries (Dentina)."
    salida = _ingiere(
        tmp_path, monkeypatch, texto, _h(texto, "caries", "16"),
        anatomia=({"cita": texto, "pieza": "16", "n_raices": 3, "n_conductos": 4},))
    (obs,) = salida.regional
    assert obs.attributes.model_dump(exclude_none=True) == {
        "n_raices": 3, "n_conductos": 4, "hallazgos": [Hallazgo.CARIES]}
    assert obs.provenance.derivation is Derivation.DETERMINISTIC
    assert salida.provenance.confidence == 0.9


def test_lo_que_solo_lee_el_modelo_se_declara_inferido_y_va_a_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    texto = "Se nota la ausencia del 26."
    salida = _ingiere(tmp_path, monkeypatch, texto, _h(texto, "ausente", "26"))
    (obs,) = salida.regional
    assert obs.attributes.hallazgos == [Hallazgo.AUSENTE]
    assert obs.provenance.derivation is Derivation.INFERRED
    assert obs.provenance.model == "local:m@0123"
    assert salida.provenance.confidence < 0.7  # el umbral de la revisión humana
    assert salida.para_revisar == ["26: ausente — «Se nota la ausencia del 26.»"]


def test_la_frase_se_ensena_y_no_se_guarda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    texto = "A Ana Ejemplo le falta el 26 y podría tener caries en el 37."
    salida = _ingiere(tmp_path, monkeypatch, texto, _h(texto, "ausente", "26"),
                      _h(texto, "caries", "37", certeza="dudoso"))
    assert len(salida.para_revisar) == 2 and all("Ana" in t for t in salida.para_revisar)
    assert "37: caries" in salida.detail
    assert "Ana" not in salida.model_dump_json() + repr(salida)


def test_lo_que_solo_leen_las_reglas_no_entra_y_lo_decide_alguien(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """«Sin signos de caries» contiene «caries», y las reglas la dan por buena."""
    salida = _ingiere(tmp_path, monkeypatch, "Diente 26 Diente, sin signos de caries.")
    assert salida.regional == []
    assert "26: caries" in salida.detail and "el modelo no" in salida.detail


def test_un_informe_a_medias_entre_los_dos_da_dos_procedencias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    texto = "Diente 46 Diente, 2 raíces, 3 conductos, obturación de amalgama."
    salida = _ingiere(
        tmp_path, monkeypatch, texto, _h(texto, "restauracion", "46"),
        anatomia=({"cita": texto, "pieza": "46", "n_raices": 2, "n_conductos": 3},))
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
