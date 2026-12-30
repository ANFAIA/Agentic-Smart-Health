"""La lista de piezas sacada de los informes: lo que dicen, y nada de lo que no dicen."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from core_schemas import Denticion, EstadoPieza

RAIZ = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("denticion_script", RAIZ / "scripts/denticion.py")
assert _spec and _spec.loader
guion = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guion)

PRIMERO = ("Informe 2026-03-01\n"
           "Diente 16 Diente, 3 raíces, 4 canales, Signos de caries.\n"
           "Diente 17 Diente, 3 raíces, 3 conductos.\n"
           "Diente 14 Ausente.\n")


def _corre(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *extra: str) -> Denticion:
    """La lista que sale de un informe con `PRIMERO` y de lo que se añada."""
    informe, salida = tmp_path / "APELLIDO_informe.txt", tmp_path / "lista.json"
    informe.write_text(PRIMERO, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["denticion.py", str(informe), *extra,
                                      "--salida", str(salida)])
    assert guion.main() == 0
    texto = salida.read_text(encoding="utf-8")
    assert "APELLIDO" not in texto
    return Denticion.model_validate_json(texto)


def test_del_informe_sale_lo_que_dice_y_lo_demas_no_se_supone(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    lista = _corre(monkeypatch, tmp_path)
    assert lista.piezas == {"14": EstadoPieza.AUSENTE, "16": EstadoPieza.PRESENTE,
                            "17": EstadoPieza.PRESENTE}
    assert lista.origen == "informe" and not lista.revisada
    assert len(lista.fuentes) == 1 and lista.fuentes[0].startswith("sha256:")
    dicho = capsys.readouterr().out
    assert "falta saber de 15, 13, 12, 11," in dicho and "sin revisar" in dicho


def test_lo_que_dice_una_persona_manda_y_queda_dicho(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    lista = _corre(monkeypatch, tmp_path, "--ausentes", "17", "--implantes", "26",
                   "--resto-presentes", "upper", "--revisada")
    assert lista.origen == "persona" and lista.revisada
    assert lista.estado(17) is EstadoPieza.AUSENTE and lista.estado(26) is EstadoPieza.IMPLANTE
    assert lista.estado(14) is EstadoPieza.AUSENTE and lista.estado(21) is EstadoPieza.PRESENTE
    # Ni los terceros molares ni la otra arcada: de eso no ha dicho nada nadie.
    assert lista.estado(18) is lista.estado(36) is EstadoPieza.NO_EXAMINADA
    assert "falta saber" not in capsys.readouterr().out


def test_donde_dos_informes_se_contradicen_no_se_elige(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    otro = tmp_path / "otro.txt"
    otro.write_text("Informe 2026-05-01\nDiente 17 Ausente.\n", encoding="utf-8")
    lista = _corre(monkeypatch, tmp_path, str(otro))
    assert lista.estado(17) is EstadoPieza.NO_EXAMINADA and lista.estado(16) is EstadoPieza.PRESENTE
    assert "se contradicen en 17" in capsys.readouterr().out and len(lista.fuentes) == 2


def test_un_diente_de_leche_dice_que_hay_en_el_sitio_del_que_le_sucede() -> None:
    lista = Denticion(origen="persona", piezas={"55": "presente"})
    assert 15 not in guion.por_saber(lista, "upper") and 25 in guion.por_saber(lista, "upper")
    assert "De leche: 55" in guion.dibuja(lista)


@pytest.mark.parametrize("args", [[], ["--ausentes", "19"]])
def test_sin_nada_que_decir_o_con_un_codigo_que_no_existe_no_hay_lista(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, args: list[str]) -> None:
    salida = tmp_path / "lista.json"
    monkeypatch.setattr(sys, "argv", ["denticion.py", *args, "--salida", str(salida)])
    with pytest.raises(SystemExit):
        guion.main()
    assert not salida.exists()


def test_no_pisa_una_lista_que_alguien_pudo_corregir(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _corre(monkeypatch, tmp_path)
    antes = (tmp_path / "lista.json").read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        _corre(monkeypatch, tmp_path, "--resto-presentes", "upper")
    assert (tmp_path / "lista.json").read_text(encoding="utf-8") == antes


def _con_modelo(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *extra: str) -> Path:
    """Un informe en prosa leído por un modelo de mentira, que da por ausentes la 14 y la 15."""
    from ingestion_agents import lector_local

    monkeypatch.setattr(guion, "version", lambda m: f"{m}@0123")
    monkeypatch.setattr(lector_local, "version", lambda m: f"{m}@0123")
    monkeypatch.setattr(lector_local, "pregunta", lambda bloque, _: {
        c.clave: ["falta"] if set(c.piezas) & {"14", "15"} else ["restaurada"]
        for c in bloque.casillas})
    informe, salida = tmp_path / "informe.txt", tmp_path / "lista.json"
    informe.write_text("Se han perdido la 14 y la 15. Corona en la 26.", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["denticion.py", "--informes-en-prosa", str(informe), *extra,
                                      "--salida", str(salida)])
    return salida


def test_lo_que_lee_un_modelo_se_propone_y_no_se_apunta(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """La lista salía firmada por «persona» con las ausencias que había leído el modelo."""
    salida = _con_modelo(monkeypatch, tmp_path, "--ausentes", "48")
    assert guion.main() == 0
    lista = Denticion.model_validate_json(salida.read_text(encoding="utf-8"))
    assert lista.piezas == {"48": EstadoPieza.AUSENTE} and lista.origen == "persona"
    dicho = capsys.readouterr().out
    assert "--ausentes 14 15 --presentes 26" in dicho
    assert "«Se han perdido la 14 y la 15.»" in dicho, "con la frase delante"


def test_confirmar_lo_que_ha_leido_un_modelo_lo_apunta(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    salida = _con_modelo(monkeypatch, tmp_path, "--ausentes", "14", "15", "--presentes", "26")
    assert guion.main() == 0
    lista = Denticion.model_validate_json(salida.read_text(encoding="utf-8"))
    assert lista.piezas == {"14": EstadoPieza.AUSENTE, "15": EstadoPieza.AUSENTE,
                            "26": EstadoPieza.PRESENTE}
    assert "lo ha leído un modelo" not in capsys.readouterr().out


def test_sin_confirmar_nada_no_hay_lista(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    salida = _con_modelo(monkeypatch, tmp_path)
    with pytest.raises(SystemExit) as fin:
        guion.main()
    assert fin.value.code == 2 and not salida.exists()
    assert "--ausentes 14 15 --presentes 26" in capsys.readouterr().out


def test_sin_servidor_no_se_escribe_una_lista_a_medias(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:1")
    informe, salida = tmp_path / "informe.txt", tmp_path / "lista.json"
    informe.write_text("Falta la 14.", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["denticion.py", str(informe), "--informes-en-prosa",
                                      "--ausentes", "48", "--salida", str(salida)])
    with pytest.raises(SystemExit) as fin:
        guion.main()
    assert fin.value.code == 2 and not salida.exists()
    assert "No hay un servidor" in capsys.readouterr().err
