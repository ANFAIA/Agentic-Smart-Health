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
    # Ni «el resto, presentes» la da por presente.
    lista = _corre(monkeypatch, tmp_path, str(otro), "--resto-presentes", "upper")
    assert lista.estado(17) is EstadoPieza.NO_EXAMINADA and lista.estado(16) is EstadoPieza.PRESENTE
    assert "se contradicen en 17" in capsys.readouterr().out and len(lista.fuentes) == 2


@pytest.mark.parametrize(("informes", "duda"), [
    # Uno la da por ausente y el otro dice que tiene algo, aunque eso no haya entrado.
    (["Diente 14 Ausente.", "Diente 14 Diente, Signos de caries (95%)."], "14"),
    (["Diente 14 Diente, Signos de caries (95%).", "Diente 14 Ausente."], "14"),
    # En el sitio de la 15 está la de leche.
    (["Diente 55 Diente de leche, 3 raíces.\nDiente 16 Diente, 3 raíces."], "55"),
    (["Diente 55: pH 5,4    Diente 16: pH 6,1"], "55"),
])
def test_lo_que_no_se_lee_solo_tampoco_se_da_por_sabido(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture,
        informes: list[str], duda: str) -> None:
    rutas, salida = [], tmp_path / "lista.json"
    for i, texto in enumerate(informes):
        rutas.append(tmp_path / f"{i}.txt")
        rutas[-1].write_text(texto, encoding="utf-8")
    orden = ["denticion.py", *map(str, rutas), "--resto-presentes", "upper", "--salida",
             str(salida)]
    monkeypatch.setattr(sys, "argv", orden)
    assert guion.main() == 1 and not salida.exists()
    assert f"No está claro si falta: {duda}." in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", [*orden, "--presentes", duda])
    assert guion.main() == 0
    assert "15" not in Denticion.model_validate_json(salida.read_text()).piezas or duda == "14"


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


def _con_modelo(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *extra: str,
                texto: str = "Se han perdido la 14 y la 15. Corona en la 26.") -> Path:
    """Un informe en prosa leído por un modelo de mentira, que da por ausentes la 14 y la 15."""
    from ingestion_agents import lector_local

    monkeypatch.setattr(guion, "version", lambda m: f"{m}@0123")
    monkeypatch.setattr(lector_local, "version", lambda m: f"{m}@0123")
    monkeypatch.setattr(lector_local, "pregunta", lambda bloque, _: {
        c.clave: ["falta"] if set(c.piezas) & {"14", "15"} else ["restaurada"]
        for c in bloque.casillas})
    informe, salida = tmp_path / "informe.txt", tmp_path / "lista.json"
    informe.write_text(texto, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["denticion.py", "--informes-en-prosa", str(informe), *extra,
                                      "--salida", str(salida)])
    return salida


@pytest.mark.parametrize("extra", [
    [], ["--ausentes", "48"],
    # La 14 y la 15 salían «presente», con origen «persona».
    ["--resto-presentes", "upper"], ["--resto-presentes", "upper", "lower", "--revisada"],
])
def test_lo_que_lee_un_modelo_se_propone_y_la_lista_espera(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture,
        extra: list[str]) -> None:
    salida = _con_modelo(monkeypatch, tmp_path, *extra)
    assert guion.main() == 1 and not salida.exists()
    dicho = capsys.readouterr().out
    assert "--ausentes 14 15" in dicho
    assert ("--presentes 26" in dicho) == ("upper" not in extra), "ya lo ha dicho la persona"
    assert "«Se han perdido la 14 y la 15.»" in dicho, "con la frase delante"


def test_la_orden_que_se_propone_escribe_la_lista(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    extra = ["--ausentes", "48", "--resto-presentes", "upper"]
    salida = _con_modelo(monkeypatch, tmp_path, *extra)
    assert guion.main() == 1
    propuesta = capsys.readouterr().out.split("añade a la orden: ")[1].splitlines()[0].split()
    _con_modelo(monkeypatch, tmp_path, *extra, *propuesta)
    assert guion.main() == 0
    lista = Denticion.model_validate_json(salida.read_text(encoding="utf-8"))
    assert {c for c, e in lista.piezas.items() if e is EstadoPieza.AUSENTE} == {"14", "15", "48"}
    assert lista.estado(26) is lista.estado(11) is EstadoPieza.PRESENTE


@pytest.mark.parametrize(("extra", "estado"), [
    (["--presentes", "14", "15"], EstadoPieza.PRESENTE),
    (["--sin-examinar", "14", "15"], EstadoPieza.NO_EXAMINADA),
])
def test_una_persona_puede_llevarle_la_contraria_al_modelo(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, extra: list[str], estado: EstadoPieza
) -> None:
    salida = _con_modelo(monkeypatch, tmp_path, "--resto-presentes", "upper", *extra)
    assert guion.main() == 0
    lista = Denticion.model_validate_json(salida.read_text(encoding="utf-8"))
    assert lista.estado(14) is lista.estado(15) is estado and lista.origen == "persona"


@pytest.mark.parametrize("texto", [
    # Las reglas cuentan sus raíces y el modelo lee que falta.
    "Diente 14 Diente, 2 raíces.\n\nSe ha perdido la 14.",
    # Entre la 15 y la 13 está la 14: no se sabe si es un tramo.
    "Ausencia de 15-13.",
])
def test_una_pieza_que_quiza_falta_no_se_da_por_presente(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture, texto: str
) -> None:
    salida = _con_modelo(monkeypatch, tmp_path, "--resto-presentes", "upper", "--ausentes", "13",
                         "15", texto=texto)
    assert guion.main() == 1 and not salida.exists()
    assert " 14" in capsys.readouterr().out.split("no se escribe la lista")[1]


@pytest.mark.parametrize(("texto", "piezas"), [
    ("Diente 14 ausente en el informe anterior.", "14"),
    ("Dientes 14 y 15 ausentes.\nDiente 16 Diente, 3 raíces.", "14, 15"),
    ("Faltan la 14 y la 15 por fractura.", "14, 15"),
    ("Faltan:\n14, 15", "14, 15"),
    ("Pieza 14: ausente\nPieza 16: sana", "14"),
    ("Diente 14 ausente, 15 ausente.", "14, 15"),
    ("Diente 23: bracket ausente.", "23"),
    ("Diente 17 Diente, sano.\nTercer molar ausente.", "17"),
])
def test_lo_que_dudan_las_reglas_tampoco_se_da_por_presente(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture,
        texto: str, piezas: str) -> None:
    informe, salida = tmp_path / "informe.txt", tmp_path / "lista.json"
    informe.write_text(texto, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["denticion.py", str(informe), "--resto-presentes", "upper",
                                      "--salida", str(salida)])
    assert guion.main() == 1 and not salida.exists()
    assert f"No está claro si falta: {piezas}.\n" in capsys.readouterr().out


@pytest.mark.parametrize(("otro", "extra"), [
    (None, []),  # no está
    ("Numeración universal.\nDiente 14 ausente.", []),
    ("Diente 14 Ausente.\nFe de erratas: donde dice 14 debe decir 15.", []),
    ("Falta la 14.", ["--informes-en-prosa"]),  # el servidor se cae a mitad
])
def test_si_un_informe_se_queda_sin_leer_no_se_escribe_la_lista(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture,
        otro: str | None, extra: list[str]) -> None:
    """Puede ser el que dice cuál falta, y con `--resto-presentes` salía «presente»."""
    from ingestion_agents import lector_local

    def pregunta(bloque: lector_local.Bloque, _: str) -> dict:
        if "Falta la 14" in str(bloque):
            raise RuntimeError("se ha cortado la conexión")
        return {c.clave: ["nada"] for c in bloque.casillas}

    monkeypatch.setattr(guion, "version", lambda m: f"{m}@0123")
    monkeypatch.setattr(lector_local, "version", lambda m: f"{m}@0123")
    monkeypatch.setattr(lector_local, "pregunta", pregunta)
    bueno, malo, salida = (tmp_path / n for n in ("bueno.txt", "malo.txt", "lista.json"))
    bueno.write_text("Diente 16 Diente, 3 raíces.", encoding="utf-8")
    if otro is not None:
        malo.write_text(otro, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["denticion.py", str(bueno), str(malo), *extra,
                                      "--resto-presentes", "upper", "--salida", str(salida)])
    assert guion.main() == 1 and not salida.exists()
    assert "Sin leer: malo.txt." in capsys.readouterr().out


@pytest.mark.parametrize(("escaneados", "dice"), [
    (["Diente 14 Ausente."], "--ausentes 14"),
    (["Diente 14 Ausente.", "Diente 14 Diente, 2 raíces."], "No está claro si falta: 14"),
])
def test_un_informe_escaneado_tampoco_se_apunta_solo(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture,
        escaneados: list[str], dice: str) -> None:
    """Lo lee un OCR, que también es un modelo."""
    from ingestion_agents import report_agent

    monkeypatch.setattr(report_agent, "extract_text", lambda _: "")
    monkeypatch.setattr(report_agent, "ocr_pdf", lambda ruta: escaneados[int(ruta.stem)])
    informes, salida = [], tmp_path / "lista.json"
    for i in range(len(escaneados)):
        informes.append(tmp_path / f"{i}.pdf")
        informes[-1].write_bytes(b"%PDF")
    monkeypatch.setattr(sys, "argv", ["denticion.py", *map(str, informes), "--resto-presentes",
                                      "upper", "--salida", str(salida)])
    assert guion.main() == 1 and not salida.exists()
    assert dice in capsys.readouterr().out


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
