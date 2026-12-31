"""`scripts/contradicciones.py`: lo que ve quien mira un caso, y con qué sale."""

from __future__ import annotations

import hashlib
import json
import random
import sys
import zipfile
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "scripts"))

import benchmark_contradicciones as banco  # noqa: E402
import contradicciones  # noqa: E402


def corre(monkeypatch: pytest.MonkeyPatch, ruta: Path) -> int:
    monkeypatch.setattr(sys, "argv", ["contradicciones.py", str(ruta)])
    return contradicciones.main()


def _caso(carpeta: Path, si: str, no: str) -> tuple[Path, str]:
    caso, esperado = banco.siembra_par(random.Random(3), "needs-people", si, no)
    return banco.escribe(caso, carpeta)[0], esperado.piezas[0]


def test_lo_que_ve_el_dentista(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                               capsys: pytest.CaptureFixture[str]) -> None:
    uos, pieza = _caso(tmp_path, "ficha:apunta", "informe:falta")
    assert corre(monkeypatch, uos) == 1
    sale = capsys.readouterr().out
    assert sale.startswith("Se comparan: ") and uos.name not in sale
    assert "BLOQUEA. Alguien tiene que aclararlo antes de enviar el caso (1)" in sale
    assert f"\n  {pieza} · " in sale
    assert "    NO  el informe" in sale and "    SÍ  la ficha" in sale
    assert "clinical/record.json#/entries/" in sale and "capa 1, lo escribió una persona" in sale
    assert "Esto no dice quién tiene razón" in sale


def test_lo_que_solo_ve_un_modelo_avisa_y_no_bloquea(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    uos, _ = _caso(tmp_path, "escaneo:hay", "lista:falta")
    assert corre(monkeypatch, uos) == 0
    sale = capsys.readouterr().out
    assert "AVISA. Conviene mirarlo (1)" in sale and "BLOQUEA" not in sale
    assert "capa 3, lo dice un modelo" in sale
    # La lista viaja con las etiquetas, pero no la escribió un modelo.
    assert "capa 3, por viajar con la segmentación, no por ser de un modelo" in sale


def test_sin_contradicciones_no_dice_que_el_caso_este_bien(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    assert corre(monkeypatch, banco.FIXTURES / "record-complete.uos") == 0
    sale = capsys.readouterr().out
    assert "Se comparan: la ficha (1 pieza)" in sale
    # De un pH no se deduce que haya un diente: el informe está, y no dice nada comparable.
    assert "No están, o no dicen nada comparable de ninguna pieza: el informe, " in sale
    assert "no se contradicen en lo que miran las reglas" in sale
    assert "\nSin comparar: algo\n" in contradicciones.dibuja(
        contradicciones.Comparison({}, [], ["algo"]))


@pytest.mark.parametrize("nombre", ["hash-mismatch.uos", "no-existe.uos"])
def test_lo_que_no_se_puede_leer_sale_con_dos(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], nombre: str) -> None:
    assert corre(monkeypatch, banco.FIXTURES / nombre) == 2
    sale = capsys.readouterr().err
    assert "no se puede comparar" in sale and nombre not in sale


@pytest.mark.parametrize(("si", "no", "fichero", "roto"), [
    ("ficha:apunta", "informe:falta", "clinical/observations.json",
     {"teeth": [{"fdi": "36", "findings": {"value": 5}}]}),
    ("escaneo:hay", "lista:falta", "derived/seg_teeth.meta.json", {"dentition": {
        "states": {"36": ["absent"]}}}),
])
def test_un_fichero_con_otra_forma_se_dice_y_no_se_cae(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
        si: str, no: str, fichero: str, roto: dict[str, object]) -> None:
    """La huella cuadra y el validador lo da por bueno, pero dentro no hay lo que se espera."""
    uos, _ = _caso(tmp_path, si, no)
    with zipfile.ZipFile(uos) as z:
        dentro = {n: z.read(n) for n in z.namelist()}
    m, crudo = json.loads(dentro["manifest.json"]), json.dumps(
        json.loads(dentro[fichero]) | roto).encode()
    for a in m["assets"]:
        if a["uri"] == fichero:
            a["sha256"], a["bytes"] = hashlib.sha256(crudo).hexdigest(), len(crudo)
    m["provenance"] = {"chain": None, "prev_manifest_sha256": None}
    with zipfile.ZipFile(uos, "w") as z:
        for nombre, x in {
                **dentro, "manifest.json": json.dumps(m).encode(), fichero: crudo}.items():
            if not nombre.startswith("provenance/"):
                z.writestr(nombre, x)
    assert banco.validate(uos).valid
    assert corre(monkeypatch, uos) == 2
    assert "alguno de sus ficheros no tiene la forma" in capsys.readouterr().err


def test_lo_que_dice_un_fallo_no_llega_a_la_pantalla(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """El texto de una excepción puede llevar algo de dentro del fichero."""
    monkeypatch.setattr(contradicciones, "compare_sources", lambda _: int("Ana Garcia"))
    assert corre(monkeypatch, banco.FIXTURES / "record-complete.uos") == 2
    sale = capsys.readouterr().err
    assert "no tiene la forma que debería (ValueError)" in sale and "Garcia" not in sale


def test_un_texto_ajeno_no_llega_a_la_pantalla(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                               capsys: pytest.CaptureFixture[str]) -> None:
    """Un caso lo escribe otro: ni órdenes de terminal, ni lo que alguien puso en un texto."""
    caso, esperado = banco.siembra_par(
        random.Random(3), "presence-seen", "escaneo:hay", "informe:falta")
    caso.ficha = [banco.dato("procedure", "Endodoncia\x1b[2J de Ana", caso.dia_ficha,
                             tooth=esperado.piezas[0])]
    uos = banco.escribe(caso, tmp_path)[0]
    with zipfile.ZipFile(uos) as z:
        assert b"de Ana" in z.read("clinical/record.json")
    corre(monkeypatch, uos)
    sale = capsys.readouterr().out
    assert "(endodoncia)" in sale and "Ana" not in sale and "\x1b" not in sale
    # Tampoco por otro camino, como el nombre de un fichero de dentro.
    assert contradicciones._visible("x\x1b[2J\n") == "x?[2J\n"
