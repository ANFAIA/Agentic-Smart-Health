"""La orden del orquestador: lo que ve quien la lanza."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from ingestion_agents import synthetic

_spec = importlib.util.spec_from_file_location(
    "orquestador_main", Path(__file__).resolve().parents[1] / "main.py")
assert _spec and _spec.loader
orden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(orden)


def test_lo_que_hay_que_mirar_se_ensena_con_su_frase_y_no_se_guarda(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    synthetic.write_case(tmp_path / "caso", spacing=1.2)
    (tmp_path / "caso/informe.txt").write_text(
        "Ana Ejemplo, saliva con un pH de 6,8.\nDiente 16: pH 5,4", encoding="utf-8")
    salida = tmp_path / "gemelo.json"
    orden.main(["--case", str(tmp_path / "caso"), "--store", str(tmp_path / "almacen"),
                "--quarantine", str(tmp_path / "cuarentena"), "--out", str(salida)])
    dicho = capsys.readouterr().out
    assert "✎ pH 6.8 → pH sin diente" in dicho and "«Ana Ejemplo, saliva" in dicho
    assert "Ana" not in salida.read_text(encoding="utf-8")
