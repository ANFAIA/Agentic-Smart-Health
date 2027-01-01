"""Declarar que una persona corrigió un borde, y que llegue al caso. Y si nadie lo dice, también."""

from __future__ import annotations

import importlib.util
import json
import struct
import sys
import zipfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from analysis_agents.correccion import guarda
from ingestion_agents import synthetic
from ingestion_agents.mesh_agent import read_mesh

RAIZ = Path(__file__).resolve().parent.parent
MODELO = np.array([0, 0, 16, 16, 17, 17], dtype=np.int16)
DECLARA = ("--por", "dentist", "--fecha", "2026-11-04", "--origen", "Curvas sobre el escaneo")


def _carga(nombre: str, ruta: str):  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / ruta)
    assert spec and spec.loader
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = modulo
    spec.loader.exec_module(modulo)
    return modulo


guion = _carga("declara_correccion", "scripts/declara_correccion.py")
cc = _carga("caso_completo_correccion", "scripts/caso_completo.py")


def _declara(monkeypatch: pytest.MonkeyPatch, *args: object) -> int:
    monkeypatch.setattr(sys, "argv", ["declara_correccion.py", *map(str, args)])
    return guion.main()


@pytest.fixture
def rutas(tmp_path: Path) -> tuple[Path, Path]:
    """Las etiquetas del modelo y las mismas con el borde del 17 cambiado."""
    (tmp_path / "modelo").mkdir()
    (tmp_path / "corregida").mkdir()
    guarda(tmp_path / "modelo", "upper", MODELO, {"arcada": "upper"})
    corregidas = tmp_path / "corregida/etiquetas_upper.npy"
    np.save(corregidas, np.array([0, 17, 16, 16, 17, 17], dtype=np.int16))
    return tmp_path / "modelo/etiquetas_upper.npy", corregidas


def test_cuenta_los_dientes_y_deja_la_declaracion_al_lado(
        monkeypatch: pytest.MonkeyPatch, rutas: tuple[Path, Path],
        capsys: pytest.CaptureFixture) -> None:
    assert _declara(monkeypatch, *rutas, *DECLARA) == 0
    assert "17: 1 vértices · dentist · 2026-11-04" in capsys.readouterr().out
    registro = json.loads(rutas[1].with_name("fdi_upper.json").read_text(encoding="utf-8"))
    assert registro["corrections"] == {"17": {
        "by": "dentist", "date": "2026-11-04", "source": "Curvas sobre el escaneo",
        "vertices_changed": 1}}
    cc.revisa_correcciones(rutas[1])  # y el caso la da por buena


@pytest.mark.parametrize(("cambio", "dice"), [
    ({"--por": "Dra. Apellido"}, "invalid choice"), ({"--por": "model"}, "invalid choice"),
    ({"--fecha": "04/11/2026"}, "invalid"), ({"--origen": "  "}, "está vacío"),
    ({"--fecha": str(date.today() + timedelta(days=2))}, "aún no ha llegado")])
def test_lo_que_no_vale_no_se_escribe(monkeypatch: pytest.MonkeyPatch, rutas: tuple[Path, Path],
                                      capsys: pytest.CaptureFixture, cambio: dict[str, str],
                                      dice: str) -> None:
    opciones = dict(zip(DECLARA[::2], DECLARA[1::2], strict=True)) | cambio
    with pytest.raises(SystemExit, match="2"):
        _declara(monkeypatch, *rutas, *(x for par in opciones.items() for x in par))
    assert dice in capsys.readouterr().err
    assert not rutas[1].with_name("fdi_upper.json").exists()


def test_un_fallo_se_dice_y_no_sale_una_traza(monkeypatch: pytest.MonkeyPatch,
                                              rutas: tuple[Path, Path],
                                              capsys: pytest.CaptureFixture) -> None:
    for pareja, dice in (((rutas[0], rutas[0].with_name("no.npy")), "no está"),
                         ((rutas[0], rutas[0]), "iguales")):
        with pytest.raises(SystemExit, match="2"):
            _declara(monkeypatch, *pareja, *DECLARA)
        assert dice in capsys.readouterr().err


@pytest.mark.parametrize("bloque", [
    {"17": {"by": "Dra. Apellido", "date": "2026-11-04", "source": "x", "vertices_changed": 1}},
    {"17": {"by": "dentist"}}, ["17"], "17"])
def test_el_caso_se_para_al_empezar_si_la_declaracion_escrita_a_mano_no_vale(
        tmp_path: Path, bloque: Any) -> None:
    (tmp_path / "fdi_upper.json").write_text(json.dumps({"corrections": bloque}))
    with pytest.raises(SystemExit, match="la corrección declarada") as fallo:
        cc.revisa_correcciones(tmp_path / "etiquetas_upper.npy")
    assert "Apellido" not in str(fallo.value)


def test_el_caso_completo_dice_quien_corrigio_o_que_nadie_lo_ha_dicho(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """`caso_completo.py --fdi` de verdad: con el JSON del modelo copiado, como se hacía a mano, y
    después con la corrección declarada."""
    caso = tmp_path / "caso"
    synthetic.write_case(caso, spacing=1.2)
    (caso / "cbct").rename(caso / "cbct_files")
    malla = read_mesh(next(caso.rglob("*.obj")))
    t = np.zeros(len(malla["faces"]), dtype=[("n", "<3f4"), ("v", "<3,3f4"), ("a", "<u2")])
    t["v"] = malla["positions"][malla["faces"]]
    stl = caso / "upper.stl"
    stl.write_bytes(bytes(80) + struct.pack("<I", len(t)) + t.tobytes())

    # Cada vértice, del diente más cercano; por debajo de la corona, encía.
    V = read_mesh(stl)["positions"]
    codigos = synthetic.upper_arch_codes()
    centros = synthetic._tooth_centers(codigos)
    cerca = np.linalg.norm(V[:, None] - centros[None], axis=2).argmin(1)
    del_modelo = np.where(V[:, 2] < -3, 0, np.array(codigos, dtype=np.int16)[cerca])
    (tmp_path / "modelo").mkdir()
    json_ = guarda(tmp_path / "modelo", "upper", del_modelo,
                   {"arcada": "upper", "checkpoint": {"file": "c3.pt", "sha256": "ab" * 32}})
    # Una persona sube el borde del 25: la corona empieza un milímetro más arriba.
    corregidas = tmp_path / "corregida/etiquetas_upper.npy"
    corregidas.parent.mkdir()
    np.save(corregidas, np.where((del_modelo == 25) & (V[:, 2] < -2), 0, del_modelo))
    cambiados = int((np.load(corregidas) != del_modelo).sum())
    assert cambiados > 10
    corregidas.with_name("fdi_upper.json").write_text(json_.read_text(encoding="utf-8"))

    def corre(salida: str) -> tuple[str, dict]:
        monkeypatch.setattr(sys, "argv", [
            "caso_completo.py", "--caso", str(caso), "--salida", str(tmp_path / salida), "--fdi",
            str(corregidas)])
        assert cc.main() == 0
        with zipfile.ZipFile(next((tmp_path / salida / "export").glob("*.uos"))) as z:
            return (capsys.readouterr().out.partition("GATE DE REVISIÓN HUMANA")[2],
                    json.loads(z.read("derived/seg_teeth.meta.json")))

    gate, meta = corre("sin-declarar")
    assert "etiquetas del escáner: no son las que escribió el modelo, y nadie ha declarado" in gate
    assert meta["model_output"] == "changed" and "corrections" not in meta

    assert _declara(monkeypatch, tmp_path / "modelo/etiquetas_upper.npy", corregidas, *DECLARA) == 0
    gate, meta = corre("declarada")
    assert "nadie ha declarado" not in gate and meta["model_output"] == "changed"
    [(diente, dato)] = meta["corrections"].items()
    assert diente == "25" and dato["by"] == "dentist" and dato["date"] == "2026-11-04"
    # Lo que la limpieza devuelve al modelo no se cuenta, y se dice.
    assert 0 < dato["vertices_changed"] <= cambiados
    assert ("la limpieza ha deshecho" in gate) == (dato["vertices_changed"] < cambiados)
    # El modelo que las numeró sigue siendo ese, y todo sigue en la capa 3.
    assert meta["model"]["weights_sha256"] == "ab" * 32 and meta["regulatory"]["layer"] == 3
