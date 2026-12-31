"""`fetch_cbct_scidb.py`: qué se elige, y que lo que llega es lo que dice el zip. Sin red."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

RUTA = Path(__file__).resolve().parent.parent / "scripts/fetch_cbct_scidb.py"
_spec = importlib.util.spec_from_file_location("fetch_cbct_scidb", RUTA)
assert _spec and _spec.loader
fc = importlib.util.module_from_spec(_spec)
sys.modules["fetch_cbct_scidb"] = fc
_spec.loader.exec_module(fc)


def test_la_eleccion_esta_fijada_y_las_dos_partes_no_se_tocan() -> None:
    """Cambiarla después de medir sería elegir las series que salen bien."""
    partes = fc.elige()
    assert partes == {
        "diseno": ["K27", "K16", "N29"],
        "medida": ["K23", "K05", "K20", "K34", "K02", "K18", "K26", "N03", "N13", "N09"]}
    assert not set(partes["diseno"]) & set(partes["medida"])


@pytest.fixture
def remoto(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Un zip pequeño servido por rangos, con la misma forma que el publicado."""
    cortes = {f"slice_K27{n:04d}.dcm": bytes([n]) * 5000 for n in range(1, 4)}
    memoria = io.BytesIO()
    with zipfile.ZipFile(memoria, "w", zipfile.ZIP_DEFLATED) as zf:
        for nombre, datos in cortes.items():
            zf.writestr(f"a/b/image/Kavo/K27/{nombre}", datos)
        zf.writestr("a/b/image/Otro/M01/slice_M010001.dcm", b"no se usa")
        zf.writestr("a/b/label/Kavo/K27/slice_K270001.dcm", b"tampoco")
        inicio = zf.start_dir
    crudo = bytearray(memoria.getvalue())
    pedidos: list[tuple[int, int]] = []

    def pide(a: int, b: int) -> bytes:
        pedidos.append((a, b))
        return bytes(crudo[a:b])

    monkeypatch.setattr(fc, "pide", pide)
    monkeypatch.setattr(fc, "TOTAL", len(crudo))
    monkeypatch.setattr(fc, "INICIO_INDICE", inicio)
    monkeypatch.setattr(fc, "SHA256_INDICE", hashlib.sha256(crudo[inicio:]).hexdigest())
    monkeypatch.setattr(fc, "elige", lambda: {"diseno": ["K27"], "medida": []})
    return {"crudo": crudo, "cortes": cortes, "pedidos": pedidos}


def _orden(monkeypatch: pytest.MonkeyPatch, destino: Path) -> int:
    monkeypatch.setattr(sys, "argv", ["fetch", "diseno", "--destino", str(destino)])
    return fc.main()


def test_trae_solo_lo_elegido_y_no_lo_pide_dos_veces(remoto, tmp_path, monkeypatch) -> None:
    assert _orden(monkeypatch, tmp_path) == 0
    carpeta = tmp_path / "diseno/K27"
    assert {p.name: p.read_bytes() for p in carpeta.iterdir()} == remoto["cortes"]
    assert json.loads((tmp_path / "diseno/series.json").read_text())["series"] == ["K27"]
    assert [p.name for p in (tmp_path / "diseno").iterdir() if p.is_dir()] == ["K27"]

    pedidos = len(remoto["pedidos"])
    assert _orden(monkeypatch, tmp_path) == 0 and len(remoto["pedidos"]) == pedidos


def test_un_corte_estropeado_no_se_da_por_bueno(remoto, tmp_path, monkeypatch) -> None:
    remoto["crudo"][80] ^= 0xFF
    with pytest.raises((SystemExit, fc.zlib.error)):
        _orden(monkeypatch, tmp_path)
    assert not (tmp_path / "diseno/K27").exists(), "una serie a medias parecería entera"


def test_si_el_zip_publicado_cambia_se_para(remoto, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(fc, "SHA256_INDICE", "0" * 64)
    with pytest.raises(SystemExit, match="ya no es el que se fijó"):
        _orden(monkeypatch, tmp_path)


def test_ante_un_corte_de_red_reintenta_y_al_final_lo_dice(monkeypatch) -> None:
    intentos: list[str] = []

    def abre(peticion, timeout):
        intentos.append(peticion.headers["Range"])
        raise OSError("sin red")

    monkeypatch.setattr(fc.urllib.request, "urlopen", abre)
    monkeypatch.setattr(fc.time, "sleep", lambda _: None)
    with pytest.raises(SystemExit, match="volver a lanzar"):
        fc.pide(10, 20, intentos=3)
    assert intentos == ["bytes=10-19"] * 3
