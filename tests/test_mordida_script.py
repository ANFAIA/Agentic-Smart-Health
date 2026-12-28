"""`mordida.py` de punta a punta: entran dos STL y su numeración, y sale lo que lee el caso."""

from __future__ import annotations

import importlib.util
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
from ingestion_agents.mesh_agent import read_mesh
from scipy.spatial import cKDTree

RAIZ = Path(__file__).resolve().parent.parent


def _carga(nombre: str, ruta: str):  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / ruta)
    assert spec and spec.loader
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = modulo
    spec.loader.exec_module(modulo)
    return modulo


guion = _carga("mordida_script", "scripts/mordida.py")
cc = _carga("caso_completo_mordida", "scripts/caso_completo.py")
_boca = _carga("boca_de_cajas", "packages/analysis-agents/tests/test_mordida.py")._boca


def _corre(monkeypatch: pytest.MonkeyPatch, carpeta: Path, boca: dict[str, np.ndarray]) -> dict:
    """Escribe la boca como la dejan el escáner y `segmentar_fdi.py`, y ejecuta el script."""
    for corta, arcada in (("sup", "upper"), ("inf", "lower")):
        P = boca[f"V_{corta}"][:len(boca[f"V_{corta}"]) // 3 * 3]
        t = np.zeros(len(P) // 3, dtype=[("n", "<3f4"), ("v", "<3,3f4"), ("a", "<u2")])
        t["v"] = P.reshape(-1, 3, 3)
        stl = carpeta / f"{arcada}.stl"
        stl.write_bytes(bytes(80) + struct.pack("<I", len(t)) + t.tobytes())
        V = read_mesh(stl)["positions"]
        np.savez(carpeta / f"segmentacion_{arcada}.npz", V=V,
                 limpias=boca[f"E_{corta}"][cKDTree(P).query(V)[1]])
        (carpeta / f"fdi_{arcada}.json").write_text(json.dumps({
            "arcada": arcada, "checkpoint": {"file": "c3.pt", "sha256": "abc"},
            "instancias": [{"fdi": c, "n": 500, "confianza": math.log(0.8 if c == 31 else 0.9)}
                           for c in (11, 21, 31, 41, 16, 36)]}))
    monkeypatch.setattr(sys, "argv", [
        "mordida.py", "--superior", str(carpeta / "upper.stl"),
        "--inferior", str(carpeta / "lower.stl"), "--numeracion", str(carpeta)])
    assert guion.main() == 0
    return json.loads((carpeta / "mordida.json").read_text(encoding="utf-8"))


def test_lo_que_escribe_entra_en_el_caso_con_cualquiera_de_sus_dos_arcadas(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    datos = _corre(monkeypatch, tmp_path, _boca(resalte=4.0, solape=2.0))
    assert datos["motivos"] == []
    for arcada in ("upper", "lower"):
        medidas, _ = cc.lee_mordida(tmp_path / "mordida.json", tmp_path / f"{arcada}.stl")
        assert [m.valor for m in medidas] == pytest.approx([4.0, 2.0], abs=0.1)
        # La peor de los cuatro incisivos centrales, que es el 31.
        assert medidas[0].provenance.confidence == pytest.approx(0.8)
        assert medidas[0].provenance.model == "c3.pt sha256:abc"


def test_si_no_se_puede_medir_no_inventa_nada_y_dice_por_que(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    boca = _boca()
    boca["V_inf"] = boca["V_inf"] - [0.0, 0.0, 8.0]
    datos = _corre(monkeypatch, tmp_path, boca)
    assert datos["medidas"] == []
    assert len(datos["motivos"]) == 1 and "no se tocan" in datos["motivos"][0]


def test_no_mezcla_un_escaneo_con_la_numeracion_de_otro(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _corre(monkeypatch, tmp_path, _boca())
    monkeypatch.setattr(sys, "argv", [
        "mordida.py", "--superior", str(tmp_path / "lower.stl"),
        "--inferior", str(tmp_path / "lower.stl"), "--numeracion", str(tmp_path)])
    with pytest.raises(SystemExit, match="no es de"):
        guion.main()
