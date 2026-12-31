"""`mordida.py` de punta a punta: entran dos STL y su numeración, y sale lo que lee el caso."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import struct
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from core_schemas import Derivation, Medida, Modality, Provenance
from ingestion_agents import synthetic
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


def _escribe_stl(ruta: Path, V: np.ndarray, F: np.ndarray) -> Path:
    t = np.zeros(len(F), dtype=[("n", "<3f4"), ("v", "<3,3f4"), ("a", "<u2")])
    t["v"] = V[F]
    ruta.write_bytes(bytes(80) + struct.pack("<I", len(t)) + t.tobytes())
    return ruta


def _corre(monkeypatch: pytest.MonkeyPatch, carpeta: Path, boca: tuple, peor: float = 0.8) -> dict:
    """Escribe la boca como la dejan el escáner y `segmentar_fdi.py`, y ejecuta el script.

    `peor` es la confianza del 31, la más baja de los cuatro incisivos centrales.
    """
    for a, arcada in zip(boca, ("upper", "lower"), strict=True):
        malla = read_mesh(_escribe_stl(carpeta / f"{arcada}.stl", a.V, a.F))
        np.savez(carpeta / f"segmentacion_{arcada}.npz", V=malla["positions"], F=malla["faces"],
                 limpias=a.etiquetas[cKDTree(a.V).query(malla["positions"])[1]])
        (carpeta / f"fdi_{arcada}.json").write_text(json.dumps({
            "arcada": arcada, "checkpoint": {"file": "c3.pt", "sha256": "abc"},
            "instancias": [{"fdi": c, "n": 500, "confianza": math.log(peor if c == 31 else 0.9)}
                           for c in (11, 21, 31, 41, 16, 36)]}))
    monkeypatch.setattr(sys, "argv", [
        "mordida.py", "--superior", str(carpeta / "upper.stl"),
        "--inferior", str(carpeta / "lower.stl"), "--numeracion", str(carpeta)])
    assert guion.main() == 0
    return json.loads((carpeta / "mordida.json").read_text(encoding="utf-8"))


def test_lo_que_escribe_entra_en_el_caso_con_cualquiera_de_sus_dos_arcadas(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    datos = _corre(monkeypatch, tmp_path, _boca(resalte=4.0, solape=2.0))
    assert datos["motivos"] == []
    assert "No se da: solapamiento." in capsys.readouterr().out
    assert datos["escaneos"] == [hashlib.sha256((tmp_path / f"{a}.stl").read_bytes()).hexdigest()
                                 for a in ("upper", "lower")]
    for arcada in ("upper", "lower"):
        medidas, _ = cc.lee_mordida(tmp_path / "mordida.json", tmp_path / f"{arcada}.stl")
        assert [(m.nombre, m.valor) for m in medidas] == [
            ("resalte (overjet)", pytest.approx(4.0, abs=0.1))]
        # La peor de los cuatro incisivos centrales, que es el 31.
        assert medidas[0].provenance.confidence == pytest.approx(0.8)
        assert medidas[0].provenance.model == "c3.pt sha256:abc"


def test_si_la_numeracion_es_dudosa_mide_y_pide_que_lo_mire_una_persona(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    datos = _corre(monkeypatch, tmp_path, _boca(), peor=0.35)
    assert len(datos["medidas"]) == 1
    assert len(datos["motivos"]) == 1 and "confianza de 0.35" in datos["motivos"][0]


def test_si_no_se_puede_medir_no_inventa_nada_y_dice_por_que(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sup, inf = _boca()
    datos = _corre(monkeypatch, tmp_path, (sup, replace(inf, V=inf.V - [0.0, 0.0, 8.0])))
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


def test_la_confianza_es_la_del_peor_incisivo_central_y_no_la_de_un_resto() -> None:
    def arcada(nombre: str, *instancias: tuple[int, int, float]) -> dict:
        return {"arcada": nombre, "instancias": [
            {"fdi": c, "n": n, "confianza": math.log(p)} for c, n, p in instancias]}

    arriba = arcada("upper", (11, 900, 0.9), (21, 900, 0.8), (11, 50, 0.1), (16, 900, 0.2))
    assert guion.confianza([arriba, arcada("lower", (31, 900, 0.7), (41, 900, 0.9))]
                           ) == pytest.approx(0.7)
    assert guion.confianza([arriba, arcada("lower")]) == pytest.approx(0.8)
    assert guion.confianza([arcada("upper"), arcada("lower")]) == 0.0


def test_el_caso_completo_las_lleva_al_contenedor_y_los_motivos_a_la_revision(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """`caso_completo.py --mordida` de verdad, con un caso sintético."""
    caso = tmp_path / "caso"
    synthetic.write_case(caso, spacing=1.2)
    (caso / "cbct").rename(caso / "cbct_files")
    malla = read_mesh(next(caso.rglob("*.obj")))
    stl = _escribe_stl(caso / "upper.stl", malla["positions"], malla["faces"])
    medida = Medida(nombre="resalte (overjet)", valor=2.5, unidad="mm", provenance=Provenance(
        source_file="x", modality=Modality.MESH, agent="analysis_agents.mordida", confidence=0.9,
        derivation=Derivation.INFERRED, model="c3"))
    fichero = tmp_path / "mordida.json"
    fichero.write_text(json.dumps({
        "escaneos": [hashlib.sha256(stl.read_bytes()).hexdigest()],
        "medidas": [medida.model_dump(mode="json")], "motivos": ["hay que mirar la mordida"]}))
    monkeypatch.setattr(sys, "argv", ["caso_completo.py", "--caso", str(caso), "--salida",
                                      str(tmp_path / "salida"), "--mordida", str(fichero)])
    assert cc.main() == 0
    dicho = capsys.readouterr().out
    assert "· hay que mirar la mordida" in dicho
    assert "fuera del paquete del visor, por inferido: resalte (overjet)" in dicho
    with zipfile.ZipFile(next((tmp_path / "salida/export").glob("*.uos"))) as z:
        medidas = [m for n in z.namelist() if n.startswith("derived/") and n.endswith(".json")
                   for m in json.loads(z.read(n)).get("measurements", [])]
    assert [(m["name"], m["value"]) for m in medidas] == [("resalte (overjet)", 2.5)]
    # Al visor no: enseña el número sin decir que lo calculó un modelo.
    [visor] = (tmp_path / "salida/export").glob("*-visor.json")
    assert json.loads(visor.read_text(encoding="utf-8"))["medidas"] == []
