"""`fetch_cbct_ios.py`: quién entra en cada grupo, y que llega lo que dice el zip. Sin red."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import fetch_cbct_ios as fc  # noqa: E402


def caso(k: str, cbct: int, arriba: int, abajo: int) -> dict[str, fc.Fichero]:
    return {f"{k}_{n}": ("u", f"{k}/{k}_x/{k}_{n}", crc, 10) for n, crc in (
        ("cbct.nii.gz", cbct), ("UpperJawScan.stl", arriba), ("LowerJawScan.stl", abajo),
        ("os1.stl", 7), ("os2.stl", 7))}


def conjunto() -> dict[str, dict[str, fc.Fichero]]:
    casos = {f"{k:03d}": caso(f"{k:03d}", 1000 + k, 2000 + k, 3000 + k) for k in range(300)}
    casos["001"] = caso("001", 1002, 2001, 3001)  # el CBCT de la 002
    casos["003"] = caso("003", 1003, 2004, 3003)  # el escaneo de arriba de la 004
    del casos["005"]["005_LowerJawScan.stl"]
    return casos


def test_quedan_fuera_las_parejas_repetidas_las_mezcladas_y_las_incompletas() -> None:
    s = fc.sortea(conjunto())
    assert {k: len(v) for k, v in s.items()} == {"diseno": 12, "examen": 100, "reserva": 183}
    todas = [c for v in s.values() for c in v]
    assert len(set(todas)) == len(todas)
    assert set(conjunto()) - set(todas) == {"001", "002", "003", "004", "005"}
    assert s["diseno"][0] == fc.YA_VISTA


def test_el_sorteo_no_depende_de_en_que_orden_llega_el_indice() -> None:
    casos = conjunto()
    assert fc.sortea(dict(reversed(casos.items()))) == fc.sortea(casos)


def test_el_sorteo_fijado_va_en_el_orden_de_la_semilla() -> None:
    """Cambiarlo después de medir sería elegir a las personas que salen bien."""
    s = json.loads(fc.SORTEO.read_text(encoding="utf-8"))
    assert [len(s[k]) for k in ("diseno", "examen", "reserva")] == [12, 100, 139]
    assert s["diseno"][0] == fc.YA_VISTA
    orden = s["diseno"][1:] + s["examen"] + s["reserva"]
    assert orden == sorted(
        orden, key=lambda c: hashlib.sha256(f"{fc.SEMILLA}:{c}".encode()).hexdigest())


@pytest.fixture
def remoto(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Un zip servido por rangos, como los publicados. Se pueden romper sus bytes."""
    memoria = io.BytesIO()
    contenido = {"001/001_cbct/001_cbct.nii.gz": b"gris" * 5000,
                 "001/001_ios/001_UpperJawScan.stl": b"arriba" * 500}
    with zipfile.ZipFile(memoria, "w", zipfile.ZIP_STORED) as z:
        z.writestr("001/", b"")
        for nombre, datos in contenido.items():
            z.writestr(nombre, datos)
    crudo = bytearray(memoria.getvalue())
    pedidos: list[tuple[int, int]] = []

    class Trozo(io.BytesIO):
        headers = {"Content-Range": f"bytes 0-0/{len(crudo)}"}

    def pide(self, a: int, b: int) -> Trozo:
        pedidos.append((a, b))
        return Trozo(bytes(crudo[a:b + 1]))

    class Articulo(io.BytesIO):
        pass

    lista = json.dumps({"files": [{"name": "z.zip", "download_url": "u"}]}).encode()
    monkeypatch.setattr(fc.Remoto, "_pide", pide)
    monkeypatch.setattr(fc.urllib.request, "urlopen", lambda *a, **k: Articulo(lista))
    monkeypatch.setattr(fc.time, "sleep", lambda s: None)
    monkeypatch.setattr(fc, "SHA256_INDICE", "")
    return {"crudo": crudo, "contenido": contenido, "pedidos": pedidos}


def test_si_lo_publicado_cambia_no_sigue(remoto: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit, match="ya no es lo que se sorteó"):
        fc.indice()
    with zipfile.ZipFile(io.BytesIO(remoto["crudo"])) as z:
        casos = {"001": {Path(e.filename).name: ("u", e.filename, e.CRC, e.file_size)
                         for e in z.infolist() if not e.is_dir()}}
    monkeypatch.setattr(fc, "SHA256_INDICE", fc.huella(casos))
    assert fc.indice() == casos


def test_baja_lo_suyo_y_no_lo_repite(remoto: dict, tmp_path: Path) -> None:
    ficheros = {Path(n).name: ("u", n, 0, len(d)) for n, d in remoto["contenido"].items()}
    fc.baja("001", ficheros, tmp_path)
    assert {p.name: p.read_bytes() for p in (tmp_path / "001").iterdir()} == {
        Path(n).name: d for n, d in remoto["contenido"].items()}
    remoto["pedidos"].clear()
    fc.baja("001", ficheros, tmp_path)
    assert not remoto["pedidos"]


def test_un_fichero_roto_no_se_queda_con_el_nombre_del_bueno(remoto: dict, tmp_path: Path) -> None:
    """El zip dice un CRC y los bytes dan otro: se para, y no aparece ningún fichero entero."""
    sitio = bytes(remoto["crudo"]).index(b"grisgris")
    remoto["crudo"][sitio + 50] ^= 0xFF
    nombre = "001/001_cbct/001_cbct.nii.gz"
    with pytest.raises(SystemExit, match="no se puede bajar"):
        fc.baja("001", {"001_cbct.nii.gz": ("u", nombre, 0, 20000)}, tmp_path, intentos=2)
    assert not (tmp_path / "001/001_cbct.nii.gz").exists()


def test_si_no_queda_sitio_en_el_disco_se_para(tmp_path: Path, monkeypatch) -> None:
    """Llenarlo dejaría a medias lo que estén haciendo los demás."""
    bajados: list[str] = []
    libre = iter([30e9, 9e9])
    monkeypatch.setattr(fc, "indice", lambda: dict.fromkeys(
        json.loads(fc.SORTEO.read_text(encoding="utf-8"))["diseno"], {}))
    monkeypatch.setattr(fc, "baja", lambda caso, *resto: bajados.append(caso))
    monkeypatch.setattr(fc.shutil, "disk_usage",
                        lambda ruta: type("Disco", (), {"free": next(libre)}))
    with pytest.raises(SystemExit, match="menos de 10 GB en el disco: me paro antes de 212"):
        fc.main(["diseno", "--destino", str(tmp_path)])
    assert bajados == ["265"]


def test_hay_que_decir_que_grupo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fc, "indice", conjunto)
    with pytest.raises(SystemExit):
        fc.main([])
    assert fc.main(["--sortea"]) == 1  # el de verdad no sale de este conjunto
