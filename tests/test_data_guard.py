"""`incrustados`: una malla dentro de un texto, en base64 o en números, es el mismo dato que un
`.stl`."""

from __future__ import annotations

import base64
import importlib.util
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

_RUTA = Path(__file__).resolve().parents[1] / "scripts" / "data_guard.py"
_spec = importlib.util.spec_from_file_location("data_guard", _RUTA)
assert _spec and _spec.loader
dg = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = dg
_spec.loader.exec_module(dg)


def _png(lado: int = 200) -> bytes:
    """PNG válido y poco comprimible, para que su base64 supere el mínimo."""
    rng = np.random.default_rng(0)
    filas = b"".join(b"\x00" + rng.integers(0, 256, lado * 3, dtype=np.uint8).tobytes()
                     for _ in range(lado))

    def trozo(tipo: bytes, datos: bytes) -> bytes:
        return (struct.pack(">I", len(datos)) + tipo + datos
                + struct.pack(">I", zlib.crc32(tipo + datos)))

    cabecera = struct.pack(">IIBBBBB", lado, lado, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + trozo(b"IHDR", cabecera)
            + trozo(b"IDAT", zlib.compress(filas)) + trozo(b"IEND", b""))


def _html(binario: bytes) -> bytes:
    return (b'<html><script>const d="' + base64.b64encode(binario)
            + b'";</script></html>')


def test_png_pasa() -> None:
    assert dg.bloques_no_imagen(_html(_png())) == []


def test_ply_se_veta() -> None:
    ply = b"ply\nformat binary_little_endian 1.0\nelement vertex 9000\n" + bytes(108000)
    [(tam, parece)] = dg.bloques_no_imagen(_html(ply))
    assert parece == "PLY" and tam > 100_000


def test_gltf_se_veta() -> None:
    [(_, parece)] = dg.bloques_no_imagen(_html(b"glTF" + bytes(20000)))
    assert parece == "glTF binario"


def test_array_float_crudo_se_veta() -> None:
    vertices = np.random.default_rng(1).normal(size=(5000, 3)).astype(np.float32)
    [(_, parece)] = dg.bloques_no_imagen(_html(vertices.tobytes()))
    assert "sin firma conocida" in parece


def test_bloque_pequeno_se_ignora() -> None:
    assert dg.bloques_no_imagen(_html(b"ply\n" + bytes(1000))) == []


def test_notebook_con_lineas_partidas(tmp_path: Path, monkeypatch) -> None:
    codificado = base64.b64encode(b"ply\n" + bytes(30000)).decode()
    trozos = [codificado[i:i + 76] + "\n" for i in range(0, len(codificado), 76)]
    nb = {"cells": [{"outputs": [{"data": {"application/octet-stream": trozos}}]}]}
    (tmp_path / "n.ipynb").write_text(json.dumps(nb))
    (tmp_path / "foto.ipynb").write_text(json.dumps(
        {"cells": [{"outputs": [{"data": {"image/png": base64.b64encode(_png()).decode()}}]}]}))
    monkeypatch.setattr(dg, "REPO", tmp_path)
    problemas = dg.revisar_incrustados({"n.ipynb": 1, "foto.ipynb": 1, "otro.py": 1})
    assert len(problemas) == 1 and "`n.ipynb`" in problemas[0] and "PLY" in problemas[0]


PUNTOS = np.random.default_rng(2).normal(scale=30, size=(dg.PUNTOS, 3))


@pytest.mark.parametrize("escribe", [
    lambda p: json.dumps(p.ravel().tolist()),
    lambda p: json.dumps(p.round(2).tolist(), indent=1),
    lambda p: json.dumps([{"x": x, "y": y, "z": z} for x, y, z in p]),
    lambda p: "\n".join(f"v {x:.3f} {y:.3f} {z:.3f}" for x, y, z in p),
    lambda p: ",".join(f"{v:.2e}" for v in p.ravel()),
    lambda p: ",".join(f"{v:.2f}".replace("0.", ".") for v in p.ravel()),
])
def test_una_malla_escrita_como_numeros_se_veta(escribe) -> None:
    [cuantos] = dg.listas_de_puntos(f"<script>const v={escribe(PUNTOS)};</script>".encode())
    assert cuantos >= 3 * dg.PUNTOS - 2


def test_lo_que_no_es_una_malla_pasa() -> None:
    resultados = json.dumps([{"patient": i, "median_mm": x, "worst_point_mm": y}
                             for i, (x, y, _) in enumerate(np.abs(PUNTOS))])
    assert dg.listas_de_puntos(resultados.encode()) == []
    assert dg.listas_de_puntos(json.dumps(list(range(2000))).encode()) == []  # un sorteo
    assert dg.listas_de_puntos(json.dumps(PUNTOS[:-5].tolist()).encode()) == []
    assert dg.listas_de_puntos(b"\0" + json.dumps(PUNTOS.tolist()).encode()) == []


def test_se_mira_cualquier_fichero_de_texto(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "datos.js").write_text(f"export const v = {json.dumps(PUNTOS.tolist())}")
    monkeypatch.setattr(dg, "REPO", tmp_path)
    [problema] = dg.revisar_incrustados({"datos.js": 1, "no-existe.html": 1})
    assert "`datos.js` lleva 600 números" in problema
