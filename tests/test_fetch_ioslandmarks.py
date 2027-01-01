"""El lector de IOSLandmarks-1k: mallas de fuera, números por comprobar y un reparto fijo."""

from __future__ import annotations

import base64
import importlib.util
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("fetch_ioslandmarks",
                                               RAIZ / "scripts/fetch_ioslandmarks.py")
assert _spec and _spec.loader
fi = importlib.util.module_from_spec(_spec)
sys.modules["fetch_ioslandmarks"] = fi
_spec.loader.exec_module(fi)


# ── La lectura ──────────────────────────────────────────────────────────────────

def _comprime(x: np.ndarray, bloque: int = 256) -> bytes:
    """Un array como lo escribe VTK: la cabecera y los datos, cada uno en su base64."""
    datos = x.tobytes()
    trozos = [datos[i: i + bloque] for i in range(0, len(datos), bloque)]
    zs = [zlib.compress(t) for t in trozos]
    ultimo = len(trozos[-1]) % bloque if trozos else 0
    cabecera = struct.pack(f"<{3 + len(zs)}I", len(zs), bloque, ultimo, *map(len, zs))
    return base64.b64encode(cabecera) + base64.b64encode(b"".join(zs))


def _vtp(pos: np.ndarray, tri: np.ndarray, etiqueta: np.ndarray, *, fines: np.ndarray | None = None,
         caras: int | None = None, antes: bytes = b"") -> bytes:
    arrays = [("CellData", "Label", "UInt8", etiqueta.astype("<u1"), ""),
              ("Points", "Points", "Float64", pos.astype("<f8"), ' NumberOfComponents="3"'),
              ("Polys", "connectivity", "Int32", tri.astype("<i4"), ""),
              ("Polys", "offsets", "Int32",
               (3 * np.arange(1, len(tri) + 1) if fines is None else fines).astype("<i4"), "")]
    cuerpo, xml = b"_", ""
    for donde, nombre, tipo, x, mas in arrays:
        xml += (f'<{donde}><DataArray type="{tipo}" Name="{nombre}"{mas} format="appended" '
                f'offset="{len(cuerpo) - 1}"/></{donde}>')
        cuerpo += _comprime(x)
    return (b'<?xml version="1.0"?>\n' + antes + b'<VTKFile type="PolyData" version="0.1" '
            b'byte_order="LittleEndian" header_type="UInt32" compressor="vtkZLibDataCompressor">'
            b"<PolyData>" + f'<Piece NumberOfPoints="{len(pos)}" NumberOfPolys='
            f'"{len(tri) if caras is None else caras}">{xml}</Piece>'.encode()
            + b'</PolyData><AppendedData encoding="base64">\n   ' + cuerpo
            + b"\n</AppendedData></VTKFile>")


def _malla(n: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    i = np.arange((n - 1) ** 2)
    a = i // (n - 1) * n + i % (n - 1)
    tri = np.r_[np.c_[a, a + 1, a + n], np.c_[a + 1, a + n + 1, a + n]]
    pos = np.random.default_rng(0).normal(size=(n * n, 3))
    return pos, tri, np.arange(len(tri)) % 17


def test_la_malla_sale_como_entro() -> None:
    pos, tri, etiqueta = _malla()
    p, t, e = fi.lee_vtp(_vtp(pos, tri, etiqueta))
    np.testing.assert_array_equal(p, pos)
    np.testing.assert_array_equal(t, tri)
    np.testing.assert_array_equal(e, etiqueta)


@pytest.mark.parametrize("cambio", [
    {"antes": b'<!DOCTYPE x [<!ENTITY a "a">]>'},            # entidades: un XML que se multiplica
    {"fines": 4 * np.arange(1, 243)},                         # cuadriláteros
    {"caras": 5},                                             # dice tener otras
], ids=["entidades", "no son triángulos", "los tamaños mienten"])
def test_un_fichero_que_no_es_una_malla_de_triangulos_no_se_lee(cambio: dict) -> None:
    with pytest.raises(fi.NoEsDeFiar):
        fi.lee_vtp(_vtp(*_malla(), **cambio))


def test_un_indice_fuera_de_la_malla_no_se_lee() -> None:
    pos, tri, etiqueta = _malla()
    tri[7, 1] = len(pos)
    with pytest.raises(fi.NoEsDeFiar):
        fi.lee_vtp(_vtp(pos, tri, etiqueta))


def test_un_bloque_que_se_hincha_no_llena_la_memoria() -> None:
    """Un bloque de pocos bytes que al abrirse mide gigas: se para al pasar de lo que declara."""
    bomba = zlib.compress(b"\0" * 50_000_000)
    cabecera = struct.pack("<4I", 1, 256, 0, len(bomba))
    texto = base64.b64encode(cabecera) + base64.b64encode(bomba)
    with pytest.raises(fi.NoEsDeFiar):
        fi._bloques(texto, "<u1", 10**9)
    grande = struct.pack("<4I", 10**6, 2**31, 0, 1)
    with pytest.raises(fi.NoEsDeFiar):
        fi._bloques(base64.b64encode(grande) + b"AAAA", "<u1", 10**9)


def test_cada_etiqueta_es_el_diente_que_dice_el_conjunto() -> None:
    """Los ejemplos de su README: la 3 es el 16 arriba y el 36 abajo."""
    assert [fi.codigo_de(k, "upper") for k in (0, 1, 3, 8, 9, 16)] == [0, 18, 16, 11, 21, 28]
    assert [fi.codigo_de(k, "lower") for k in (0, 1, 3, 8, 9, 16)] == [0, 38, 36, 31, 41, 48]
    with pytest.raises(fi.NoEsDeFiar):
        fi.codigo_de(17, "upper")


# ── ¿Son de fiar los números? ───────────────────────────────────────────────────

def _arcada(arcada: str = "lower", faltan: tuple[int, ...] = ()
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Una tira de encía en U con sus dientes y su número, sin base ni sitio para los que faltan."""
    codigos = [c for c in ([48 - k for k in range(8)] + [31 + k for k in range(8)]
                           if arcada == "lower" else
                           [18 - k for k in range(8)] + [21 + k for k in range(8)])
               if c % 10 < 8 and c not in faltan]
    anchos = np.array([11.0 if c % 10 > 5 else 6.8 for c in codigos])
    cortes = 7 + np.r_[0.0, np.cumsum(anchos)]
    largo = cortes[-1] + 7
    u, w = np.arange(0, largo, 0.5), np.arange(-6, 6.01, 0.5)
    g = (u - largo / 2) / largo * np.pi * 1.1
    # Desde los dientes, la derecha del paciente se ve a la derecha abajo y a la izquierda arriba.
    linea = np.c_[-24 * np.sin(g), 30 * np.cos(g)]
    normal = np.c_[-np.sin(g), np.cos(g)]
    k = np.clip(np.searchsorted(cortes, u, side="right") - 1, 0, len(codigos) - 1)
    dentro = (u >= 7) & (u < cortes[-1])
    r = np.abs(u - cortes[k] - anchos[k] / 2) / anchos[k] * 2
    alto = np.where(dentro, 8 - 2 * r**4, 0.0)
    muerde = 1.0 if arcada == "lower" else -1.0
    pos = np.concatenate([np.c_[linea[i] + normal[i] * w[:, None],
                                muerde * (alto[i] * np.clip(1.4 - (np.abs(w) / 3.5) ** 4, 0, 1)
                                          - 0.3 * np.abs(w))] for i in range(len(u))])
    # Una boca no tiene planos ni paredes a plomo, que es lo que se toma por la base de un modelo.
    pos += np.random.default_rng(0).normal(scale=0.06, size=pos.shape)
    m = len(w)
    a = (np.arange(len(u) - 1)[:, None] * m + np.arange(m - 1)).ravel()
    tri = np.r_[np.c_[a, a + 1, a + m], np.c_[a + 1, a + m + 1, a + m]]
    cu, cw = tri.min(axis=1) // m, tri.min(axis=1) % m
    cara = np.where(dentro[cu] & (np.abs(w[cw]) < 3.5), np.array(codigos)[k[cu]], 0)
    return pos, tri, cara.astype(np.int16)


def _puntos(pos: np.ndarray, tri: np.ndarray, cara: np.ndarray) -> dict[int, np.ndarray]:
    return {int(c): pos[np.unique(tri[cara == c])][::9][:5] for c in np.unique(cara) if c}


NOMBRE = {"lower": "00_0123456789ab_lower", "upper": "00_0123456789ab_upper"}


@pytest.mark.parametrize("arcada", ["lower", "upper"])
def test_una_arcada_bien_numerada_pasa(arcada: str) -> None:
    pos, tri, cara = _arcada(arcada)
    f = fi.revisa(NOMBRE[arcada], pos, tri, cara, _puntos(pos, tri, cara))
    assert f["excluded"] == [] and len(f["codes"]) == 14 and not f["mirrored"]


def test_en_el_espejo_no_pasa() -> None:
    pos, tri, cara = _arcada()
    motivos = fi.revisa(NOMBRE["lower"], pos * [-1, 1, 1], tri, cara,
                        _puntos(pos * [-1, 1, 1], tri, cara))["excluded"]
    assert motivos == ["la derecha y la izquierda están cambiadas"]


def test_dos_dientes_con_el_numero_cambiado_no_pasan() -> None:
    pos, tri, cara = _arcada()
    otra = np.where(cara == 47, 46, np.where(cara == 46, 47, cara)).astype(np.int16)
    motivos = fi.revisa(NOMBRE["lower"], pos, tri, otra, _puntos(pos, tri, cara))["excluded"]
    assert motivos == ["los números no van en orden a lo largo del arco",
                       "los puntos de un diente caen en otro"]


def test_un_numero_en_dos_sitios_no_pasa_y_una_mota_si() -> None:
    pos, tri, cara = _arcada()
    lejos = np.flatnonzero((cara == 0) & (tri.min(axis=1) // 25 > 245))
    dos = cara.copy()
    dos[lejos] = 36
    assert fi.revisa(NOMBRE["lower"], pos, tri, dos, _puntos(pos, tri, cara))["excluded"][0] == (
        "el 36 está en dos sitios")
    mota = cara.copy()
    mota[lejos[:2]] = 36
    assert fi.revisa(NOMBRE["lower"], pos, tri, mota, _puntos(pos, tri, cara))["excluded"] == []


@pytest.mark.parametrize(("arcada", "falta"), [("lower", 45), ("upper", 24)])
def test_un_molar_con_numero_de_premolar_no_pasa(arcada: str, falta: int) -> None:
    """Sin un premolar y con el hueco cerrado: vale si los molares llevan el 6 y el 7, y no si quien
    numeró siguió contando."""
    q = falta // 10
    pos, tri, cara = _arcada(arcada, faltan=(falta,))
    nombre = NOMBRE[arcada].replace("00_", "01_")
    f = fi.revisa(nombre, pos, tri, cara, _puntos(pos, tri, cara))
    assert f["excluded"] == [] and f["molars_as_premolars"] == []
    contando = cara.copy()
    for antes, despues in ((5, 4), (6, 5), (7, 6)):
        contando[cara == 10 * q + antes] = 10 * q + despues
    f = fi.revisa(nombre, pos, tri, contando, _puntos(pos, tri, contando))
    assert f["excluded"] == ["un molar lleva el número de un premolar"]
    assert f["molars_as_premolars"] == [10 * q + 5]


def test_si_al_quitar_la_base_se_va_un_diente_no_pasa(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    pos, tri, cara = _arcada()
    monkeypatch.setattr(fi.fp, "zocalo", lambda pos, tri: cara == 47)
    f = fi.revisa(NOMBRE["lower"], pos, tri, cara, _puntos(pos, tri, cara))
    assert f["excluded"] == ["al quitar la base se pierden dientes"]


def test_si_los_dientes_no_son_los_que_dice_el_nombre_no_pasa() -> None:
    pos, tri, cara = _arcada()
    sin = np.where(cara == 35, 0, cara).astype(np.int16)
    motivos = fi.revisa(NOMBRE["lower"], pos, tri, sin, _puntos(pos, tri, sin))["excluded"]
    assert motivos == ["los dientes de la malla, los puntos y el nombre no dicen lo mismo"]


# ── El reparto ──────────────────────────────────────────────────────────────────

def _filas() -> dict[str, dict]:
    """700 pacientes: a uno de cada tres le falta el 35; la mitad trae las dos arcadas."""
    filas = {}
    for k in range(700):
        caso = f"{k:012x}"
        for arcada in ("lower", "upper")[: 1 + k % 2]:
            codigos = [10 * q + p for q in ((3, 4) if arcada == "lower" else (1, 2))
                       for p in range(1, 8) if not (k % 3 == 0 and q == 3 and p == 5)]
            filas[f"00_{caso}_{arcada}"] = {"case": caso, "arch": arcada, "codes": codigos,
                                            "excluded": ["mal"] if k % 50 == 7 else []}
    return filas


def test_el_reparto_es_por_paciente_y_a_la_mitad_del_examen_le_falta_algo() -> None:
    filas = _filas()
    partes = fi.reparto(filas)
    todas = [n for p in partes.values() for n in p]
    assert len(todas) == len(set(todas)) == sum(not f["excluded"] for f in filas.values())
    de = {p: {n.split("_")[1] for n in v} for p, v in partes.items()}
    for a in fi.PARTES:
        for b in fi.PARTES:
            assert a == b or not de[a] & de[b]
    for p in ("examen", "reserva-1", "reserva-2"):
        assert fi.ARCADAS_POR_PARTE <= len(partes[p]) <= fi.ARCADAS_POR_PARTE + 1
    con = [sum(fi.les_falta(filas[n]["codes"]) for n in partes[p])
           for p in ("examen", "reserva-1", "reserva-2")]
    assert max(con) - min(con) <= 2
    assert not any(fi.les_falta(filas[n]["codes"]) for n in partes["resto"])
    assert fi.reparto(dict(reversed(filas.items()))) == partes      # no depende del orden
