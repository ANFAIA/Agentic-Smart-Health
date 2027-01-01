"""Los escaneos en PLY: de texto y binarios, y los que vienen mal."""

from __future__ import annotations

import tracemalloc
from pathlib import Path

import numpy as np
import pytest
from core_schemas import ModalityStatus
from ingestion_agents import ArtifactStore, MeshAgent
from ingestion_agents.mesh_agent import parse_ply, parse_stl

# Una caja sin tapa: cinco caras de cuatro lados, y ocho vértices que se comparten.
V = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)]) * 9.7 + 0.1
CAJA = [(0, 2, 3, 1), (0, 1, 5, 4), (1, 3, 7, 5), (3, 2, 6, 7), (2, 0, 4, 6)]
COLOR = np.arange(24).reshape(8, 3) * 11
TRIANGULOS = [t for a, b, c, d in CAJA for t in ((a, b, c), (a, c, d))]
ORDEN = {"binary_little_endian": "<", "binary_big_endian": ">"}
FORMATOS = ["ascii", *ORDEN]


def escribe(ruta: Path, formato: str, vertices: np.ndarray = V, caras=tuple(CAJA), color=None,
            tipo: str = "double", salto: bytes = b"\n") -> Path:
    """Un PLY con los vértices, su color si se da, y las caras."""
    cabecera = ["ply", f"format {formato} 1.0", "comment escrito en una prueba",
                f"element vertex {len(vertices)}", *(f"property {tipo} {c}" for c in "xyz"),
                *(f"property uchar {c}" for c in ("red", "green", "blue") if color is not None),
                f"element face {len(caras)}", "property list uchar int vertex_indices",
                "end_header", ""]
    if formato == "ascii":
        filas = [" ".join(map(repr, map(float, v)))
                 + ("" if color is None else " " + " ".join(map(str, color[k])))
                 for k, v in enumerate(vertices)]
        filas += [" ".join(map(str, (len(c), *c))) for c in caras]
        datos = b"".join(f.encode() + salto for f in filas)
    else:
        o = ORDEN[formato]
        t = np.zeros(len(vertices), [("v", o + {"double": "f8", "float": "f4"}[tipo], 3),
                                     *([] if color is None else [("c", "u1", 3)])])
        t["v"] = vertices
        if color is not None:
            t["c"] = color
        datos = t.tobytes() + b"".join(
            bytes([len(c)]) + np.array(c, dtype=o + "i4").tobytes() for c in caras)
    ruta.write_bytes(salto.join(c.encode() for c in cabecera) + datos)
    return ruta


def esquinas(malla: dict[str, np.ndarray]) -> np.ndarray:
    """Dónde está cada esquina de cada triángulo: lo que no depende de cómo se numeren."""
    return malla["positions"][malla["faces"]]


# --- lo que se lee --------------------------------------------------------- #
@pytest.mark.parametrize("salto", [b"\n", b"\r\n", b"\r"])
@pytest.mark.parametrize("formato", FORMATOS)
def test_las_posiciones_salen_exactas_y_las_caras_en_triangulos(
        tmp_path: Path, formato: str, salto: bytes) -> None:
    malla = parse_ply(escribe(tmp_path / "a.ply", formato, color=COLOR, salto=salto))
    np.testing.assert_array_equal(esquinas(malla), V[np.array(TRIANGULOS)])
    assert malla["positions"].dtype == np.float64 and len(malla["positions"]) == len(V)
    donde = [int(np.flatnonzero((V == p).all(axis=1))[0]) for p in malla["positions"]]
    np.testing.assert_array_equal(np.rint(malla["colors"] * 255), COLOR[donde])


@pytest.mark.parametrize("formato", FORMATOS)
def test_caras_de_distinto_numero_de_lados(tmp_path: Path, formato: str) -> None:
    caras = [(0, 1, 2), (0, 2, 3, 1), (4, 5, 7, 6, 2), (1, 5, 7)]
    malla = parse_ply(escribe(tmp_path / "a.ply", formato, caras=caras))
    np.testing.assert_array_equal(esquinas(malla), V[np.array(
        [(0, 1, 2), (0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (4, 6, 2), (1, 5, 7)])])


def test_lo_que_no_hace_falta_se_salta(tmp_path: Path) -> None:
    """Otras propiedades y otros elementos, delante y detrás, también con listas."""
    ruta = tmp_path / "a.ply"
    ruta.write_text("\n".join([
        "ply", "format ascii 1.0", "obj_info de otro programa", "element material 2",
        "property list uchar float luz", "property int n", "element vertex 4", "property float nx",
        "property float x", "property float y", "property float z", "property uchar alpha",
        "element face 2", "property uchar flags", "property list uchar float texcoord",
        "property list uchar uint vertex_index", "element edge 1", "property int vertex1",
        "property int vertex2", "end_header",
        "2 .1 .2 7", "0 8", "9 0 0 0 255", "9 1 0 0 255", "9 0 1 0 255", "9 0 0 1 255",
        "0 6 0 0 1 0 0 1 3 0 1 2", "0 2 5 5 3 0 2 3", "0 1", ""]))
    malla = parse_ply(ruta)
    np.testing.assert_array_equal(esquinas(malla)[1], [[0, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert len(malla["positions"]) == 4 and "colors" not in malla


@pytest.mark.parametrize("formato", list(ORDEN))
def test_el_mismo_escaneo_da_la_misma_malla_en_stl_y_en_ply(tmp_path: Path, formato: str) -> None:
    """Las etiquetas FDI van por vértice: si cada formato los ordenara a su manera, las que se
    hicieron con uno pintarían dientes donde no son en el otro, y el número de vértices cuadra."""
    exactos = V.astype(np.float32)
    t = np.zeros(len(TRIANGULOS), [("n", "<3f4"), ("v", "<3,3f4"), ("a", "<u2")])
    t["v"] = exactos[np.array(TRIANGULOS)]
    (stl := tmp_path / "a.stl").write_bytes(
        bytes(80) + np.uint32(len(t)).tobytes() + t.tobytes())
    en_stl = parse_stl(stl)
    barajados = np.random.default_rng(0).permutation(len(V))
    sitio = np.argsort(barajados)
    en_ply = [parse_ply(escribe(tmp_path / "b.ply", formato, exactos[barajados],
                                [tuple(sitio[list(c)]) for c in CAJA], tipo="float")),
              # Y si repite los vértices en cada cara, como un STL.
              parse_ply(escribe(tmp_path / "c.ply", formato,
                                exactos[np.array(TRIANGULOS)].reshape(-1, 3),
                                np.arange(3 * len(t)).reshape(-1, 3), tipo="float"))]
    for malla in en_ply:
        np.testing.assert_array_equal(malla["positions"], en_stl["positions"])
        np.testing.assert_array_equal(malla["faces"], en_stl["faces"])


# --- el agente ------------------------------------------------------------- #
def test_el_color_llega_exacto(tmp_path: Path, store: ArtifactStore) -> None:
    """Los 256 valores que puede tener un canal."""
    vertices = np.stack([np.arange(256.0), np.zeros(256), np.zeros(256)], axis=1)
    color = np.stack([np.arange(256)] * 3, axis=1)
    salida = MeshAgent(store).ingest(
        escribe(tmp_path / "a.ply", "binary_little_endian", vertices, [(0, 1, 2)], color))
    assert salida.provenance is not None and salida.provenance.confidence == 1.0
    np.testing.assert_array_equal(store.load(salida.artifact_ref or "")["colors_rgb8"], color)


@pytest.mark.parametrize("rgb", [(128, 128, 128), (200, 200, 200), (227, 218, 201)])
def test_un_color_igual_en_todos_los_vertices_no_es_color(
        tmp_path: Path, store: ArtifactStore, rgb: tuple[int, int, int]) -> None:
    salida = MeshAgent(store).ingest(
        escribe(tmp_path / "a.ply", "ascii", color=np.tile(rgb, (8, 1))))
    assert "colors_rgb8" not in store.load(salida.artifact_ref or "")
    assert salida.provenance is not None and salida.provenance.confidence == 0.6


def test_los_colores_con_decimales_van_de_0_a_1_o_de_0_a_255(tmp_path: Path) -> None:
    for tope in (1.0, 255.0):
        filas = [f"{x} 0 {x * x} {x / 4 * tope} 0 {tope}" for x in range(4)]
        (ruta := tmp_path / "a.ply").write_text("\n".join([
            "ply", "format ascii 1.0", "element vertex 4",
            *(f"property float {c}" for c in ("x", "y", "z", "red", "green", "blue")),
            "element face 1", "property list uchar int vertex_indices", "end_header",
            *filas, "3 0 1 2", ""]))
        np.testing.assert_allclose(parse_ply(ruta)["colors"][:, 0], [0, 0.25, 0.5, 0.75])


# --- lo que viene mal ------------------------------------------------------ #
def _con(cabecera: str, datos: bytes = b"") -> bytes:
    return cabecera.replace("\n    ", "\n").encode() + datos


VERTICES = """ply
    format binary_little_endian 1.0
    element vertex {n}
    property float x
    property float y
    property float z
    """
CARAS = """element face {n}
    property list {cuenta} int vertex_indices
    end_header
    """
TRES = np.eye(3, dtype="<f4").tobytes()
UNA = b"\x03" + np.arange(3, dtype="<i4").tobytes()

MALOS = {
    "vértices imposibles": (_con((VERTICES + CARAS).format(n=4_000_000_000, cuenta="uchar"), TRES),
                            "no caben"),
    "caras imposibles": (_con(VERTICES.format(n=3) + CARAS.format(n=4_000_000_000, cuenta="uchar"),
                              TRES + UNA), "no caben"),
    "una cara de cuatro mil millones de lados": (
        _con(VERTICES.format(n=3) + CARAS.format(n=1, cuenta="uint"),
             TRES + b"\xff" * 4 + bytes(12)), "número imposible"),
    "una cara con un número negativo de lados": (
        _con(VERTICES.format(n=3) + CARAS.format(n=1, cuenta="char"), TRES + b"\xff" + bytes(12)),
        "número imposible"),
    "un elemento desconocido e imposible": (
        _con(VERTICES.format(n=3) + "element nada 900000000000000000\n    "
             "property list uchar uchar x\n    " + CARAS.format(n=1, cuenta="uchar"),
             TRES + UNA), "no caben"),
    "cortado en los vértices": (
        _con(VERTICES.format(n=3) + CARAS.format(n=1, cuenta="uchar"), TRES[:-1]), "no caben"),
    "cortado en las caras": (
        _con(VERTICES.format(n=3) + CARAS.format(n=1, cuenta="uchar"), TRES + UNA[:-1]),
        "no caben"),
    "cortado en la cabecera": (VERTICES.format(n=3).encode(), "no acaba"),
    "le sobran datos": (
        _con(VERTICES.format(n=3) + CARAS.format(n=1, cuenta="uchar"), TRES + UNA + UNA),
        "sobran datos"),
    "un vértice que no existe": (
        _con(VERTICES.format(n=3) + CARAS.format(n=1, cuenta="uchar"),
             TRES + b"\x03" + np.array([0, 1, 3], "<i4").tobytes()), "no existen"),
    "un vértice negativo": (
        _con(VERTICES.format(n=3) + CARAS.format(n=1, cuenta="uchar"),
             TRES + b"\x03" + np.array([0, 1, -1], "<i4").tobytes()), "no existen"),
    "una cara de dos lados": (
        _con(VERTICES.format(n=3) + CARAS.format(n=1, cuenta="uchar"),
             TRES + b"\x02" + np.arange(2, dtype="<i4").tobytes()), "menos de 3"),
    "una coordenada que no es un número": (
        _con(VERTICES.format(n=3) + CARAS.format(n=1, cuenta="uchar"),
             np.array([np.nan, *range(8)], "<f4").tobytes() + UNA), "no finitas"),
    "una nube de puntos": (_con(VERTICES.format(n=3) + "end_header\n", TRES), "nube de puntos"),
    "caras, pero ninguna": (
        _con(VERTICES.format(n=3) + CARAS.format(n=0, cuenta="uchar"), TRES), "nube de puntos"),
    "sin vértices": (_con(VERTICES.format(n=0) + CARAS.format(n=1, cuenta="uchar"), UNA),
                     "no trae vértices"),
    "sin la z": (b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\n"
                 b"end_header\n0 0\n", "no trae vértices"),
    "letras entre los números": (
        b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\n"
        b"property float z\nend_header\n0 0 hola\n", "no es un número"),
    "faltan números": (
        b"ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\n"
        b"property float z\nend_header\n0 0 1\n0 2\n", "no caben"),
    "un vértice con decimales": (
        b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\n"
        b"property float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n"
        b"0 0 1\n3 0 0 0.5\n", "no es entero"),
    "un tipo inventado": (b"ply\nformat ascii 1.0\nelement vertex 1\nproperty quad x\nend_header\n",
                          "línea 4"),
    "otra versión": (b"ply\nformat ascii 2.0\nend_header\n", "línea 2"),
    "sin formato": (b"ply\nelement vertex 1\nproperty float x\nend_header\n0\n",
                    "texto o binario"),
    "no es un PLY": (b"solid escaneo\n", "no es un PLY"),
    "vacío": (b"", "no es un PLY"),
}


@pytest.mark.parametrize("caso", MALOS)
def test_lo_que_no_cuadra_falla_con_su_motivo_y_sin_pedir_memoria(
        tmp_path: Path, store: ArtifactStore, caso: str) -> None:
    datos, motivo = MALOS[caso]
    (ruta := tmp_path / "escaneo de Pérez.ply").write_bytes(datos)
    tracemalloc.start()
    try:
        salida = MeshAgent(store).ingest(ruta)
        pico = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert salida.status is ModalityStatus.FAILED and salida.artifact_ref is None
    assert motivo in (salida.detail or "") and "Pérez" not in (salida.detail or "")
    assert pico < 5_000_000


@pytest.mark.filterwarnings("ignore:overflow")  # un vértice puede quedar a 1e300 mm
@pytest.mark.parametrize("formato", FORMATOS)
def test_un_fichero_estropeado_nunca_rompe_el_programa(
        tmp_path: Path, store: ArtifactStore, formato: str) -> None:
    """Con bytes cambiados o cortado por cualquier sitio, se lee o se dice por qué no."""
    bueno = escribe(tmp_path / "a.ply", formato, color=COLOR).read_bytes()
    azar = np.random.default_rng(0)
    for _ in range(400):
        malo = bytearray(bueno[:azar.integers(len(bueno))] if azar.random() < 0.3 else bueno)
        for k in azar.integers(len(malo), size=azar.integers(1, 4)) if malo else ():
            malo[k] = azar.integers(256)
        (ruta := tmp_path / "b.ply").write_bytes(malo)
        salida = MeshAgent(store).ingest(ruta)
        assert salida.ok or (salida.detail or "").startswith("ValueError: "), salida.detail
