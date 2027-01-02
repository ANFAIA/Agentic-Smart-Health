"""Las imágenes del artículo. Ver `scripts/figuras_articulo.py`.

Una figura mal dibujada no da error: sale otra figura. Aquí se prueba lo que la haría mentir.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from uos.escena import SplatsKHR, build_glb

RAIZ = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "figuras_articulo", RAIZ / "scripts" / "figuras_articulo.py")
assert _spec and _spec.loader
fa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fa)

BLANCO, ROJO = [1.0, 1.0, 1.0], [1.0, 0.0, 0.0]


def _dos(orden: list[int], tono: np.ndarray | None = None) -> np.ndarray:
    uv = np.array([[20.0, 15.0], [22.0, 15.0]])[orden]
    formas = np.array([[[9.0, 2.0], [2.0, 4.0]], [[4.0, 0.0], [0.0, 4.0]]])[orden]
    return fa.dibuja(uv, formas, np.array([0.8, 0.5])[orden], (30, 40),
                     None if tono is None else tono[orden])


def test_sumar_no_depende_del_orden_y_componer_si() -> None:
    tono = np.array([BLANCO, ROJO])
    assert np.allclose(_dos([0, 1]), _dos([1, 0]))
    assert not np.allclose(_dos([0, 1], tono), _dos([1, 0], tono), atol=0.05)


def test_una_gaussiana_sumada_es_la_de_la_formula() -> None:
    S = np.array([[9.0, 2.0], [2.0, 4.0]])
    imagen = fa.dibuja(np.array([[20.0, 15.0]]), S[None], np.array([0.8]), (30, 40))[..., 0]
    d = np.array([3.0, -2.0])
    assert imagen[15, 20] == pytest.approx(0.8)
    assert imagen[13, 23] == pytest.approx(0.8 * np.exp(-0.5 * d @ np.linalg.inv(S) @ d))
    # Lo que suma en total es su integral, salvo lo que queda más allá de tres sigmas.
    assert imagen.sum() == pytest.approx(0.8 * 2 * np.pi * np.sqrt(np.linalg.det(S)), rel=0.02)


def test_lo_opaco_de_delante_tapa_lo_de_detras() -> None:
    uv, S = np.full((2, 2), 10.0), np.repeat(np.eye(2)[None] * 4, 2, axis=0)
    imagen = fa.dibuja(uv, S, np.array([1.0, 1.0]), (20, 20), np.array([ROJO, BLANCO]))
    assert np.allclose(imagen[10, 10], ROJO)


def test_lee_las_gaussianas_que_escribe_el_contenedor() -> None:
    gs = SplatsKHR(
        posiciones=np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32),
        rotacion=np.array([[0, 0, np.sqrt(0.5), np.sqrt(0.5)], [0, 0, 0, 1]], dtype=np.float32),
        escala=np.array([[0.1, 0.2, 0.3], [0.4, 0.2, 0.1]], dtype=np.float32),
        opacidad=np.array([0.25, 0.75], dtype=np.float32),
        sh0=np.array([[0.05, 0.1, 0.15]] * 2, dtype=np.float32))
    glb = build_glb(np.ones((3, 3)), np.array([[0, 1, 2]]), splats=gs, include_mesh=False)
    gsplat = "KHR_gaussian_splatting:"
    assert np.allclose(fa.accesor(glb, "POSITION"), gs.posiciones)
    assert np.allclose(fa.accesor(glb, f"{gsplat}OPACITY")[:, 0], gs.opacidad)
    assert fa.eje_mayor_mediano_um(glb) == pytest.approx(350)
    # El cuaternión lleva la parte real al final: el primero gira 90° alrededor de z.
    giro = fa.giros(fa.accesor(glb, f"{gsplat}ROTATION"))
    assert np.allclose(giro[0] @ [1, 0, 0], [0, 1, 0], atol=1e-6)
    assert np.allclose(giro[1], np.eye(3))


def test_lee_las_columnas_de_un_ply() -> None:
    cabecera = ("ply\nformat binary_little_endian 1.0\nelement vertex 2\nproperty double x\n"
                "property float density\nproperty short region_id\nend_header\n")
    filas = np.array([(1.5, 0.25, 23), (-2.5, 0.75, 0)],
                     [("x", "<f8"), ("density", "<f4"), ("region_id", "<i2")])
    columnas = fa.columnas_ply(cabecera.encode() + filas.tobytes())
    assert columnas["x"].tolist() == [1.5, -2.5]
    assert columnas["region_id"].tolist() == [23, 0]


def test_se_ve_la_cara_de_mas_arriba() -> None:
    uv = np.array([[0.0, 0], [10, 0], [0, 10]] * 2)
    z = np.array([1.0, 1, 1, 0, 0, 5])          # la segunda sube hacia el tercer vértice
    caras = np.array([[0, 1, 2], [3, 4, 5]])
    for orden in ([0, 1], [1, 0]):
        cara, sitio, altura = fa.lo_mas_cerca(uv, z, caras[orden], (12, 12))
        ve = np.where(cara >= 0, np.array([*orden, -1])[cara], -1).reshape(12, 12)
        assert ve[0, 0] == 0 and ve[8, 0] == 1  # abajo gana la primera y arriba la otra
        assert ve[11, 11] == -1
        assert altura.reshape(12, 12)[8, 0] == pytest.approx(0.85 * 5)
        assert np.allclose(sitio[cara >= 0].sum(axis=1), 1)


def test_las_normales_de_un_plano() -> None:
    V = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    assert np.allclose(fa.normales(V, np.array([[0, 1, 2], [1, 3, 2]])), [0, 0, 1])


def test_un_tercio_de_los_dientes_cae_donde_se_rechaza() -> None:
    # La raya de la figura está en un tercio, y el programa rechaza desde un tercio justo.
    assert fa.en_novenos([0, 1 / 9, 2 / 6, 3 / 9, 5 / 14, 1]) == [1, 1, 0, 3, 0, 0, 0, 0, 1]


def test_no_recorta_una_captura_pequena(tmp_path: Path) -> None:
    for nombre in ("entero", "sin-inferencia"):
        Image.new("RGB", (900, 558)).save(tmp_path / f"{nombre}.png")
    with pytest.raises(SystemExit, match="ppp"):
        fa.paneles("inferencia", tmp_path, tmp_path / "salida")
    for nombre in ("entero", "sin-inferencia"):
        Image.new("RGB", (3000, 1860)).save(tmp_path / f"{nombre}.png")
    fa.paneles("inferencia", tmp_path, tmp_path / "salida")
    ancho, alto = Image.open(tmp_path / "salida" / "inferencia-a-entero.png").size
    assert ancho / alto == pytest.approx(7.5 / 4.69, rel=0.01)


def test_el_articulo_usa_las_imagenes_que_hay() -> None:
    tex = (RAIZ / "docs" / "spec" / "uos-white-paper.tex").read_text(encoding="utf-8")
    hay = {f.name: f.stat().st_size for f in fa.DESTINO.glob("*.png")}
    assert set(re.findall(r"\\includegraphics\[[^]]*\]\{([^}]+)\}", tex)) == set(hay)
    assert max(hay.values()) < 1e6
