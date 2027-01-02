"""Casar las marcas de IOP-Compass con las fotos locales, sin los datos."""

from __future__ import annotations

import io
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageOps

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))

import fotos_iop as iop  # noqa: E402

PUNTOS = np.array([[3.0, 2.0], [30.0, 7.0], [11.0, 19.0]])


@pytest.mark.parametrize("giro", range(8))
def test_quitar_la_postura_deshace_ponerla(giro: int) -> None:
    puesto, ancho, alto = iop._pon(PUNTOS, giro, 40, 20)
    assert (ancho, alto) == ((20, 40) if giro % 2 else (40, 20))
    assert np.allclose(iop._quita(puesto, giro, 40, 20), PUNTOS)


@pytest.mark.parametrize("giro", range(8))
def test_la_postura_es_la_que_tiene_la_imagen_girada(giro: int) -> None:
    im = np.zeros((20, 40))
    im[6, 31] = 1
    girada = np.rot90(im[:, ::-1] if giro >= 4 else im, giro % 4)
    (y, x), = np.argwhere(girada)
    puesto, _, _ = iop._pon(np.array([[31.5, 6.5]]), giro, 40, 20)
    assert np.allclose(puesto[0], [x + 0.5, y + 0.5])


@pytest.mark.parametrize("orientacion", range(1, 9))
def test_endereza_como_cualquier_programa(orientacion: int) -> None:
    im = Image.new("L", (40, 20))
    im.putpixel((31, 6), 255)
    exif = Image.Exif()
    exif[274] = orientacion
    im.info["exif"] = exif.tobytes()
    im.getexif()[274] = orientacion
    (y, x), = np.argwhere(np.asarray(ImageOps.exif_transpose(im)))
    derecho = iop._endereza(np.array([[31.5, 6.5]]), orientacion, 40, 20)
    assert np.allclose(derecho[0], [x + 0.5, y + 0.5])


def test_la_huella_es_la_de_la_foto_sin_sus_metadatos() -> None:
    limpia = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (16, 16, 3), np.uint8)).save(
        limpia, "JPEG")
    datos = limpia.getvalue()
    exif = b"Exif\x00\x00" + b"una camara"
    con = datos[:2] + b"\xff\xe1" + (len(exif) + 2).to_bytes(2, "big") + exif + datos[2:]
    assert con != datos and zlib.crc32(datos) in iop.huellas_sin_metadatos(con)


def test_la_nota_es_alta_donde_las_marcas_caen_en_los_dientes() -> None:
    rgb = np.full((100, 200, 3), (150, 60, 65), np.uint8)
    rgb[30:70, 20:60] = (225, 215, 190)
    mapa = iop._claro_y_poco_rojo(rgb)
    bien = np.array([[20.0, 30], [60, 30], [60, 70], [20, 70]])
    mal = bien + [100, 0]
    notas = [iop._nota_de_postura(mapa, [c], 200) for c in (bien, mal)]
    assert notas[0] > iop.NOTA_MINIMA and notas[0] - notas[1] > iop.VENTAJA_MINIMA


@pytest.mark.skipif(not iop.IOP.is_dir(), reason="sin IOP-Compass en local")
def test_nadie_esta_en_dos_partes() -> None:
    partes = iop.reparto()
    todos = [c for p in iop.PARTES for c in partes[p]]
    assert len(todos) == len(set(todos)) == len(iop.pacientes())
    assert (len(partes["examen"]), len(partes["reserva"])) == (iop.N_EXAMEN, iop.N_RESERVA)
    # Quien está dos veces no puede caer en el examen ni en la reserva.
    assert not iop._repetidos() & {*partes["examen"], *partes["reserva"]}
