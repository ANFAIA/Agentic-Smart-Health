"""Qué píxeles de una foto intraoral son diente.

Es la mitad de `tono_foto` que no sabe de números de diente: umbral de Otsu sobre `a*` de
CIELAB. La frontera diente/encía sí está en el color; ver
`docs/research/frontera-encia-desde-foto.md`.

Aquí vivía también la postura de la cámara (`pose_foto`, hasta el 2026-12-31), con la que se
pintaba cada vértice con el píxel que le tocaba. Se quitó porque daba por buenas posturas
equivocadas: ver `docs/research/color-de-las-fotos.md`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def es_radiografia(ruta: Path) -> bool:
    """Si la imagen es en escala de grises. Una periapical no trae color que medir.

    ⚠️ Existe porque las «fotos intraorales» de un caso real no son todas fotos: de nueve,
    **tres eran radiografías** y una era de la arcada contraria.
    """
    from PIL import Image

    im = Image.open(ruta)
    a = np.asarray(im.convert("RGB"))
    return bool(np.allclose(a[..., 0], a[..., 1], atol=6)
                and np.allclose(a[..., 1], a[..., 2], atol=6))


def _lab_a(rgb: np.ndarray) -> np.ndarray:
    """La componente `a*` de CIELAB: el eje verde-rojo, donde vive la frontera."""
    m = rgb.astype(np.float64) / 255.0
    m = np.where(m <= 0.04045, m / 12.92, ((m + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805],
                  [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]])
    xyz = m @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return 500 * (f[..., 0] - f[..., 1])


def _otsu(v: np.ndarray) -> float:
    h, e = np.histogram(v, bins=256)
    p = h / h.sum()
    c = np.cumsum(p)
    m = np.cumsum(p * ((e[:-1] + e[1:]) / 2))
    sb = (m[-1] * c - m) ** 2 / np.maximum(c * (1 - c), 1e-12)
    k = int(np.nanargmax(sb))
    return float((e[k] + e[k + 1]) / 2)


def mascara_diente(ruta: Path, lado: int = 1400) -> tuple[np.ndarray, np.ndarray, float]:
    """`(rgb, mascara, umbral)`. Diente = poco rojo Y claro.

    Solo `a*` deja pasar el metal de los separadores y las sombras oscuras del fondo, así
    que se cruza con un suelo de luminancia.
    """
    from PIL import Image, ImageOps

    # Un móvil guarda la foto como sale y apunta aparte cuánto hay que girarla. Aquí va derecha,
    # que es como la ve quien dice qué diente es el primero.
    im = ImageOps.exif_transpose(Image.open(ruta)).convert("RGB")
    im.thumbnail((lado, lado))
    rgb = np.asarray(im)
    a = _lab_a(rgb)
    u = _otsu(a)
    lum = rgb.astype(np.float64).mean(-1)
    from scipy import ndimage

    m = (a < u) & (lum > np.percentile(lum, 40))
    m = ndimage.binary_opening(m, np.ones((3, 3)))
    m = ndimage.binary_closing(m, np.ones((5, 5)))
    return rgb, m, u


def _arco(m: np.ndarray) -> np.ndarray:
    """La componente del arco, sin separadores.

    Los separadores de carrillo son plástico pálido y pasan el umbral de `a*`; viven en el
    borde del encuadre por construcción, así que se anula un margen antes de etiquetar. No
    vale descartar «lo que toca el borde»: en una lateral los incisivos salen cortados.
    """
    from scipy import ndimage

    borde = max(int(0.035 * min(m.shape)), 1)
    n = m.copy()
    n[:borde] = n[-borde:] = False
    n[:, :borde] = n[:, -borde:] = False
    lab, k = ndimage.label(n)
    if k == 0:
        return n
    tam = ndimage.sum(n, lab, range(1, k + 1))
    return lab == (int(np.argmax(tam)) + 1)
