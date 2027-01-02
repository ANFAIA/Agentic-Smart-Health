#!/usr/bin/env python
"""figuras_articulo.py — Las imágenes de `docs/spec/uos-white-paper.tex` y las cifras de su ejemplo.

    uv run python scripts/figuras_articulo.py portada --capturas CARPETA
    uv run python scripts/figuras_articulo.py fisicas --uos CASO.uos
    uv run python scripts/figuras_articulo.py inferencia --capturas CARPETA
    uv run python scripts/figuras_articulo.py corte --datos data/processed/registro-simulado
    uv run python scripts/figuras_articulo.py numeros --poseidon CARPETA --medida CARPETA
    uv run python scripts/figuras_articulo.py personas --examen CARPETA --simulados FICHERO
    uv run python scripts/figuras_articulo.py cifras --uos CASO.uos --paciente CARPETA

Las demás figuras son vectoriales y están escritas en el propio `.tex`.

`corte` dibuja, sobre el CBCT de un paciente simulado, dónde deja las coronas el registro de antes y
dónde el de ahora. No registra nada: lee las poses de la medida de `registro-por-bordes.md`. El
escaneo no se elige a ojo: es el 12.º de 24 por el error del registro de antes en las series con
huecos. El CBCT se dibuja entero, aunque los dos registros solo vieron los cortes que quedaban.

`fisicas` dibuja los dientes de delante del caso de ejemplo cuatro veces: la densidad y la
apariencia, cada una sumada a lo largo del rayo y compuesta de delante atrás. Le basta el `.uos`,
sin tarjeta gráfica. La densidad compuesta toma su valor como opacidad y como tono: es lo que haría
un programa que la confundiera con un splat.

`numeros` dibuja una arcada de Poseidon3D con los números que le puso el modelo sin la lista de
dientes y con ella. Lee las predicciones de la medida de `numeracion-con-huecos.md`, comprueba que
dan lo que se publicó e imprime dónde va cada número en la figura.

`personas` no dibuja: escribe los puntos de la figura del registro en personas, de la medida de
`registro-en-personas.md`. Los pacientes simulados salen de `registro_en_personas.py comprueba
simulador`. Del conjunto de personas no se enseña nada más que esas cifras.

`portada` e `inferencia` recortan paneles de capturas de `uos-viewer` con el caso de ejemplo, tema
oscuro e interfaz en inglés. Solo recortan, y se niegan si a alguno no le llegan los puntos para
imprimirse a 300 ppp. Las capturas, todas con `deviceScaleFactor` 2 o más:

- `encia.png` y `hueso.png`: ventana de 1500×930, la cámara de frente girada 30° y subida 6°, sin
  paneles. Coronas y encía en una; en la otra, sin encía y con las raíces y el hueso del CBCT.
- `diente.png`: solo la 23, corona y raíz, sin nada más en la escena. Se recorta alrededor de ella.
- `ficha.png`: el panel de la 23 con «show provenance» abierto en un valor, y nada más en la imagen.
- `entero.png` y `sin-inferencia.png`: ventana de 1500×930 y la cámara de frente girada −50° y
  subida 4°, sin paneles. En la primera, el caso sin la encía y con las raíces y el hueso. En la
  otra, lo que deja `uos.remove_inference`, entero.

`cifras` lee el `.uos` del paciente de ejemplo y lo compara con la verdad del simulador. Lo que sale
está en `docs/research/paciente-de-ejemplo.md`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import zipfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates

RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))

from ingestion_agents import cbct_agent  # noqa: E402
from ingestion_agents.mesh_agent import read_mesh  # noqa: E402
from uos import validate  # noqa: E402

RESUMEN_EN = "Draws the article's images and computes the figures of its example patient."

DESTINO = RAIZ / "docs" / "assets" / "articulo"

PIEZA = {"superior": 26, "inferior": 36}  # el corte pasa por el primer molar
ANCHO_MM, ARRIBA_MM, ABAJO_MM = 24.0, 11.0, 16.0
ANCHO_PX, AUMENTO = 1000, 3
GRISES = (-800.0, 2600.0)
RAYA_MM, HUECO_MM = 1.0, 0.6
ANTES, AHORA = (255, 158, 46), (90, 225, 255)

# Cada panel: de qué captura sale, qué se recorta (fracción de la captura: izquierda, arriba,
# derecha, abajo) y a qué tamaño se imprime, en cm. Sin recorte, lo que no es fondo, con aire.
MEDIA_BOCA = (0.0, 10 / 930, 1280 / 1500, 810 / 930)
PANELES = {
    "portada": {
        "a-encia": ("encia", (205 / 1500, 215 / 930, 1395 / 1500, 705 / 930), (7.4, 3.05)),
        "b-raices-hueso": ("hueso", (205 / 1500, 45 / 930, 1395 / 1500, 785 / 930), (7.4, 4.6)),
        "c-diente-23": ("diente", None, (3.0, 7.75)),
        "d-ficha-23": ("ficha", (0.0, 0.0, 1.0, None), (5.4, 7.75)),
    },
    "inferencia": {
        "a-entero": ("entero", MEDIA_BOCA, (7.5, 4.69)),
        "b-sin-ella": ("sin-inferencia", MEDIA_BOCA, (7.5, 4.69)),
    },
}
PPP, PPP_MAXIMO = 300, 420

# Los dientes de delante del ejemplo: ancho y fondo de lo que se dibuja, y alto de cada capa.
ANCHURA_MM, FONDO_MM, PUNTO_MM = 44.0, 14.0, 0.04
ALTO_MM = {"densidad": 27.0, "apariencia": 18.0}

# De las 18 que arregla la lista, la única en la que, sin ella, hay tantos números como dientes y no
# se salta ninguno: mirándolos, nada parece mal.
ARCADA = "000047_lower"
BIEN, MAL, ENCIA = (0.96, 0.95, 0.90), (0.78, 0.34, 0.02), (0.80, 0.74, 0.73)
PUNTO_ARCADA_MM, MARGEN_MM = 0.055, 1.0

NO_SE_ABRIA = "244"     # sus dos escaneos estaban en un formato que el programa no abría


def escaneo_del_medio(medida: Path) -> tuple[str, str]:
    """`(paciente, arcada)` del 12.º de los 24 escaneos por el error del registro de antes."""
    casos = [json.loads(f.read_text()) for f in medida.glob("apartados-2-*-auto-huecos.json")]
    if len(casos) != 24:
        raise SystemExit(f"esperaba 24 escaneos en {medida} y hay {len(casos)}")
    casos.sort(key=lambda c: c["error"]["median_mm"])
    return casos[11]["patient"].split("/")[1], casos[11]["arch"]


def contornos(V: np.ndarray, caras: np.ndarray, x: float) -> list[np.ndarray]:
    """Donde el plano sagital `x` corta la malla, como líneas seguidas de puntos `(y, z)`."""
    vecinos: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    punto: dict[tuple[int, int], np.ndarray] = {}
    d = V[:, 0] - x
    dentro = (d[caras] < 0).sum(axis=1)
    for cara in caras[(dentro == 1) | (dentro == 2)]:
        corta = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            a, b = sorted((int(cara[i]), int(cara[j])))
            if (d[a] < 0) != (d[b] < 0):
                punto[a, b] = (V[a] + d[a] / (d[a] - d[b]) * (V[b] - V[a]))[1:]
                corta.append((a, b))
        vecinos[corta[0]].append(corta[1])
        vecinos[corta[1]].append(corta[0])
    lineas, vistos = [], set()
    # primero los extremos sueltos, y al final lo que quede, que son anillos
    for inicio in sorted(vecinos, key=lambda k: len(vecinos[k])):
        if inicio in vistos:
            continue
        linea, k = [], inicio
        while k is not None:
            vistos.add(k)
            linea.append(punto[k])
            k = next((n for n in vecinos[k] if n not in vistos), None)
        if len(linea) > 1:
            lineas.append(np.array(linea))
    return lineas


def a_rayas(linea: np.ndarray) -> list[np.ndarray]:
    largo = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(linea, axis=0), axis=1))]
    rayas = []
    for s in np.arange(0.0, largo[-1], RAYA_MM + HUECO_MM):
        t = np.linspace(s, min(s + RAYA_MM, largo[-1]), 12)
        rayas.append(np.column_stack([np.interp(t, largo, linea[:, k]) for k in (0, 1)]))
    return rayas


def corte(datos: Path, destino: Path) -> Path:
    paciente, arcada = escaneo_del_medio(datos / "medida-2")
    carpeta = datos / "apartados-2" / paciente
    serie = cbct_agent._read_series(carpeta / "serie")
    malla = read_mesh(carpeta / f"escaneo-{arcada}.stl")
    V, caras = malla["positions"].astype(float), malla["faces"]
    verdad = np.load(carpeta / "verdad.npz")
    fdi, sitio = verdad[f"{arcada}_fdi"], verdad[f"{arcada}_sitio"]
    coronas = caras[(fdi[caras] > 0).all(axis=1)]
    x, y, z = np.median(sitio[fdi == PIEZA[arcada]], axis=0)

    px = ANCHO_MM / (ANCHO_PX * AUMENTO)
    ys = y + (np.arange(ANCHO_PX * AUMENTO) + 0.5) * px - ANCHO_MM / 2
    zs = z + ARRIBA_MM - (np.arange(round((ARRIBA_MM + ABAJO_MM) / px)) + 0.5) * px
    fila = (ys - serie.origin_xy[1]) / serie.spacing[1]
    columna = (x - serie.origin_xy[0]) / serie.spacing[0]
    indice = np.interp(zs, serie.z, np.arange(len(serie.z)))
    Z, Y = np.meshgrid(indice, fila, indexing="ij")
    gris = map_coordinates(serie.volume, [Z, Y, np.full_like(Z, columna)], order=1, mode="nearest")
    gris = np.clip((gris - GRISES[0]) / (GRISES[1] - GRISES[0]), 0, 1) * 255
    lienzo = Image.fromarray(gris.astype(np.uint8)).convert("RGB")
    pinta = ImageDraw.Draw(lienzo)

    for registro, color in (("auto", ANTES), ("bordes", AHORA)):
        pose = json.loads((datos / "medida-2" / f"apartados-2-{paciente}-{arcada}-{registro}"
                           "-huecos.json").read_text())
        print(f"{registro}: {pose['error']['median_mm']:.3f} mm de mediana en las coronas")
        movida = V @ np.array(pose["rotation"]).T + np.array(pose["translation"])
        lineas = contornos(movida, coronas, x)
        if registro == "auto":
            lineas = [r for linea in lineas for r in a_rayas(linea)]
        puntos = [[((a - ys[0]) / px, (zs[0] - b) / px) for a, b in linea] for linea in lineas]
        for tinta, grosor in (((0, 0, 0), 9), (color, 5)):
            for p in puntos:
                pinta.line(p, fill=tinta, width=grosor * AUMENTO, joint="curve")

    destino.mkdir(parents=True, exist_ok=True)
    salida = destino / "registro-corte.png"
    lienzo.resize((ANCHO_PX, round(lienzo.height / AUMENTO)), Image.Resampling.LANCZOS).save(
        salida, optimize=True)
    print(f"{salida}: paciente {paciente}, arcada {arcada}, {ANCHO_MM:g} mm de ancho")
    return salida


def encuadre(im: Image.Image, caja: tuple | None,
             tamano: tuple[float, float]) -> tuple[int, int, int, int]:
    """Qué trozo de la captura entra en el panel, en puntos."""
    ancho, alto = im.size
    if caja is not None:
        x0, y0, x1, y1 = caja
        izquierda, arriba, derecha = round(x0 * ancho), round(y0 * alto), round(x1 * ancho)
        segun_panel = arriba + (derecha - izquierda) * tamano[1] / tamano[0]
        return izquierda, arriba, derecha, round(y1 * alto if y1 else segun_panel)
    gris = np.asarray(im.convert("L"), dtype=float)
    filas, columnas = np.nonzero(gris > np.median(gris) + 25)
    y0, y1 = np.percentile(filas, [0.1, 99.9])
    x0, x1 = np.percentile(columnas, [0.1, 99.9])
    alto_panel = 1.12 * max(y1 - y0, (x1 - x0) * tamano[1] / tamano[0])
    ancho_panel = alto_panel * tamano[0] / tamano[1]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (round(cx - ancho_panel / 2), round(cy - alto_panel / 2),
            round(cx + ancho_panel / 2), round(cy + alto_panel / 2))


def paneles(figura: str, capturas: Path, destino: Path) -> None:
    destino.mkdir(parents=True, exist_ok=True)
    for nombre, (captura, caja, tamano) in PANELES[figura].items():
        im = Image.open(capturas / f"{captura}.png").convert("RGB")
        x0, y0, x1, y1 = encuadre(im, caja, tamano)
        if min(x0, y0) < 0 or x1 > im.width or y1 > im.height:
            raise SystemExit(f"{captura}.png se queda corta para {nombre}: hace falta de "
                             f"({x0}, {y0}) a ({x1}, {y1}) y mide {im.size}")
        recorte = im.crop((x0, y0, x1, y1))
        ppp = recorte.width / (tamano[0] / 2.54)
        if ppp < PPP:
            raise SystemExit(f"{captura}.png da {ppp:.0f} ppp en {nombre} y hacen falta {PPP}")
        if ppp > PPP_MAXIMO:
            recorte = recorte.resize([round(c * PPP_MAXIMO / ppp) for c in recorte.size],
                                     Image.Resampling.LANCZOS)
        salida = destino / f"{figura}-{nombre}.png"
        recorte.save(salida, optimize=True)
        print(f"{salida}: {recorte.size}, {min(ppp, PPP_MAXIMO):.0f} ppp")


def guarda(imagen: np.ndarray, salida: Path) -> None:
    salida.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(imagen, 0, 1) * 255).astype(np.uint8)).save(salida, optimize=True)
    print(f"{salida}: {imagen.shape[1]} × {imagen.shape[0]}")


def accesor(glb: bytes, nombre: str) -> np.ndarray:
    """Un atributo de las gaussianas de la apariencia, `(gaussianas, componentes)`."""
    largo = struct.unpack("<I", glb[12:16])[0]
    g = json.loads(glb[20:20 + largo])
    acceso = g["accessors"][g["meshes"][0]["primitives"][0]["attributes"][nombre]]
    ancho = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[acceso["type"]]
    inicio = 28 + largo + g["bufferViews"][acceso["bufferView"]]["byteOffset"]
    return np.frombuffer(glb, "<f4", count=ancho * acceso["count"],
                         offset=inicio).reshape(-1, ancho).astype(float)


def columnas_ply(crudo: bytes) -> np.ndarray:
    fin = crudo.index(b"end_header\n") + len(b"end_header\n")
    tipos = {"double": "<f8", "float": "<f4", "short": "<i2"}
    campos = [x.split()[1:] for x in crudo[:fin].decode().splitlines() if x.startswith("property")]
    return np.frombuffer(crudo, [(nombre, tipos[tipo]) for tipo, nombre in campos], offset=fin)


def giros(q: np.ndarray) -> np.ndarray:
    """Cuaterniones `(x, y, z, w)` a matrices."""
    x, y, z, w = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
                    axis=1).reshape(-1, 3, 3)


def dibuja(uv: np.ndarray, S: np.ndarray, valor: np.ndarray, tamano: tuple[int, int],
           tono: np.ndarray | None = None) -> np.ndarray:
    """Las dos reglas. Sin `tono` se suman; con él se componen, de la primera a la última.

    `uv` es el centro en la imagen y `S` la covarianza, todo en puntos. `valor`, lo que vale cada
    gaussiana en su centro: lo que aporta al rayo que pasa por él, o su opacidad.
    """
    alto, ancho = tamano
    inversa, radio = np.linalg.inv(S), 3 * np.sqrt(np.maximum(S[:, 0, 0], S[:, 1, 1]))
    imagen = np.zeros((alto, ancho, 1 if tono is None else 3))
    pasa = np.ones((alto, ancho, 1))
    for i, ((u, v), r) in enumerate(zip(uv, radio, strict=True)):
        x0, x1 = max(0, int(u - r)), min(ancho, int(u + r) + 2)
        y0, y1 = max(0, int(v - r)), min(alto, int(v + r) + 2)
        if x0 >= x1 or y0 >= y1:
            continue
        dx, dy = np.arange(x0, x1) - u, (np.arange(y0, y1) - v)[:, None]
        (a, b), (_, d) = inversa[i]
        g = valor[i] * np.exp(-0.5 * (a * dx * dx + 2 * b * dx * dy + d * dy * dy))[..., None]
        trozo = np.s_[y0:y1, x0:x1]
        if tono is None:
            imagen[trozo] += g
        else:
            imagen[trozo] += pasa[trozo] * g * tono[i]
            pasa[trozo] *= 1 - g
    return imagen


def fisicas(uos: Path, destino: Path) -> None:
    with zipfile.ZipFile(uos) as z:
        registros = {r["id"]: r for r in json.loads(z.read("manifest.json"))["registrations"]}
        camara = next(v["camera"] for v in json.loads(z.read("views.json"))["views"]
                      if v["id"] == "view.frontal")
        campo, glb = columnas_ply(z.read("scene/field.ply")), z.read("derived/appearance.glb")
        fdi = np.frombuffer(z.read("derived/seg_gaussians.appearance.bin"), "<u2")
    ojo, mira, arriba = (np.array(camara[k], float) for k in ("position", "target", "up"))
    dentro = (mira - ojo) / np.linalg.norm(mira - ojo)
    derecha = np.cross(dentro, arriba)
    derecha /= np.linalg.norm(derecha)
    ejes = np.stack([derecha, np.cross(derecha, dentro), dentro])

    T = np.reshape(registros["reg.ct_centered_to_ios"]["transform_4x4_row_major"], (4, 4))
    densidad, gs = campo["density"].astype(float), "KHR_gaussian_splatting:"
    sh1 = [accesor(glb, f"{gs}SH_DEGREE_1_COEF_{k}") for k in range(3)]
    # El color de cada una visto desde la cámara, como lo calcula cualquier lector del glTF.
    color = 0.5 + 0.28209479 * accesor(glb, f"{gs}SH_DEGREE_0_COEF_0") + 0.48860251 * (
        -dentro[1] * sh1[0] + dentro[2] * sh1[1] - dentro[0] * sh1[2])
    capas = {
        # Las del CBCT son redondas: no hace falta girarlas.
        "densidad": (np.column_stack([campo[k] for k in "xyz"]) @ T[:3, :3].T + T[:3, 3],
                     np.eye(3) * campo["scale_0"][:, None, None], densidad,
                     np.repeat(densidad[:, None], 3, axis=1)),
        "apariencia": (accesor(glb, "POSITION"),
                       giros(accesor(glb, f"{gs}ROTATION")) * accesor(glb, f"{gs}SCALE")[:, None],
                       accesor(glb, f"{gs}OPACITY")[:, 0], np.clip(color, 0, None)),
    }
    incisivos = (capas["apariencia"][0] @ ejes.T)[np.isin(fdi, (11, 21))]
    izquierda = incisivos[:, 0].mean() - ANCHURA_MM / 2
    suelo, frente = incisivos[:, 1].min() - 1.0, np.percentile(incisivos[:, 2], 1)

    for letras, (capa, (centros, formas, valor, tono)) in zip(("ab", "cd"), capas.items(),
                                                              strict=True):
        alto, c = ALTO_MM[capa], centros @ ejes.T
        uv = np.column_stack([c[:, 0] - izquierda, suelo + alto - c[:, 1]])
        k = np.flatnonzero(((uv > -1) & (uv < (ANCHURA_MM + 1, alto + 1))).all(axis=1)
                           & (c[:, 2] < frente + FONDO_MM))
        k = k[np.argsort(c[k, 2], kind="stable")]
        M = ejes @ formas[k]
        S = M @ M.transpose(0, 2, 1)
        # Lo que mide, a lo largo del rayo, una gaussiana que vale 1 en su centro.
        grosor = np.sqrt(2 * np.pi * np.linalg.det(S) / np.linalg.det(S[:, :2, :2]))
        # En la imagen la vertical va hacia abajo. Un tercio de punto de más, para las muy finas.
        S = S[:, :2, :2] * [[1, -1], [-1, 1]] / PUNTO_MM**2 + np.eye(2) / 9
        uv, tamano = uv[k] / PUNTO_MM - 0.5, (round(alto / PUNTO_MM), round(ANCHURA_MM / PUNTO_MM))
        suma = dibuja(uv, S, valor[k] * grosor, tamano)[..., 0]
        pintada = dibuja(uv, S, np.clip(valor[k], 0, 1), tamano, tono[k])
        if capa == "densidad":
            pintada = pintada[..., 0] / np.percentile(pintada, 99.9)
        for letra, regla, imagen in (
                (letras[0], "sumada", 1 - np.exp(-1.6 * suma / np.percentile(suma, 99))),
                (letras[1], "compuesta", pintada)):
            guarda(imagen, destino / f"fisicas-{letra}-{capa}-{regla}.png")
        print(f"{capa}: {len(k):,} gaussianas")


def normales(V: np.ndarray, caras: np.ndarray) -> np.ndarray:
    de_cara = np.cross(V[caras[:, 1]] - V[caras[:, 0]], V[caras[:, 2]] - V[caras[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, caras[:, k], de_cara)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def lo_mas_cerca(uv: np.ndarray, z: np.ndarray, caras: np.ndarray, tamano: tuple[int, int]
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Qué cara se ve en cada punto (−1 si ninguna), en qué sitio de ella y a qué altura."""
    alto, ancho = tamano
    a, b, c = (uv[caras[:, k]] for k in range(3))
    ab, ac = b - a, c - a
    det = ab[:, 0] * ac[:, 1] - ac[:, 0] * ab[:, 1]
    desde = np.floor(np.minimum(np.minimum(a, b), c)).astype(int)
    lado = (np.ceil(np.maximum(np.maximum(a, b), c)).astype(int) - desde).max(axis=1) + 1
    altura, cara = np.full(alto * ancho, -np.inf), np.full(alto * ancho, -1)
    sitio = np.zeros((alto * ancho, 3))
    for n in np.unique(lado):
        filas, columnas = np.divmod(np.arange(n * n), n)
        suyas = np.flatnonzero((lado == n) & (np.abs(det) > 1e-9))
        for t in np.array_split(suyas, 1 + len(suyas) * n * n // 2_000_000):
            x, y = desde[t, 0, None] + columnas, desde[t, 1, None] + filas
            dx, dy = x + 0.5 - a[t, 0, None], y + 0.5 - a[t, 1, None]
            p = (dx * ac[t, 1, None] - dy * ac[t, 0, None]) / det[t, None]
            q = (dy * ab[t, 0, None] - dx * ab[t, 1, None]) / det[t, None]
            cae = ((p >= 0) & (q >= 0) & (p + q <= 1)
                   & (x >= 0) & (x < ancho) & (y >= 0) & (y < alto))
            cual, donde = np.nonzero(cae)[0], (y * ancho + x)[cae]
            peso = np.column_stack([1 - p[cae] - q[cae], p[cae], q[cae]])
            h = (peso * z[caras[t[cual]]]).sum(axis=1)
            # De abajo arriba: en cada punto queda escrita la última, que es la más alta.
            orden = np.argsort(h, kind="stable")
            orden = orden[h[orden] > altura[donde[orden]]]
            donde, peso, cual = donde[orden], peso[orden], cual[orden]
            altura[donde], cara[donde], sitio[donde] = h[orden], t[cual], peso
    return cara, sitio, altura


def numeros(poseidon: Path, medida: Path, destino: Path) -> None:
    sys.path.insert(0, str(RAIZ / "scripts"))
    import benchmark_huecos as bh
    from analysis_agents.orientacion import marco_de_frente

    publicado, = medida.glob("medida-*.json")
    fila = next(f for f in json.loads(publicado.read_text())["per_arch"] if f["case"] == ARCADA)
    m, arcada = bh.fp.carga(poseidon / f"{ARCADA}.npz"), ARCADA.split("_")[1]
    V, caras, experto = m["pos"].astype(float), m["tri"].astype(int), m["labels"].astype(int)
    presentes = {int(c) for c in np.unique(experto) if c > 0}
    limpia = bh._carga("benchmark_margen").limpieza_actual
    with np.load(medida / "medida" / publicado.stem.split("-")[1] / f"{ARCADA}.npz") as z:
        sin_lista, _ = bh.quita_terceros_molares_pequenos(V, caras, z["libre"].astype(int))
    sin_lista = limpia(V, sin_lista)
    con_lista = limpia(V, bh.coloca(V, caras, sin_lista, bh.lista_de(presentes, arcada),
                                    arcada).etiquetas)
    area = bh.area_por_vertice(V, caras)

    centro, ejes, _, _ = marco_de_frente(V, caras)
    P = (V - centro) @ ejes.T
    N = normales(P, caras)
    N *= np.sign(np.median(N[experto > 0, 2]))
    izquierda, suelo = P[:, :2].min(axis=0) - MARGEN_MM
    derecha, techo = P[:, :2].max(axis=0) + MARGEN_MM
    mm = PUNTO_ARCADA_MM / 2                # el doble de puntos, y luego se reduce
    tamano = 2 * round((techo - suelo) / mm / 2), 2 * round((derecha - izquierda) / mm / 2)
    cara, sitio, altura = lo_mas_cerca(
        np.column_stack([P[:, 0] - izquierda, techo - P[:, 1]]) / mm, P[:, 2], caras, tamano)
    hay = cara >= 0
    suyos = caras[cara[hay]]
    n = (sitio[hay][..., None] * N[suyos]).sum(axis=1)
    foco = np.array([-0.35, 0.45, 0.82]) / np.linalg.norm([-0.35, 0.45, 0.82])
    luz = 0.30 + 0.70 * np.clip(n @ foco / np.linalg.norm(n, axis=1), 0, 1)
    relieve = np.where(hay, altura, altura[hay].min()).reshape(tamano)
    hondo = 1 + 0.16 * (relieve - gaussian_filter(relieve, 0.64 / mm)).ravel()[hay]
    luz *= np.clip(hondo, 0.55, 1.12)

    for letra, cual, clave, etiquetas in (("a", "sin-lista", "libre", sin_lista),
                                          ("b", "con-lista", "lista", con_lista)):
        bien = bh.bien_numeradas(etiquetas, experto, area)
        if sorted(bien) != sorted(d for c in fila["quadrants"] for d in c["correct"][clave]):
            raise SystemExit(f"⚠ {ARCADA}, {cual}: no sale lo que se publicó.")
        color = np.tile(ENCIA, (len(V), 1))
        print(f"{cual}: {len(bien)} de {len(presentes)} · x/y/número, y el suyo si es otro")
        for diente in sorted(presentes):
            suyo = experto == diente
            color[suyo] = BIEN if diente in bien else MAL
            puesto = int(np.bincount(etiquetas[suyo], weights=area[suyo]).argmax())
            x, y = (np.average(P[suyo, :2], axis=0, weights=area[suyo] * np.maximum(N[suyo, 2], 0))
                    - (izquierda, suelo)) / (derecha - izquierda, techo - suelo)
            print(f"  {x:.3f}/{y:.3f}/{puesto}" + ("" if puesto == diente else f"/{diente}"))
        imagen = np.ones((tamano[0] * tamano[1], 3))
        imagen[hay] = (sitio[hay][..., None] * color[suyos]).sum(axis=1) * luz[:, None]
        imagen = imagen.reshape(tamano[0] // 2, 2, tamano[1] // 2, 2, 3).mean(axis=(1, 3))
        guarda(imagen, destino / f"numeros-{letra}-{cual}.png")


def en_novenos(partes: list[float]) -> list[int]:
    """Cuántos hay en cada noveno. El que cae justo en un límite va al de arriba, menos el 1."""
    donde = np.minimum((np.array(partes) * 9 + 1e-9).astype(int), 8)
    return np.bincount(donde, minlength=9).tolist()


def personas(examen: Path, simulados: Path) -> None:
    sys.path.insert(0, str(RAIZ / "scripts"))
    import registro_en_personas as rp

    filas = rp.sin_abrir([json.loads(p.read_text()) for p in sorted(examen.glob(rp.PERSONA_JSON))],
                         [NO_SE_ABRIA])
    mordian = [x for x in filas if rp.se_juzga(x)]
    alturas = {3: [x["D"] for x in json.loads(simulados.read_text())],
               2: [x["D_own"] for x in mordian], 1: [x["D_own_uncorrected"] for x in mordian]}
    for cual, sube in (("median_mm", 0.17), ("max_mm", -0.17)):
        print(f"(a) {cual}:", " ".join(f"({v:.3g},{y + sube:.2f})" for y, d in alturas.items()
                                       for v in sorted(x[cual] for x in d)))
    huecos = json.loads((examen / "huecos.json").read_text())
    lados = [v for k, x in huecos.items() if k != NO_SE_ABRIA and "why" not in x
             for v in x.values()]
    print("(b)", " ".join(f"({a:.2f},{b:.2f})" for a, b in lados))
    for de_quien in ("own", "other_scan"):
        sueltos = [list(x[de_quien][a]["report"]["tooth_shift_mm"].values())
                   for x in filas for a in rp.ARCADAS if "report" in x[de_quien][a]]
        print(f"(c) {de_quien}:", en_novenos(
            [sum(v is None or v > 1 for v in d) / len(d) for d in sueltos]))
    print(f"{len(mordian)} personas, {len(lados)} lados")


def eje_mayor_mediano_um(glb: bytes) -> float:
    """La mediana, entre las gaussianas de la apariencia, de su eje más largo (una sigma)."""
    return float(np.median(accesor(glb, "KHR_gaussian_splatting:SCALE").max(axis=1))) * 1000


def cifras(uos: Path, paciente: Path) -> dict:
    with zipfile.ZipFile(uos) as z:
        m = json.loads(z.read("manifest.json"))
        vistas = json.loads(z.read("views.json"))
        cadena = json.loads(z.read("provenance/chain.json"))
        ficha = json.loads(z.read("clinical/record.json"))
        pesos: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for n in z.namelist():
            dato = z.read(n)
            tipo = Path(n).suffix.lstrip(".")
            pesos[tipo][0] += len(dato)
            pesos[tipo][1] += len(zlib.compress(dato, 6))
        huella_um = eje_mayor_mediano_um(z.read("derived/appearance.glb"))
        capas_gs = {a["uri"]: a["regulatory"]["layer"] for a in m["assets"]
                    if a["kind"] == "mesh_gs_scene"}
        descritas = {n: json.loads(z.read(n)) for n in z.namelist()
                     if n.endswith((".gs.json", "appearance.meta.json")) and "seg_" not in n}
        entradas = len(z.namelist())

    r = next(r for r in m["registrations"] if r["source_frame"] == "frame.ct_001")
    al_cbct = np.linalg.inv(np.array(r["transform_4x4_row_major"], float).reshape(4, 4))
    V = read_mesh(paciente / "escaneo-superior.stl")["positions"].astype(float)
    verdad = np.load(paciente / "verdad.npz")
    corona = verdad["superior_fdi"] > 0
    error = np.linalg.norm(
        V @ al_cbct[:3, :3].T + al_cbct[:3, 3] - verdad["superior_sitio"], axis=1)[corona]

    informe = validate(uos)
    return {
        "sha256": hashlib.sha256(uos.read_bytes()).hexdigest(),
        "formato": m["uos_version"], "escritor": m["generator"]["version"],
        "entradas": entradas, "assets": len(m["assets"]),
        "originales referenciados": sum(a["uri"].startswith("sha256:") for a in m["assets"]),
        "extensiones": m["extensions_used"], "obligatorias": m["extensions_required"],
        "vistas": len(vistas.get("views", vistas)), "versiones": len(cadena["links"]),
        "MB guardados y comprimidos": {
            k: [round(a / 1e6, 1), round(b / 1e6, 1)] for k, (a, b) in sorted(pesos.items())},
        "MB en total": [round(sum(v[i] for v in pesos.values()) / 1e6, 1) for i in (0, 1)],
        "capas": {n: {"gaussianas": d["n_primitives"], "medida": d["measured"]}
                  for n, d in descritas.items()},
        "capa regulatoria": capas_gs,
        "apariencia, eje mayor mediano (um)": round(huella_um, 1),
        "ficha": {"entradas": dict(Counter(e["status"] for e in ficha["entries"])),
                  "avisos": dict(Counter(a["action"] for a in ficha["notices"]))},
        "registro": {"metodo": r["method"], "rms_mm": round(r["rms_error_mm"], 3),
                     "error mediano en la corona (mm)": round(float(np.median(error)), 3),
                     "p95": round(float(np.percentile(error, 95)), 3),
                     "peor punto": round(float(error.max()), 3)},
        "validador": {"valido": informe.valid, "niveles": [str(n) for n in informe.levels],
                      "errores": len(informe.errors), "distribuible": informe.distributable,
                      "avisos": dict(Counter(a.code for a in informe.warnings))},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=RESUMEN_EN)
    p.add_argument("--destino", type=Path, default=DESTINO)
    sub = p.add_subparsers(dest="figura", required=True)
    sub.add_parser("corte").add_argument("--datos", type=Path, required=True)
    for figura in PANELES:
        sub.add_parser(figura).add_argument("--capturas", type=Path, required=True)
    sub.add_parser("fisicas").add_argument("--uos", type=Path, required=True)
    arcada = sub.add_parser("numeros")
    arcada.add_argument("--poseidon", type=Path, required=True, help="la carpeta `abiertas`")
    arcada.add_argument("--medida", type=Path, required=True, help="`benchmark-huecos`")
    gente = sub.add_parser("personas")
    gente.add_argument("--examen", type=Path, required=True)
    gente.add_argument("--simulados", type=Path, required=True)
    ejemplo = sub.add_parser("cifras")
    ejemplo.add_argument("--uos", type=Path, required=True)
    ejemplo.add_argument("--paciente", type=Path, required=True)
    args = p.parse_args()
    if args.figura == "corte":
        corte(args.datos, args.destino)
    elif args.figura in PANELES:
        paneles(args.figura, args.capturas, args.destino)
    elif args.figura == "fisicas":
        fisicas(args.uos, args.destino)
    elif args.figura == "numeros":
        numeros(args.poseidon, args.medida, args.destino)
    elif args.figura == "personas":
        personas(args.examen, args.simulados)
    else:
        print(json.dumps(cifras(args.uos, args.paciente), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
