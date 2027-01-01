#!/usr/bin/env python
"""figuras_articulo.py — Las imágenes de `docs/spec/uos-white-paper.tex` y las cifras de su ejemplo.

    uv run python scripts/figuras_articulo.py corte --datos data/processed/registro-simulado
    uv run python scripts/figuras_articulo.py capas --capturas CARPETA
    uv run python scripts/figuras_articulo.py cifras --uos CASO.uos --paciente CARPETA

`corte` dibuja, sobre el CBCT de un paciente simulado, dónde deja las coronas el registro de antes y
dónde el de ahora. No registra nada: lee las poses de la medida de `registro-por-bordes.md`. El
escaneo no se elige a ojo: es el 12.º de 24 por el error del registro de antes en las series con
huecos. El CBCT se dibuja entero, aunque los dos registros solo vieron los cortes que quedaban.

`capas` junta cuatro capturas de `uos-viewer` (commit 4c05f76) con el caso de ejemplo: tema oscuro,
1500×930, y la cámara de frente girada 30° y subida 6°. Son `encia` (coronas y encía), `pieza` (sin
encía y con el 11 elegido), `raices` (más los dientes del CBCT) y `hueso` (más el resto de su tejido
duro). Solo recorta: la escala y el sitio son los mismos en las cuatro.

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
from scipy.ndimage import map_coordinates

RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))

from ingestion_agents import cbct_agent  # noqa: E402
from ingestion_agents.mesh_agent import read_mesh  # noqa: E402
from uos import validate  # noqa: E402

RESUMEN_EN = "Draws the article's two images and computes the figures of its example patient."

DESTINO = RAIZ / "docs" / "assets" / "articulo"

PIEZA = {"superior": 26, "inferior": 36}  # el corte pasa por el primer molar
ANCHO_MM, ARRIBA_MM, ABAJO_MM = 24.0, 11.0, 16.0
ANCHO_PX, AUMENTO = 1000, 3
GRISES = (-800.0, 2600.0)
RAYA_MM, HUECO_MM = 1.0, 0.6
ANTES, AHORA = (255, 158, 46), (90, 225, 255)

ANCHO_CAPAS = 1400
COLUMNA, FILAS = (205, 1395), ((215, 705), (45, 785))
CAPTURAS = (("encia", "pieza"), ("raices", "hueso"))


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


def capas(capturas: Path, destino: Path, separa: int = 14) -> Path:
    ancho = COLUMNA[1] - COLUMNA[0]
    altos = [b - a for a, b in FILAS]
    lienzo = Image.new("RGB", (2 * ancho + separa, sum(altos) + separa), (255, 255, 255))
    for f, (nombres, (y0, y1)) in enumerate(zip(CAPTURAS, FILAS, strict=True)):
        for c, nombre in enumerate(nombres):
            captura = Image.open(capturas / f"{nombre}-oscuro.png").convert("RGB")
            recorte = captura.crop((COLUMNA[0], y0, COLUMNA[1], y1))
            lienzo.paste(recorte, (c * (ancho + separa), f * (altos[0] + separa)))
    destino.mkdir(parents=True, exist_ok=True)
    salida = destino / "capas-paciente-simulado.png"
    lienzo.resize((ANCHO_CAPAS, round(lienzo.height * ANCHO_CAPAS / lienzo.width)),
                  Image.Resampling.LANCZOS).save(salida, optimize=True)
    print(f"{salida}: {lienzo.size} -> {ANCHO_CAPAS} px")
    return salida


def eje_mayor_mediano_um(glb: bytes) -> float:
    """La mediana, entre las gaussianas de la apariencia, de su eje más largo (una sigma)."""
    largo = struct.unpack("<I", glb[12:16])[0]
    g, datos = json.loads(glb[20:20 + largo]), 20 + largo + 8
    atributos = g["meshes"][0]["primitives"][0]["attributes"]
    acceso = g["accessors"][atributos["KHR_gaussian_splatting:SCALE"]]
    inicio = datos + g["bufferViews"][acceso["bufferView"]]["byteOffset"]
    escalas = np.frombuffer(glb, np.float32, count=3 * acceso["count"], offset=inicio)
    return float(np.median(escalas.reshape(-1, 3).max(axis=1))) * 1000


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
    sub.add_parser("capas").add_argument("--capturas", type=Path, required=True)
    ejemplo = sub.add_parser("cifras")
    ejemplo.add_argument("--uos", type=Path, required=True)
    ejemplo.add_argument("--paciente", type=Path, required=True)
    args = p.parse_args()
    if args.figura == "corte":
        corte(args.datos, args.destino)
    elif args.figura == "capas":
        capas(args.capturas, args.destino)
    else:
        print(json.dumps(cifras(args.uos, args.paciente), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
