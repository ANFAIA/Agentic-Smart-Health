#!/usr/bin/env python
"""Unas pocas series CBCT públicas, para probar el control de la serie con datos reales.

    uv run python -I scripts/fetch_cbct_scidb.py diseno
    uv run python -I scripts/fetch_cbct_scidb.py medida

**Por qué existe.** Las series sintéticas no traen lo que traen los equipos de verdad: relleno
alrededor del campo, metal, cabeceras escritas a la manera de cada fabricante. Para saber si
`scripts/control_cbct.py` avisa cuando no debe hacen falta series reales que se puedan usar, y
estas tienen licencia CC BY 4.0 (`docs/research/dataset-cbct-scidb.md`).

El conjunto es un zip de 23,5 GB. No se baja entero: se lee su índice por rangos y se traen solo
las carpetas elegidas, comprobando el CRC de cada corte. El servidor es lento y limita las
peticiones; con cuatro conexiones son unos 100-300 KB/s, y se reanuda donde se quedó.

La elección está fijada con semilla **antes** de mirar un solo píxel: `diseno` es para ajustar y
`medida` para medir una sola vez.

Solo se usan dos de los tres equipos del conjunto (ver la ficha). Nada de esto se
versiona. Los ficheros son de terceros: se leen con `python -I` y cada serie va a su carpeta.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RESUMEN_EN = "Fetches a fixed subset of a public CBCT dataset by HTTP range, without the full zip."
RAIZ = Path(__file__).resolve().parent.parent
DESTINO = RAIZ / "data/raw/cbct-scidb"

URL = ("https://download.scidb.cn/download?fileId=8e263f7b3391e011251970d5a86c8e2a"
       "&path=/V2/Dataset_repaired.zip&fileName=Dataset_repaired.zip")
TOTAL = 23_534_221_851
# El directorio central del zip lleva el nombre, el sitio y el CRC de cada corte. Con su huella
# fijada, si el fichero publicado cambiara el script se para en vez de traer otra cosa.
INICIO_INDICE = 23_526_307_959
SHA256_INDICE = "135e2506b5375b912f820c94b252da389d4c9f829bde1f8dbc1376607d012b24"

TROZO = 1 << 20
CONEXIONES = 4
CORTE = re.compile(r"slice_[KN]\d+\.dcm")

# Los volúmenes de cada configuración, leídos de sus cabeceras (equipo, cortes, diámetro declarado).
GRUPOS = {
    "kavo-400": (4, 5, 6, 11, 14, 21, 23, 25, 27, 28, 29),
    "kavo-448-110": (3, 7, 8, 9, 10, 12, 13, 16, 20, 22, 24, 30, 31, 32, 33, 34, 35),
    "kavo-448-160": (1, 2, 15, 17, 18, 19),
    "kavo-528": (26,),
    "newtom-505": (1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24,
                   25, 26, 27, 28),
    "newtom-510": (9, 13, 22, 29),
}
# ── Elección, fijada el 2026-12-30 antes de abrir los píxeles de ningún volumen ──
SEMILLA = 20261230
CUOTA = {"diseno": {"kavo-400": 1, "kavo-448-110": 1, "newtom-510": 1},
         "medida": {"kavo-400": 2, "kavo-448-110": 2, "kavo-448-160": 2, "kavo-528": 1,
                    "newtom-505": 1, "newtom-510": 2}}


def elige() -> dict[str, list[str]]:
    """Qué carpetas van a cada parte: barajadas por grupo con semilla fija, sin repetir."""
    import numpy as np

    salida: dict[str, list[str]] = {parte: [] for parte in CUOTA}
    for k, (grupo, numeros) in enumerate(sorted(GRUPOS.items())):
        orden = np.random.default_rng([SEMILLA, k]).permutation(sorted(numeros))
        letra, hecho = grupo[0].upper(), 0
        for parte, cuota in CUOTA.items():
            toma = cuota.get(grupo, 0)
            salida[parte] += [f"{letra}{int(n):02d}" for n in orden[hecho:hecho + toma]]
            hecho += toma
    return salida


def pide(a: int, b: int, intentos: int = 14) -> bytes:
    """Los bytes `[a, b)` del zip. Ante un 429 o un corte espera cada vez más y reintenta."""
    for intento in range(intentos):
        try:
            peticion = urllib.request.Request(
                URL, headers={"Range": f"bytes={a}-{b - 1}", "User-Agent": "python-urllib"})
            with urllib.request.urlopen(peticion, timeout=300) as r:
                datos = r.read()
                if r.status == 206 and len(datos) == b - a:
                    return datos
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(min(2.0 ** intento, 60.0))
    raise SystemExit(f"⚠ el servidor no sirve los bytes {a}-{b}; volver a lanzar para seguir.")


def trozos(a: int, b: int, cache: Path, conexiones: int = CONEXIONES) -> bytes:
    """`[a, b)` en trozos paralelos que se guardan en `cache`, para poder reanudar."""
    cache.mkdir(parents=True, exist_ok=True)
    cerrojo, hechos = threading.Lock(), [0]
    limites = [(i, min(i + TROZO, b)) for i in range(a, b, TROZO)]

    def uno(tramo: tuple[int, int]) -> bytes:
        ruta = cache / f"{tramo[0]}.parte"
        if not ruta.is_file() or ruta.stat().st_size != tramo[1] - tramo[0]:
            temporal = ruta.with_suffix(".tmp")
            temporal.write_bytes(pide(*tramo))
            temporal.replace(ruta)
        with cerrojo:
            hechos[0] += 1
            if hechos[0] % 25 == 0:
                print(f"    {hechos[0]} de {len(limites)} MB", flush=True)
        return ruta.read_bytes()

    with ThreadPoolExecutor(conexiones) as ex:
        return b"".join(ex.map(uno, limites))


class _Cola(io.RawIOBase):
    """El zip entero, del que solo existe el final: lo justo para que `zipfile` lea el índice."""

    def __init__(self, cola: bytes) -> None:
        self.cola, self.pos = cola, 0

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, desplazamiento: int, desde: int = 0) -> int:
        self.pos = {0: 0, 1: self.pos, 2: TOTAL}[desde] + desplazamiento
        return self.pos

    def read(self, n: int = -1) -> bytes:
        n = TOTAL - self.pos if n is None or n < 0 else n
        datos = self.cola[self.pos - INICIO_INDICE:self.pos - INICIO_INDICE + n]
        self.pos += len(datos)
        return datos


def indice(destino: Path = DESTINO) -> dict[str, list[tuple[str, int, int, int]]]:
    """`{carpeta: [(nombre, posición, tamaño comprimido, CRC)]}` de los cortes del conjunto."""
    ruta = destino / "indice.bin"
    if not ruta.is_file():
        destino.mkdir(parents=True, exist_ok=True)
        ruta.write_bytes(trozos(INICIO_INDICE, TOTAL, destino / "partes" / "indice"))
    cola = ruta.read_bytes()
    if hashlib.sha256(cola).hexdigest() != SHA256_INDICE:
        raise SystemExit("⚠ el zip publicado ya no es el que se fijó; no sigo.")
    carpetas: dict[str, list[tuple[str, int, int, int]]] = {}
    with zipfile.ZipFile(_Cola(cola)) as zf:  # type: ignore[arg-type]
        for info in zf.infolist():
            partes = info.filename.split("/")
            if len(partes) == 6 and partes[2] == "image" and CORTE.fullmatch(partes[5]):
                carpetas.setdefault(partes[4], []).append(
                    (partes[5], info.header_offset, info.compress_size, info.CRC))
    return {k: sorted(v, key=lambda e: e[1]) for k, v in carpetas.items()}


def extrae(datos: bytes, inicio: int, entradas: list[tuple[str, int, int, int]],
           carpeta: Path) -> None:
    """Escribe cada corte de `datos` en `carpeta`, comprobando su CRC."""
    carpeta.mkdir(parents=True)
    for nombre, posicion, tamano, crc in entradas:
        a = posicion - inicio
        largo_nombre, largo_extra = struct.unpack("<HH", datos[a + 26:a + 30])
        a += 30 + largo_nombre + largo_extra
        corte = zlib.decompressobj(-15).decompress(datos[a:a + tamano])
        if zlib.crc32(corte) != crc:
            raise SystemExit(f"⚠ {nombre}: el CRC no cuadra; borrar sus partes y repetir.")
        (carpeta / nombre).write_bytes(corte)


def baja(nombre: str, entradas: list[tuple[str, int, int, int]], carpeta: Path,
         cache: Path) -> None:
    """Una serie a su carpeta. La carpeta solo aparece cuando está completa."""
    if carpeta.is_dir():
        return
    a = entradas[0][1]
    # La cabecera local de cada entrada ocupa 30 bytes, el nombre y un campo extra pequeño.
    b = min(entradas[-1][1] + entradas[-1][2] + 512, INICIO_INDICE)
    print(f"  {nombre}: {len(entradas)} cortes, {(b - a) / 1e6:.0f} MB", flush=True)
    datos = trozos(a, b, cache)
    temporal = carpeta.with_name(carpeta.name + ".tmp")
    if temporal.is_dir():
        for f in temporal.iterdir():
            f.unlink()
        temporal.rmdir()
    extrae(datos, a, entradas, temporal)
    temporal.replace(carpeta)
    for f in cache.iterdir():
        f.unlink()
    cache.rmdir()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parte", choices=sorted(CUOTA))
    ap.add_argument("--destino", type=Path, default=DESTINO)
    args = ap.parse_args()
    carpetas = indice(args.destino)
    (args.destino / args.parte).mkdir(parents=True, exist_ok=True)
    for nombre in elige()[args.parte]:
        t0 = time.time()
        baja(nombre, carpetas[nombre], args.destino / args.parte / nombre,
             args.destino / "partes" / nombre)
        print(f"  {nombre}: lista en {time.time() - t0:.0f} s", flush=True)
    (args.destino / args.parte / "series.json").write_text(json.dumps(
        {"index_sha256": SHA256_INDICE, "seed": SEMILLA, "series": elige()[args.parte]},
        indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
