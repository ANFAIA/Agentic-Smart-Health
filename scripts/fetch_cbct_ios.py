#!/usr/bin/env python
"""Personas con su CBCT y los dos escaneos de su boca, para medir el registro fuera del simulador.

    uv run python scripts/fetch_cbct_ios.py diseno
    uv run python scripts/fetch_cbct_ios.py examen
    uv run python scripts/fetch_cbct_ios.py --sortea

**Por qué existe.** Un simulador dice el error exacto, pero de un paciente inventado. Este conjunto
trae, de la misma persona, el CBCT y los escaneos de arriba y de abajo colocados como muerden, y con
eso se puede mirar si dos registros hechos por separado se contradicen
(`docs/research/registro-en-personas.md`).

Son 15 zip de unos 4 GB. No se bajan enteros: se lee el índice de cada uno por rangos y se trae solo
a las personas pedidas, unos 200 MB cada una, comprobando el CRC de cada fichero. Lo que ya está
entero no se repite. Si en el disco quedan menos de `LIBRE_GB`, se para.

Quién es de cada grupo se sorteó **antes** de abrir ningún fichero menos los de la 265, y está en
`docs/research/registro-en-personas-sorteo.json`. `--sortea` lo repite desde el índice y dice si
sale lo mismo.

El registro del DOI dice que es CC BY 4.0 y la página de figshare no dice ninguna licencia
(`docs/research/dataset-cbct-ios-289.md`). ⚠️ Aquí se usa para medir, y no se reparte nada, tampoco
una imagen. Nada de esto se versiona. Los ficheros son de terceros: aquí solo se copian.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

RESUMEN_EN = "Fetches people with a CBCT and both intraoral scans by HTTP range, and draws them."
RAIZ = Path(__file__).resolve().parent.parent
DESTINO = RAIZ / "data/raw/cbct-ios-289"
SORTEO = RAIZ / "docs/research/registro-en-personas-sorteo.json"

ARTICULO = "https://api.figshare.com/v2/articles/26965903/versions/3"
# La huella de lo que dicen los índices (ruta, CRC y tamaño de cada fichero): si lo publicado
# cambiara, el script se para en vez de traer otra cosa.
SHA256_INDICE = "cb51e3b8cbd69579f7914dc26d39f0987e3b5c493e81b46e5d885d04a9f123ba"

SEMILLA = "ash-registro-en-personas-2027"
YA_VISTA = "265"  # se había abierto antes del sorteo, así que va a diseño
DISENO, EXAMEN = 12, 100
LIBRE_GB = 10  # lo que se deja libre en el disco

Fichero = tuple[str, str, int, int]  # (url del zip, ruta dentro, CRC, tamaño)


class Remoto(io.RawIOBase):
    """Un fichero remoto que se lee por rangos: lo justo para que `zipfile` lo abra."""

    def __init__(self, url: str) -> None:
        self.url, self.pos = url, 0
        with self._pide(0, 0) as r:
            self.total = int(r.headers["Content-Range"].split("/")[1])

    def _pide(self, a: int, b: int):  # noqa: ANN202
        return urllib.request.urlopen(urllib.request.Request(
            self.url, headers={"Range": f"bytes={a}-{b}", "User-Agent": "python-urllib"}),
            timeout=300)

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, desplazamiento: int, desde: int = 0) -> int:
        self.pos = {0: 0, 1: self.pos, 2: self.total}[desde] + desplazamiento
        return self.pos

    def readinto(self, hueco) -> int:  # noqa: ANN001
        if self.pos >= self.total or not len(hueco):
            return 0
        with self._pide(self.pos, min(self.pos + len(hueco), self.total) - 1) as r:
            datos = r.read()
        hueco[:len(datos)] = datos
        self.pos += len(datos)
        return len(datos)


def abre(url: str, tampon: int = 1 << 20) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(Remoto(url), tampon))


def indice() -> dict[str, dict[str, Fichero]]:
    """`{persona: {nombre: fichero}}` de los 15 zip, sin bajarlos."""
    peticion = urllib.request.Request(ARTICULO, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(peticion, timeout=60) as r:
        zips = [f["download_url"] for f in json.load(r)["files"]]
    casos: dict[str, dict[str, Fichero]] = {}
    for url in zips:
        with abre(url) as z:
            for e in z.infolist():
                if not e.is_dir():
                    ruta = PurePosixPath(e.filename)
                    casos.setdefault(ruta.parts[0], {})[ruta.name] = (
                        url, e.filename, e.CRC, e.file_size)
    if huella(casos) != SHA256_INDICE:
        raise SystemExit("⚠ lo publicado ya no es lo que se sorteó; no sigo.")
    return casos


def huella(casos: dict[str, dict[str, Fichero]]) -> str:
    lineas = sorted(f"{ruta}\t{crc}\t{tamano}\n"
                    for caso in casos.values() for _, ruta, crc, tamano in caso.values())
    return hashlib.sha256("".join(lineas).encode()).hexdigest()


def sortea(casos: dict[str, dict[str, Fichero]]) -> dict[str, list[str]]:
    """El reparto, mirando solo el índice.

    Fuera quien no trae un CBCT y los dos escaneos, quien tiene un CBCT que se repite (la misma
    persona dos veces, o un error) y quien lleva un escaneo que también lleva otra.
    """
    piezas = {}
    for caso, ficheros in casos.items():
        tres = [[f[2] for nombre, f in ficheros.items() if fin in nombre.lower()]
                for fin in ("_cbct.nii.gz", "upperjaw", "lowerjaw")]
        if all(len(t) == 1 for t in tres):
            piezas[caso] = [t[0] for t in tres]
    cbct = Counter(p[0] for p in piezas.values())
    unicos = {caso: p for caso, p in piezas.items() if cbct[p[0]] == 1}
    repetidos = [Counter(p[k] for p in unicos.values()) for k in range(3)]
    buenos = [caso for caso, p in unicos.items()
              if all(repetidos[k][p[k]] == 1 for k in (1, 2)) and caso != YA_VISTA]
    orden = sorted(buenos, key=lambda c: hashlib.sha256(f"{SEMILLA}:{c}".encode()).hexdigest())
    corte = DISENO - 1
    return {"diseno": [YA_VISTA, *orden[:corte]], "examen": orden[corte:corte + EXAMEN],
            "reserva": orden[corte + EXAMEN:]}


def baja(caso: str, ficheros: dict[str, Fichero], destino: Path = DESTINO, intentos: int = 8
         ) -> None:
    """Los ficheros de una persona, en su carpeta. El CRC lo comprueba `zipfile` al leer, y un
    fichero solo aparece con su nombre cuando está entero."""
    carpeta = destino / caso
    carpeta.mkdir(parents=True, exist_ok=True)
    for nombre, (url, ruta, _, tamano) in ficheros.items():
        final = carpeta / nombre
        if final.is_file() and final.stat().st_size == tamano:
            continue
        parcial = final.with_name(nombre + ".parcial")
        for intento in range(intentos):
            try:
                with abre(url, 1 << 24) as z, z.open(ruta) as a, parcial.open("wb") as b:
                    shutil.copyfileobj(a, b, 1 << 24)
                break
            except (OSError, zipfile.BadZipFile):
                time.sleep(min(15 * (intento + 1), 60))
        else:
            raise SystemExit(f"⚠ no se puede bajar {nombre}; volver a lanzar para seguir.")
        parcial.replace(final)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("grupo", nargs="?", choices=("diseno", "examen", "reserva"))
    ap.add_argument("--sortea", action="store_true", help="Repite el sorteo y lo compara.")
    ap.add_argument("--destino", type=Path, default=DESTINO)
    args = ap.parse_args(argv)
    if not args.grupo and not args.sortea:
        ap.error("falta el grupo, o --sortea")
    fijado = json.loads(SORTEO.read_text(encoding="utf-8"))
    casos = indice()
    if args.sortea:
        igual = sortea(casos) == fijado
        print("el sorteo sale igual" if igual else "⚠ el sorteo sale distinto")
        return 0 if igual else 1
    args.destino.mkdir(parents=True, exist_ok=True)
    for k, caso in enumerate(fijado[args.grupo], 1):
        if shutil.disk_usage(args.destino).free < LIBRE_GB * 1e9:
            raise SystemExit(f"⚠ quedan menos de {LIBRE_GB} GB en el disco: me paro antes de "
                             f"{caso}")
        baja(caso, casos[caso], args.destino)
        print(f"{k} de {len(fijado[args.grupo])}: {caso}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
