#!/usr/bin/env python
"""Las fotos de Bite2Text con los dientes que marcó un ortodoncista, y quién es quién.

    uv run python scripts/fotos_iop.py            # casa las fotos y escribe la tabla
    uv run python scripts/fotos_iop.py --reparto  # cuántos pacientes hay en cada parte

IOP-Compass (`docs/research/dataset-iop-compass.md`) trae el contorno y el número de cada diente, y
Bite2Text trae las fotos y los escaneos. Cada uno llama a los pacientes y a las fotos de una manera.
Aquí se juntan, y se reparten los pacientes entre diseño, entrenamiento, examen y reserva. El
reparto se fijó el 2027-01-01, antes de entrenar y de medir nada.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import random
import struct
import sys
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np

RESUMEN_EN = "Matches IOP-Compass tooth outlines to the Bite2Text photos and splits the patients."
RAIZ = Path(__file__).resolve().parent.parent
IOP = RAIZ / "data/raw/iop-compass"
BITE2TEXT = Path.home() / "anfaia/Bite2Text"
SALIDA = RAIZ / "data/processed/color-real"
TABLA = SALIDA / "fotos.json"
#: El índice del ZIP de Bite2Text v04: nombre, tamaño y CRC de cada foto corregida.
INDICE = SALIDA / "indice-bite2text-v04.json"

#: Las cinco vistas, con el nombre que les da IOP-Compass.
VISTAS = {"Center": "frente", "PatientRight": "derecha", "PatientLeft": "izquierda",
          "Upper": "arriba", "Down": "abajo"}

# ── Reparto de los pacientes ────────────────────────────────────────────────────────────
#
# `diseno`: 192 pacientes. Son los 153 cuyas fotos ya se miraron el 2026-12-31 y los 39
#   siguientes de aquella lista, por si acaso. Con ellos se elige el método; la red no los ve.
# `examen` y `reserva`: 120 y 60, al azar entre los que tienen el escaneo numerado y las fotos
#   sin abrir. Ni la red ni nadie los ve hasta medir. La reserva no se abre.
# `entrenar`: todos los demás. Solo sus fotos; de los 282 de la segunda medida de la mordida no se
#   toca el escaneo.
#
# Los autores marcaron 300 pacientes desde cero, pero no dicen cuáles ni se puede deducir: de ahí
# que el examen sea al azar.
PARTES = ("diseno", "examen", "reserva", "entrenar")
VISTOS = 192
N_EXAMEN, N_RESERVA = 120, 60
HUELLAS = {
    "diseno": "ea80e6031eddc260a260f4c48a85b55768b854c95f4071b76e80d6a8442de6bc",
    "examen": "905b53994e70230f78f6484b257c429caa890b8e814c1aa7180867355970ee54",
    "reserva": "3269e3ddad74043e5244604071291249092cf135ef0b4741dcf3d2b31a88c6bc",
}


def _carga(nombre: str):  # type: ignore[no-untyped-def]
    if nombre in sys.modules:
        return sys.modules[nombre]
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / f"scripts/{nombre}.py")
    assert spec and spec.loader
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = modulo
    spec.loader.exec_module(modulo)
    return modulo


@cache
def pacientes() -> dict[str, int]:
    """`caso de Bite2Text → número de paciente en IOP-Compass`."""
    with open(IOP / "patient_id_mapping.csv", encoding="utf-8") as f:
        return {x["bite2text_v03"]: int(x["iop_compass_v5"].split("_")[1])
                for x in csv.DictReader(f) if x["bite2text_v03"] and x["iop_compass_v5"]}


def _repetidos() -> set[str]:
    """Los pacientes que están dos veces: antes y después de un tratamiento, o el mismo día."""
    de = {f"Patient_{n}": c for c, n in pacientes().items()}
    fuera: set[str] = set()
    for nombre in ("pre_post_patients.csv", "same_day_patients.csv"):
        with open(IOP / nombre, encoding="utf-8") as f:
            fuera |= {de[v] for fila in csv.reader(f) for v in fila if v in de}
    return fuera


def huella(casos: list[str]) -> str:
    return hashlib.sha256("\n".join(casos).encode()).hexdigest()


@cache
def reparto() -> dict[str, list[str]]:
    """Qué pacientes hay en cada parte. Una persona está siempre en una sola."""
    mordida = _carga("benchmark_mordida").particion()
    numerados = [*mordida["diseno"], *mordida["medida"]]
    # Con esta baraja se eligieron las fotos que se miraron el 2026-12-31.
    random.Random(164).shuffle(numerados)
    en_iop = pacientes()
    diseno = [c for c in numerados[:VISTOS] if c in en_iop]
    sin_abrir = sorted(set(numerados[VISTOS:]) & set(en_iop) - _repetidos())
    sorteo = random.Random(20270101).sample(sin_abrir, N_EXAMEN + N_RESERVA)
    partes = {"diseno": sorted(diseno), "examen": sorted(sorteo[:N_EXAMEN]),
              "reserva": sorted(sorteo[N_EXAMEN:])}
    partes["entrenar"] = sorted(set(en_iop) - set().union(*partes.values()))
    for parte, esperada in HUELLAS.items():
        if esperada and huella(partes[parte]) != esperada:
            raise SystemExit(f"⚠ `{parte}` no es el reparto que se fijó: {huella(partes[parte])}")
    return partes


# ── Las marcas del experto ──────────────────────────────────────────────────────────────

def marcas(caso: str, vista: str) -> dict[int, list[np.ndarray]] | None:
    """`FDI → contornos`, en píxeles de la foto corregida. `None` si no están."""
    ruta = IOP / "marcas" / f"IOP_{vista}_{pacientes()[caso]}.json"
    if not ruta.is_file():
        return None
    salida: dict[int, list[np.ndarray]] = {}
    for diente in json.loads(ruta.read_text(encoding="utf-8"))["teeth"]:
        if diente["FDI_NUM"] is None:
            continue
        for contorno in diente["contours"] or [diente["contour"]]:
            if len(contorno) >= 3:
                salida.setdefault(int(diente["FDI_NUM"]), []).append(
                    np.asarray(contorno, dtype=np.float64))
    return salida


# ── Qué foto local es cada vista ────────────────────────────────────────────────────────
#
# Los autores corrigieron los nombres, quitaron los metadatos y giraron unas pocas. Quitando los
# mismos metadatos, nueve de cada diez salen iguales byte a byte, y el índice de su ZIP dice la
# huella de cada una: no hace falta bajarlas. Las demás se casan por las marcas.

def _jpeg(datos: bytes) -> list[tuple[str, bytes]]:
    """Los trozos de un JPEG, con el nombre de los metadatos que se pueden quitar."""
    nombres = {0xE0: "JFIF", 0xEE: "Adobe", 0xFE: "comentario"}
    trozos, i = [], 2
    while i < len(datos) and datos[i] == 0xFF:
        marca = datos[i + 1]
        if marca == 0xDA:
            return [*trozos, ("", datos[i:])]
        largo = struct.unpack(">H", datos[i + 2:i + 4])[0] + 2
        trozo = datos[i:i + largo]
        if marca == 0xE2 and trozo[4:15] == b"ICC_PROFILE":
            nombre = "ICC"
        else:
            nombre = nombres.get(marca, "otro" if 0xE0 <= marca <= 0xEF else "")
        trozos.append((nombre, trozo))
        i += largo
    return trozos


def huellas_sin_metadatos(datos: bytes) -> set[int]:
    """El CRC del fichero con unos u otros metadatos quitados."""
    salida = {zlib.crc32(datos)}
    if datos[:2] == b"\xff\xd8":
        trozos = _jpeg(datos)
        for deja in ((), ("JFIF",), ("ICC",), ("JFIF", "ICC"), ("ICC", "Adobe"),
                     ("JFIF", "ICC", "Adobe")):
            salida.add(zlib.crc32(datos[:2] + b"".join(
                t for n, t in trozos if not n or n in deja)))
    elif datos[:8] == b"\x89PNG\r\n\x1a\n":
        trozos, i = [], 8
        while i < len(datos):
            largo = struct.unpack(">I", datos[i:i + 4])[0] + 12
            trozos.append((datos[i + 4:i + 8], datos[i:i + largo]))
            i += largo
        for fuera in ((b"tEXt", b"zTXt", b"iTXt", b"eXIf"),
                      (b"tEXt", b"zTXt", b"iTXt", b"eXIf", b"iDOT")):
            salida.add(zlib.crc32(datos[:8] + b"".join(t for n, t in trozos if n not in fuera)))
    return salida


def _casa_uno(caso: str) -> tuple[str, dict[str, dict]]:
    """Qué foto local es cada vista de un paciente, por sus bytes."""
    indice = json.loads(INDICE.read_text(encoding="utf-8"))
    n = pacientes()[caso]
    vistas = {}
    for nombre, (_, crc) in indice.items():
        carpeta, _, fichero = nombre.split("/")
        partes = Path(fichero).stem.split("_")
        if carpeta == f"Patient_{n}" and len(partes) == 3 and partes[1] in VISTAS:
            vistas[partes[1]] = crc
    de_quien = {}
    for foto in sorted((BITE2TEXT / caso / "intraoral-photo").iterdir()):
        for crc in huellas_sin_metadatos(foto.read_bytes()):
            de_quien.setdefault(crc, foto.name)
    return caso, {v: {"foto": de_quien[crc], "como": "bytes"}
                  for v, crc in sorted(vistas.items()) if crc in de_quien}


def casa() -> dict[str, dict[str, dict]]:
    """Casa las fotos de todos los pacientes por sus bytes y guarda la tabla."""
    with ThreadPoolExecutor(4) as ex:
        tabla = dict(ex.map(_casa_uno, sorted(pacientes())))
    SALIDA.mkdir(parents=True, exist_ok=True)
    TABLA.write_text(json.dumps(tabla, indent=1), encoding="utf-8")
    return tabla


@cache
def tabla_de_fotos() -> dict[str, dict[str, dict]]:
    return json.loads(TABLA.read_text(encoding="utf-8"))


def foto_exacta(caso: str, vista: str) -> Path | None:
    """La foto local de esa vista, si es la misma que se marcó píxel a píxel."""
    ficha = tabla_de_fotos().get(caso, {}).get(vista)
    if ficha is None or ficha["como"] != "bytes":
        return None
    return BITE2TEXT / caso / "intraoral-photo" / ficha["foto"]


def cuenta_reparto() -> None:
    partes = reparto()
    for nombre in PARTES:
        print(f"{nombre:9s} {len(partes[nombre]):4d} pacientes  {huella(partes[nombre])}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reparto", action="store_true", help="Solo cuenta los pacientes.")
    args = ap.parse_args()
    if args.reparto:
        cuenta_reparto()
        return 0
    tabla = casa()
    cuenta = Counter(v for vistas in tabla.values() for v in vistas)
    print(f"{sum(cuenta.values())} de {len(tabla) * len(VISTAS)} fotos casadas por sus bytes:",
          ", ".join(f"{VISTAS[v]} {cuenta[v]}" for v in VISTAS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
