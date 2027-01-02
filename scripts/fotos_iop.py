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


# ── Las que los autores giraron ─────────────────────────────────────────────────────────
#
# Una de cada diez no sale igual: la giraron, la voltearon o la guardaron otra vez. Para esas se
# prueban las fotos que sobran del paciente en las ocho posturas, y vale la que deja las marcas
# encima de los dientes.

def _pon(p: np.ndarray, giro: int, ancho: float, alto: float) -> tuple[np.ndarray, float, float]:
    """Lleva puntos de la foto local a la corregida: con 4 o más, volteada, y luego girada."""
    x, y = p[:, 0], p[:, 1]
    if giro >= 4:
        x = ancho - x
    for _ in range(giro % 4):
        x, y, ancho, alto = y, ancho - x, alto, ancho
    return np.column_stack([x, y]), ancho, alto


def _quita(p: np.ndarray, giro: int, ancho: float, alto: float) -> np.ndarray:
    """La vuelta de `_pon`. `ancho` y `alto` son los de la foto local."""
    x, y = p[:, 0], p[:, 1]
    w, h = (alto, ancho) if giro % 2 else (ancho, alto)
    for _ in range(giro % 4):
        x, y, w, h = h - y, x, h, w
    return np.column_stack([ancho - x if giro >= 4 else x, y])


def _endereza(p: np.ndarray, orientacion: int, ancho: float, alto: float) -> np.ndarray:
    """De la foto como está guardada a como se ve, según la orientación de sus metadatos."""
    x, y = p[:, 0], p[:, 1]
    return np.column_stack({
        2: (ancho - x, y), 3: (ancho - x, alto - y), 4: (x, alto - y), 5: (y, x),
        6: (alto - y, x), 7: (alto - y, ancho - x), 8: (y, ancho - x),
    }.get(orientacion, (x, y)))


def _claro_y_poco_rojo(rgb: np.ndarray) -> np.ndarray:
    """Alto en el diente y bajo en la encía, el labio y el fondo."""
    v = rgb.astype(np.float32) / 255
    v = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    xyz = v @ np.array([[0.4339, 0.3762, 0.1899], [0.2126, 0.7152, 0.0722]], np.float32).T
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return (0.25 * np.clip(116 * f[..., 1] - 16, 0, 90)
            - np.clip(500 * (f[..., 0] - f[..., 1]), 0, 40))


def _nota_de_postura(mapa: np.ndarray, contornos: list[np.ndarray], ancho: float) -> float:
    """Cuánto se distingue lo que queda dentro de las marcas de lo que las rodea."""
    from PIL import Image, ImageDraw
    from scipy import ndimage

    k = mapa.shape[1] / ancho
    lienzo = Image.new("L", (mapa.shape[1], mapa.shape[0]))
    for c in contornos:
        ImageDraw.Draw(lienzo).polygon([tuple(x) for x in (c * k).tolist()], fill=1)
    dentro = np.asarray(lienzo) > 0
    cerca = ndimage.binary_dilation(dentro, iterations=max(int(0.02 * max(mapa.shape)), 2))
    cerca &= ~ndimage.binary_dilation(dentro)
    dentro = ndimage.binary_erosion(dentro, iterations=2)
    if min(dentro.sum(), cerca.sum()) < 50:
        return -9.0
    a, b = mapa[dentro], mapa[cerca]
    return float((a.mean() - b.mean()) / (0.5 * (a.std() + b.std()) + 1e-3))


#: Lo que tiene que distinguirse la mejor postura, y cuánto más que la segunda.
NOTA_MINIMA, VENTAJA_MINIMA = 1.0, 0.3


def _casa_por_marcas(caso: str, vistas: dict[str, dict]) -> dict[str, dict]:
    """Las vistas que faltan de un paciente: qué foto local es cada una y cómo la giraron."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    usadas = {x["foto"] for x in vistas.values()}
    mapas = {}
    for ruta in sorted((BITE2TEXT / caso / "intraoral-photo").iterdir()):
        if ruta.name in usadas:
            continue
        try:
            with Image.open(ruta) as im:
                tam = im.size
                im.draft("RGB", (700, 700))
                chica = im.convert("RGB")
        except OSError:
            continue
        chica.thumbnail((700, 700))
        mapas[ruta.name] = tam, _claro_y_poco_rojo(np.asarray(chica))
    salida = {}
    for vista in VISTAS:
        suyas = None if vista in vistas else marcas(caso, vista)
        if not suyas:
            continue
        contornos = [c for cs in suyas.values() for c in cs]
        ancho_min, alto_min = np.concatenate(contornos).max(0) - 2
        notas = []
        for foto, ((w, h), mapa) in mapas.items():
            for giro in range(8):
                ancho, alto = (h, w) if giro % 2 else (w, h)
                if ancho >= ancho_min and alto >= alto_min:
                    girado = np.rot90(mapa[:, ::-1] if giro >= 4 else mapa, giro % 4)
                    notas.append((_nota_de_postura(girado, contornos, ancho), foto, giro))
        notas.sort(reverse=True)
        if notas and notas[0][0] >= NOTA_MINIMA and (
                len(notas) < 2 or notas[0][0] - notas[1][0] >= VENTAJA_MINIMA):
            salida[vista] = {"foto": notas[0][1], "como": "marcas", "giro": notas[0][2]}
    return salida


def casa() -> dict[str, dict[str, dict]]:
    """Casa las fotos de todos los pacientes y guarda la tabla."""
    with ThreadPoolExecutor(4) as ex:
        tabla = dict(ex.map(_casa_uno, sorted(pacientes())))
    for caso, vistas in tabla.items():
        if len(vistas) < len(VISTAS):
            vistas |= _casa_por_marcas(caso, vistas)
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


def foto_de_la_clinica(caso: str, vista: str) -> Path | None:
    """La foto de esa vista tal como la entregó la clínica, sin girar."""
    ficha = tabla_de_fotos().get(caso, {}).get(vista)
    return None if ficha is None else BITE2TEXT / caso / "intraoral-photo" / ficha["foto"]


def marcas_en_la_foto(caso: str, vista: str) -> dict[int, list[np.ndarray]] | None:
    """Las marcas del experto en la foto de la clínica, vista como dicen sus metadatos.

    Si la foto está en espejo, los números siguen siendo los de verdad: un 16 es el 16 aunque salga
    en el lado del 26.
    """
    from PIL import Image

    ruta, suyas = foto_de_la_clinica(caso, vista), marcas(caso, vista)
    if ruta is None or suyas is None:
        return None
    with Image.open(ruta) as im:
        (ancho, alto), orientacion = im.size, im.getexif().get(274, 1)
    giro = tabla_de_fotos()[caso][vista].get("giro", 0)
    return {f: [_endereza(_quita(c, giro, ancho, alto), orientacion, ancho, alto) for c in cs]
            for f, cs in suyas.items()}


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
    fichas = [(v, x) for vistas in tabla.values() for v, x in vistas.items()]
    cuenta = Counter(v for v, _ in fichas)
    print(f"{len(fichas)} de {len(tabla) * len(VISTAS)} fotos casadas:",
          ", ".join(f"{VISTAS[v]} {cuenta[v]}" for v in VISTAS))
    giradas = Counter("volteada" if x["giro"] >= 4 else "girada" if x["giro"] else "igual"
                      for _, x in fichas if x["como"] == "marcas")
    print(f"{sum(x['como'] == 'bytes' for _, x in fichas)} son iguales byte a byte y "
          f"{sum(giradas.values())} salen por las marcas:", dict(giradas))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
