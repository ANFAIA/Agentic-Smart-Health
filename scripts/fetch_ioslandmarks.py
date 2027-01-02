#!/usr/bin/env python
"""IOSLandmarks-1k: 1.214 arcadas numeradas. Solo para examinar modelos, nunca para hacerlos.

    uv run python scripts/fetch_ioslandmarks.py                  # revisa y convierte `lectura`
    uv run python scripts/fetch_ioslandmarks.py --parte examen   # con el modelo ya fijado

**Por qué existe.** Al modelo abierto se le acabaron los datos con los que medirse: las 198 arcadas
numeradas de Poseidon3D están usadas (`docs/research/modelo-fdi-abierto.md`). Este conjunto, de la
Universidad de Granada, trae el número de cada diente en 1.214 arcadas, 335 de ellas con dientes que
faltan.

⚠️ **Su licencia es CC BY-NC 4.0, y los pesos del modelo abierto tienen que poder venderse.** Aquí no
se entrena, no se elige una receta y no se saca ninguna constante: solo se mide.

**Qué hace.** Comprueba la huella de los ficheros, lee cada malla del zip sin extraerla y mira,
**solo con geometría y sin pasar ningún modelo**, si los números son de fiar (`revisa`). Con las que
lo son hace el reparto, por paciente (`reparto`), y convierte a npz la parte que se le pida, como
`fetch_poseidon3d.py`: `pos`, `tri`, el código FDI por cara y por vértice, y qué caras son la base
con la que viene cerrada la malla. `fetch_poseidon3d.carga` devuelve el escaneo sin ella.

⚠️ **Los ficheros no son de fiar.** El zip trae un programa; no se ejecuta nada de él. Las mallas son
XML: se rechaza cualquiera que declare entidades, y cada bloque comprimido se abre con su tamaño
máximo por delante, para que un fichero pequeño no pueda llenar la memoria.

Licencia y ficha: `docs/research/dataset-ioslandmarks.md`. Nada de esto se versiona.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import re
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

RESUMEN_EN = "Reads IOSLandmarks-1k (numbered arches, exam only), checks its labels and splits it."
RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))


def _carga(nombre: str):  # type: ignore[no-untyped-def]
    if nombre in sys.modules:
        return sys.modules[nombre]
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / f"scripts/{nombre}.py")
    assert spec and spec.loader
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = modulo
    spec.loader.exec_module(modulo)
    return modulo


fp = _carga("fetch_poseidon3d")

URL = "https://zenodo.org/api/records/17281325/files/{}/content"
ORIGEN = RAIZ / "data/raw/ioslandmarks-1k"
NPZ = RAIZ / "data/processed/ioslandmarks-npz"
MALLAS, PUNTOS = "meshes.zip", "annotations.zip"
SHA256 = {
    MALLAS: "017f81b22dd76bc1ebf5b41087fc43642ca20a620bba31e3c403476d696934e7",
    PUNTOS: "85a19dacb7cb13fc348af3f2608950c5ad4eaf6dbf753d77df50ae5ba3c762ec",
}
NOMBRE = re.compile(r"^([01])([0-4])_([0-9a-f]{12})_(upper|lower)$")

# ── La lectura ──────────────────────────────────────────────────────────────────
TIPOS = {"Float64": "<f8", "Float32": "<f4", "Int64": "<i8", "Int32": "<i4", "UInt8": "<u1"}
MAXIMO_DE_DATOS = 400_000_000      # bytes de una malla, sin comprimir

# ── Cuándo un número no es de fiar ──────────────────────────────────────────────
# Las dos primeras salen de Poseidon3D: en sus 198 arcadas el segundo trozo de un diente no llega al
# 0,3 % del primero, y solo un diente, un canino fuera de la fila, queda por detrás del que le sigue
# (4,5 mm).
SEGUNDO_TROZO = 0.10
TROZO_MINIMO_MM2 = 5.0
RETROCESO_MM = 5.0
PUNTOS_LEJOS_MM = 1.5              # de media, los cinco puntos de un diente a su superficie
ANCHO_MM = (30.0, 150.0)           # lo que ocupan los dientes de una arcada, si va en milímetros
DIENTE_EN_LA_BASE = 0.01           # parte de la corona que se puede ir con la base

# ── El reparto, fijado antes de pasar ningún modelo ─────────────────────────────
PARTES = ("lectura", "examen", "reserva-1", "reserva-2", "resto")
CASOS_DE_LECTURA = 6               # de cada grupo: con dientes que faltan y enteros
ARCADAS_POR_PARTE = 200
EXAMEN_SHA256 = "ecedb652228eabfdc50417eefbc0ea19b418a43b8ba445461da178164a18ee43"


class NoEsDeFiar(ValueError):
    """El fichero trae algo que una malla no necesita, o no dice lo que tiene que decir."""


def _bloques(texto: bytes, tipo: str, tope: int) -> np.ndarray:
    """Un array de VTK: cabecera en base64 y, detrás, sus bloques comprimidos con zlib."""
    # Cuántos bloques, lo que mide cada uno y lo que mide el último, si no va entero.
    n, entero, ultimo = struct.unpack("<3I", base64.b64decode(texto[:16]))
    if n * entero > tope:
        raise NoEsDeFiar(f"un array de {n * entero} bytes")
    fin = 4 * -(-4 * (3 + n) // 3)
    cabecera = base64.b64decode(texto[:fin])[: 4 * (3 + n)]
    if len(cabecera) != 4 * (3 + n):
        raise NoEsDeFiar("la cabecera está cortada")
    comprimidos = struct.unpack(f"<{3 + n}I", cabecera)[3:]
    datos = base64.b64decode(texto[fin: fin + 4 * -(-sum(comprimidos) // 3)])
    fuera, i = [], 0
    for k, largo in enumerate(comprimidos):
        espera = ultimo if k == n - 1 and ultimo else entero
        bloque = zlib.decompressobj().decompress(datos[i: i + largo], espera + 1)
        if len(bloque) != espera:
            raise NoEsDeFiar(f"un bloque de {len(bloque)} bytes que dice medir {espera}")
        fuera.append(bloque)
        i += largo
    return np.frombuffer(b"".join(fuera), dtype=tipo)


def lee_vtp(datos: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(vértices, caras, etiqueta por cara)` de una malla VTK en XML, solo de triángulos."""
    corte = datos.find(b"<AppendedData")
    if corte < 0:
        raise NoEsDeFiar("no es una malla VTK con los datos al final")
    if b"<!" in datos[:corte]:
        raise NoEsDeFiar("declara entidades")
    raiz = ET.fromstring(datos[:corte] + b"</VTKFile>")
    if (raiz.get("type"), raiz.get("byte_order"), raiz.get("header_type"),
            raiz.get("compressor")) != ("PolyData", "LittleEndian", "UInt32",
                                        "vtkZLibDataCompressor"):
        raise NoEsDeFiar(f"no es lo que se sabe leer: {raiz.attrib}")
    if b'encoding="base64"' not in datos[corte: corte + 60]:
        raise NoEsDeFiar("los datos no van en base64")
    cuerpo = datos[datos.index(b"_", corte) + 1: datos.rindex(b"</AppendedData>")]
    piezas = raiz.findall("./PolyData/Piece")
    if len(piezas) != 1:
        raise NoEsDeFiar(f"{len(piezas)} mallas en un fichero")
    pieza = piezas[0]

    def array(donde: str, nombre: str) -> np.ndarray:
        for x in pieza.findall(f"./{donde}/DataArray"):
            if x.get("Name") == nombre and x.get("format") == "appended":
                return _bloques(cuerpo[int(x.get("offset", "-1")):], TIPOS[x.get("type", "")],
                                MAXIMO_DE_DATOS)
        raise NoEsDeFiar(f"falta {donde}/{nombre}")

    pos = array("Points", "Points").reshape(-1, 3).astype(np.float64)
    corona = array("CellData", "Label").astype(np.int64)
    caras = array("Polys", "connectivity").astype(np.int64)
    fines = array("Polys", "offsets").astype(np.int64)
    n, m = int(pieza.get("NumberOfPoints", -1)), int(pieza.get("NumberOfPolys", -1))
    if (len(pos), len(corona), len(fines)) != (n, m, m):
        raise NoEsDeFiar("los tamaños no cuadran")
    if not np.array_equal(fines, 3 * np.arange(1, m + 1)) or len(caras) != 3 * m:
        raise NoEsDeFiar("hay caras que no son triángulos")
    if m == 0 or caras.min() < 0 or caras.max() >= n or not np.isfinite(pos).all():
        raise NoEsDeFiar("hay caras o vértices imposibles")
    return pos, caras.reshape(-1, 3), corona


def codigo_de(etiqueta: int, arcada: str) -> int:
    """El FDI de una etiqueta del conjunto.

    De la 1 a la 8 van del tercer molar al incisivo, a la derecha arriba y a la izquierda abajo. De
    la 9 a la 16, del incisivo al tercer molar del otro lado.
    """
    if not 0 <= etiqueta <= 16:
        raise NoEsDeFiar(f"etiqueta {etiqueta}")
    primero, segundo = (1, 2) if arcada == "upper" else (3, 4)
    return 0 if etiqueta == 0 else (
        10 * primero + 9 - etiqueta if etiqueta <= 8 else 10 * segundo + etiqueta - 8)


def lee_arcada(zf: zipfile.ZipFile, nombre: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(vértices, caras, código FDI por cara)` de una arcada, del zip y sin extraerla."""
    info = zf.getinfo(f"meshes/{nombre}.vtp")
    if info.file_size > MAXIMO_DE_DATOS:
        raise NoEsDeFiar(f"{info.file_size} bytes")
    pos, tri, etiqueta = lee_vtp(zf.read(info))
    tabla = np.array([codigo_de(k, nombre.rsplit("_", 1)[1])
                      for k in range(int(etiqueta.max()) + 1)], dtype=np.int16)
    return pos, tri, tabla[etiqueta]


def puntos_de(zf: zipfile.ZipFile, nombre: str) -> dict[int, np.ndarray]:
    """`FDI → sus cinco puntos`, de la otra anotación del conjunto."""
    datos = json.loads(zf.read(f"annotations/json/{nombre}.json"))
    fuera: dict[int, list[list[float]]] = defaultdict(list)
    for p in datos["landmarks"]:
        fuera[int(p["label_id"].split("_")[0])].append(p["coord"])
    return {c: np.array(x, dtype=np.float64) for c, x in fuera.items()}


# ── ¿Son de fiar los números? Solo geometría ────────────────────────────────────

def revisa(nombre: str, pos: np.ndarray, tri: np.ndarray, cara: np.ndarray,
           puntos: dict[int, np.ndarray]) -> dict[str, Any]:
    """Lo que se mide de una arcada sin ningún modelo, y por qué no es de fiar, si no lo es."""
    from analysis_agents.colocacion import despliega
    from analysis_agents.denticion import codigos_de_arcada
    from analysis_agents.margen_metricas import area_por_vertice
    from analysis_agents.orientacion import vertices_de_borde
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    encaja = NOMBRE.match(nombre)
    if encaja is None:
        raise NoEsDeFiar("el nombre no es el de una arcada")
    hay_8, faltan, caso, arcada = encaja.groups()
    y, area = fp.fdi_por_vertice(len(pos), tri, cara), area_por_vertice(pos, tri)
    codigos = [c for c in codigos_de_arcada(arcada) if (cara == c).any()]
    motivos = []
    if set(codigos) != set(puntos) or (hay_8 == "1") != any(c % 10 == 8 for c in codigos) or (
            min(14 - sum(c % 10 < 8 for c in codigos), 4) != int(faltan)):
        motivos.append("los dientes de la malla, los puntos y el nombre no dicen lo mismo")
    centros, trozos = [], []
    for c in codigos:
        suyas = tri[cara == c]
        grafo = coo_matrix((np.ones(2 * len(suyas), dtype=np.int8),
                            (suyas[:, [0, 1]].ravel(), suyas[:, [1, 2]].ravel())),
                           shape=(len(pos),) * 2)
        usados = np.unique(suyas)
        cual = connected_components(grafo, directed=False)[1][usados]
        tamano = np.sort(np.bincount(cual, weights=area[usados]))[::-1]
        trozos.append(float(tamano[1]) if len(tamano[tamano > 0]) > 1 else 0.0)
        if trozos[-1] >= max(SEGUNDO_TROZO * tamano[0], TROZO_MINIMO_MM2):
            motivos.append(f"el {c} está en dos sitios")
        centros.append(usados)
    arco = despliega(pos, tri, y > 0, area, arcada)
    paso = None
    if arco is None:
        motivos.append("no se encuentra el arco")
    else:
        s = np.array([np.average(arco.s[v], weights=area[v] + 1e-9) for v in centros])
        paso = float(np.diff(s if s[-1] > s[0] else -s).min())
        if paso < -RETROCESO_MM:
            motivos.append("los números no van en orden a lo largo del arco")
    espejo = bool(fp.en_espejo(pos, y, arcada))
    if espejo:
        motivos.append("la derecha y la izquierda están cambiadas")
    lejos = {c: float(cKDTree(pos[np.unique(tri[cara == c])]).query(puntos[c])[0].mean())
             for c in codigos if c in puntos}
    if any(x > PUNTOS_LEJOS_MM for x in lejos.values()):
        motivos.append("los puntos de un diente caen en otro")
    dientes = pos[y > 0]
    ancho = float(np.linalg.norm(np.ptp(dientes, axis=0))) if len(dientes) else 0.0
    if not ANCHO_MM[0] <= ancho <= ANCHO_MM[1]:
        motivos.append("no va en milímetros")
    base, por_cara = fp.zocalo(pos, tri), _area_por_cara(pos, tri)
    comido = float(por_cara[base & (cara > 0)].sum() / por_cara[cara > 0].sum())
    if comido > DIENTE_EN_LA_BASE:
        motivos.append("al quitar la base se pierden dientes")
    escaneo = fp.sin_zocalo(pos, tri, cara, base)
    ocupa = fp.planta(escaneo["pos"], escaneo["tri"], escaneo["labels"])
    if fp.numeros_imposibles(ocupa):
        motivos.append("un diente no tiene el tamaño de su número")
    return {"case": caso, "arch": arcada, "codes": sorted(codigos), "vertices": len(pos),
            "faces": len(tri), "open_edge_vertices": len(vertices_de_borde(tri)),
            "base_area_share": round(float(por_cara[base].sum() / por_cara.sum()), 3),
            "tooth_in_base_share": round(comido, 5),
            "second_piece_mm2": round(max(trozos, default=0.0), 2),
            "smallest_step_mm": None if paso is None else round(paso, 2),
            "points_mm": round(max(lejos.values(), default=0.0), 2), "mirrored": espejo,
            "seen_from_bite_mm2": {c: round(mm2, 1) for c, mm2 in ocupa.items()},
            "excluded": motivos}


def _area_por_cara(pos: np.ndarray, tri: np.ndarray) -> np.ndarray:
    a = pos[tri[:, 1]] - pos[tri[:, 0]]
    return np.asarray(np.linalg.norm(np.cross(a, pos[tri[:, 2]] - pos[tri[:, 0]]), axis=1) / 2)


# ── El reparto ──────────────────────────────────────────────────────────────────

def les_falta(codigos: list[int]) -> bool:
    """Si a la arcada le falta alguna pieza de la 1 a la 7."""
    return sum(c % 10 < 8 for c in codigos) < 14


def reparto(filas: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    """Qué arcada va a cada parte. Por paciente, y solo con las que son de fiar.

    El orden sale de un sha256 del paciente. Los pacientes con alguna arcada a la que le falta un
    diente se reparten por igual entre el examen y las dos reservas, y cada parte se completa con
    pacientes sin nada ausente hasta `ARCADAS_POR_PARTE`.
    """
    casos: dict[str, list[str]] = defaultdict(list)
    for nombre, f in filas.items():
        if not f["excluded"]:
            casos[f["case"]].append(nombre)
    orden = sorted(casos, key=lambda c: hashlib.sha256(f"ioslandmarks:{c}".encode()).hexdigest())
    con = [c for c in orden if any(les_falta(filas[n]["codes"]) for n in casos[c])]
    sin = [c for c in orden if c not in set(con)]
    partes: dict[str, list[str]] = {"lectura": con[:CASOS_DE_LECTURA] + sin[:CASOS_DE_LECTURA]}
    con, sin = con[CASOS_DE_LECTURA:], sin[CASOS_DE_LECTURA:]
    for k, parte in enumerate(PARTES[1:4]):
        partes[parte] = con[k * len(con) // 3: (k + 1) * len(con) // 3]
    for parte in PARTES[1:4]:
        while sin and sum(len(casos[c]) for c in partes[parte]) < ARCADAS_POR_PARTE:
            partes[parte].append(sin.pop(0))
    partes["resto"] = sin
    return {p: sorted(n for c in partes[p] for n in casos[c]) for p in PARTES}


def huella(nombres: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(nombres)).encode()).hexdigest()


# ── La orden ────────────────────────────────────────────────────────────────────

def comprueba() -> None:
    for nombre, sha in SHA256.items():
        if fp.huella(ORIGEN / nombre, "sha256") != sha:
            raise SystemExit(f"⚠ {nombre} no es el fichero que se fijó; no sigo.")


def _revisa_una(nombre: str) -> tuple[str, dict[str, Any]]:
    with zipfile.ZipFile(ORIGEN / MALLAS) as zm, zipfile.ZipFile(ORIGEN / PUNTOS) as zp:
        try:
            return nombre, revisa(nombre, *lee_arcada(zm, nombre), puntos_de(zp, nombre))
        except NoEsDeFiar as exc:
            return nombre, {"case": nombre.split("_")[1], "codes": [],
                            "excluded": [f"no se puede leer: {exc}"]}


def convierte(nombre: str, destino: Path) -> None:
    with zipfile.ZipFile(ORIGEN / MALLAS) as zf:
        pos, tri, cara = lee_arcada(zf, nombre)
    destino.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destino / f"{nombre}.npz", pos=pos.astype(np.float32),
                        tri=tri.astype(np.int32), cara=cara, zocalo=fp.zocalo(pos, tri),
                        labels=fp.fdi_por_vertice(len(pos), tri, cara))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parte", choices=PARTES[:2], default="lectura")
    ap.add_argument("--procesos", type=int, default=6)
    args = ap.parse_args()
    comprueba()
    with ProcessPoolExecutor(args.procesos) as ex:
        revision = NPZ / "revision.json"
        if not revision.is_file():
            with zipfile.ZipFile(ORIGEN / MALLAS) as zf:
                nombres = sorted(Path(n).stem for n in zf.namelist() if n.endswith(".vtp"))
            filas = dict(ex.map(_revisa_una, nombres, chunksize=8))
            NPZ.mkdir(parents=True, exist_ok=True)
            revision.write_text(json.dumps({"source_sha256": SHA256, "arches": filas}, indent=1)
                                + "\n")
        filas = json.loads(revision.read_text())["arches"]
        partes = reparto(filas)
        for p in PARTES:
            faltan = sum(les_falta(filas[n]["codes"]) for n in partes[p])
            print(f"{p:10s} {len(partes[p]):4d} arcadas, {faltan} con dientes que faltan · "
                  f"{huella(partes[p])}")
        destino = NPZ / args.parte
        list(ex.map(convierte, partes[args.parte], [destino] * len(partes[args.parte])))
    print(f"→ {destino}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
