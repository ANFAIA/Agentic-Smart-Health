#!/usr/bin/env python
"""Poseidon3D: escaneos de arcadas con dientes que faltan, numerados por un clínico.

    uv run python scripts/fetch_poseidon3d.py
    uv run python scripts/fetch_poseidon3d.py --evaluacion-final

**Por qué existe.** Es el conjunto abierto que hacía falta para medir la numeración donde
falta un diente (`docs/research/numeracion-con-huecos.md`): 200 arcadas elegidas por sus
autores por tener piezas ausentes, apiñamiento o terceros molares, con el número de cada
diente. Y su licencia, CC BY 4.0, permite además entrenar y publicar los pesos.

Baja el zip de Zenodo, comprueba su huella y convierte cada arcada a npz sin extraer los 9 GB
de STL en texto: `pos` y `tri` como los lee nuestra ingesta (vértices deduplicados), y el
código FDI por cara (`cara`) y por vértice (`labels`), con `0` = encía.

⚠️ **Todas las mallas vienen cerradas con un zócalo**: el escaneo original prolongado en una
falda vertical hasta una base plana, como un modelo de ortodoncia. Un escaneo intraoral está
abierto por la encía, y de ese borde saca el pipeline hacia dónde muerden los dientes. Aquí se
marca qué caras son zócalo (`zocalo`), solo por geometría y sin mirar las etiquetas, y `carga`
devuelve el escaneo sin él.

⚠️ **Las etiquetas vienen en espejo.** Con el número que traen, casi todas las arcadas son la
imagen en el espejo de una boca: la derecha y la izquierda están cambiadas. No se puede saber si
lo que está al revés es la malla o el número, y para usarlas da igual, porque una boca y su
espejo son igual de posibles. Lo que no vale es mezclarlas. Aquí se deja la malla y se cambia de
lado el número (`en_espejo`), y el índice dice en qué arcadas se hizo.

- Por defecto convierte `train` y `validation`, 160 arcadas.
- `--evaluacion-final` convierte las 40 de los dos `test` de los autores. ⚠️ **Ya no están
  cerradas:** se abrieron el 2027-01-01 para medir una sola vez el modelo abierto.

⚠️ **Las etiquetas vienen en `pickle`, y abrir un pickle ajeno puede ejecutar código.** Se
leen con un cargador que rechaza cualquier clase o función: los de este conjunto son solo
listas, tuplas y números, y si algún día dejaran de serlo esto falla en vez de ejecutarlos.

Licencia y ficha: `docs/research/dataset-poseidon3d.md`. Nada de esto se versiona.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import pickle
import sys
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

RESUMEN_EN = "Fetches Poseidon3D (scans with missing teeth) and converts it to npz."
RAIZ = Path(__file__).resolve().parent.parent
for _paquete in ("ingestion-agents", "core-schemas"):
    sys.path.insert(0, str(RAIZ / f"packages/{_paquete}/src"))

URL = "https://zenodo.org/api/records/15608906/files/poseidon3d.zip/content"
MD5 = "44904dbb8d55ba6b48380eeca89933d6"  # el que publica Zenodo
SHA256 = "9b53515f841c63faf0a910066600094b7b7be387cea4cfd09a8786c28333440f"
ZIP = RAIZ / "data/raw/poseidon3d/poseidon3d.zip"
NPZ = RAIZ / "data/processed/poseidon3d-npz"

ABIERTAS = ("train", "validation")
CERRADAS = ("test-simple", "test-complex")
ENCIA = 17
# Cuadrantes en el orden en que el conjunto numera las posiciones, de la 1 a la 16: del último
# molar derecho al último izquierdo. Comprobado cara a cara contra los casos que traen además
# el código FDI: ninguna discrepancia. ⚠️ Eso dice qué número le ponen, no que el lado sea el
# bueno: ver `en_espejo`.
CUADRANTES = {"upper": (1, 2), "lower": (4, 3)}
LADO_CONTRARIO = {1: 2, 2: 1, 3: 4, 4: 3}
ARCADA = {"maxilla": "upper", "mandible": "lower"}

# El zócalo. La base es plana y mira al lado contrario de los dientes; la falda es vertical y
# sube desde ella. La encía casi nunca es vertical a menos de 2 grados en una zona amplia.
COSENO_PLANO = 0.995
SENO_VERTICAL = 0.03
AREA_MINIMA_BASE_MM2 = 20.0
GROSOR_BASE_MM = 0.2
BISEL_MM = 1.0
# Lo que ocupa un diente visto desde la mordida, comparado con otro de su boca. Un premolar ocupa
# algo más de la mitad que el 6; una muela de leche, hasta 0,87; y un 6, lo mismo que su 7.
COMO_UN_MOLAR = 0.9
MENOS_QUE_UN_MOLAR = 0.75
CORONA_MM = 5.0          # lo que se mira de cada diente, desde su punto más alto: la encía no entra


class CargadorSeguro(pickle.Unpickler):
    """Un `Unpickler` que no importa nada: solo listas, tuplas, diccionarios y números."""

    def find_class(self, modulo: str, nombre: str) -> Any:
        raise pickle.UnpicklingError(
            f"el pickle pide {modulo}.{nombre}; este conjunto solo trae números")


def carga_pickle(datos: bytes) -> Any:
    return CargadorSeguro(io.BytesIO(datos)).load()


def huella(ruta: Path, algoritmo: str) -> str:
    h = hashlib.new(algoritmo)
    with ruta.open("rb") as f:
        for trozo in iter(lambda: f.read(1 << 22), b""):
            h.update(trozo)
    return h.hexdigest()


def baja(destino: Path = ZIP) -> Path:
    """El zip, reanudable, y con su huella comprobada antes de darlo por bueno."""
    import requests

    if not destino.is_file():
        destino.parent.mkdir(parents=True, exist_ok=True)
        parcial = destino.with_suffix(".parcial")
        hecho = parcial.stat().st_size if parcial.is_file() else 0
        cabecera = {"Range": f"bytes={hecho}-"} if hecho else {}
        with requests.get(URL, headers=cabecera, stream=True, timeout=300) as r:
            r.raise_for_status()
            with parcial.open("ab" if r.status_code == 206 else "wb") as f:
                for trozo in r.iter_content(1 << 22):
                    f.write(trozo)
        parcial.replace(destino)
    if huella(destino, "sha256") != SHA256:
        raise SystemExit(f"⚠ {destino.name} no es el fichero que se fijó; no sigo.")
    return destino


def particion(zf: zipfile.ZipFile) -> dict[str, str]:
    """`{caso: conjunto}` de la partición de los autores."""
    salida: dict[str, str] = {}
    for linea in zf.read("data/split.txt").decode().split():
        nombre, casos = linea.split(":")
        salida.update(dict.fromkeys(casos.split(","), nombre))
    return salida


def codigo_de_posicion(posicion: int, arcada: str) -> int:
    """El código FDI de una posición del conjunto, de la 1 a la 16."""
    if not 1 <= posicion <= 16:
        raise ValueError(f"posición {posicion} fuera de 1-16")
    derecha, izquierda = CUADRANTES[arcada]
    return 10 * derecha + 9 - posicion if posicion <= 8 else 10 * izquierda + posicion - 8


def codigos_por_region(mapa: list[int], arcada: str) -> dict[int, int]:
    """`{región: FDI}`. `mapa[posición]` es la región que ocupa esa posición, o -1."""
    regiones = {int(r): codigo_de_posicion(p, arcada) for p, r in enumerate(mapa) if r >= 0}
    if len(regiones) != sum(r >= 0 for r in mapa):
        raise ValueError("una región ocupa dos posiciones")
    return regiones


def fdi_por_cara(regiones: list[int], mapa: list[int], arcada: str) -> np.ndarray:
    """El código FDI de cada cara; `0` = encía. Falla si alguna región no tiene número."""
    codigos = {ENCIA: 0, **codigos_por_region(mapa, arcada)}
    r = np.asarray(regiones, dtype=np.int64)
    sin_numero = sorted({int(x) for x in np.unique(r)} - set(codigos))
    if sin_numero:
        raise ValueError(f"las regiones {sin_numero} no tienen número de pieza")
    tabla = np.zeros(max(codigos) + 1, dtype=np.int16)
    for region, codigo in codigos.items():
        tabla[region] = codigo
    return tabla[r]


def fdi_por_vertice(n: int, tri: np.ndarray, cara: np.ndarray) -> np.ndarray:
    """El código que más caras del vértice llevan; en un empate, el menor (la encía primero)."""
    codigos = np.unique(cara)
    cuenta = np.zeros((n, len(codigos)), dtype=np.int32)
    columna = np.searchsorted(codigos, cara)
    for k in range(3):
        np.add.at(cuenta, (tri[:, k], columna), 1)
    return codigos[np.argmax(cuenta, axis=1)].astype(np.int16)


def giro(pos: np.ndarray, labels: np.ndarray, arcada: str) -> float:
    """El área con signo que encierra la arcada, en mm², vista desde los dientes.

    Se recorre de la derecha a la izquierda del paciente según los números y se cierra por
    detrás. El signo distingue una boca de su espejo sin ejes ni saber cómo está puesta la
    malla: en un paciente es negativo en la arcada superior y positivo en la inferior. Es un
    área y no una suma de ángulos porque los dientes apiñados van en zigzag. `pos` viene sin
    zócalo: hacia dónde muerden los dientes se saca de dónde queda la encía.
    """
    derecha, izquierda = CUADRANTES[arcada]
    orden = [10 * derecha + p for p in range(8, 0, -1)] + [10 * izquierda + p for p in range(1, 9)]
    presentes = set(np.unique(labels).tolist())
    centros = np.array([pos[labels == c].mean(axis=0) for c in orden if c in presentes])
    oclusal = pos[labels > 0].mean(axis=0) - pos[labels == 0].mean(axis=0)
    oclusal /= np.linalg.norm(oclusal)
    radios = centros[1:] - centros[0]
    return float(np.cross(radios[:-1], radios[1:]).sum(axis=0) @ oclusal / 2)


def en_espejo(pos: np.ndarray, labels: np.ndarray, arcada: str) -> bool:
    """Si, con sus números, la arcada es la imagen en el espejo de una boca."""
    return (giro(pos, labels, arcada) > 0) != (arcada == "lower")


def cambia_de_lado(codigos: np.ndarray) -> np.ndarray:
    """El mismo diente en el otro lado: 11 por 21, 36 por 46. La encía sigue siendo 0."""
    cuadrante, pieza = np.divmod(codigos, 10)
    tabla = np.array([0, *(LADO_CONTRARIO[q] for q in range(1, 5))], dtype=codigos.dtype)
    return np.where(codigos > 0, 10 * tabla[cuadrante] + pieza, 0).astype(codigos.dtype)


def planta(pos: np.ndarray, tri: np.ndarray, labels: np.ndarray) -> dict[int, float]:
    """Cuánto ocupa cada diente visto desde la mordida, en mm²: el contorno de su corona."""
    from analysis_agents.orientacion import marco_de_frente
    from scipy.spatial import ConvexHull

    centro, R, _, _ = marco_de_frente(pos, tri)
    Q = (pos - centro) @ R.T
    if np.median(Q[labels > 0, 2]) < np.median(Q[labels == 0, 2]):
        Q[:, 2] *= -1
    ocupa = {}
    for c in (int(c) for c in np.unique(labels) if c > 0):
        P = Q[labels == c]
        P = P[P[:, 2] > np.percentile(P[:, 2], 98) - CORONA_MM, :2]
        if len(P) > 3:
            ocupa[c] = float(ConvexHull(P, qhull_options="QJ").volume)    # en plano es el área
    return ocupa


def numeros_imposibles(ocupa: dict[int, float]) -> list[int]:
    """Los dientes que, por su tamaño, no pueden ser lo que dice su número.

    Pasa donde falta un premolar y los demás han cerrado el hueco: quien numera cuenta dientes, y el
    primer molar se queda con el 5. O al revés: una muela de leche en el sitio del 5 se lleva el 6,
    y el primer molar, el 7.
    """
    seis = [mm2 for c, mm2 in ocupa.items() if c % 10 == 6]
    el_de_la_boca = float(np.median(seis)) if seis else np.inf
    return sorted(c for c, mm2 in ocupa.items() if (
        c % 10 in (4, 5) and mm2 >= COMO_UN_MOLAR * el_de_la_boca
        or c % 10 == 5 and mm2 >= COMO_UN_MOLAR * ocupa.get(c + 1, np.inf)     # el 6 de su lado
        or c % 10 == 6 and c - 1 not in ocupa
        and mm2 < MENOS_QUE_UN_MOLAR * ocupa.get(c + 1, 0.0)))


def _componentes(n_vertices: int, tri: np.ndarray, caras: np.ndarray) -> np.ndarray:
    """La componente de cada una de `caras`, unidas por vértices compartidos."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    k, t = len(caras), tri[caras]
    grafo = coo_matrix((np.ones(3 * k, dtype=np.int8), (np.repeat(np.arange(k), 3),
                                                        k + t.ravel())),
                       shape=(k + n_vertices, k + n_vertices))
    return connected_components(grafo, directed=False)[1][:k]


def _eje_de_base(centros: np.ndarray, u: np.ndarray, area: np.ndarray) -> np.ndarray:
    """La dirección, hacia fuera, de las caras coplanarias que suman más área."""
    _, grupo = np.unique(np.round(u * 20).astype(np.int64), axis=0, return_inverse=True)
    grupo = grupo.ravel()
    mejor, eje = -1.0, np.array([0.0, 0.0, -1.0])
    for g in np.argsort(-np.bincount(grupo, weights=area))[:12]:
        v = (u[grupo == g] * area[grupo == g, None]).sum(axis=0)
        v /= np.linalg.norm(v)
        for _ in range(3):
            m = u @ v > COSENO_PLANO
            d = np.round(centros[m] @ v / 0.1).astype(np.int64)
            suma = np.bincount(d - d.min(), weights=area[m])
            capa = np.flatnonzero(m)[np.abs(d - d.min() - np.argmax(suma)) <= 1]
            v = (u[capa] * area[capa, None]).sum(axis=0)
            v /= np.linalg.norm(v)
        if suma.max() > mejor:
            mejor, eje = float(suma.max()), v
    return eje


def zocalo(pos: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Qué caras son zócalo o quedan sueltas al quitarlo. Solo geometría, sin etiquetas.

    Semillas: los trozos planos que miran hacia fuera de la base, estén a la altura que estén.
    Crece por caras verticales y por el canto de la base, unidas por vértices. De lo que queda
    solo se conserva la pieza mayor, que es el escaneo. Sin base no se quita nada.
    """
    pos = np.asarray(pos, dtype=np.float64)
    a = pos[tri[:, 1]] - pos[tri[:, 0]]
    n = np.cross(a, pos[tri[:, 2]] - pos[tri[:, 0]])
    largo = np.linalg.norm(n, axis=1)
    u = np.divide(n, largo[:, None], out=np.zeros_like(n), where=largo[:, None] > 1e-12)
    area = largo / 2
    eje = _eje_de_base(pos[tri].mean(axis=1), u, area)
    altura = (pos @ eje)[tri]
    semilla = np.zeros(len(tri), dtype=bool)
    canto = np.zeros(len(tri), dtype=bool)
    planas = np.flatnonzero(u @ eje > COSENO_PLANO)
    if len(planas):
        comp = _componentes(len(pos), tri, planas)
        for c in np.flatnonzero(np.bincount(comp, weights=area[planas]) >= AREA_MINIMA_BASE_MM2):
            f = planas[comp == c]
            nivel = np.median(altura[f])
            if np.percentile(np.abs(altura[f] - nivel), 95) <= GROSOR_BASE_MM:
                semilla[f] = True
                canto |= np.abs(altura - nivel).min(axis=1) < BISEL_MM
    fuera = np.zeros(len(tri), dtype=bool)
    if not semilla.any():
        return fuera
    candidatas = np.flatnonzero(semilla | canto | (np.abs(u @ eje) < SENO_VERTICAL))
    comp = _componentes(len(pos), tri, candidatas)
    fuera[candidatas[np.isin(comp, np.unique(comp[semilla[candidatas]]))]] = True
    resto = np.flatnonzero(~fuera)
    comp = _componentes(len(pos), tri, resto)
    fuera[resto[comp != np.argmax(np.bincount(comp, weights=area[resto]))]] = True
    return fuera


def sin_zocalo(pos: np.ndarray, tri: np.ndarray, cara: np.ndarray, fuera: np.ndarray
               ) -> dict[str, np.ndarray]:
    """Lo que queda de una arcada al quitar las caras `fuera`, con sus vértices renumerados."""
    usados, nuevas = np.unique(tri[~fuera], return_inverse=True)
    nuevas = nuevas.reshape(-1, 3).astype(np.int32)
    return {"pos": pos[usados], "tri": nuevas, "cara": cara[~fuera],
            "labels": fdi_por_vertice(len(usados), nuevas, cara[~fuera])}


def carga(ruta: Path, con_zocalo: bool = False) -> dict[str, np.ndarray]:
    """`pos`, `tri`, `labels` y `cara` de una arcada, sin el zócalo salvo que se pida."""
    with np.load(ruta) as z:
        pos, tri, cara, labels, fuera = (z[k] for k in ("pos", "tri", "cara", "labels", "zocalo"))
    if con_zocalo or not fuera.any():
        return {"pos": pos, "tri": tri, "cara": cara, "labels": labels}
    return sin_zocalo(pos, tri, cara, fuera)


def convierte(zip_: Path, caso: str, conjunto: str, destino: Path) -> dict[str, Any]:
    """Un caso a npz. Devuelve su entrada del índice; `codigos` vacío si no trae números."""
    from ingestion_agents.mesh_agent import parse_stl

    with zipfile.ZipFile(zip_) as zf:
        stl = next(n for n in zf.namelist()
                   if n.startswith(f"data/{caso}/") and n.endswith(".stl"))
        nombre = next(k for k in ARCADA if k in stl)
        arcada = ARCADA[nombre]
        regiones = carga_pickle(zf.read(f"data/{caso}/{caso}_REGIONS_FACES_{nombre}.pkl"))
        mapa = list(carga_pickle(zf.read(f"data/{caso}/{caso}_MAPPING_{nombre}.pkl")))
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "malla.stl"
            ruta.write_bytes(zf.read(stl))
            malla = parse_stl(ruta)
    pos, tri = malla["positions"], np.asarray(malla["faces"], dtype=np.int32)
    if len(regiones) != len(tri):
        raise ValueError(f"{caso}: {len(regiones)} etiquetas y {len(tri)} caras")
    fila: dict[str, Any] = {"case": caso, "split": conjunto, "arch": arcada,
                            "vertices": len(pos), "faces": len(tri), "codes": []}
    try:
        cara = fdi_por_cara(regiones, mapa, arcada)
    except ValueError as exc:
        return {**fila, "excluded": str(exc)}
    fuera = zocalo(pos, tri)
    fila["base_faces"] = int(fuera.sum())
    labels = fdi_por_vertice(len(pos), tri, cara)
    escaneo = np.unique(tri[~fuera])
    fila["mirrored"] = en_espejo(pos[escaneo], labels[escaneo], arcada)
    if fila["mirrored"]:
        cara, labels = cambia_de_lado(cara), cambia_de_lado(labels)
    fila["codes"] = sorted({int(c) for c in np.unique(cara)} - {0})
    destino.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destino / f"{caso}_{arcada}.npz", pos=pos.astype(np.float32), tri=tri,
                        cara=cara, labels=labels, zocalo=fuera)
    return fila


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evaluacion-final", action="store_true",
                    help="Convierte las 40 arcadas de test. Están cerradas: solo para medir "
                         "una vez un modelo ya elegido.")
    ap.add_argument("--procesos", type=int, default=8)
    args = ap.parse_args()
    zip_ = baja()
    with zipfile.ZipFile(zip_) as zf:
        casos = particion(zf)
    quiero = CERRADAS if args.evaluacion_final else ABIERTAS
    destino = NPZ / ("test" if args.evaluacion_final else "abiertas")
    tareas = sorted((c, s) for c, s in casos.items() if s in quiero)
    with ProcessPoolExecutor(args.procesos) as ex:
        filas = list(ex.map(convierte, [zip_] * len(tareas), [c for c, _ in tareas],
                            [s for _, s in tareas], [destino] * len(tareas)))
    (destino / "indice.json").write_text(
        json.dumps({"source_sha256": SHA256, "arches": filas}, indent=1) + "\n")
    fuera = [f for f in filas if "excluded" in f]
    for f in fuera:
        print(f"⚠ {f['case']} ({f['arch']}) fuera: {f['excluded']}")
    print(f"→ {destino}: {len(filas) - len(fuera)} arcadas de {len(filas)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
