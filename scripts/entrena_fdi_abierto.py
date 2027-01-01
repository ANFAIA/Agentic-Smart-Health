#!/usr/bin/env python
"""Entrenar el modelo que numera dientes solo con Poseidon3D, para poder publicar sus pesos.

    ~/.venvs/dental-gpu/bin/python scripts/entrena_fdi_abierto.py prepara
    ~/.venvs/dental-gpu/bin/python scripts/entrena_fdi_abierto.py entrena --receta firme \\
        --parte con-test --epocas 600 --semilla 0 --salida SEMILLA-0.pt --reanuda
    ~/.venvs/dental-gpu/bin/python scripts/entrena_fdi_abierto.py cierra SEMILLA-*.pt \\
        --version abierto-2 --salida data/processed/a3-checkpoints/fdi-abierto-2.pt

**Por qué existe.** C3 aprendió de Teeth3DS+, que es CC BY-NC-ND: sus pesos no se pueden publicar.
Poseidon3D es CC BY 4.0. Este script no lee nada de Teeth3DS+: ni pesos de partida, ni poses, ni
constantes. Ver `docs/research/modelo-fdi-abierto.md`.

**Qué es igual que en C3 y qué no.** La red es la misma (`segmentar_fdi.Net`, entrada de normales).
Cambia lo que se le enseña: hay nueve veces menos arcadas, así que cada vez que ve una es distinta.
`muestra` dice cómo. Y todas entran ya puestas en la misma pose (`orientacion.marco_de_frente`), con
lo que no hacen falta arcadas de referencia para usar el modelo.

**El reparto.** De las 159 arcadas abiertas y numeradas quedan fuera las dos del caso de ejemplo
(`EJEMPLO`). De las otras 157, una de cada cuatro sirve para elegir la receta (`elegir`) y el resto
para entrenarla (`entrenar`). `abierto-1` se entrenó con las 157 (`todas`) y se midió con las 39 de
los dos `test` de los autores (`test`). Ya no sirven para medir, así que los siguientes aprenden
también de ellas, y de las 196 se quitan las 15 que el experto numeró mal (`CORRIDAS`): 181
(`con-test`).

**Cada muestra depende solo de la semilla, la época y la arcada**, no de lo que se hizo antes: así
el entrenamiento se puede cortar y seguir otro día (`--minutos`, `--reanuda`). Repetirlo da un
modelo equivalente, no los mismos pesos: la tarjeta gráfica redondea distinto, y la red elige al
azar por dónde empieza a muestrear sin que se pueda fijar.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np

RESUMEN_EN = "Trains the openly licensed scanner FDI model on Poseidon3D only."
RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))

from analysis_agents.margen_metricas import area_por_vertice  # noqa: E402
from analysis_agents.orientacion import marco_de_frente  # noqa: E402


def _carga(nombre: str):  # type: ignore[no-untyped-def]
    if nombre in sys.modules:
        return sys.modules[nombre]
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / f"scripts/{nombre}.py")
    assert spec and spec.loader
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = modulo
    spec.loader.exec_module(modulo)
    return modulo


bh = _carga("benchmark_huecos")
fp = bh.fp

SALIDA = RAIZ / "data/processed/modelo-fdi-abierto"
CACHE = SALIDA / "cache"
# Con ellas se hizo el paciente del caso de ejemplo: el modelo lo tiene que numerar sin conocerlas.
EJEMPLO = ("000101_lower", "000128_upper")
# Las que el experto numeró mal: falta un premolar, los demás cerraron el hueco y el primer molar
# lleva el número del 5, o una muela de leche lleva el del 6. Las señala `fp.numeros_imposibles`, y
# `prepara` lo comprueba. Enseñarían justo lo que el modelo no tiene que hacer: contar dientes.
CORRIDAS = ("000009_lower", "000011_upper", "000021_upper", "000049_lower", "000124_upper",
            "000125_lower", "000127_lower", "000136_upper", "000141_lower", "000142_lower",
            "000144_upper", "000155_upper", "000160_lower", "000168_lower", "999988_upper")
FRACCION_ELEGIR = 1 / 4
PARTES = ("entrenar", "elegir", "todas")
# Viajan dentro del fichero de pesos: quien lo use tiene que citar a los autores de los datos.
LICENCIA = "CC-BY-4.0"
CITA = ("Trained on a modified copy of Poseidon3D, by Tibor Kubík and Michal Španěl (CC BY 4.0). "
        "T. Kubík and M. Španěl, LMVSegRNN and Poseidon3D: Addressing Challenging Teeth "
        "Segmentation Cases in 3D Dental Surface Orthodontic Scans, Bioengineering 11(10), 1014, "
        "2024. doi:10.3390/bioengineering11101014. Data: https://zenodo.org/records/15608906")
# Cuándo no hay que fiarse de lo que ve el modelo (`denticion.Limites`). Viajan con los pesos.
LIMITES = {"encia": 0.12, "numero": 0.6, "tamano": 1.8}
# Encía y los 32 códigos permanentes, en el orden de las salidas del modelo.
CODIGOS = [0, *(10 * q + p for q in range(1, 5) for p in range(1, 9))]
PESO_MAXIMO = 50.0       # tope del peso de una clase rara
PASO_ARCO_MM = 0.25
CONTACTO_MM = 5.0        # a partir de aquí, el diente de al lado no cuenta
SURCO_MM = 1.0           # la encía pegada a un diente se va con él: sin diente no hay surco


# ── El reparto ──────────────────────────────────────────────────────────────────

def reparto(filas: list[dict[str, Any]]) -> dict[str, list[str]]:
    """`entrenar`, `elegir` y `todas`, con la misma proporción de arcadas con hueco y de maxilares.

    El orden sale de un sha256 del nombre, así que cualquiera lo rehace.
    """
    grupos: dict[tuple[str, bool], list[str]] = defaultdict(list)
    for f in filas:
        if bh.nombre(f) in EJEMPLO:
            continue
        hueco = any(bh.tipo_de_cuadrante(p) == "gap"
                    for p in bh.cuadrantes_de(f["codes"], f["arch"]).values())
        grupos[f["arch"], hueco].append(bh.nombre(f))
    partes: dict[str, list[str]] = {p: [] for p in PARTES}
    for grupo in grupos.values():
        orden = sorted(grupo, key=lambda c: hashlib.sha256(f"abierto:{c}".encode()).hexdigest())
        corte = round(FRACCION_ELEGIR * len(orden))
        partes["elegir"] += orden[:corte]
        partes["entrenar"] += orden[corte:]
        partes["todas"] += orden
    return {p: sorted(v) for p, v in partes.items()}


def huella(nombres: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(nombres)).encode()).hexdigest()


def arcadas_de(parte: str) -> list[str]:
    abiertas = reparto(bh.arcadas_abiertas())
    if parte in abiertas:
        return abiertas[parte]
    test = [bh.nombre(f) for f in bh.arcadas_de_indice(fp.NPZ / "test")]
    return sorted(test if parte == "test" else {*abiertas["todas"], *test} - set(CORRIDAS))


def ruta_de(caso: str) -> Path:
    """La malla de una arcada, abierta o de los `test`."""
    abierta = bh.ABIERTAS / f"{caso}.npz"
    return abierta if abierta.is_file() else fp.NPZ / "test" / abierta.name


# ── Una arcada, lista para entrenar ─────────────────────────────────────────────

def _recorrido(codigos: list[int], arcada: str) -> list[int]:
    """Los códigos presentes en el orden en que se recorre el arco."""
    derecha, izquierda = fp.CUADRANTES[arcada]
    orden = [10 * derecha + p for p in range(8, 0, -1)] + [10 * izquierda + p for p in range(1, 9)]
    return [c for c in orden if c in set(codigos)]


def linea_del_arco(centros: np.ndarray) -> np.ndarray:
    """La curva suave que pasa cerca de los centros de los dientes, en planta, cada 0,25 mm.

    Un polinomio por coordenada y no un trazador que pase por todos: los dientes apiñados van en
    zigzag. Se prolonga en recta por los dos lados, donde siguen las muelas.
    """
    t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(centros, axis=0), axis=1))]
    grado = min(5, len(centros) - 2) if len(centros) > 3 else 1
    fino = np.linspace(0.0, t[-1], 400)
    u, v = t / t[-1], fino / t[-1]
    curva = np.c_[np.polyval(np.polyfit(u, centros[:, 0], grado), v),
                  np.polyval(np.polyfit(u, centros[:, 1], grado), v)]
    ini, fin = curva[0] - curva[8], curva[-1] - curva[-9]
    curva = np.r_[[curva[0] + 25 * ini / np.linalg.norm(ini)], curva,
                  [curva[-1] + 25 * fin / np.linalg.norm(fin)]]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(curva, axis=0), axis=1))]
    pasos = np.arange(0.0, s[-1], PASO_ARCO_MM)
    return np.c_[np.interp(pasos, s, curva[:, 0]), np.interp(pasos, s, curva[:, 1])]


def _difunde(x: np.ndarray, aristas: np.ndarray, veces: int) -> np.ndarray:
    """Media con los vecinos de la malla, `veces` veces, y otra vez a longitud uno."""
    from scipy.sparse import coo_matrix, diags

    n = len(x)
    i, j = np.r_[aristas[:, 0], aristas[:, 1]], np.r_[aristas[:, 1], aristas[:, 0]]
    A = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    A = A + diags(np.ones(n))
    A = diags(1.0 / np.asarray(A.sum(axis=1)).ravel()) @ A
    for _ in range(veces):
        x = A @ x
    return np.asarray(x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9))


def reborde(pos: np.ndarray, aristas: np.ndarray, diente: np.ndarray) -> np.ndarray:
    """Dónde quedaría cada vértice de diente si no hubiera dientes: la encía, cerrada.

    Una membrana tensa entre los márgenes de encía de los dos lados. Es lo que se usa para fabricar
    un hueco: un reborde que ha cicatrizado no es un agujero en la malla.
    """
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import splu

    n = len(pos)
    i, j = np.r_[aristas[:, 0], aristas[:, 1]], np.r_[aristas[:, 1], aristas[:, 0]]
    A = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    L = (diags(np.asarray(A.sum(axis=1)).ravel()) - A).tocsr()
    d = np.flatnonzero(diente)
    # Un pelo de ancla a su sitio: una corona suelta, sin encía alrededor, no tendría solución.
    dentro = (L[d][:, d] + diags(np.full(len(d), 1e-6))).tocsc()
    fuera = -(L[d][:, np.flatnonzero(~diente)] @ pos[~diente]) + 1e-6 * pos[d]
    salida = pos.copy()
    salida[d] = splu(dentro).solve(np.asarray(fuera))
    return salida


def _normales(pos: np.ndarray, tri: np.ndarray, como: np.ndarray) -> np.ndarray:
    """Normales por vértice de una malla deformada, con el sentido de las de `como`."""
    n = np.zeros_like(pos)
    c = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    for k in range(3):
        np.add.at(n, tri[:, k], c)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return n if float((n * como).sum()) > 0 else -n


@dataclass(frozen=True)
class Arcada:
    """Una arcada lista para entrenar, en su marco: lateral, delante, mordida; en mm."""

    nombre: str
    pos: np.ndarray
    nrm: np.ndarray
    suave: np.ndarray      # las normales de la misma superficie, alisada
    y: np.ndarray          # código FDI por vértice
    dueno: np.ndarray      # lo mismo, con la encía pegada a cada diente
    area: np.ndarray
    a_diente: np.ndarray   # mm hasta el diente más cercano; 0 en los dientes
    s: np.ndarray          # mm recorridos sobre la línea del arco
    r: np.ndarray          # mm a un lado u otro de ella
    linea: np.ndarray
    orden: np.ndarray      # los códigos presentes, en el orden del recorrido
    extremos: np.ndarray   # dónde empieza y acaba cada uno, en `s`
    vecinos: np.ndarray    # mm hasta el diente de delante y el de detrás
    plano: np.ndarray      # dónde caería cada vértice sin dientes
    n_plano: np.ndarray
    hondo: np.ndarray      # mm desde ahí hasta la encía que no cambia
    encoge: np.ndarray     # qué parte de su área le queda ahí
    base_pos: np.ndarray   # la base con la que venía cerrada la malla
    base_nrm: np.ndarray

    @property
    def arcada(self) -> str:
        return self.nombre.split("_")[1]


def arcada_lista(nombre: str, V: np.ndarray, tri: np.ndarray, y: np.ndarray, N: np.ndarray,
                 base: tuple[np.ndarray, np.ndarray] | None = None) -> Arcada:
    """Calcula una vez lo que `muestra` necesita de una arcada. `N` son sus normales, y `base` los
    vértices y las normales de la base que cerraba la malla."""
    from scipy.spatial import cKDTree

    V, y = np.asarray(V, dtype=np.float64), np.asarray(y, dtype=np.int64)
    centro, R, _, _ = marco_de_frente(V, tri)
    pos, nrm = (V - centro) @ R.T, np.asarray(N, dtype=np.float64) @ R.T
    aristas = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]),
                                axis=1), axis=0)
    area, diente = area_por_vertice(pos, tri), y > 0
    orden = _recorrido([int(c) for c in np.unique(y[diente])], nombre.split("_")[1])
    linea = linea_del_arco(np.array([np.average(pos[y == c, :2], axis=0, weights=area[y == c])
                                     for c in orden]))
    d, k = cKDTree(linea).query(pos[:, :2])
    tangente = np.gradient(linea, axis=0)
    v = pos[:, :2] - linea[k]
    s = k * PASO_ARCO_MM
    dientes = np.flatnonzero(diente)
    a_diente, cual = cKDTree(pos[dientes]).query(pos)
    dueno = np.where(a_diente < SURCO_MM, y[dientes[cual]], 0)
    vecinos = np.full((len(pos), 2), np.inf)
    for i, c in enumerate(orden):
        suyo = np.flatnonzero(dueno == c)
        for lado, j in enumerate((i - 1, i + 1)):
            if 0 <= j < len(orden):
                vecinos[suyo, lado] = cKDTree(pos[y == orden[j]]).query(
                    pos[suyo], distance_upper_bound=CONTACTO_MM)[0]
    plano = reborde(pos, aristas, dueno > 0)
    hondo = np.zeros(len(pos))
    hondo[dueno > 0] = cKDTree(pos[dueno == 0]).query(plano[dueno > 0])[0]
    enteros = {"y": y, "dueno": dueno, "orden": np.array(orden)}
    reales = {
        "pos": pos, "nrm": nrm, "suave": _difunde(nrm, aristas, 10), "area": area,
        "a_diente": a_diente, "s": s,
        "r": d * np.sign(tangente[k, 0] * v[:, 1] - tangente[k, 1] * v[:, 0]),
        "linea": linea, "extremos": np.array([np.percentile(s[y == c], [3, 97]) for c in orden]),
        "vecinos": vecinos, "plano": plano, "hondo": hondo,
        "n_plano": _difunde(_normales(plano, tri, nrm), aristas, 4),
        "encoge": np.clip(area_por_vertice(plano, tri) / np.maximum(area, 1e-9), 0.0, 1.0),
        "base_pos": np.zeros((0, 3)) if base is None else (base[0] - centro) @ R.T,
        "base_nrm": np.zeros((0, 3)) if base is None else base[1] @ R.T}
    return Arcada(nombre, **{n: x.astype(np.int16) for n, x in enteros.items()},
                  **{n: x.astype(np.float32) for n, x in reales.items()})


def prepara_arcada(caso: str) -> str:
    """Deja una arcada lista en `CACHE`, para no repetir el cálculo en cada época."""
    destino = CACHE / f"{caso}.npz"
    if destino.is_file():
        return caso
    m = fp.carga(ruta_de(caso))
    tri = m["tri"].astype(np.int64)
    # Las normales, con la misma función con que se calculan al usar el modelo.
    normales = _carga("segmentar_fdi").normales_vtk
    with np.load(ruta_de(caso)) as z:
        pos, todas, zocalo = z["pos"], z["tri"].astype(np.int64), z["zocalo"]
    solo_base = np.setdiff1d(todas[zocalo], todas[~zocalo])
    a = arcada_lista(caso, m["pos"], tri, m["labels"], normales(m["pos"], tri),
                     (pos[solo_base].astype(np.float64), normales(pos, todas)[solo_base]))
    CACHE.mkdir(parents=True, exist_ok=True)
    temporal = destino.with_suffix(".tmp.npz")
    np.savez(temporal, **{f.name: getattr(a, f.name) for f in fields(Arcada)
                          if f.name != "nombre"})
    temporal.replace(destino)
    return caso


def lee_arcada(caso: str) -> Arcada:
    with np.load(CACHE / f"{caso}.npz") as z:
        return Arcada(caso, **{f.name: z[f.name] for f in fields(Arcada) if f.name != "nombre"})


# ── Cada vez que se ve una arcada, es otra ──────────────────────────────────────

@dataclass(frozen=True)
class Receta:
    """Qué se le cambia a una arcada cada vez que se entrena con ella. Cero, o `None`: nada."""

    escala_mm: float | None = None   # entre cuánto se dividen los mm; None, la arcada a talla 1
    solo_su_arcada: bool = False     # la pérdida mira solo los 16 códigos posibles
    espejo: float = 0.0              # probabilidad de verla en el espejo, con los números cambiados
    giro: float = 15.0               # grados, sobre un eje cualquiera
    planta: float = 0.0              # grados de más en planta: donde más se equivoca el marco
    escala: float = 0.05             # ± fracción, toda por igual
    estira: float = 0.0              # ± fracción, cada eje por su cuenta
    hueco: float = 0.0               # probabilidad, por cuadrante, de quitar un diente
    corto: float = 0.0               # probabilidad, por cuadrante, de quitar los del fondo
    mueve: float = 0.0               # grados que se tuerce cada diente, desviación típica
    recorta: float = 0.0             # probabilidad de que el escaneo traiga menos encía
    densidad: float = 0.0            # de 0 a 1: cuánto cambia dónde están los puntos
    menos_puntos: float = 0.0        # hasta qué fracción se quitan puntos
    normales: float = 0.0            # ruido de las normales, y cuánto se alisan
    base: float = 0.0                # probabilidad de verla cerrada con su base, que es encía


RECETAS: dict[str, Receta] = {
    # La receta con la que se entrenó C2 (y C3), tal cual, sobre estos datos.
    "c2": Receta(),
    # Lo que sale gratis: la misma boca en el espejo, los milímetros y los códigos de su arcada.
    "base": Receta(escala_mm=40.0, solo_su_arcada=True, espejo=0.5),
    "huecos": Receta(escala_mm=40.0, solo_su_arcada=True, espejo=0.5, hueco=0.35, corto=0.1),
    "todo": Receta(escala_mm=40.0, solo_su_arcada=True, espejo=0.5, estira=0.08, hueco=0.35,
                   corto=0.1, mueve=4.0, recorta=0.5, densidad=1.0, menos_puntos=0.4,
                   normales=1.0),
    # Y lo que falla con `todo`: una malla cerrada con una base y una arcada mal puesta de frente.
    "firme": Receta(escala_mm=40.0, solo_su_arcada=True, espejo=0.5, planta=25.0, estira=0.08,
                    hueco=0.35, corto=0.1, mueve=4.0, recorta=0.5, densidad=1.0,
                    menos_puntos=0.4, normales=1.0, base=0.15),
}

# Qué pieza se quita, de la 1 a la 7, y cuánto se cierra el hueco. En las arcadas abiertas el que
# más falta es el primer molar, con el hueco a medio cerrar, y después el segundo premolar, casi
# siempre cerrado del todo.
PIEZA_QUE_FALTA = np.array([0.06, 0.10, 0.06, 0.18, 0.26, 0.24, 0.10])
SE_CIERRA_DEL_TODO = np.array([0.2, 0.5, 0.5, 0.5, 0.7, 0.1, 0.1])
PARED_MM = 0.8          # lo que tarda en caer la pared del diente que queda junto a un hueco
REABSORBE_MM = 3.0      # cuánto puede bajar el reborde de un hueco
DESLIZA_MM = (8.0, 18.0)   # hasta aquí la encía va con los dientes, y desde aquí no se mueve
PARTE_DE_BASE = (0.05, 0.5)   # de los puntos: una base puede venir con pocos vértices o muchos


def quita_dientes(a: Arcada, rng: np.random.Generator, receta: Receta) -> dict[int, float]:
    """`código → cuánto se cierra su hueco`, de 0 a 1. Los del fondo se quitan sin cerrar nada."""
    fuera: dict[int, float] = {}
    presentes = {int(c) for c in a.orden}
    for q in fp.CUADRANTES[a.arcada]:
        suyos = sorted(c % 10 for c in presentes if c // 10 == q)
        azar = rng.random()
        if azar < receta.hueco:
            posibles = [p for p in suyos if p < 8 and p < suyos[-1]]
            if posibles:
                pesos = PIEZA_QUE_FALTA[np.array(posibles) - 1]
                p = int(rng.choice(posibles, p=pesos / pesos.sum()))
                cierra = rng.random() < SE_CIERRA_DEL_TODO[p - 1]
                fuera[10 * q + p] = float(rng.uniform(0.85, 1.0) if cierra else rng.uniform(0, 0.8))
        elif azar < receta.hueco + receta.corto and len(suyos) > 4:
            for p in suyos[-int(rng.integers(1, 3)):]:
                fuera[10 * q + p] = 0.0
    return fuera


def _sin_dientes(a: Arcada, v: np.ndarray, fuera: dict[int, float], baja: float
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Posición, normal y código de los vértices `v` cuando faltan los dientes de `fuera`."""
    pos, nrm, y = a.pos[v].astype(np.float64), a.nrm[v].astype(np.float64), a.y[v].astype(np.int64)
    for c in fuera:
        m = np.flatnonzero(a.dueno[v] == c)
        if not len(m):
            continue
        pared = _pared(a, v[m], c, fuera)[:, None]
        pos[m] = a.plano[v[m]] * (1 - pared) + pos[m] * pared
        # El reborde de un hueco viejo queda más bajo, menos junto a los dientes que quedan.
        pos[m, 2] -= baja * (1 - pared[:, 0]) * (1 - np.exp(-a.hondo[v[m]] / 2.0))
        n = a.n_plano[v[m]] * (1 - pared) + nrm[m] * pared
        nrm[m] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        y[m] = 0
    return pos, nrm, y


def _pared(a: Arcada, v: np.ndarray, codigo: int, fuera: dict[int, float]) -> np.ndarray:
    """De 0 a 1: cuánto de cada vértice de un diente quitado es pared del diente de al lado."""
    i = int(np.flatnonzero(a.orden == codigo)[0])
    cerca = np.full(len(v), np.inf)
    for lado, j in enumerate((i - 1, i + 1)):
        if 0 <= j < len(a.orden) and int(a.orden[j]) not in fuera:
            cerca = np.minimum(cerca, a.vecinos[v, lado])
    return np.exp(-cerca / PARED_MM)


def _cierra_huecos(a: Arcada, v: np.ndarray, pos: np.ndarray, nrm: np.ndarray,
                   fuera: dict[int, float]) -> tuple[np.ndarray, np.ndarray]:
    """Lleva hacia delante los dientes de detrás de cada hueco, a lo largo del arco."""
    s = a.s[v].astype(np.float64)
    medio = float(np.mean([a.extremos[a.orden % 10 <= 2].mean()])) if (
        a.orden % 10 <= 2).any() else float(a.s.mean())
    nueva = s.copy()
    for c, cierra in fuera.items():
        ini, fin = a.extremos[int(np.flatnonzero(a.orden == c)[0])].astype(float)
        hacia_el_final = (ini + fin) / 2 > medio
        dentro = np.clip((s - ini) / max(fin - ini, 1e-6), 0.0, 1.0)
        nueva += cierra * (fin - ini) * (-dentro if hacia_el_final else 1 - dentro)
    desliza = np.clip((DESLIZA_MM[1] - np.abs(a.r[v])) / (DESLIZA_MM[1] - DESLIZA_MM[0]), 0, 1)
    nueva = s + (nueva - s) * desliza
    if np.allclose(nueva, s):
        return pos, nrm
    eje = np.arange(len(a.linea)) * PASO_ARCO_MM
    t = np.gradient(a.linea.astype(np.float64), axis=0)
    angulo = np.unwrap(np.arctan2(t[:, 1], t[:, 0]))

    def punto(donde: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g = np.interp(donde, eje, angulo)
        base = np.c_[np.interp(donde, eje, a.linea[:, 0]), np.interp(donde, eje, a.linea[:, 1])]
        return base + a.r[v][:, None] * np.c_[-np.sin(g), np.cos(g)], g

    (antes, g0), (despues, g1) = punto(s), punto(nueva)
    pos, giro = pos.copy(), g1 - g0
    pos[:, :2] += despues - antes
    co, se = np.cos(giro), np.sin(giro)
    nrm = np.c_[co * nrm[:, 0] - se * nrm[:, 1], se * nrm[:, 0] + co * nrm[:, 1], nrm[:, 2]]
    return pos, nrm


def gira(eje: int, grados: float) -> np.ndarray:
    """Giro sobre uno de los tres ejes: lateral, delante o mordida."""
    i, j = (k for k in range(3) if k != eje)
    c, s = math.cos(math.radians(grados)), math.sin(math.radians(grados))
    G = np.eye(3)
    G[i, i], G[i, j], G[j, i], G[j, j] = c, -s, s, c
    return G


def giro_al_azar(rng: np.random.Generator, grados: float) -> np.ndarray:
    """Giro de ángulo uniforme en ±`grados` sobre un eje cualquiera."""
    eje = rng.normal(size=3)
    eje /= np.linalg.norm(eje)
    g = math.radians(rng.uniform(-grados, grados))
    k = np.array([[0, -eje[2], eje[1]], [eje[2], 0, -eje[0]], [-eje[1], eje[0], 0]])
    return np.asarray(np.eye(3) + math.sin(g) * k + (1 - math.cos(g)) * k @ k)


def _pesos(a: Arcada, rng: np.random.Generator, receta: Receta, fuera: dict[int, float]
           ) -> np.ndarray:
    """Con qué peso entra cada vértice en la muestra. Cero es que no está."""
    w = np.ones(len(a.y))
    for c in fuera:
        m = np.flatnonzero(a.dueno == c)
        pared = _pared(a, m, c, fuera)
        w[m] = a.encoge[m] * (1 - pared) + pared
    if rng.random() < receta.recorta:
        # Hasta dónde llega el escaneo por la encía, distinto a cada lado.
        tope = rng.uniform(3.0, 14.0) * (1 + 0.4 * np.sin(a.s / rng.uniform(8, 25)
                                                          + rng.uniform(0, 2 * np.pi)))
        w[a.a_diente > tope] = 0.0
    if receta.densidad:
        # Unos escáneres reparten los vértices por igual y otros los juntan donde hay relieve.
        w *= (a.area / max(float(a.area.mean()), 1e-9)) ** (receta.densidad * rng.random())
        ondas = rng.normal(size=(3, 3)) / 12.0
        fase = (a.pos @ ondas.T + rng.uniform(0, 2 * np.pi, 3)).astype(np.float64)
        w *= np.exp(receta.densidad * rng.uniform(0, 0.6) * np.sin(fase).sum(axis=1))
    return w


def muestra(a: Arcada, rng: np.random.Generator, receta: Receta, puntos: int
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(posiciones, normales, clase)` de una versión al azar de la arcada.

    Se decide primero qué le falta y qué vértices entran, y solo se calcula sobre esos.
    """
    fuera = quita_dientes(a, rng, receta)
    con_base = receta.base > 0 and len(a.base_pos) > 0 and rng.random() < receta.base
    # La base sale del borde del escaneo: con ella no se recorta.
    w = _pesos(a, rng, replace(receta, recorta=0.0) if con_base else receta, fuera)
    if receta.menos_puntos:
        puntos = int(puntos * (1 - receta.menos_puntos * rng.random()))
    de_base = int(puntos * rng.uniform(*PARTE_DE_BASE)) if con_base else 0
    puntos -= de_base
    hay = np.flatnonzero(w > 0)
    if len(hay) > puntos:
        # Muestreo con pesos y sin repetir: los `puntos` mayores de log(azar)/peso.
        clave = np.log(rng.random(len(hay))) / w[hay]
        v = hay[np.argpartition(-clave, puntos)[:puntos]]
    else:
        v = rng.choice(hay, size=puntos)
    pos, nrm, y = _sin_dientes(a, v, fuera, baja=rng.uniform(0, REABSORBE_MM))
    if receta.normales:
        parte = receta.normales * rng.random()
        quedan = ~np.isin(a.dueno[v], list(fuera))   # las de un reborde ya van alisadas
        nrm[quedan] = ((1 - parte) * nrm + parte * a.suave[v])[quedan]
        nrm += rng.normal(scale=0.08 * receta.normales * rng.random(), size=nrm.shape)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    if receta.mueve:
        for c in np.unique(y[y > 0]):
            m = y == c
            G = giro_al_azar(rng, 1.7 * receta.mueve)
            centro = pos[m].mean(axis=0)
            pos[m] = (pos[m] - centro) @ G.T + centro + rng.normal(scale=0.07 * receta.mueve,
                                                                   size=3)
            nrm[m] = nrm[m] @ G.T
    if fuera:
        pos, nrm = _cierra_huecos(a, v, pos, nrm, fuera)
    if de_base:
        b = rng.choice(len(a.base_pos), size=de_base)
        pos, nrm = np.r_[pos, a.base_pos[b]], np.r_[nrm, a.base_nrm[b]]
        y = np.r_[y, np.zeros(de_base, dtype=y.dtype)]
    if rng.random() < receta.espejo:
        pos, nrm, y = pos * [-1, 1, 1], nrm * [-1, 1, 1], fp.cambia_de_lado(y)
    if receta.estira:
        talla = rng.uniform(1 - receta.estira, 1 + receta.estira, 3)
        pos, nrm = pos * talla, nrm / talla
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    G = giro_al_azar(rng, receta.giro)
    if receta.planta:
        G = G @ gira(2, rng.uniform(-receta.planta, receta.planta))
    pos, nrm = pos @ G.T, nrm @ G.T
    pos = pos - pos.mean(axis=0)
    pos /= receta.escala_mm or float(np.abs(pos).max())
    pos *= rng.uniform(1 - receta.escala, 1 + receta.escala)
    return pos.astype(np.float32), nrm.astype(np.float32), a_clase(y)


def a_clase(y: np.ndarray) -> np.ndarray:
    """De código FDI a índice de salida del modelo."""
    y = np.asarray(y, dtype=np.int64)
    return np.where(y > 0, 8 * (y // 10 - 1) + y % 10, 0)


def pesos_de_clase(arcadas: list[Arcada], espejo: bool) -> np.ndarray:
    """Peso de cada clase en la pérdida: la frecuencia mediana entre la suya, con tope."""
    cuentas = np.zeros(len(CODIGOS))
    for a in arcadas:
        for y in (a.y, *((fp.cambia_de_lado(a.y),) if espejo else ())):
            cuentas += np.bincount(a_clase(y), minlength=len(CODIGOS))
    hay = cuentas > 0
    pesos = np.zeros(len(CODIGOS))
    pesos[hay] = np.minimum(np.median(cuentas[hay]) / cuentas[hay], PESO_MAXIMO)
    return pesos


def tallas_de(arcadas: list[Arcada]) -> dict[str, Any]:
    """Cuánto miden los dientes de estas arcadas (`denticion.Tallas`): viaja con los pesos.

    Con ello decide el programa si lo que pinta el modelo es un diente entero, así que tiene que
    salir de los mismos datos que él.
    """
    def areas(maxilar: str | None, pieza: int) -> list[float]:
        return [float(a.area[a.y == c].sum()) for a in arcadas if maxilar in (None, a.arcada)
                for c in a.orden if c % 10 == pieza]

    return {"fuente": "Poseidon3D",
            "corona_mm2": {m: tuple(round(float(np.median(areas(m, p))), 1) for p in range(1, 8))
                           for m in fp.CUADRANTES},
            "tercer_molar_mm2": round(float(np.percentile(areas(None, 8), 5)), 1)}


# ── Desde dónde se mira al usarlo ───────────────────────────────────────────────

def _poses() -> dict[str, np.ndarray]:
    """La arcada de frente, girada un poco en planta o cabeceando, y el espejo de cada una."""
    rectas = {"recta": np.eye(3), "z+10": gira(2, 10), "z-10": gira(2, -10), "x+8": gira(0, 8),
              "x-8": gira(0, -8)}
    return {**rectas, **{f"{k}-espejo": np.diag([-1.0, 1.0, 1.0]) @ G for k, G in rectas.items()}}


POSES = _poses()
# Las que lleva el modelo, elegidas en `elegir`. Viajan con los pesos.
POSES_DEL_MODELO = ("recta", "recta-espejo")


# ── Entrenamiento ───────────────────────────────────────────────────────────────

def _registro(semilla: int) -> dict[str, Any]:
    cc = _carga("caso_completo")
    registro = {"schema": "ash-run-record/1.0", "argv": list(sys.argv),
                "code": cc.revision_de_codigo(), "environment": cc.entorno_de_software(),
                "seed": semilla}
    # Solo textos y números: así los pesos se abren sin permitir que el fichero ejecute nada.
    return dict(json.loads(json.dumps(registro)))


def entrena(args: argparse.Namespace) -> int:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    seg = _carga("segmentar_fdi")
    receta = RECETAS[args.receta]
    casos = arcadas_de(args.parte)
    if args.limite:
        casos = casos[: args.limite]
    if set(casos) & set(EJEMPLO):
        raise SystemExit("⚠ las arcadas del caso de ejemplo no pueden estar en el entrenamiento.")
    registro = _registro(args.semilla)
    t0 = time.perf_counter()
    arcadas = [lee_arcada(c) for c in casos]
    K = len(CODIGOS)
    posibles = np.zeros((2, K), dtype=bool)
    for i, maxilar in enumerate(("upper", "lower")):
        posibles[i, a_clase(np.array([0, *(10 * q + p for q in fp.CUADRANTES[maxilar]
                                           for p in range(1, 9))]))] = True
    print(f"{len(casos)} arcadas en {time.perf_counter() - t0:.0f} s · receta {args.receta}",
          flush=True)

    class Muestras(Dataset):  # type: ignore[type-arg]
        def __init__(self) -> None:
            self.epoca = 0

        def __len__(self) -> int:
            return len(arcadas)

        def __getitem__(self, clave: tuple[int, int]) -> tuple[Any, ...]:
            epoca, i = clave
            rng = np.random.default_rng([args.semilla, epoca, i])
            p, n, y = muestra(arcadas[i], rng, receta, args.puntos)
            return p, n, y, arcadas[i].arcada == "lower"

    def junta(lote: list[tuple[Any, ...]]) -> tuple[Any, ...]:
        tamanos = [len(x[2]) for x in lote]
        return (*(torch.from_numpy(np.concatenate([x[k] for x in lote])) for k in range(3)),
                torch.repeat_interleave(torch.arange(len(lote)), torch.tensor(tamanos)),
                torch.tensor([bool(x[3]) for x in lote]))

    torch.manual_seed(args.semilla)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    modelo = seg.Net(3, K, dim_model=list(seg.DIM_MODELO), k=16).to(dev)
    opt = torch.optim.AdamW(modelo.parameters(), lr=args.lr, weight_decay=args.decae)
    por_epoca = math.ceil(len(arcadas) / args.lote)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epocas * por_epoca, pct_start=0.05)
    W = torch.tensor(pesos_de_clase(arcadas, receta.espejo > 0), dtype=torch.float32, device=dev)
    mascara = torch.tensor(posibles, device=dev)
    estado = args.salida.with_suffix(".estado.pt")
    firma = {**{k: v for k, v in vars(args).items() if k not in ("reanuda", "salida", "minutos",
                                                                 "func", "orden", "obreros")},
             "receta": {"name": args.receta, **asdict(receta)}, "arcadas": huella(casos)}
    historia: list[dict[str, Any]] = []
    primera = 0
    if args.reanuda and estado.is_file():
        e = torch.load(estado, map_location=dev, weights_only=False)
        if e["firma"] != firma:
            raise SystemExit(f"⚠ {estado.name} es de otra orden: {e['firma']}")
        modelo.load_state_dict(e["modelo"])
        opt.load_state_dict(e["opt"])
        sched.load_state_dict(e["sched"])
        torch.set_rng_state(e["rng_torch"].cpu())
        if e["rng_cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(e["rng_cuda"].cpu())
        historia, primera = e["historia"], e["epoca"]
        registro["resumed"] = [*e["resumed"], {"at_epoch": primera, "code": registro["code"]}]
        print(f"reanudado en la época {primera + 1}", flush=True)
    lotes_de: dict[str, Any] = {"lotes": []}

    class Lotes:
        def __iter__(self):  # type: ignore[no-untyped-def]
            return iter(lotes_de["lotes"])

        def __len__(self) -> int:
            return por_epoca

    cargador = DataLoader(Muestras(), batch_sampler=Lotes(), collate_fn=junta,
                          num_workers=args.obreros, persistent_workers=False)
    for epoca in range(primera, args.epocas):
        modelo.train()
        orden = np.random.default_rng([args.semilla, epoca, 10**6]).permutation(len(arcadas))
        lotes_de["lotes"] = [[(epoca, int(i)) for i in orden[k: k + args.lote]]
                             for k in range(0, len(orden), args.lote)]
        perdida = aciertos = total = 0.0
        te = time.perf_counter()
        for p, n, y, b, abajo in cargador:
            p, n, y, b = p.to(dev), n.to(dev), y.to(dev), b.to(dev)
            opt.zero_grad()
            salida = modelo(n, p, b)
            if receta.solo_su_arcada:
                suyas = mascara[abajo.long().to(dev)][b]
                salida = salida.masked_fill(~suyas, -1e9).log_softmax(dim=1)
            loss = F.nll_loss(salida, y, weight=W)
            loss.backward()
            opt.step()
            sched.step()
            perdida += loss.item() * len(abajo)
            diente = y != 0
            aciertos += float((salida.argmax(1)[diente] == y[diente]).sum())
            total += float(diente.sum())
        fila = {"epoch": epoca + 1, "loss": round(perdida / len(arcadas), 4),
                "train_tooth_acc": round(aciertos / max(total, 1), 4),
                "seconds": round(time.perf_counter() - te, 1)}
        historia.append(fila)
        if (epoca + 1) % 10 == 0 or epoca == primera:
            print(json.dumps(fila), flush=True)
        acaba = epoca + 1 == args.epocas
        corta = args.minutos and (time.perf_counter() - t0) / 60 > args.minutos
        if acaba or corta or (epoca + 1) % 10 == 0:
            temporal = estado.with_suffix(".tmp")
            torch.save({"firma": firma, "epoca": epoca + 1, "modelo": modelo.state_dict(),
                        "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "rng_torch": torch.get_rng_state(),
                        "rng_cuda": (torch.cuda.get_rng_state() if torch.cuda.is_available()
                                     else None),
                        "historia": historia, "resumed": registro.get("resumed", [])}, temporal)
            temporal.replace(estado)
        if corta and not acaba:
            print(f"tanda acabada en la época {epoca + 1}; sigue con --reanuda", flush=True)
            return SIN_ACABAR

    args.salida.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {k: v.cpu() for k, v in modelo.state_dict().items()},
        "cols": [0, 1, 2], "in_ch": 3, "K": K, "codes": CODIGOS,
        "dim_model": list(seg.DIM_MODELO), "num_points": args.puntos,
        "name": f"Poseidon3D · {args.receta} · {args.puntos} pts · {len(casos)} arcadas",
        "version": args.version, "license": LICENCIA, "attribution": CITA,
        "seed": args.semilla, "scale_mm": receta.escala_mm, "frame": "marco_de_frente",
        "recipe": {"name": args.receta, **asdict(receta)}, "tooth_sizes": tallas_de(arcadas),
        "poses": {k: POSES[k].tolist() for k in POSES_DEL_MODELO},
        "epochs": args.epocas, "lr": args.lr, "weight_decay": args.decae, "batch": args.lote,
        "part": args.parte, "train_arches": len(casos), "train_ids_sha256": huella(casos),
        "history": historia, "run_record": registro,
    }, args.salida)
    estado.unlink(missing_ok=True)
    print(f"→ {args.salida}", flush=True)
    return 0


SIN_ACABAR = 75   # código de salida: queda entrenamiento por hacer


# Lo que puede cambiar entre los entrenamientos que se promedian. Lo demás tiene que ser igual.
SUYO = ("state_dict", "seed", "name", "part", "train_arches", "train_ids_sha256", "tooth_sizes",
        "history", "run_record", "version")


def reune(todos: list[dict[str, Any]], version: str) -> dict[str, Any]:
    """Los pesos que se usan: los de un entrenamiento, o varios de la misma receta juntos."""
    comun = {k: v for k, v in todos[0].items() if k not in SUYO}
    if any({k: v for k, v in x.items() if k not in SUYO} != comun for x in todos[1:]):
        raise ValueError("no son de la misma receta")
    if len({(x["seed"], x["train_ids_sha256"]) for x in todos}) != len(todos):
        raise ValueError("hay dos iguales: la misma semilla con las mismas arcadas")
    mayor = max(todos, key=lambda x: int(x["train_arches"]))
    propio = {k: mayor[k] for k in SUYO}
    if len(todos) > 1:
        del propio["state_dict"]
        propio |= {"name": f"{mayor['name']} · {len(todos)} juntos",
                   "state_dicts": [x["state_dict"] for x in todos],
                   **{k: [x[k] for x in todos] for k in (
                       "seed", "part", "train_arches", "train_ids_sha256", "history",
                       "run_record")}}
    return {**comun, **propio, "version": version, "limits": LIMITES}


def cierra(args: argparse.Namespace) -> int:
    import torch

    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        todos = [torch.load(p, map_location="cpu", weights_only=True) for p in args.pesos]
    torch.save(reune(todos, args.version), args.salida)
    print(f"→ {args.salida}", flush=True)
    return 0


def _esta_corrida(caso: str) -> bool:
    m = fp.carga(ruta_de(caso))
    return bool(fp.numeros_imposibles(fp.planta(m["pos"], m["tri"], m["labels"])))


def prepara(args: argparse.Namespace) -> int:
    casos = [*arcadas_de("todas"), *arcadas_de("test"), *EJEMPLO]
    with ProcessPoolExecutor(args.procesos) as ex:
        corridas = {c for c, mal in zip(casos, ex.map(_esta_corrida, casos, chunksize=4),
                                        strict=True) if mal}
        if corridas != set(CORRIDAS):
            raise SystemExit(f"⚠ CORRIDAS no es lo que sale: {sorted(corridas ^ set(CORRIDAS))}")
        for k, caso in enumerate(ex.map(prepara_arcada, casos), 1):
            if k % 20 == 0 or k == len(casos):
                print(f"  [{k}/{len(casos)}] {caso}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ordenes = ap.add_subparsers(dest="orden", required=True)
    p = ordenes.add_parser("prepara", help="Deja las arcadas listas en el disco (CPU).")
    p.add_argument("--procesos", type=int, default=6)
    p.set_defaults(func=prepara)
    e = ordenes.add_parser("entrena", help="Entrena una receta (GPU).")
    e.add_argument("--receta", choices=sorted(RECETAS), required=True)
    e.add_argument("--parte", choices=("entrenar", "todas", "con-test"), required=True)
    e.add_argument("--salida", type=Path, required=True)
    e.add_argument("--version", default=None, help="La que declara el modelo que se va a usar.")
    e.add_argument("--puntos", type=int, default=8192)
    e.add_argument("--epocas", type=int, default=300)
    e.add_argument("--lote", type=int, default=4)
    e.add_argument("--lr", type=float, default=1e-3)
    e.add_argument("--decae", type=float, default=0.0, help="Peso de la regularización L2.")
    e.add_argument("--semilla", type=int, default=0)
    e.add_argument("--limite", type=int, help="Solo N arcadas (prueba de humo).")
    e.add_argument("--obreros", type=int, default=4, help="Procesos que preparan muestras.")
    e.add_argument("--minutos", type=float, default=0.0,
                   help="Para al acabar la época que pase de estos minutos, guarda y suelta la "
                        "gráfica. Se sigue con --reanuda. Sale con el código 75.")
    e.add_argument("--reanuda", action="store_true", help="Sigue desde el estado guardado.")
    e.set_defaults(func=entrena)
    j = ordenes.add_parser("cierra", help="Deja los pesos listos: un entrenamiento o varios.")
    j.add_argument("pesos", type=Path, nargs="+")
    j.add_argument("--salida", type=Path, required=True)
    j.add_argument("--version", required=True)
    j.set_defaults(func=cierra)
    args = ap.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
