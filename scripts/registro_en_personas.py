#!/usr/bin/env python
"""registro_en_personas.py — Cuánto se equivoca el registro en personas de verdad.

    P=data/processed/registro-en-personas
    uv run python scripts/registro_en_personas.py mide diseno --salida $P/diseno
    uv run python scripts/registro_en_personas.py resume $P/diseno
    uv run python scripts/registro_en_personas.py comprueba mueve 265 255 293

De cada persona hay un CBCT y los escaneos de sus dos arcadas, colocados como muerden
(`scripts/fetch_cbct_ios.py`). Nadie dice dónde va cada escaneo en el CBCT, así que el error no se
puede medir. Lo que se mide es `D`: cada arcada se registra por su lado, con la ingesta y la fusión
de `caso_completo.py`, y se mira a qué distancia deja el mismo punto el registro de una y el de la
otra. Si los dos aciertan, en el CBCT muerden igual que en el escáner y `D` es cero.

Solo vale si en el CBCT la persona mordía. Eso lo dice `entre_muelas`, que mira el CBCT y nada más.
A cada persona se le da además el escaneo de la siguiente, que tendría que vetarse.

Las etiquetas FDI las pone antes `scripts/segmentar_fdi.py`, como en un caso real. Con qué criterios
se juzga, cómo se eligieron `ESCALA_CBCT` y `HUECO_CERRADA_MM`, y qué no se puede afirmar:
`docs/research/registro-en-personas.md`.

`mide` escribe un JSON por persona y se salta los que ya están: si se corta, se vuelve a lanzar
igual. `resume` saca las tablas y dice si se cumple cada criterio. `huecos` mira si los escaneos
colocados separan las muelas lo mismo que se ve en el CBCT, también con la boca abierta. `despues`
son las cuentas que se hicieron sabiendo ya el resultado, y `comprueba`, las pruebas que se hicieron
con las personas de diseño.
"""

from __future__ import annotations

import argparse
import gzip
import json
import struct
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize
from scipy.spatial import cKDTree

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "scripts"))

from registro_simulado import _a_json, _lo_que_dice, limpia  # noqa: E402  isort: skip
from registro_simulado import lee_escaneo as lee_simulado  # noqa: E402  isort: skip
from agent_orchestrator.pipeline import (  # noqa: E402
    DEFAULT_HITL_THRESHOLD,
    CaseInput,
    IngestionPipeline,
)
from analysis_agents import mordida  # noqa: E402
from caso_completo import escribe_registro, registro_ejecucion  # noqa: E402
from core_schemas import Modality  # noqa: E402
from export_agents.anatomia import anatomical_frame  # noqa: E402
from export_agents.stl import write_binary_stl  # noqa: E402
from fusion_agents import bordes  # noqa: E402
from fusion_agents.registration import (  # noqa: E402
    EPSILON_IOS_CBCT_MM,
    kabsch,
    rotacion_de_vector,
)
from ingestion_agents import ArtifactStore, IngestionOutput, cbct_agent  # noqa: E402
from ingestion_agents.mesh_agent import read_mesh  # noqa: E402

RESUMEN_EN = "Measures the registration on real people, from how their two arches bite."

DATOS = RAIZ / "data/raw/cbct-ios-289"
ETIQUETAS = RAIZ / "data/processed/registro-en-personas/fdi"
SIMULADOS = RAIZ / "data/processed/registro-simulado"
SORTEO = RAIZ / "docs/research/registro-en-personas-sorteo.json"
ARCADAS = ("upper", "lower")
PERSONA_JSON = "[0-9][0-9][0-9].json"

# --- lo que se fijó con las doce personas de diseño ------------------------- #
# El CBCT de este conjunto mide un 2,75 % más que el escaneo, igual en todas.
ESCALA_CBCT = 1.0275
# Mordía si, en los dos lados, el 5 % de las muelas que más cerca están no se separa más que esto.
PERCENTIL_HUECO, HUECO_CERRADA_MM = 5, 0.25

# --- los criterios ---------------------------------------------------------- #
PERSONAS = 100  # las del examen: con otras no se juzga nada
D_MEDIANA_MM = 0.30  # P1: la D mediana, de todos los que mordían
PEOR_PUNTO_MM = EPSILON_IOS_CBCT_MM  # P2: ningún punto de la corona más lejos que esto…
CASI_TODOS = 0.95  # …en 95 de cada 100. Lo mismo para P3 y P4, los vetos
PERSONAS_MINIMAS = 10  # con menos bocas cerradas, P1 y P2 no se juzgan

# --- dónde se mira si mordía ------------------------------------------------ #
DENTADURA_MM = (82, 70, 56)  # lo que mide como mucho una dentadura: ancho, fondo y alto
OTRA_ARCADA = 0.5  # cuánto tiene que tener una masa, al lado de la mayor, para ser la otra arcada
MUELAS_MM = (18, 48)  # cuánto quedan por detrás del diente más adelantado
MAXIMO_HUECO_MM, ESMALTE_MM = 10.0, 1.25
COLUMNAS_MINIMAS = 300
HUECO_A_LA_VISTA_MM = 0.75  # a las bocas abiertas a propósito, desde aquí lo mide bien
PASO_MM = 0.125


# --------------------------------------------------------------------------- #
# Los datos
# --------------------------------------------------------------------------- #
def lee_nifti(ruta: Path) -> cbct_agent.Serie:
    """El volumen como lo daría el `cbct-agent`: cortes de abajo arriba y ejes LPS (x hacia la
    izquierda del paciente, y hacia atrás).

    Un NIfTI va en RAS, con x e y al revés, y cada eje puede ir hacia atrás. Solo se admite sin
    girar, con la matriz en diagonal.
    """
    with gzip.open(ruta, "rb") as f:
        b = f.read()
    n = struct.unpack("<8h", b[40:56])[1:4]
    codigo, = struct.unpack("<h", b[70:72])
    inicio, = struct.unpack("<f", b[108:112])
    por, mas = struct.unpack("<2f", b[112:120])
    con_matriz, = struct.unpack("<h", b[254:256])
    tipo = {4: "<i2", 8: "<i4", 16: "<f4", 512: "<u2"}.get(codigo)
    A = np.array(struct.unpack("<12f", b[280:328])).reshape(3, 4)
    M = A[:, :3]
    girado = np.abs(M - np.diag(np.diag(M))).max() > 1e-4
    if b[344:347] != b"n+1" or tipo is None or con_matriz < 1 or girado:
        raise ValueError(f"{ruta.name}: no es un NIfTI como los de este conjunto")
    gris = np.frombuffer(b, tipo, int(np.prod(n, dtype=np.int64)), int(inicio)).reshape(n[::-1])
    gris = gris.astype(np.float32)
    if por != 0 and (por, mas) != (1, 0):  # con cero, el gris ya es el que es
        gris = gris * np.float32(por) + np.float32(mas)
    ejes = []
    for eje, a_lps in enumerate((-1.0, -1.0, 1.0)):
        p = a_lps * (M[eje, eje] * np.arange(n[eje]) + A[eje, 3])
        if p[0] > p[-1]:
            p, gris = p[::-1], np.flip(gris, 2 - eje)
        ejes.append(p)
    x, y, z = ejes
    return cbct_agent.Serie(
        volume=np.ascontiguousarray(gris), patient_id="", z=z, huecos=0, z_es_superior=True,
        spacing=(float(x[1] - x[0]), float(y[1] - y[0]), float(z[1] - z[0])),
        origin_xy=(float(x[0]), float(y[0])))


def a_escala(serie: cbct_agent.Serie, k: float) -> cbct_agent.Serie:
    """La misma serie con el milímetro multiplicado por `k`."""
    (sx, sy, sz), (ox, oy) = serie.spacing, serie.origin_xy
    return replace(serie, spacing=(k * sx, k * sy, k * sz), z=k * serie.z,
                   origin_xy=(k * ox, k * oy))


def ejes_de(serie: cbct_agent.Serie) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dónde está cada corte, cada fila y cada columna, en mm: `(z, y, x)`."""
    (sx, sy, _), (ox, oy) = serie.spacing, serie.origin_xy
    _, filas, columnas = serie.volume.shape
    return serie.z, oy + np.arange(filas) * sy, ox + np.arange(columnas) * sx


@dataclass(frozen=True)
class Escaneo:
    """Un STL con sus vértices, sus caras y el código FDI de cada vértice (0, encía)."""

    stl: Path
    V: np.ndarray
    F: np.ndarray
    fdi: np.ndarray

    @property
    def coronas(self) -> np.ndarray:
        return self.V[self.fdi > 0]


def fichero_del_escaneo(datos: Path, caso: str, arcada: str) -> Path:
    """Casi todos vienen en STL, y alguno en PLY."""
    stl = datos / caso / f"{caso}_{arcada.capitalize()}JawScan.stl"
    ply = stl.with_suffix(".ply")
    return ply if ply.is_file() and not stl.is_file() else stl


def lee_escaneo(datos: Path, etiquetas: Path, caso: str, arcada: str) -> Escaneo:
    """El escaneo con sus etiquetas limpias, como en un caso real. Si no se pudo numerar, sin
    ninguna: el registro lo dirá."""
    stl = fichero_del_escaneo(datos, caso, arcada)
    malla = read_mesh(stl)
    V = malla["positions"].astype(np.float64)
    numeros = etiquetas / caso / f"etiquetas_{arcada}.npy"
    fdi = limpia(V, np.load(numeros)) if numeros.is_file() else np.zeros(len(V), np.int64)
    return Escaneo(stl, V, np.asarray(malla["faces"]), fdi)


def en_mordida(arriba: Escaneo, abajo: Escaneo) -> bool:
    """Si los dos STL vienen colocados como muerden: se tocan y no se atraviesan. Son las dos
    comprobaciones, con los mismos límites, de `analysis_agents.mordida`."""
    dientes = [mordida.dientes(mordida.Arcada(e.V, e.F, e.fdi)) for e in (arriba, abajo)]
    try:
        M = mordida.ejes(*dientes)
    except mordida.NoMedible:
        return False
    P, Q = (np.concatenate(list(d.values())) for d in dientes)
    hueco = cKDTree(Q).query(P[::5])[0].min()
    dentro = mordida._cuanto_se_atraviesan(P @ M.T, Q @ M.T)
    return bool(hueco <= mordida.HUECO_MAXIMO_MM and dentro <= mordida.ATRAVIESAN_MAXIMO_MM)


# --------------------------------------------------------------------------- #
# ¿Mordía en el CBCT?
# --------------------------------------------------------------------------- #
class SinArcadas(ValueError):
    """En ese CBCT no salen las dos arcadas."""


def en_masas(p: np.ndarray, lado: float) -> tuple[np.ndarray, np.ndarray]:
    """`(de qué masa contigua es cada punto, cuántos tiene cada una)`, con cubos de `lado` mm. La 0
    son los puntos sueltos."""
    cubo = tuple(((p - p.min(0)) / lado).astype(int).T)
    cuantos = np.zeros([c.max() + 1 for c in cubo], np.int32)
    np.add.at(cuantos, cubo, 1)
    masa, n = ndi.label(cuantos >= 3)
    de_cual = masa[cubo]
    return de_cual, np.bincount(de_cual, minlength=n + 1)


def dentadura(v: np.ndarray, ejes: tuple[np.ndarray, ...]) -> tuple[int, np.ndarray]:
    """`(umbral, puntos (x, y, z) en mm)` de los dientes. El umbral sube hasta que la masa más
    grande mide lo que una dentadura: por debajo arrastra hueso.

    El metal que entra por abajo o por arriba, como un protector de plomo, no cuenta: se aparta con
    la regla del recorte del `cbct-agent`. Y si la boca está tan abierta que las dos arcadas son dos
    masas, se cogen las dos.
    """
    z, y, x = ejes
    k, j, i = np.nonzero(v >= cbct_agent.HU_ESMALTE)
    if not len(k):
        raise SinArcadas("no se encuentra la dentadura")
    p, gris = np.c_[x[i], y[j], z[k]], v[k, j, i]
    masa, cuantos = en_masas(p, cbct_agent.PASO_AGRUPACION_MM)
    for m in np.flatnonzero(cuantos[1:] >= cbct_agent.VOXELES_MINIMOS) + 1:
        if cbct_agent._metal_del_borde(p[masa == m], gris[masa == m], z):
            p, gris, masa = (q[masa != m] for q in (p, gris, masa))
    for umbral in range(2000, 4001, 200):
        q = p[gris >= umbral]
        if len(q) < 1000:
            break
        masa, cuantos = en_masas(q, 3.0)
        if len(cuantos) < 2:
            break
        mayor = 1 + int(np.argmax(cuantos[1:]))
        if (np.ptp(q[masa == mayor], axis=0) < DENTADURA_MM).all():
            suyas = 1 + np.flatnonzero(cuantos[1:] >= OTRA_ARCADA * cuantos[mayor])
            return umbral, q[np.isin(masa, suyas)]
    raise SinArcadas("no se encuentra la dentadura")


def superficie_de_mordida(v: np.ndarray, ejes: tuple[np.ndarray, ...], esmalte: float
                          ) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """La altura, en cada `(x, y)`, de la superficie que pasa entre las dos arcadas.

    Es la de segundo grado que mejor pasa por el medio de los huecos que tienen esmalte encima y
    debajo. Por dentro de un diente hay huecos, pero ninguno tiene esmalte a los dos lados.
    """
    z, y, x = ejes
    dz = z[1] - z[0]
    hueco = np.pad(v < esmalte / 2, ((1, 1), (0, 0), (0, 0))).transpose(1, 2, 0).astype(np.int8)
    cambia = np.diff(hueco, axis=2)
    (j, i, a), (_, _, b) = np.nonzero(cambia == 1), np.nonzero(cambia == -1)  # [a, b)
    dentro = (a > 0) & (b < len(z)) & ((b - a) * dz <= MAXIMO_HUECO_MM)
    j, i, a, b = (q[dentro] for q in (j, i, a, b))
    cerca = np.arange(round(ESMALTE_MM / dz))
    debajo, encima = (np.max([v[np.clip(k, 0, len(z) - 1), j, i] for k in ks], axis=0)
                      for ks in ((a - 1 - q for q in cerca), (b + q for q in cerca)))
    con = np.minimum(debajo, encima) >= 0.85 * esmalte
    if con.sum() < COLUMNAS_MINIMAS:
        raise SinArcadas("no se ven las dos arcadas enfrentadas")
    X, Y, Z = x[i[con]], y[j[con]], z[a[con]] + (b - a - 1)[con] / 2 * dz
    cx, cy = X.mean(), Y.mean()

    def base(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        u, w = px - cx, py - cy
        return np.stack([np.ones_like(u), u, w, u * u, u * w, w * w], axis=-1)

    B = base(X, Y)
    rng, suyos = np.random.default_rng(0), np.zeros(len(X), bool)
    for _ in range(400):  # primero, el plano que pasa cerca de más huecos
        t = rng.choice(len(X), 3, replace=False)
        if abs(np.linalg.det(B[t, :3])) < 50:  # casi en línea
            continue
        plano = np.linalg.solve(B[t, :3], Z[t])
        cerca_de = np.abs(B[:, :3] @ plano - Z) < 1.5
        if np.hypot(*plano[1:]) < 0.6 and cerca_de.sum() > suyos.sum():
            suyos = cerca_de
    if suyos.sum() < COLUMNAS_MINIMAS:
        raise SinArcadas("no se ven las dos arcadas enfrentadas")
    for tolerancia in (1.5, 1.2, 1.0, 1.0):
        c = np.linalg.lstsq(B[suyos], Z[suyos], rcond=None)[0]
        suyos = np.abs(B @ c - Z) < tolerancia
    return lambda px, py: base(px, py) @ c


def entre_muelas(serie: cbct_agent.Serie, sigue_mm: float = 0.0) -> dict:
    """Cuánto se separan las muelas de arriba de las de abajo, y si eso es morder.

    El CBCT tiene que seguir `sigue_mm` hacia arriba y hacia abajo desde donde se juntan las dos
    arcadas. Si no, es que se acaba por medio de los dientes.

    En cada columna con diente arriba y abajo, el hueco va desde donde el gris baja de la mitad de
    lo que tiene una pared hasta donde vuelve a subir a la mitad de lo que tiene la otra. De cada
    lado se da el percentil `PERCENTIL_HUECO`: las muelas no se tocan en toda su superficie.
    """
    ejes = ejes_de(serie)
    umbral, p = dentadura(serie.volume, ejes)
    lo, hi = np.percentile(p, (0.5, 99.5), axis=0)
    caja = tuple(slice(*np.searchsorted(e, (a - 3, b + 3)))
                 for e, a, b in zip(ejes, lo[::-1], hi[::-1], strict=True))
    v, (z, y, x) = serie.volume[caja], (e[c] for e, c in zip(ejes, caja, strict=True))
    esmalte = float(np.median(v[v >= umbral]))
    altura = superficie_de_mordida(v, (z, y, x), esmalte)
    medio = np.median(altura(p[::20, 0], p[::20, 1]))
    if min(medio - ejes[0][0], ejes[0][-1] - medio) < sigue_mm:
        raise SinArcadas("se acaba por medio de los dientes")

    j, i = np.nonzero(np.broadcast_to(((y > lo[1] + MUELAS_MM[0]) & (y < lo[1] + MUELAS_MM[1])
                                       )[:, None], v.shape[1:]))
    pasos = np.arange(-6.0, 6.0 + PASO_MM / 2, PASO_MM)
    k = (altura(x[i], y[j])[:, None] + pasos - z[0]) / (z[1] - z[0])
    g = ndi.map_coordinates(v, [k, *(np.broadcast_to(q[:, None], k.shape) for q in (j, i))],
                            order=1, mode="nearest")
    hay = g >= esmalte / 2
    encima, debajo = (pasos >= 2.0) & (pasos <= 4.5), (pasos <= -2.0) & (pasos >= -4.5)
    pares = hay[:, encima].any(1) & hay[:, debajo].any(1)
    g, x_de = g[pares], x[i[pares]]

    en_medio = np.where(np.abs(pasos) <= 2.5, g, np.inf)
    m, n = np.argmin(en_medio, axis=1), len(pasos)
    hueco, entero = np.zeros(len(g)), np.ones(len(g), bool)
    for perfil, desde in ((g, m), (g[:, ::-1], n - 1 - m)):  # hacia arriba, y hacia abajo
        q = np.arange(n)
        sigue = q >= desde[:, None]
        pared = np.argmax(sigue & (perfil >= esmalte / 2), axis=1)
        entero &= pared >= desde  # si no, por ese lado ya no hay diente
        techo = np.where((q >= pared[:, None]) & (q <= pared[:, None] + round(2 / PASO_MM)),
                         perfil, -np.inf).max(axis=1)
        sube = np.argmax(sigue & (perfil >= techo[:, None] / 2), axis=1)
        a, b = (perfil[np.arange(len(g)), np.maximum(sube - s, 0)] for s in (1, 0))
        falta = np.where(sube > desde, (techo / 2 - a) / np.maximum(b - a, 1e-6) - 1, 0.0)
        hueco += (sube - desde + falta) * PASO_MM
    derecha = x_de < (lo[0] + hi[0]) / 2
    lados = [hueco[entero & derecha], hueco[entero & ~derecha]]
    if min(map(len, lados)) < COLUMNAS_MINIMAS:
        raise ValueError("faltan muelas que se miren en algún lado")
    if np.percentile(hueco[entero], 75) == 0:
        # Dos muelas que encajan se tocan en pocos sitios. Si no hay hueco en casi ninguno, la
        # superficie va por dentro de los dientes.
        raise ValueError("no se ve por dónde se separan las muelas")
    separadas = [float(np.percentile(w, PERCENTIL_HUECO)) for w in lados]
    return {"right_mm": separadas[0], "left_mm": separadas[1], "columns": [len(w) for w in lados],
            "closed": max(separadas) <= HUECO_CERRADA_MM}


# --------------------------------------------------------------------------- #
# Registrar, y comparar
# --------------------------------------------------------------------------- #
def tuberia(carpeta: Path) -> IngestionPipeline:
    """El programa, con los valores por defecto de `caso_completo.py`."""
    return IngestionPipeline(ArtifactStore(carpeta / "a"), quarantine_dir=carpeta / "q",
                             cbct_recorte_dental=True, cbct_max_primitivas=2_500_000)


def ingiere(serie: cbct_agent.Serie, carpeta: Path) -> IngestionOutput:
    with patch.object(cbct_agent, "_read_series", lambda _: serie):
        return tuberia(carpeta).agents[Modality.CBCT].ingest(carpeta)


def coloca(ingerido: IngestionOutput, escaneos: dict[str, Escaneo], carpeta: Path
           ) -> dict[str, dict]:
    """Lo que dice el programa de cada escaneo, con el CBCT que `ingiere` dejó en esa carpeta."""
    salida, pipe = {}, tuberia(carpeta)
    with patch.object(pipe.agents[Modality.CBCT], "ingest", lambda _: ingerido):
        for nombre, e in escaneos.items():
            inicio = time.perf_counter()
            try:
                r = pipe.run(CaseInput(acquisition_id=nombre, mesh=e.stl, cbct=carpeta))
                dice = _lo_que_dice(pipe.fuse(r, malla=e.stl, dos_arcadas=True,
                                              etiquetas_origen=e.fdi))
            except Exception as x:  # cuenta como un escaneo sin registrar, y se dice por qué
                dice = {"exception": f"{type(x).__name__}: {x}"}
            salida[nombre] = dice | {"seconds": round(time.perf_counter() - inicio, 1)}
    return salida


def registra(serie: cbct_agent.Serie, escaneos: dict[str, Escaneo], tmp: Path) -> dict[str, dict]:
    """Lo que dice el programa de cada escaneo en ese CBCT, que se ingiere una sola vez."""
    with TemporaryDirectory(dir=tmp) as carpeta:
        return coloca(ingiere(serie, Path(carpeta)), escaneos, Path(carpeta))


def vale(dice: dict) -> bool:
    """Si hay una pose y el programa no la veta."""
    return "rotation" in dice and dice["method"] == "fusion_agents.bordes" and not dice["vetoed"]


def lleva(dice: dict, X: np.ndarray) -> np.ndarray:
    return X @ np.asarray(dice["rotation"]).T + np.asarray(dice["translation"])


def desacuerdo(arriba: dict, abajo: dict, X: np.ndarray) -> dict[str, float]:
    """`D`: lo que va de donde deja cada punto `X` de las coronas el registro de abajo a donde lo
    deja el de arriba. `up_mm` positivo: cada arcada se va hacia su raíz, o la boca estaba abierta.
    `flat_mm` es lo mismo que la mediana, sin contar la altura.
    """
    d = lleva(arriba, X) - lleva(abajo, X)
    n = np.linalg.norm(d, axis=1)
    izquierda, atras, alto = d.mean(axis=0)
    return {"median_mm": float(np.median(n)), "p95_mm": float(np.percentile(n, 95)),
            "max_mm": float(n.max()), "flat_mm": float(np.median(np.hypot(d[:, 0], d[:, 1]))),
            "left_mm": float(izquierda), "back_mm": float(atras), "up_mm": float(alto)}


def rejilla_de(serie: cbct_agent.Serie, p: np.ndarray) -> bordes.Rejilla:
    """El CBCT alrededor de los puntos `p`, a resolución entera, con el gris como lo guarda el
    campo: sin lo que no llega a tejido duro, y con techo."""
    ejes = ejes_de(serie)
    caja = tuple(slice(*np.searchsorted(q, (a - 8, b + 8)))
                 for q, a, b in zip(ejes, p.min(0)[::-1], p.max(0)[::-1], strict=True))
    g = serie.volume[caja]
    z, y, x = (q[c] for q, c in zip(ejes, caja, strict=True))
    return bordes.Rejilla(
        np.where(g >= 300, np.minimum(g, 2000), bordes.FUERA).astype(np.float32), z,
        np.array([y[0], x[0]]), np.array([y[1] - y[0], x[1] - x[0]]))


def escala_de(serie: cbct_agent.Serie, e: Escaneo, dice: dict) -> float:
    """Por cuánto hay que multiplicar el escaneo para que encaje en el CBCT. Desde la pose del
    registro, y a resolución entera, se ajustan a la vez la escala, el giro y el sitio."""
    P, N, _ = bordes.corona_del_escaner(e.V, e.F, e.fdi)
    p, n = lleva(dice, P)[::5], N[::5] @ np.asarray(dice["rotation"]).T
    rejilla = rejilla_de(serie, p)
    f = bordes.afina(rejilla, p, n, np.eye(3), np.zeros(3), bordes.SALTOS[1:])
    p, n = f.lleva(p), n @ f.rot.T
    centro, brazo, (salto, _) = p.mean(axis=0), bordes.BRAZO_MM, bordes.SALTOS[-1]

    def sube(q: np.ndarray) -> float:
        giro = rotacion_de_vector(q[:3] / brazo)
        movido = (p - centro) @ giro.T * (1 + q[6] / brazo) + centro + q[3:6]
        return -bordes.caida(rejilla, movido, n @ giro.T, salto)[0]

    r = minimize(sube, np.zeros(7), method="Powell",
                 options={"xtol": 0.005, "ftol": 1e-5, "direc": np.eye(7) * salto})
    return float(1 + r.x[6] / brazo)


def que_falta(casos: list[str], datos: Path, etiquetas: Path) -> tuple[list[str], list[str]]:
    """Los ficheros que no están, y los escaneos sin numerar. Si se empezara sin ellos, contarían
    como fallos del registro. Uno que se ha intentado numerar y no se ha podido no falta: ese sí es
    un fallo, y `mide_personas.sh` deja dicho cuál es."""
    sin_fichero = [f for c in casos for f in (datos / c / f"{c}_cbct.nii.gz", *(
        fichero_del_escaneo(datos, c, a) for a in ARCADAS)) if not f.is_file()]
    sin_numero = [etiquetas / c / f"etiquetas_{a}.npy" for c in casos for a in ARCADAS
                  if not any((etiquetas / c / n).is_file()
                             for n in (f"etiquetas_{a}.npy", f"sin_numerar_{a}"))]
    return ([f"{r.parent.name}/{r.name}" for r in sin_fichero],
            [f"{r.parent.name}/{r.name}" for r in sin_numero])


def mide_persona(caso: str, otro: str, datos: Path, etiquetas: Path, destino: Path, commit: str
                 ) -> None:
    """Todo lo de una persona, en un JSON."""
    ruta = destino / f"{caso}.json"
    if ruta.is_file():
        return
    inicio = time.perf_counter()
    salida = {"person": caso, "other": otro, "commit": commit}
    try:
        salida |= mira_persona(caso, otro, datos, etiquetas, destino)
    except Exception as x:  # un fichero que no se puede leer cuenta en contra, y se dice cuál
        nada = dict.fromkeys(ARCADAS, {"exception": f"{type(x).__name__}: {x}"})
        salida |= {"mouth": {"closed": None, "why": "no se ha podido mirar"}, "scale": {},
                   "scans_in_bite": False, "own": nada, "other_scan": nada, "own_uncorrected": nada}
    salida["seconds"] = round(time.perf_counter() - inicio, 1)
    ruta.with_suffix(".tmp").write_text(
        json.dumps(_a_json(salida), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    ruta.with_suffix(".tmp").replace(ruta)


def mira_persona(caso: str, otro: str, datos: Path, etiquetas: Path, tmp: Path) -> dict:
    """Si mordía, cada registro, `D` con la escala corregida y sin corregir, y la escala."""
    original = lee_nifti(datos / caso / f"{caso}_cbct.nii.gz")
    corregida = a_escala(original, 1 / ESCALA_CBCT)
    suyos, ajenos = ({a: lee_escaneo(datos, etiquetas, quien, a) for a in ARCADAS}
                     for quien in (caso, otro))
    try:
        boca = entre_muelas(corregida)
    except (ValueError, IndexError) as x:
        boca = {"closed": None, "why": str(x)}
    X = np.vstack([suyos[a].coronas for a in ARCADAS])
    salida: dict = {"mouth": boca, "scans_in_bite": en_mordida(suyos["upper"], suyos["lower"])}
    for clave, serie, escaneos in (("own", corregida, suyos), ("other_scan", corregida, ajenos),
                                   ("own_uncorrected", original, suyos)):
        dice = registra(serie, escaneos, tmp)
        salida[clave] = dice
        if clave != "other_scan" and len(X) and all("rotation" in dice[a] for a in ARCADAS):
            salida[f"D_{clave}"] = desacuerdo(dice["upper"], dice["lower"], X)
    salida["scale"] = {a: escala_de(original, suyos[a], salida["own_uncorrected"][a])
                       for a in ARCADAS if vale(salida["own"][a])
                       and "rotation" in salida["own_uncorrected"][a]}
    return salida


# --------------------------------------------------------------------------- #
# El resumen
# --------------------------------------------------------------------------- #
def _intervalo(valores: np.ndarray, personas: int | None = None) -> list[float]:
    """Entre qué valores cae la mediana 95 de cada 100 veces, sorteando otra vez las personas."""
    rng = np.random.default_rng(0)
    medianas = np.median(rng.choice(valores, (10_000, personas or len(valores))), axis=1)
    return [float(q) for q in np.percentile(medianas, (2.5, 97.5))]


def cifras_de_d(d: list[dict]) -> dict | None:
    """Las cifras de `D` en un grupo de personas."""
    if not d:
        return None
    mediana, peor, plano, alto = (
        np.array([x[q] for x in d]) for q in ("median_mm", "max_mm", "flat_mm", "up_mm"))
    return {"people": len(d), "median_mm": float(np.median(mediana)),
            "median_interval_mm": _intervalo(mediana),
            "range_mm": [float(mediana.min()), float(mediana.max())],
            "worst_median_mm": float(np.median(peor)), "worst_mm": float(peor.max()),
            "within": int((peor <= PEOR_PUNTO_MM).sum()),
            "flat_mm": float(np.median(plano)),
            "up_mm": [float(np.median(alto)), float(alto.min()), float(alto.max())]}


def se_juzga(x: dict) -> bool:
    """Si entra en P1 y P2: mordía en el CBCT, trae los escaneos en mordida y valen sus dos
    registros."""
    return bool(x["mouth"]["closed"] and x["scans_in_bite"]
                and all(vale(x["own"][a]) for a in ARCADAS))


def resume(filas: list[dict]) -> dict:
    """Las cifras y los criterios.

    A nadie se le quita por lo que salga. Un escaneo suyo sin una pose que valga cuenta en P3,
    tenga o no veto; uno de otra persona solo cuenta en P4 si se veta. Un criterio es `None` si no
    están las personas del examen, o si para P1 y P2 mordían muy pocas.
    """
    cerradas = [x for x in filas if x["mouth"]["closed"]]
    con_mordida = [x for x in cerradas if x["scans_in_bite"]]
    juzgadas = [x for x in filas if se_juzga(x)]
    d = cifras_de_d([x["D_own"] for x in juzgadas])
    escaneos = len(ARCADAS) * len(filas)
    buenos = sum(vale(x["own"][a]) for x in filas for a in ARCADAS)
    vetados = sum(x["other_scan"][a].get("vetoed", False) for x in filas for a in ARCADAS)
    estan = len(filas) == PERSONAS
    bastan = estan and d is not None and d["people"] >= PERSONAS_MINIMAS
    escala = np.array([e for x in filas for e in x["scale"].values()])
    return {
        "commits": sorted({x["commit"] for x in filas}), "people": len(filas),
        "mouth": {"closed": len(cerradas),
                  "open": sum(x["mouth"]["closed"] is False for x in filas),
                  "unknown": sum(x["mouth"]["closed"] is None for x in filas),
                  "closed_without_bite": len(cerradas) - len(con_mordida),
                  "closed_vetoed": [x["person"] for x in con_mordida if x not in juzgadas]},
        "D": d,
        "D_uncorrected": cifras_de_d([x["D_own_uncorrected"] for x in juzgadas
                                      if "D_own_uncorrected" in x]),
        "declared_covers": sum(
            x["D_own"]["median_mm"] <= float(np.hypot(*(x["own"][a]["declared_mm"]
                                                        for a in ARCADAS)))
            for x in juzgadas),
        "uncorrected_good": sum(vale(x["own_uncorrected"][a]) for x in filas for a in ARCADAS),
        # De los que valen, los que aun así pide que mire alguien: se fía poco.
        "to_review": {k: sum(vale(x[k][a]) and x[k][a]["confidence"] < DEFAULT_HITL_THRESHOLD
                             for x in filas for a in ARCADAS) for k in ("own", "own_uncorrected")},
        "scale": None if not len(escala) else {
            "scans": len(escala), "median": float(np.median(escala)),
            "sd": float(escala.std(ddof=1)), "range": [float(escala.min()), float(escala.max())]},
        "both_vetoed": [x["person"] for x in filas if not any(vale(x["own"][a]) for a in ARCADAS)],
        "errors": [x["person"] for x in filas
                   if any("exception" in r for k in ("own", "other_scan") for r in x[k].values())],
        "criteria": {
            "P1": {"met": d["median_mm"] <= D_MEDIANA_MM if d and bastan else None,
                   "median_mm": d["median_mm"] if d else None},
            "P2": {"met": d["within"] >= CASI_TODOS * d["people"] if d and bastan else None,
                   "count": d["within"] if d else 0, "of": d["people"] if d else 0},
            "P3": {"met": buenos >= CASI_TODOS * escaneos if estan else None,
                   "count": buenos, "of": escaneos},
            "P4": {"met": vetados >= CASI_TODOS * escaneos if estan else None,
                   "count": vetados, "of": escaneos}},
        "seconds_median": float(np.median([x["seconds"] for x in filas]))}


def sin_abrir(filas: list[dict], ilegibles: list[str]) -> list[dict]:
    """Lo mismo, con los escaneos de esas personas como los deja el programa: sin abrir. Son fallos
    en P3 y, donde se le dan a otra persona, en P4."""
    nada = dict.fromkeys(ARCADAS, {"exception": "el programa no abre este escaneo"})
    suyos = {"own": nada, "own_uncorrected": nada, "scale": {}}
    return [{k: v for k, v in x.items() if not (k.startswith("D_") and x["person"] in ilegibles)}
            | (suyos if x["person"] in ilegibles else {})
            | ({"other_scan": nada} if x["other"] in ilegibles else {}) for x in filas]


def informe_md(r: dict, filas: list[dict]) -> str:
    """Las tablas que van a la nota."""
    si = {True: "sí", False: "no", None: "no se juzga"}
    boca, c = r["mouth"], r["criteria"]
    lineas = [f"Medido con el código de {', '.join(f'`{q}`' for q in r['commits'])}: "
              f"{r['people']} personas, {boca['closed']} con la boca cerrada en el CBCT, "
              f"{boca['open']} abierta y {boca['unknown']} sin saberse.", "",
              "| `D`, en quien mordía | Personas | Mediana (mm) | De la que menos a la que más | "
              "Peor punto: mediana y peor persona | En horizontal | En vertical |",
              "|---|---|---|---|---|---|---|"]
    for nombre, clave in (("con la escala corregida", "D"), ("sin corregir", "D_uncorrected")):
        if d := r[clave]:
            lineas.append(
                "| {} | {} | {:.2f} ({:.2f}–{:.2f}) | {:.2f}–{:.2f} | {:.2f} y {:.2f} | {:.2f} | "
                "{:+.2f} ({:+.2f} a {:+.2f}) |".format(
                    nombre, d["people"], d["median_mm"], *d["median_interval_mm"], *d["range_mm"],
                    d["worst_median_mm"], d["worst_mm"], d["flat_mm"], *d["up_mm"]))
    lineas += ["", "| Criterio | ¿Se cumple? | |", "|---|---|---|"]
    textos = {
        "P1": f"`D` mediana de {D_MEDIANA_MM:.2f} mm como mucho",
        "P2": f"ningún punto a más de {PEOR_PUNTO_MM} mm, en 95 de cada 100 personas",
        "P3": "sus escaneos, aceptados, en 95 de cada 100",
        "P4": "los de otra persona, rechazados, en 95 de cada 100"}
    for k, texto in textos.items():
        cuantos = (f"{c[k]['count']} de {c[k]['of']}" if "count" in c[k] else
                   f"{r['D']['median_mm']:.2f} mm" if r["D"] else "")
        lineas.append(f"| {k} · {texto} | {si[c[k]['met']]} | {cuantos} |")
    lineas += ["", f"Lo que declara el programa de las dos arcadas cubre `D` en "
               f"{r['declared_covers']} de {d['people'] if (d := r['D']) else 0} personas.",
               f"Sin corregir la escala acepta {r['uncorrected_good']} de {c['P3']['of']} "
               "escaneos.",
               f"De los aceptados, pide que alguien mire {r['to_review']['own']}, y sin corregir "
               f"{r['to_review']['own_uncorrected']}: la confianza no llega a "
               f"{DEFAULT_HITL_THRESHOLD}."]
    if e := r["scale"]:
        lineas.append("El CBCT mide un {:.2f} % más que el escaneo (mediana de {}; de {:.2f} a "
                      "{:.2f}; desviación {:.2f}).".format(
                          100 * e["median"] - 100, e["scans"], *(100 * q - 100 for q in e["range"]),
                          100 * e["sd"]))
    for frase, quien in (("Bocas cerradas que no se miran porque algún escaneo suyo no vale",
                          boca["closed_vetoed"]),
                         ("Personas sin ningún escaneo suyo que valga", r["both_vetoed"]),
                         ("Personas en las que algo se ha roto o no se ha podido abrir",
                          r["errors"])):
        lineas.append(f"{frase}: {', '.join(quien) or 'ninguna'}.")
    lineas.append(f"Bocas cerradas cuyos escaneos no vienen en mordida: "
                  f"{boca['closed_without_bite']}.")
    lineas += ["", "| Persona | Hueco entre las muelas, der. e izq. (mm) | Boca | `D` (mm) | "
               "Peor punto | En vertical | Escala arriba y abajo (%) |", "|---|---|---|---|---|---|"
               "---|"]
    estado = {True: "cerrada", False: "abierta", None: "no se sabe"}
    for x in filas:
        m, d = x["mouth"], x.get("D_own")
        hueco = f"{m['right_mm']:.2f} y {m['left_mm']:.2f}" if "right_mm" in m else m["why"]
        cifras = ("{median_mm:.2f} | {max_mm:.2f} | {up_mm:+.2f}".format(**d) if d else
                  "— | — | —")
        lineas.append("| {} | {} | {} | {} | {} |".format(
            x["person"], hueco, estado[m["closed"]], cifras,
            " y ".join(f"{100 * x['scale'][a] - 100:+.2f}" if a in x["scale"] else "—"
                       for a in ARCADAS)))
    return "\n".join(lineas) + "\n"


# --------------------------------------------------------------------------- #
# Las pruebas que se hicieron en el simulador y con las personas de diseño
# --------------------------------------------------------------------------- #
def en_el_simulador(carpetas: list[Path], pacientes: Path) -> None:
    """`D` frente al error de verdad, con las poses que dejó `registro_simulado.py mide`."""
    todos = []

    @cache
    def coronas(quien: str) -> np.ndarray:
        escaneos = [lee_simulado(pacientes / quien, n) for n in ("superior", "inferior")]
        return np.vstack([V[fdi > 0] for _, V, fdi in escaneos])

    for carpeta in carpetas:
        grupos: dict[tuple, dict] = {}
        for ruta in sorted(carpeta.glob("*-*.json")):
            x = json.loads(ruta.read_text(encoding="utf-8"))
            if "error" in x:
                grupos.setdefault((x["mode"], x["slices_removed"]), {}).setdefault(
                    x["patient"], {})[x["arch"]] = x
        for (modo, huecos), personas in sorted(grupos.items()):
            filas = []
            for quien, p in personas.items():
                if len(p) < 2:
                    continue
                d = desacuerdo(p["superior"], p["inferior"], coronas(quien))
                e = [q["error"] for q in p.values()]
                filas.append((d["median_mm"], np.mean([q["median_mm"] for q in e]), d["max_mm"],
                              max(q["max_mm"] for q in e)))
            if not filas:
                continue
            f = np.array(filas)
            todos.append(f)
            lejos = f[:, 3] > PEOR_PUNTO_MM
            print(f"{carpeta.name}, {modo}, {'con huecos' if huecos else 'completa'}: {len(f)} "
                  f"personas; D {np.median(f[:, 0]):.2f} mm ({f[:, 0].min():.2f}-"
                  f"{f[:, 0].max():.2f}), y de 25 personas saldría entre "
                  "{:.2f} y {:.2f}".format(*_intervalo(f[:, 0], 25)) +
                  f"; error {np.median(f[:, 1]):.2f}; con algún punto a más de {PEOR_PUNTO_MM} mm, "
                  f"{lejos.sum()}, y D lo ve en {(f[lejos, 2] > PEOR_PUNTO_MM).sum()}", flush=True)
            dicen = [q for p in personas.values() for q in p.values()]
            if all("tooth_shift_mm" in q.get("report", {}) for q in dicen):
                print(f"  {dientes_sueltos(dicen)}", flush=True)
    f = np.vstack(todos)
    bien = f[:, 0] <= D_MEDIANA_MM
    print(f"con D de {D_MEDIANA_MM:.2f} mm o menos, {bien.sum()} de {len(f)}; el error de la que "
          f"más, {f[bien, 1].max():.2f} mm. Correlación de los logaritmos: "
          f"{np.corrcoef(np.log(f[:, :2].T))[0, 1]:.2f}")


def juguete(arriba: Escaneo, abajo: Escaneo, abierta_mm: float) -> cbct_agent.Serie:
    """Un CBCT de mentira para saber qué ve `entre_muelas`: los dos escaneos muerden como en el
    escáner, y luego la arcada de abajo baja `abierta_mm`."""
    marco, motivo = anatomical_frame(arriba.V, arriba.fdi)
    if marco is None:
        raise ValueError(motivo)
    a_lps = np.stack([-marco.derecha, -marco.anterior, marco.superior])
    return de_mentira(replace(arriba, V=arriba.V @ a_lps.T),
                      replace(abajo, V=abajo.V @ a_lps.T - [0, 0, abierta_mm]))


def de_mentira(arriba: Escaneo, abajo: Escaneo) -> cbct_agent.Serie:
    """Un CBCT con las coronas de dos escaneos que ya están en LPS: cada una, 1,3 mm de esmalte
    sobre dentina, con vóxeles de 0,25 mm, el desenfoque y el ruido de los de este conjunto."""
    paso = 0.25
    puntos = []
    for e in (arriba, abajo):
        T = e.V[e.F[(e.fdi[e.F] > 0).all(axis=1)]]
        puntos.append(np.vstack([T.reshape(-1, 3), (T + np.roll(T, 1, axis=1)).reshape(-1, 3) / 2,
                                 T.mean(axis=1)]))
    todos = np.vstack(puntos)
    x, y, z = (np.arange(a, b, paso) for a, b in zip(todos.min(0) - 4, todos.max(0) + 4,
                                                     strict=True))
    v = np.full((len(z), len(y), len(x)), 50.0)
    for P, lado in zip(puntos, (1, -1), strict=True):  # el diente sigue hacia su raíz
        i, j = (np.round((P[:, c] - eje[0]) / paso).astype(int) for c, eje in ((0, x), (1, y)))
        borde = np.full(v.shape[1:], np.inf)
        np.minimum.at(borde, (j, i), lado * P[:, 2])
        hay = np.isfinite(borde)
        cercano = ndi.distance_transform_edt(~hay, return_distances=False, return_indices=True)
        borde = np.where(ndi.binary_closing(hay, iterations=2), borde[tuple(cercano)], np.inf)
        dentro = lado * z[:, None, None] - borde
        lleno = np.clip(dentro / paso + 0.5, 0, 1) * (dentro < 7)
        v = np.maximum(v, 50 + lleno * (np.where(dentro < 1.3, 2900.0, 1900.0) - 50))
    v = ndi.gaussian_filter(v, 0.3 / paso) + np.random.default_rng(0).normal(0, 90, v.shape)
    return cbct_agent.Serie(
        volume=v.astype(np.float32), spacing=(paso, paso, paso), patient_id="", z=z, huecos=0,
        z_es_superior=True, origin_xy=(float(x[0]), float(y[0])))


def hueco_de_los_escaneos(escaneos: dict[str, Escaneo], dice: dict[str, dict]) -> dict:
    """Lo que ve `entre_muelas` en un CBCT de mentira con cada escaneo donde lo pone su registro.

    Si están en su sitio, es el hueco del CBCT de verdad, mordiera la persona o no. Si las dos
    arcadas se hunden hacia su raíz, es mayor."""
    return entre_muelas(de_mentira(*(replace(escaneos[a], V=lleva(dice[a], escaneos[a].V))
                                     for a in ARCADAS)))


def compara_huecos(filas: list[dict], salida: Path, datos: Path, etiquetas: Path) -> None:
    """El hueco entre las muelas de cada lado, en el CBCT y entre los dos escaneos colocados."""
    pares: dict[str, dict] = {}
    for x in filas:
        if "right_mm" not in x["mouth"] or not all(vale(x["own"][a]) for a in ARCADAS):
            continue
        try:
            b = hueco_de_los_escaneos(
                {a: lee_escaneo(datos, etiquetas, x["person"], a) for a in ARCADAS}, x["own"])
        except ValueError as e:
            pares[x["person"]] = {"why": str(e)}
            continue
        pares[x["person"]] = {q: [x["mouth"][f"{q}_mm"], b[f"{q}_mm"]] for q in ("right", "left")}
        print(x["person"], *(f"{q}: {c:.2f} y {e:.2f}" for q, (c, e) in
                             pares[x["person"]].items()), flush=True)
    salida.write_text(json.dumps(pares, indent=1) + "\n", encoding="utf-8")
    print(frase_de_los_huecos(pares))


def frase_de_los_huecos(pares: dict[str, dict]) -> str:
    """Cuánto se parecen, donde el hueco del CBCT se ve bien."""
    p = np.array([v for x in pares.values() if "why" not in x for v in x.values()])
    p = p[p[:, 0] >= HUECO_A_LA_VISTA_MM]
    d = p[:, 1] - p[:, 0]
    return (f"{len(p)} lados con {HUECO_A_LA_VISTA_MM} mm de hueco o más en el CBCT, de "
            f"{p[:, 0].min():.1f} a {p[:, 0].max():.1f}: entre los escaneos hay "
            f"{np.median(d):+.2f} mm (mediana); la mitad se aparta {np.median(np.abs(d)):.2f} como "
            f"mucho, y {int((np.abs(d) <= 0.5).sum())}, 0,5 como mucho; el que más, "
            f"{np.abs(d).max():.2f}.")


def borde(serie: cbct_agent.Serie, e: Escaneo, dice: dict) -> float:
    """Cuánto cae el gris por mm, de media, al cruzar hacia fuera las coronas puestas en esa pose.
    Es lo que el registro busca que sea lo mayor posible."""
    P, N, _ = bordes.corona_del_escaner(e.V, e.F, e.fdi)
    p, n = lleva(dice, P)[::3], N[::3] @ np.asarray(dice["rotation"]).T
    return bordes.caida(rejilla_de(serie, p), p, n, bordes.SALTOS[-1][0])[0]


def mira_despues(filas: list[dict], datos: Path, etiquetas: Path) -> None:
    """En quien mordía, cuánto se marca en el CBCT el borde de los dientes donde pone cada arcada
    su registro, y donde la pondrían el de la otra y la mordida del escáner. Si uno de los dos se
    hubiera ido, su arcada se vería igual de bien en el otro sitio. Y de todos los escaneos suyos
    que valen, lo que se iría cada diente suelto."""
    for x in sorted(filter(se_juzga, filas), key=lambda x: x["D_own"]["median_mm"]):
        caso, frases = x["person"], []
        serie = a_escala(lee_nifti(datos / caso / f"{caso}_cbct.nii.gz"), 1 / ESCALA_CBCT)
        for a, otra in zip(ARCADAS, ARCADAS[::-1], strict=True):
            e = lee_escaneo(datos, etiquetas, caso, a)
            suyo, el_otro = (borde(serie, e, x["own"][q]) for q in (a, otra))
            frases.append(f"{a} {suyo:.0f} y {el_otro:.0f} ({100 * el_otro / suyo - 100:+.0f} %)")
        print(f"{caso} D {x['D_own']['median_mm']:.2f} mm; el gris cae, por mm, en su sitio y en "
              f"el que dice la otra: {', '.join(frases)}", flush=True)
    print(dientes_sueltos([x["own"][a] for x in filas for a in ARCADAS if vale(x["own"][a])]))


def dientes_sueltos(dicen: list[dict]) -> str:
    """Lo que se iría cada diente, soltado él solo desde donde lo deja el registro."""
    todos = [s for r in dicen for s in r["report"]["tooth_shift_mm"].values()]
    vistos = np.array([s for s in todos if s is not None])
    lejos = len(todos) - int((vistos <= bordes.DIENTE_SUELTO_MM).sum())
    return (f"{len(todos)} dientes de {len(dicen)} escaneos: sueltos se irían "
            f"{np.median(vistos):.2f} mm (mediana; percentil 90, {np.percentile(vistos, 90):.2f}); "
            f"{lejos}, a más de {bordes.DIENTE_SUELTO_MM:.0f} mm o sin borde")


def escala_en_el_simulador(pacientes: list[Path]) -> None:
    """`escala_de` donde la respuesta es 1: qué dice, y cuánto se dispersa."""
    escalas = []
    for carpeta in pacientes:
        serie = cbct_agent._read_series(carpeta / "serie")
        for nombre in ("superior", "inferior"):
            stl, V, fdi = lee_simulado(carpeta, nombre)
            with np.load(carpeta / "verdad.npz") as z:
                sitio = z[f"{nombre}_sitio"].astype(np.float64)
            R, t = kabsch(V[fdi > 0], sitio[fdi > 0])
            e = Escaneo(stl, V, np.asarray(read_mesh(stl)["faces"]), fdi)
            escalas.append(100 * escala_de(serie, e, {"rotation": R, "translation": t}) - 100)
            print(f"{carpeta.parent.name}/{carpeta.name} {nombre}: {escalas[-1]:+.2f} %",
                  flush=True)
    print(f"{len(escalas)} escaneos: {np.median(escalas):+.2f} % de mediana, de "
          f"{min(escalas):+.2f} a {max(escalas):+.2f}; desviación {np.std(escalas, ddof=1):.2f}")


def comprueba(que: str, casos: list[str], datos: Path, etiquetas: Path, tmp: Path) -> None:
    """`regla`: ¿ve `entre_muelas` la boca abierta? `espejo`: ¿encaja peor el CBCT del revés?
    `mueve`: si se cambia la mordida del escáner a propósito, ¿lo ve `D`?"""
    for caso in casos:
        e = {a: lee_escaneo(datos, etiquetas, caso, a) for a in ARCADAS}
        if que == "regla":
            for abierta in (0, 0.25, 0.5, 0.75, 1.0):
                try:
                    b = entre_muelas(juguete(e["upper"], e["lower"], abierta))
                except ValueError as x:
                    print(f"{caso} abierta {abierta:.2f} mm: {x}", flush=True)
                    continue
                print(f"{caso} abierta {abierta:.2f} mm: hueco {b['right_mm']:.2f} y "
                      f"{b['left_mm']:.2f}, {'cerrada' if b['closed'] else 'abierta'}", flush=True)
            continue
        serie = a_escala(lee_nifti(datos / caso / f"{caso}_cbct.nii.gz"), 1 / ESCALA_CBCT)
        suyo = registra(serie, e, tmp)
        if que == "espejo":
            reves = registra(replace(serie, volume=serie.volume[:, :, ::-1].copy()), e, tmp)
            for a in ARCADAS:
                cae, del_reves = (r[a]["report"]["edge_slope"] for r in (suyo, reves))
                print(f"{caso} {a}: el gris cae {cae:.0f} por mm, y del revés {del_reves:.0f}"
                      f"{' (vetado)' if reves[a]['vetoed'] else ''}", flush=True)
            continue
        # El escaneo de abajo se mueve en el marco del CBCT, y se registra otra vez.
        ejes, R = ("a un lado", "atrás", "arriba"), np.asarray(suyo["lower"]["rotation"])
        cuanto = [(eje, mm) for eje in range(3) for mm in (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0)]
        movidos = {f"{ejes[eje]} {mm:+.2f} mm": corre(e["lower"], mm * R[eje], tmp / f"{k}.stl")
                   for k, (eje, mm) in enumerate(cuanto)}
        otras = registra(serie, movidos, tmp)
        X = e["lower"].coronas
        antes = (lleva(suyo["upper"], X) - lleva(suyo["lower"], X)).mean(axis=0)
        for (eje, _), (nombre, m) in zip(cuanto, movidos.items(), strict=True):
            d = (lleva(suyo["upper"], m.coronas) - lleva(otras[nombre], m.coronas)).mean(axis=0)
            d -= antes
            print(f"{caso} {nombre}: D cambia {d[eje]:+.2f} en ese eje y "
                  f"{np.linalg.norm(np.delete(d, eje)):.2f} en los otros", flush=True)


def corre(e: Escaneo, d: np.ndarray, stl: Path) -> Escaneo:
    """El mismo escaneo, corrido `d` mm y escrito en otro fichero."""
    write_binary_stl(stl, e.V + d, e.F)
    malla = read_mesh(stl)  # que ordena los vértices a su manera, pero no las caras
    fdi = np.zeros(len(malla["positions"]), np.int64)
    fdi[np.asarray(malla["faces"]).ravel()] = e.fdi[e.F.ravel()]
    return Escaneo(stl, malla["positions"].astype(np.float64), np.asarray(malla["faces"]), fdi)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    orden = ap.add_subparsers(dest="orden", required=True)
    m = orden.add_parser("mide", help="Mide a las personas de un grupo del sorteo.")
    m.add_argument("grupo", choices=("diseno", "examen", "reserva"))
    m.add_argument("--salida", type=Path, required=True)
    m.add_argument("--procesos", type=int, default=1)
    m.add_argument("--sin-numerar", action="store_true",
                   help="Empieza aunque haya escaneos que no se han podido numerar.")
    r = orden.add_parser("resume", help="Las tablas y los criterios de una carpeta ya medida.")
    h = orden.add_parser("huecos", help="El hueco entre las muelas en el CBCT y entre los dos "
                                        "escaneos colocados, en una carpeta ya medida.")
    d = orden.add_parser("despues", help="Dónde se ve mejor el borde de los dientes, y cuánto se "
                                         "iría cada uno suelto, en una carpeta ya medida.")
    for q in (r, h, d):
        q.add_argument("salida", type=Path)
        q.add_argument("--ilegibles", nargs="+", default=[], metavar="PERSONA",
                       help="Personas cuyos escaneos el programa no abre: cuentan como fallo. El "
                            "resumen va en otro fichero.")
    c = orden.add_parser("comprueba", help="Las pruebas de diseño.")
    c.add_argument("que", choices=("regla", "espejo", "mueve", "simulador", "escala"))
    c.add_argument("cuales", nargs="+", help="Personas. Con `simulador`, carpetas ya medidas; con "
                                             "`escala`, las de los pacientes simulados.")
    for q in (m, h, d, c):
        q.add_argument("--datos", type=Path, default=DATOS)
        q.add_argument("--etiquetas", type=Path, default=ETIQUETAS)
    args = ap.parse_args(argv)
    if args.orden == "comprueba" and args.que in ("simulador", "escala"):
        carpetas = [Path(q) for q in args.cuales]
        if args.que == "escala":
            escala_en_el_simulador(carpetas)
        else:
            en_el_simulador(carpetas, SIMULADOS)
        return 0
    if args.orden == "comprueba":
        with TemporaryDirectory(dir=args.etiquetas) as tmp:
            comprueba(args.que, args.cuales, args.datos, args.etiquetas, Path(tmp))
        return 0
    if args.orden == "mide":
        ejecucion = registro_ejecucion(sys.argv if argv is None else argv, 0)
        codigo = ejecucion["code"]
        commit = codigo["git_head"][:10] + (" con cambios" if codigo["git_dirty"] else "")
        casos = json.loads(SORTEO.read_text(encoding="utf-8"))[args.grupo]
        faltan, sin_numero = que_falta(casos, args.datos, args.etiquetas)
        if faltan or (sin_numero and not args.sin_numerar):
            raise SystemExit(f"⚠ no empiezo: faltan {', '.join(faltan + sin_numero)}")
        args.salida.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(args.procesos) as ex:
            for hecha in [ex.submit(mide_persona, caso, otro, args.datos, args.etiquetas,
                                    args.salida, commit)
                          for caso, otro in zip(casos, casos[1:] + casos[:1], strict=True)]:
                hecha.result()
        ejecucion["finished_at"] = datetime.now(UTC).isoformat()
        escribe_registro(ejecucion, args.salida)
    ilegibles = [] if args.orden == "mide" else args.ilegibles
    filas = sin_abrir([json.loads(p.read_text(encoding="utf-8"))
                       for p in sorted(args.salida.glob(PERSONA_JSON))], ilegibles)
    if args.orden == "huecos":
        compara_huecos(filas, args.salida / "huecos.json", args.datos, args.etiquetas)
        return 0
    if args.orden == "despues":
        mira_despues(filas, args.datos, args.etiquetas)
        return 0
    resumen, cual = resume(filas), "-sin-".join(["resumen", *ilegibles])
    for nombre, texto in ((f"{cual}.json", json.dumps(resumen, indent=2) + "\n"),
                          (f"{cual}.md", informe_md(resumen, filas))):
        (args.salida / nombre).write_text(texto, encoding="utf-8")
    print(texto)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
