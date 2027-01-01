#!/usr/bin/env python
"""registro_comparado.py — El registro de un trabajo publicado y un ICP corriente, en los simulados.

    R=data/processed/registro-simulado C=data/processed/registro-comparado
    ~/.venvs/dental-gpu/bin/python scripts/registro_comparado.py segmenta $R/apartados-2/* \\
        --modelo data/processed/cbct-diente/modelo_p025.pt --salida $C/dientes
    uv run python scripts/registro_simulado.py mide $R/apartados-2/* --salida $C/nuestro
    uv run python scripts/registro_comparado.py mide $R/apartados-2/* --dientes $C/dientes \\
        --salida $C/medida --nuestro $C/nuestro

Compara el registro del producto (`fusion_agents.bordes`) con otros dos, en los pacientes de
`scripts/paciente_simulado.py` y con las cuentas de `scripts/registro_simulado.py`:

- **El de Kim et al.**, *Best of Both Modalities* (MICCAI 2024, doi:10.1007/978-3-031-72069-7_52).
  Casa los centroides de cada diente en las dos pruebas, ajusta las coronas con un ICP de punto a
  plano en el que cada diente solo busca pareja en el suyo, y repite el ajuste por grupos de tres
  dientes vecinos. Necesita los dientes del CBCT separados y con su número.
- **Un ICP corriente**: arranca de los mismos centroides y ajusta la corona entera, de punto a
  plano, contra el contorno que da un umbral en la imagen.

De qué diente es cada vóxel lo dice una de dos segmentaciones. La `exacta` es la verdad del
simulador: la mejor que podría haber. En la `red`, qué es diente lo dice el modelo del proyecto, y
de qué diente es cada trozo, otra vez la verdad.

Nada de esto entra en el pipeline. Qué se mide, cómo se lee y qué se ha decidido a favor de los
otros dos: `docs/research/registro-comparado.md`.

`segmenta` escribe dos ficheros por paciente y necesita torch; `mide`, un JSON por escaneo y
condición. Los dos se saltan lo que ya está: si se cortan, se vuelven a lanzar igual.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))
sys.path.insert(0, str(RAIZ / "apps/agent-orchestrator/src"))
sys.path.insert(0, str(RAIZ / "scripts"))

import paciente_simulado as simulador  # noqa: E402
from caso_completo import escribe_registro, registro_ejecucion  # noqa: E402
from fusion_agents.bordes import corona_del_escaner  # noqa: E402
from fusion_agents.registration import (  # noqa: E402
    EPSILON_IOS_CBCT_MM,
    kabsch,
    paso_punto_plano,
)
from ingestion_agents import cbct_agent  # noqa: E402
from ingestion_agents.mesh_agent import read_mesh  # noqa: E402
from numero_simulado import del_escaneo  # noqa: E402
from registro_entre_cbct import _a_json  # noqa: E402
from registro_simulado import (  # noqa: E402
    ARCADAS,
    CUBIERTOS,
    DE_OTRO,
    ESCANEOS,
    SERIES,
    _fila,
    _id,
    con_huecos,
    error_de,
    lee_escaneo,
)

RESUMEN_EN = "Compares the scan registration with a published one and a plain ICP, on simulations."

Pose = tuple[np.ndarray, np.ndarray]  # (R, t): del escáner al CBCT

# --- las segmentaciones ----------------------------------------------------- #
LEJOS_MM = 4.0      # más allá, la distancia exacta a un diente no se guarda
DE_NADIE_MM = 1.0   # lo que la red marca a más de esto de cualquier diente no es de ninguno
MINIMO_PUNTOS = 50

# --- los ajustes, elegidos con los seis pacientes de diseño (nota, §4) ------- #
# De Kim, `(etapa gruesa, etapa fina)` con cada segmentación.
KIM: dict[str, tuple[dict, dict]] = {
    "exacta": ({"recorta": 0.8}, {"recorta": 0.8, "topes": (0.5,)}),
    "red": ({"topes": (np.inf, 1.0, 0.5)}, {"topes": (0.5,)}),
}
# Del ICP corriente: a qué gris está el contorno, y cómo se ajusta a él.
NIVEL = 1000.0
CORRIENTE: dict = {"angulo": 30.0, "recorta": 0.8, "topes": (3.0, 1.0, 0.5)}
MARGEN_MM = 8.0  # alrededor de las coronas, hasta dónde se saca el contorno de la imagen

# Ninguno de los dos trae un aviso. Se les pone este: un diente encaja si queda, de mediana, a menos
# de `CERCA_MM` de la superficie, y se avisa si no encajan al menos `DIENTES_CERCA` de ellos.
CERCA_MM, DIENTES_CERCA = 0.4, 0.4

# --- cómo se lee (nota, §5) ------------------------------------------------- #
NADA_MM = 0.05  # una diferencia menor no es nada en la práctica
VUELTA_GRADOS = 90.0
# Las condiciones, y cuáles son las que se juzgan. Las demás van al lado.
MODOS = {
    "kim-exacta": "Publicado, segmentación exacta",
    "kim-exacta-gruesa": "… sin la etapa fina",
    "kim-red-gruesa": "Publicado sin la etapa fina, segmentación de la red",
    "kim-red": "… con la etapa fina",
    "icp-red": "ICP corriente",
    "icp-exacta": "… con los centroides de la segmentación exacta",
}
JUZGADOS = ("kim-exacta", "kim-red-gruesa", "icp-red")
CON_OTRO = " con el escaneo de otro"


@dataclass(frozen=True)
class Superficie:
    """Los puntos de una superficie del CBCT, en mm, y sus normales hacia fuera."""

    puntos: np.ndarray
    normales: np.ndarray

    @classmethod
    def une(cls, partes: Sequence[Superficie]) -> Superficie:
        return cls(np.vstack([p.puntos for p in partes]), np.vstack([p.normales for p in partes]))


def superficie(v: np.ndarray, nivel: float, ejes: Sequence[np.ndarray]) -> Superficie:
    """Donde `v` cruza `nivel`: los vértices que daría *marching cubes*, uno por cada arista de la
    rejilla que cruza la superficie. Dentro es donde `v` es mayor. `ejes` son las posiciones en
    (z, y, x), y los cortes pueden no ir seguidos."""
    v = np.asarray(v, dtype=np.float32)
    pendiente = np.gradient(v, *ejes)
    puntos, normales = [], []
    for eje in range(3):
        antes, despues = (tuple(s if e == eje else slice(None) for e in range(3))
                          for s in (slice(None, -1), slice(1, None)))
        i = np.nonzero((v[antes] > nivel) != (v[despues] > nivel))
        j = tuple(q + (e == eje) for e, q in enumerate(i))
        u = (nivel - v[i]) / (v[j] - v[i])
        puntos.append(np.stack([(1 - u) * x[a] + u * x[b]
                                for x, a, b in zip(ejes, i, j, strict=True)][::-1], axis=1))
        normales.append(np.stack([-(1 - u) * g[i] - u * g[j] for g in pendiente][::-1], axis=1))
    N = np.vstack(normales).astype(np.float64)
    return Superficie(np.vstack(puntos).astype(np.float64),
                      N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9))


# --- los dientes del CBCT --------------------------------------------------- #
def rejilla(serie: cbct_agent.Serie) -> list[np.ndarray]:
    """Las posiciones (z, y, x) de los vóxeles, en mm."""
    (sx, sy, _), (ox, oy) = serie.spacing, serie.origin_xy
    _, filas, columnas = serie.volume.shape
    return [serie.z, oy + np.arange(filas) * sy, ox + np.arange(columnas) * sx]


def dientes_exactos(grupo: str, caso: int, boca_a_cbct: np.ndarray, ejes: Sequence[np.ndarray]
                    ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """`{diente: (esquina, distancia)}`: los dientes enteros con los que se fabricó al paciente, en
    una caja de vóxeles alrededor de cada uno. La distancia es negativa dentro."""
    paciente = simulador.fabrica(grupo, caso)
    R, t = boca_a_cbct[:, :3], boca_a_cbct[:, 3]
    salida = {}
    for arcada in paciente["arcadas"]:
        for codigo, p in simulador.piezas(*arcada, paciente["rng"]).items():
            puntas = np.stack([p.c + p.a * (p.punta - 2.0), p.c + p.a * (p.cuello + p.largo + 1.5)])
            puntas, radio = puntas @ R.T + t, 1.45 * p.medio.max() + 1.5
            caja = [slice(*np.clip(np.searchsorted(e, (a, b)), 0, len(e))) for e, a, b in zip(
                ejes, puntas.min(0)[::-1] - radio, puntas.max(0)[::-1] + radio, strict=True)]
            q = np.stack(np.meshgrid(*(e[c] for e, c in zip(ejes, caja, strict=True)),
                                     indexing="ij")[::-1], axis=-1)
            d = p.solido((q.reshape(-1, 3) - t) @ R)[0].reshape(q.shape[:3])
            salida[int(codigo)] = (np.array([c.start for c in caja]),
                                   np.clip(d, -LEJOS_MM, LEJOS_MM).astype(np.float16))
    return salida


def reparte(dientes: dict[int, tuple[np.ndarray, np.ndarray]], prob: np.ndarray
            ) -> tuple[dict[int, np.ndarray], float]:
    """`(probabilidad de cada diente en su caja, Dice)`: lo que marca la red, repartido entre los
    dientes de verdad. Cada vóxel es del más cercano, si lo tiene a menos de `DE_NADIE_MM`."""
    cerca = np.full(prob.shape, LEJOS_MM, dtype=np.float32)
    cajas = {q: tuple(slice(a, a + n) for a, n in zip(o, d.shape, strict=True))
             for q, (o, d) in dientes.items()}
    for q, (_, d) in dientes.items():
        np.minimum(cerca[cajas[q]], d, out=cerca[cajas[q]])
    partes = {q: np.where((d <= cerca[cajas[q]]) & (d < DE_NADIE_MM), prob[cajas[q]], 0.0)
              for q, (_, d) in dientes.items()}
    dice = 2 * ((prob > 0.5) & (cerca < 0)).sum() / ((prob > 0.5).sum() + (cerca < 0).sum())
    return partes, float(dice)


def segmenta(carpeta: Path, modelo: Path, salida: Path) -> None:
    """Las dos segmentaciones de un paciente, en un fichero."""
    from composicion_cbct_ios import probabilidad_por_modelo

    grupo, caso = carpeta.parent.name, int(carpeta.name)
    destino = salida / f"{grupo}-{caso}.npz"
    if destino.is_file():
        return
    serie = cbct_agent._read_series(carpeta / "serie")
    with np.load(carpeta / "verdad.npz") as z:
        dientes = dientes_exactos(grupo, caso, z["boca_a_cbct"], rejilla(serie))
    prob = probabilidad_por_modelo(serie.volume, modelo, espaciado=np.asarray(serie.spacing))
    partes, dice = reparte(dientes, prob)
    temporal = destino.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporal, dientes=np.array(sorted(dientes)), dice=dice,
        **{f"o{q}": o for q, (o, _) in dientes.items()},
        **{f"d{q}": d for q, (_, d) in dientes.items()},
        **{f"p{q}": np.round(p * 255).astype(np.uint8) for q, p in partes.items()})
    temporal.replace(destino)
    print(f"{destino.stem}: Dice de la red {dice:.3f}", flush=True)


def superficies(fichero: Path, ejes: Sequence[np.ndarray], quedan: np.ndarray, segmentacion: str
                ) -> dict[int, Superficie]:
    """La superficie de cada diente según una segmentación, solo con los cortes que `quedan`."""
    salida = {}
    with np.load(fichero) as f:
        for q in f["dientes"]:
            o = f[f"o{q}"]
            v = -f[f"d{q}"].astype(np.float32) if segmentacion == "exacta" else f[f"p{q}"] / 255.0
            caja = [slice(a, a + n) for a, n in zip(o, v.shape, strict=True)]
            hay = quedan[caja[0]]
            v, suyos = v[hay], [e[c] for e, c in zip(ejes, caja, strict=True)]
            suyos[0] = suyos[0][hay]
            if segmentacion == "red":  # sin las motas sueltas
                trozos, n = ndi.label(v > 0.5)
                if n == 0:
                    continue
                mayor = np.argmax(np.bincount(trozos.ravel())[1:]) + 1
                v = np.where((trozos == mayor) | (v <= 0.5), v, 0.0)
            s = superficie(v, 0.0 if segmentacion == "exacta" else 0.5, suyos)
            if len(s.puntos) >= MINIMO_PUNTOS:
                salida[int(q)] = s
    return salida


# --- los registros ---------------------------------------------------------- #
APARTE = 1e3  # mm: separa los dientes en la cuarta coordenada, para buscar pareja solo en el suyo


class Destino:
    """Busca el punto más cercano de la superficie; con `por_diente`, solo en el mismo diente."""

    def __init__(self, dientes: dict[int, Superficie], por_diente: bool = True) -> None:
        todo = Superficie.une(list(dientes.values()))
        self.puntos, self.normales, self.por_diente = todo.puntos, todo.normales, por_diente
        de = np.repeat(list(dientes), [len(s.puntos) for s in dientes.values()])
        self.arbol = cKDTree(np.c_[todo.puntos, de * APARTE] if por_diente else todo.puntos)

    def __call__(self, p: np.ndarray, fdi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.arbol.query(np.c_[p, fdi * APARTE] if self.por_diente else p, workers=-1)


def por_centroides(P: np.ndarray, fdi: np.ndarray, dientes: dict[int, Superficie]) -> Pose:
    """La pose que mejor casa los centroides de los dientes."""
    return kabsch(np.array([P[fdi == q].mean(axis=0) for q in dientes]),
                  np.array([s.puntos.mean(axis=0) for s in dientes.values()]))


def solo_coronas(P: np.ndarray, fdi: np.ndarray, dientes: dict[int, Superficie], R: np.ndarray,
                 raiz: np.ndarray) -> dict[int, Superficie]:
    """De cada diente del CBCT, lo que mide de alto su corona en el escaneo, contado desde la
    punta. `raiz` es hacia dónde van las raíces en el CBCT."""
    salida = {}
    for q, s in dientes.items():
        alto = np.ptp(np.percentile(P[fdi == q] @ R.T @ raiz, (1, 99)))
        h = s.puntos @ raiz
        corona = h <= np.percentile(h, 1) + alto
        salida[q] = Superficie(s.puntos[corona], s.normales[corona])
    return salida


def icp(P: np.ndarray, N: np.ndarray, fdi: np.ndarray, destino: Destino, R: np.ndarray,
        t: np.ndarray, *, angulo: float = 60.0, recorta: float = 1.0,
        topes: Sequence[float] = (np.inf,), normal_del_escaner: bool = False, vueltas: int = 100,
        quieto_mm: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """ICP de punto a plano. Empareja cada vértice con el punto más cercano y se queda con las
    parejas cuyas normales no forman más de `angulo` grados, a menos del tope de cada etapa y, de
    esas, con la fracción `recorta` más cercana."""
    muestra = P[:: max(1, len(P) // 200)]
    for tope in topes:
        for _ in range(vueltas):
            p, n = P @ R.T + t, N @ R.T
            d, j = destino(p, fdi)
            vale = d < min(tope, APARTE / 2)
            vale[vale] = np.einsum("ij,ij->i", n[vale], destino.normales[j[vale]]) > np.cos(
                np.radians(angulo))
            if vale.sum() < MINIMO_PUNTOS:  # nada a lo que ajustarse: se queda donde está
                return R, t
            if recorta < 1.0:
                vale &= d <= np.quantile(d[vale], recorta)
            q = destino.puntos[j[vale]]
            dR, dt = paso_punto_plano(
                p[vale], q, n[vale] if normal_del_escaner else destino.normales[j[vale]])
            antes = muestra @ R.T + t
            R, t = dR @ R, dR @ t + dt
            if np.linalg.norm(muestra @ R.T + t - antes, axis=1).max() < quieto_mm:
                break
    return R, t


def a_lo_largo(codigos: np.ndarray) -> list[int]:
    """Los dientes en el orden en que están en la arcada."""
    return sorted((int(q) for q in codigos),
                  key=lambda q: q % 10 if q // 10 in (2, 3) else -(q % 10))


def por_grupos(P: np.ndarray, N: np.ndarray, fdi: np.ndarray, destino: Destino, R: np.ndarray,
               t: np.ndarray, **ajuste) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """La etapa fina de Kim: grupos de tres dientes seguidos, de un extremo al otro de la arcada, y
    cada grupo sale de donde lo dejó el anterior. Devuelve la pose de cada diente."""
    orden = a_lo_largo(np.unique(fdi))
    poses = {q: (R, t) for q in orden}
    for grupo in zip(orden, orden[1:], orden[2:], strict=False):
        suyos = np.flatnonzero(np.isin(fdi, grupo))
        p, n = np.empty((len(suyos), 3)), np.empty((len(suyos), 3))
        for q in grupo:
            es, (Rq, tq) = fdi[suyos] == q, poses[q]
            p[es], n[es] = P[suyos[es]] @ Rq.T + tq, N[suyos[es]] @ Rq.T
        dR, dt = icp(p, n, fdi[suyos], destino, np.eye(3), np.zeros(3), **ajuste)
        for q in grupo:
            Rq, tq = poses[q]
            poses[q] = dR @ Rq, dR @ tq + dt
    return poses


def kim(P: np.ndarray, N: np.ndarray, fdi: np.ndarray, dientes: dict[int, Superficie],
        segmentacion: str) -> tuple[Pose, dict[int, Pose], Destino]:
    """El registro publicado: `(pose tras la etapa gruesa, pose de cada diente tras la fina)`."""
    gruesa, fina = KIM[segmentacion]
    destino = Destino(dientes)
    pose = icp(P, N, fdi, destino, *por_centroides(P, fdi, dientes), **gruesa)
    return pose, por_grupos(P, N, fdi, destino, *pose, normal_del_escaner=True, **fina), destino


def arranque(P: np.ndarray, fdi: np.ndarray, dientes: dict[int, Superficie], raiz: np.ndarray
             ) -> Pose:
    """La pose de los centroides, pero solo de la parte de corona de los dientes del CBCT. Con el
    diente entero, la raíz deja el escaneo unos 6 mm hacia ella, y de ahí el ICP no sale."""
    pose = por_centroides(P, fdi, dientes)
    for _ in range(3):
        pose = por_centroides(P, fdi, solo_coronas(P, fdi, dientes, pose[0], raiz))
    return pose


def contorno(serie: cbct_agent.Serie, quedan: np.ndarray, p: np.ndarray) -> Destino:
    """La superficie que da el umbral en la imagen, alrededor de los puntos `p`."""
    ejes = rejilla(serie)
    caja = tuple(slice(*np.clip(np.searchsorted(e, (a, b)), 0, len(e))) for e, a, b in zip(
        ejes, p.min(0)[::-1] - MARGEN_MM, p.max(0)[::-1] + MARGEN_MM, strict=True))
    hay, suyos = quedan[caja[0]], [e[c] for e, c in zip(ejes, caja, strict=True)]
    suyos[0] = suyos[0][hay]
    return Destino({0: superficie(serie.volume[caja][hay], NIVEL, suyos)}, por_diente=False)


def encajan(P: np.ndarray, fdi: np.ndarray, destino: Destino, pose: Pose) -> float:
    """Qué parte de los dientes queda, de mediana, a menos de `CERCA_MM` de la superficie."""
    d, _ = destino(P @ pose[0].T + pose[1], fdi)
    return float(np.mean([np.median(d[fdi == q]) < CERCA_MM for q in np.unique(fdi)]))


# --- la medida -------------------------------------------------------------- #
@dataclass(frozen=True)
class Escaneo:
    """Un escaneo simulado, con sus etiquetas y dónde está de verdad cada vértice."""

    V: np.ndarray
    F: np.ndarray
    etiquetas: np.ndarray  # las del modelo que numera los escaneos, limpias
    fdi: np.ndarray        # las del clínico
    sitio: np.ndarray
    hacia_raiz: np.ndarray  # en la verdad: con esto se mide
    arriba: np.ndarray      # en el DICOM: esto es lo que sabe un registro

    @classmethod
    def lee(cls, carpeta: Path, nombre: str) -> Escaneo:
        stl, V, etiquetas = lee_escaneo(carpeta, nombre)
        eje = np.array([0.0, 0.0, 1.0 if nombre == "superior" else -1.0])
        with np.load(carpeta / "verdad.npz") as z:
            return cls(V, np.asarray(read_mesh(stl)["faces"]), etiquetas,
                       z[f"{nombre}_fdi"].astype(int), z[f"{nombre}_sitio"].astype(np.float64),
                       z["boca_a_cbct"][:, :3] @ eje, eje)

    def entrada(self, dientes: dict[int, Superficie], segmentacion: str, suyo: bool
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, Superficie]]:
        """`(vértices de corona, normales, número, dientes del CBCT)`, con los números casados.

        Con la segmentación exacta el escaneo lleva también las etiquetas del clínico. Con la de la
        red, las del modelo, y cada diente del CBCT recibe el número que el escaneo le puso al suyo:
        que los dos coincidan se da por hecho, menos si el escaneo es de otra persona.
        """
        P, N, fdi = corona_del_escaner(
            self.V, self.F, self.fdi if segmentacion == "exacta" else self.etiquetas)
        if segmentacion == "red" and suyo:
            tabla = del_escaneo(self.fdi, self.etiquetas)
            juntos: dict[int, list[Superficie]] = {}
            for q, s in dientes.items():
                juntos.setdefault(int(tabla[q]), []).append(s)
            dientes = {q: Superficie.une(s) for q, s in juntos.items()}
        comunes = [int(q) for q in np.unique(fdi) if q in dientes]
        hay = np.isin(fdi, comunes)
        return P[hay], N[hay], fdi[hay], {q: dientes[q] for q in comunes}

    def error(self, poses: dict[int, Pose], de: np.ndarray) -> dict:
        """El error en la corona si cada vértice se mueve con su diente, o con el más cercano de los
        que tienen pose. `de` es el diente de cada vértice."""
        corona, con = self.fdi > 0, np.isin(de, list(poses))
        suyo = de[con][cKDTree(self.V[con]).query(self.V[corona])[1]]
        movidos = np.empty((int(corona.sum()), 3))
        for q in np.unique(suyo):
            R, t = poses[int(q)]
            movidos[suyo == q] = self.V[corona][suyo == q] @ R.T + t
        return error_de(movidos, self.sitio[corona], self.hacia_raiz)

    def giro(self, R: np.ndarray) -> float:
        """Cuántos grados se aparta ese giro del bueno."""
        corona = self.fdi > 0
        bueno, _ = kabsch(self.V[corona], self.sitio[corona])
        return float(np.degrees(np.arccos(np.clip((np.trace(R @ bueno.T) - 1) / 2, -1, 1))))


def registra(e: Escaneo, suyo: bool, modo: str, dientes: dict[int, Superficie],
             serie: cbct_agent.Serie, quedan: np.ndarray) -> list[tuple[str, dict]]:
    """`[(condición, lo que sale)]` de un escaneo con `modo`, `kim-…` o `icp-…`."""
    que, segmentacion = modo.split("-")
    P, N, fdi, casados = e.entrada(dientes, segmentacion, suyo)
    de = e.fdi if segmentacion == "exacta" else e.etiquetas
    if que == "kim":
        pose, poses, destino = kim(P, N, fdi, casados, segmentacion)
        finales = {f"{modo}-gruesa": dict.fromkeys(poses, pose), modo: poses}
    else:
        pose = arranque(P, fdi, casados, e.arriba)
        P, N, fdi = corona_del_escaner(e.V, e.F, e.etiquetas)
        de, destino = e.etiquetas, contorno(serie, quedan, P @ pose[0].T + pose[1])
        pose = icp(P, N, fdi, destino, *pose, **CORRIENTE)
        finales = {modo: dict.fromkeys((int(q) for q in np.unique(fdi)), pose)}
    parte = encajan(P, fdi, destino, pose)
    salida = {"fitting_teeth": parte, "warned": parte < DIENTES_CERCA,
              "surface_distance_mm": float(destino(P @ pose[0].T + pose[1], fdi)[0].mean()),
              "rotation": pose[0], "translation": pose[1]}
    if suyo:
        salida |= {"rotation_deg": e.giro(pose[0])}
    return [(k, salida | ({"error": e.error(p, de)} if suyo else {})) for k, p in finales.items()]


def mide_paciente(carpeta: Path, otro: Path, segmentado: Path, destino: Path, commit: str) -> None:
    """Los dos escaneos de un paciente, y los dos del siguiente puestos en su CBCT, con la serie
    completa y con huecos."""
    paciente = f"{carpeta.parent.name}/{carpeta.name}"
    serie = cbct_agent._read_series(carpeta / "serie")
    cortes = {False: np.ones(len(serie.z), dtype=bool),
              True: np.isin(serie.z, con_huecos(serie, paciente).z)}
    for huecos, quedan in cortes.items():
        dientes = {s: superficies(segmentado / f"{carpeta.parent.name}-{carpeta.name}.npz",
                                  rejilla(serie), quedan, s) for s in KIM}
        for nombre in ARCADAS:
            for de_quien in (carpeta, otro):
                suyo, e = de_quien == carpeta, Escaneo.lee(de_quien, nombre)
                for modo in ("kim-exacta", "kim-red", "icp-red", "icp-exacta"):
                    sufijo = "" if suyo else CON_OTRO
                    if (destino / f"{_id(carpeta, nombre, modo + sufijo, huecos)}.json").is_file():
                        continue
                    inicio = time.perf_counter()
                    try:
                        filas = registra(e, suyo, modo, dientes[modo.split("-")[1]], serie, quedan)
                    except Exception as x:  # cuenta como un escaneo sin pose, y se dice cuál
                        filas = [(k, {"exception": f"{type(x).__name__}: {x}"})
                                 for k in MODOS if k.removesuffix("-gruesa") == modo]
                    for k, fila in filas:
                        fila |= {"patient": paciente, "arch": nombre, "mode": k + sufijo,
                                 "slices_removed": huecos, "commit": commit,
                                 "seconds": round(time.perf_counter() - inicio, 1)}
                        ruta = destino / f"{_id(carpeta, nombre, k + sufijo, huecos)}.json"
                        ruta.with_suffix(".tmp").write_text(json.dumps(
                            _a_json(fila), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                        ruta.with_suffix(".tmp").replace(ruta)


# --- las cuentas ------------------------------------------------------------ #
def compara(otro: list[dict], nuestro: list[dict]) -> dict:
    """Escaneo a escaneo. Gana quien quede más cerca en `CUBIERTOS` escaneos o más sin sacar del
    límite ninguno que el otro deje dentro; si no gana ninguno, empatan. Sin los 24, `None`."""
    def de(filas: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        orden = sorted(filas, key=lambda x: (x["patient"], x["arch"]))
        e = [x.get("error", {"median_mm": np.inf, "max_mm": np.inf}) for x in orden]
        return tuple(np.array([x[k] for x in e]) for k in ("median_mm", "max_mm"))

    if len(otro) != len(nuestro):
        raise ValueError(f"no son los mismos escaneos: {len(otro)} y {len(nuestro)}")
    (a, peor_a), (b, peor_b) = de(otro), de(nuestro)
    dentro_a, dentro_b = peor_a <= EPSILON_IOS_CBCT_MM, peor_b <= EPSILON_IOS_CBCT_MM
    mejor, suyo = int((a < b).sum()), int((b < a).sum())
    gana = ("other" if mejor >= CUBIERTOS and not (dentro_b & ~dentro_a).any() else
            "ours" if suyo >= CUBIERTOS and not (dentro_a & ~dentro_b).any() else "tie")
    diferencia = float(np.median(a - b))
    return {"winner": gana if len(otro) == ESCANEOS else None,
            "other_closer": mejor, "ours_closer": suyo, "median_difference_mm": diferencia,
            "matters": abs(diferencia) >= NADA_MM}


def resume(filas: list[dict], nuestras: list[dict]) -> dict:
    """Las cifras de cada condición y su comparación con el nuestro, que llega como lo escribe
    `registro_simulado.py mide` con `auto`."""
    salida: dict = {"commits": sorted({x["commit"] for x in filas + nuestras}), "series": {}}
    for serie, huecos in SERIES.items():
        suyas = [x for x in filas + nuestras if x["slices_removed"] == huecos]
        nuestro = [x for x in suyas if x["mode"] == "auto"]
        tabla = {}
        for modo in ("auto", *MODOS):
            f = [x for x in suyas if x["mode"] == modo]
            otros = [x for x in suyas if x["mode"] == (
                DE_OTRO if modo == "auto" else modo + CON_OTRO)]
            e = [x["error"] for x in f if "error" in x]
            if not e:
                continue
            medianas, maximos = ([x[k] for x in e] for k in ("median_mm", "max_mm"))
            avisa = "vetoed" if modo == "auto" else "warned"
            buenos = [x for x in f if "error" in x and x["error"]["max_mm"] <= EPSILON_IOS_CBCT_MM]
            malos = [x for x in f if x not in buenos]
            tabla[modo] = {
                "scans": len(f), "median_mm": float(np.median(medianas)),
                "median_range_mm": [min(medianas), max(medianas)],
                "max_median_mm": float(np.median(maximos)), "max_worst_mm": max(maximos),
                "vertical_mean_mm": float(np.mean([x["vertical_mm"] for x in e])),
                "within": len(buenos),
                "flipped": sum(x.get("rotation_deg", 0.0) > VUELTA_GRADOS for x in f),
                "good_warned": sum(bool(x.get(avisa)) for x in buenos),
                "bad_warned": [sum(bool(x.get(avisa)) for x in malos), len(malos)],
                "other_person_warned": [sum(bool(x.get(avisa)) for x in otros), len(otros)],
                "seconds_median": float(np.median([x["seconds"] for x in f]))}
            if modo != "auto":
                tabla[modo]["versus"] = compara(f, nuestro)
        salida["series"][serie] = tabla
    return salida


def informe_md(r: dict) -> str:
    """Las tablas que van a la nota."""
    lineas = [f"Medido con el código de {', '.join(f'`{c}`' for c in r['commits'])}.", ""]
    quien = {"other": "el otro", "ours": "el nuestro", "tie": "empatan", None: "no son 24"}
    for serie, tabla in r["series"].items():
        lineas += [f"Serie {serie}:", "", _fila(
            "Registro", "Error mediano (mm)", "Peor punto, mediana", "Peor punto, peor caso",
            "Dentro de 1,5 mm", "Del revés", "Avisa de los buenos", "Avisa si es de otro"),
            "|---|---|---|---|---|---|---|---|"]
        frente = [_fila("Frente al nuestro", "Más cerca el otro", "Más cerca el nuestro",
                        "Diferencia mediana (mm)", "Gana"), "|---|---|---|---|---|"]
        for modo, c in tabla.items():
            nombre = "**El nuestro**" if modo == "auto" else MODOS[modo]
            lineas.append(_fila(
                nombre, "{:.2f} ({:.2f}–{:.2f})".format(c["median_mm"], *c["median_range_mm"]),
                f"{c['max_median_mm']:.2f}", f"{c['max_worst_mm']:.2f}",
                f"{c['within']} de {c['scans']}", f"{c['flipped']}",
                f"{c['good_warned']} de {c['within']}",
                "{} de {}".format(*c["other_person_warned"])))
            if (v := c.get("versus")) is None:
                continue
            frente.append(_fila(
                nombre + (" (se juzga)" if modo in JUZGADOS else ""), f"{v['other_closer']}",
                f"{v['ours_closer']}", f"{v['median_difference_mm']:+.3f}",
                quien[v["winner"]] + ("" if v["matters"] else "; en la práctica, igual")))
        lineas += ["", *frente, ""]
    return "\n".join(lineas)


def _filas(carpeta: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(carpeta.glob("*-*.json"))
            if p.name != "run-record.json"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    orden = ap.add_subparsers(dest="orden", required=True)
    s = orden.add_parser("segmenta", help="Los dientes del CBCT de cada paciente, de dos maneras.")
    s.add_argument("--modelo", type=Path, required=True, help="El segmentador del CBCT.")
    m = orden.add_parser("mide", help="Registra los pacientes con los otros dos.")
    m.add_argument("--dientes", type=Path, required=True, help="Lo que escribe `segmenta`.")
    m.add_argument("--procesos", type=int, default=1)
    for q in (s, m):
        q.add_argument("pacientes", type=Path, nargs="+")
        q.add_argument("--salida", type=Path, required=True)
    r = orden.add_parser("resume", help="Las tablas y quién gana.")
    r.add_argument("salida", type=Path)
    for q in (m, r):
        q.add_argument("--nuestro", type=Path, required=q is r,
                       help="Lo que escribe `registro_simulado.py mide` con los mismos pacientes.")
    args = ap.parse_args(argv)
    args.salida.mkdir(parents=True, exist_ok=True)
    if args.orden == "segmenta":
        for p in args.pacientes:
            segmenta(p, args.modelo, args.salida)
        return 0
    if args.orden == "mide":
        ejecucion = registro_ejecucion(sys.argv if argv is None else argv, 0)
        codigo = ejecucion["code"]
        commit = codigo["git_head"][:10] + (" con cambios" if codigo["git_dirty"] else "")
        siguientes = args.pacientes[1:] + args.pacientes[:1]
        with ProcessPoolExecutor(args.procesos) as ex:
            for hecha in [ex.submit(mide_paciente, p, o, args.dientes, args.salida, commit)
                          for p, o in zip(args.pacientes, siguientes, strict=True)]:
                hecha.result()
        ejecucion["finished_at"] = datetime.now(UTC).isoformat()
        escribe_registro(ejecucion, args.salida)
        if args.nuestro is None:
            return 0
    resumen = resume(_filas(args.salida), _filas(args.nuestro))
    (args.salida / "resumen.json").write_text(json.dumps(resumen, indent=2) + "\n",
                                              encoding="utf-8")
    texto = informe_md(resumen)
    (args.salida / "resumen.md").write_text(texto, encoding="utf-8")
    print(texto)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
