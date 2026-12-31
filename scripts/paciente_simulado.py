#!/usr/bin/env python
"""paciente_simulado.py — Un paciente inventado con coronas y encía de verdad, y sus dos escaneos.

    uv run python scripts/paciente_simulado.py --grupo diseno --caso 0 --salida DIR

Es la primera mitad del simulador; la segunda, `scripts/cbct_simulado.py`, le hace el CBCT. Qué se
quiere medir con él y con qué límites: `docs/research/registro-simulado.md`.

Las coronas y la encía son dos escaneos de Poseidon3D (CC BY 4.0), con el número de cada pieza y su
límite con la encía puestos por un clínico. Cada caso de ese conjunto es una sola arcada, así que
una superior se empareja con la inferior de otro paciente que mejor le va y se cierran hasta que se
tocan. Debajo de cada corona se pone lo que el escáner no ve:

- la raíz (una, dos o tres según la pieza), con la longitud y la anchura del cuello de los libros
  de anatomía dental; esmalte que se adelgaza hasta el cuello, dentina y pulpa;
- el hueso alrededor de las raíces, con cortical por fuera y trabécula por dentro, y el ligamento
  entre los dos; la rama de la mandíbula, las vértebras, los senos y la faringe, más bastos;
- en la mitad de los pacientes, empastes o coronas de metal.

El paciente se coloca en el equipo como los dos casos reales: la boca unos 43 mm por delante del
eje de giro y el plano oclusal casi horizontal.

Escribe `paciente.npz` (los volúmenes de densidad), los dos escaneos en STL y `verdad.npz`: dónde
está de verdad cada vértice de cada escaneo en el marco del CBCT. El escaneo no es exacto: lleva el
ruido y la deformación de arcada completa que da la bibliografía.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

RAIZ = Path(__file__).resolve().parent.parent
for _src in sorted(RAIZ.glob("packages/*/src")):
    sys.path.insert(0, str(_src))
sys.path.insert(0, str(RAIZ / "scripts"))

from export_agents.anatomia import anatomical_frame  # noqa: E402
from export_agents.stl import write_binary_stl  # noqa: E402
from fetch_poseidon3d import carga  # noqa: E402
from fusion_agents.registration import rotacion_de_vector  # noqa: E402
from ingestion_agents.mesh_agent import read_mesh  # noqa: E402

RESUMEN_EN = "Builds a synthetic patient with real crowns and gums, plus its two intraoral scans."

NPZ = RAIZ / "data/processed/poseidon3d-npz/abiertas"

# --------------------------------------------------------------------------- #
# Quién es quién
# --------------------------------------------------------------------------- #
# Los grupos se separan una vez, al azar y antes de mirar nada. `diseno` sirve para construir el
# simulador y arreglar lo que falle; cada grupo de apartados se mide una sola vez.
GRUPOS = {"diseno": 6, "apartados-1": 12, "apartados-2": 12}
SEMILLA_REPARTO = 20261230
PIEZAS_MINIMAS = 12  # de las 14 que hay de la 1 a la 7


def candidatas() -> dict[str, list[str]]:
    """Las arcadas abiertas de Poseidon3D con 12 piezas o más de la 1 a la 7."""
    arcadas: dict[str, list[str]] = {"upper": [], "lower": []}
    for a in json.loads((NPZ / "indice.json").read_text(encoding="utf-8"))["arches"]:
        if sum(1 <= c % 10 <= 7 for c in a["codes"]) >= PIEZAS_MINIMAS:
            arcadas[a["arch"]].append(a["case"])
    return {k: sorted(v) for k, v in arcadas.items()}


def reparto() -> dict[str, list[tuple[str, str]]]:
    """`{grupo: [(superior, inferior), …]}`. Cada arcada se usa una vez como mucho."""
    rng = np.random.default_rng(SEMILLA_REPARTO)
    pool = {k: rng.permutation(v).tolist() for k, v in candidatas().items()}
    salida = {}
    for grupo, n in GRUPOS.items():
        # Un tercio más de inferiores que de superiores, para poder elegir la que mejor va.
        sup = [pool["upper"].pop() for _ in range(n)]
        inf = [pool["lower"].pop() for _ in range(n + n // 3)]
        coste = np.array([[desajuste(en_boca(s, "upper"), en_boca(i, "lower")) for i in inf]
                          for s in sup])
        filas, columnas = linear_sum_assignment(coste)
        salida[grupo] = [(sup[f], inf[c]) for f, c in zip(filas, columnas, strict=True)]
    return salida


# --------------------------------------------------------------------------- #
# Las dos arcadas, mordiendo
# --------------------------------------------------------------------------- #
_boca: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def en_boca(caso: str, arcada: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(V, F, fdi)` con x a la izquierda del paciente, y hacia atrás, z hacia arriba.

    El plano por las puntas de las piezas queda en z = 0 y el centro de la arcada en x = y = 0.
    """
    if (caso, arcada) in _boca:
        return _boca[caso, arcada]
    m = carga(NPZ / f"{caso}_{arcada}.npz")
    V, F, fdi = m["pos"].astype(np.float64), m["tri"], m["labels"].astype(np.int64)
    base, motivo = anatomical_frame(V, fdi)
    if base is None:
        raise ValueError(f"{caso}: {motivo}")
    ejes = np.stack([-base.derecha, -base.anterior, base.superior])
    piezas = [q for q in np.unique(fdi) if q > 0]
    for _ in range(2):  # el plano por las puntas, y otra vez con él ya horizontal
        P = V @ ejes.T
        hacia = -1.0 if arcada == "upper" else 1.0
        puntas = np.array([P[fdi == q][np.argsort(hacia * P[fdi == q, 2])[-20:]].mean(0)
                           for q in piezas])
        a, b, _ = np.linalg.lstsq(np.c_[puntas[:, :2], np.ones(len(puntas))], puntas[:, 2],
                                  rcond=None)[0]
        z = np.array([-a, -b, 1.0]) @ ejes
        z /= np.linalg.norm(z)
        y = ejes[1] - (ejes[1] @ z) * z
        y /= np.linalg.norm(y)
        ejes = np.stack([np.cross(y, z), y, z])
    P = V @ ejes.T
    P -= np.r_[P[fdi > 0, :2].mean(0), np.median([P[fdi == q][np.argsort(
        hacia * P[fdi == q, 2])[-20:], 2].mean() for q in piezas])]
    # Las caras, con la normal hacia fuera del diente.
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    q = fdi[F[:, 0]]
    centro = np.zeros((q.max() + 1, 3))
    for c in piezas:
        centro[c] = P[fdi == c].mean(0)
    if ((P[F[:, 0]] - centro[q]) * n)[q > 0].sum() < 0:
        F = F[:, ::-1].copy()
    _boca[caso, arcada] = P, F, fdi
    return _boca[caso, arcada]


def linea(P: np.ndarray, fdi: np.ndarray, corrimiento: dict[bool, float]) -> np.ndarray:
    """El punto de cada pieza que muerde con la de enfrente, en planta.

    Es el centro de la corona corrido hacia fuera lo que diga `corrimiento` para las piezas de
    delante (`True`) y las de detrás.
    """
    salida = []
    for q in np.unique(fdi[fdi > 0]):
        c = P[fdi == q, :2].mean(0)
        fuera = c - np.array([0.0, 8.0])
        salida.append(c + corrimiento[q % 10 <= 3] * fuera / np.linalg.norm(fuera))
    return np.array(salida)


# La cúspide de fuera de los molares de abajo va al centro de los de arriba, y el borde de los
# incisivos de abajo, a la cara de dentro de los de arriba.
CORRE_ARRIBA, CORRE_ABAJO = {True: -1.8, False: 0.0}, {True: 0.6, False: 2.4}


def encaje(sup: tuple, inf: tuple) -> tuple[np.ndarray, np.ndarray, float]:
    """`(R, t, rms)` en planta: la inferior puesta bajo la superior por la curva de las arcadas."""
    arriba = linea(sup[0], sup[2], CORRE_ARRIBA)
    abajo = linea(inf[0], inf[2], CORRE_ABAJO)
    curva = np.vstack([arriba[i] + (arriba[j] - arriba[i]) * u for i, j in _vecinas(sup[2])
                       for u in np.linspace(0, 1, 20)[:, None]])
    R, t = np.eye(2), arriba.mean(0) - abajo.mean(0)
    for _ in range(60):
        p = abajo @ R.T + t
        q = curva[cKDTree(curva).query(p)[1]]
        u, _, vt = np.linalg.svd((p - p.mean(0)).T @ (q - q.mean(0)))
        r = vt.T @ np.diag([1.0, np.linalg.det(vt.T @ u.T)]) @ u.T
        R, t = r @ R, r @ (t - p.mean(0)) + q.mean(0)
    d = cKDTree(curva).query(abajo @ R.T + t)[0]
    return R, t, float(np.sqrt(np.mean(d**2)))


def _vecinas(fdi: np.ndarray) -> list[tuple[int, int]]:
    """Pares de piezas seguidas a lo largo de la arcada, como índices de `np.unique`."""
    codigos = np.unique(fdi[fdi > 0])
    orden = np.argsort([c % 10 if c // 10 in (2, 3) else -(c % 10) for c in codigos])
    return list(zip(orden[:-1], orden[1:], strict=True))


def desajuste(sup: tuple, inf: tuple) -> float:
    return encaje(sup, inf)[2]


CELDA_MM = 0.4
# Las dos arcadas son de pacientes distintos y sus cúspides no están gastadas a juego: con el primer
# contacto quedan más separadas que en una boca de verdad. Se cierran esto más, como si las facetas
# de desgaste casaran. La comparación con bocas de verdad está en la nota, §2.
CIERRE_MM = 0.75


def _alturas(P: np.ndarray, sentido: float, lado: int = 220) -> np.ndarray:
    """La superficie que muerde, vista desde la otra arcada: una altura por celda, NaN si no hay."""
    ij = np.round(P[:, :2] / CELDA_MM).astype(int) + lado // 2
    dentro = ((ij >= 0) & (ij < lado)).all(1)
    salida = np.full((lado, lado), -np.inf)
    np.maximum.at(salida, tuple(ij[dentro].T), sentido * P[dentro, 2])
    return np.where(np.isfinite(salida), sentido * salida, np.nan)


def cierra(sup: tuple, inf: tuple) -> np.ndarray:
    """La inferior en su sitio, tocando a la superior por detrás a los dos lados y por delante.

    Con las curvas de las arcadas ya casadas se prueban corrimientos en planta de hasta 3 mm; en
    cada uno la inferior sube e inclina hasta apoyar en tres puntos, y se queda la posición con más
    superficie a menos de 1 mm de la de enfrente: la de máximo contacto.
    """
    (Vs, _, fs), (Vi, _, fi) = sup, inf
    R, t, _ = encaje(sup, inf)
    P = np.c_[Vi[:, :2] @ R.T + t, Vi[:, 2]]
    arriba = _alturas(Vs[fs > 0], -1.0)
    n = len(arriba)
    x, y = np.meshgrid(*[(np.arange(n) - n // 2) * CELDA_MM] * 2, indexing="ij")
    atras = np.median(P[np.isin(fi % 10, (4, 5)) & (fi > 0), 1])
    mejor: tuple[float, np.ndarray] = (np.inf, P)
    for giro in np.radians((-4.0, -2.0, 0.0, 2.0, 4.0)):
        r = rotacion_de_vector(np.array([0.0, 0.0, giro]))
        girada = P @ r.T
        abajo = _alturas(girada[fi > 0], 1.0)
        for dx in range(-7, 8):
            for dy in range(-7, 8):
                hueco = arriba - np.roll(abajo, (dx, dy), (0, 1))
                hay = np.isfinite(hueco)
                if hay.sum() < 300:
                    continue
                plano = np.zeros(3)
                zonas = [hay & (y > atras) & (x > 0), hay & (y > atras) & (x < 0),
                         hay & (y <= atras)]
                if min(z.sum() for z in zonas) < 30:
                    continue
                for _ in range(12):
                    h = hueco - (plano[0] * x + plano[1] * y + plano[2])
                    apoyos = [np.unravel_index(np.argmin(np.where(z, h, np.inf)), h.shape)
                              for z in zonas]
                    A = np.array([[x[a], y[a], 1.0] for a in apoyos])
                    if abs(np.linalg.det(A)) < 50:
                        break
                    plano = plano + np.linalg.solve(A, np.array([h[a] for a in apoyos]))
                h = hueco - (plano[0] * x + plano[1] * y + plano[2])
                junto = np.sum(h[hay] < 1.0 + CIERRE_MM) * CELDA_MM**2
                nota = -junto + 1000 * np.hypot(*plano[:2])  # sin inclinarla más de la cuenta
                if np.isfinite(nota) and nota < mejor[0]:
                    q = girada + np.array([dx * CELDA_MM, dy * CELDA_MM, 0.0])
                    inclina = rotacion_de_vector(np.array([plano[1], -plano[0], 0.0]))
                    q = q @ inclina.T
                    q[:, 2] += plano[2] + CIERRE_MM
                    mejor = nota, q
    return mejor[1]


# --------------------------------------------------------------------------- #
# Lo que hay debajo de cada corona
# --------------------------------------------------------------------------- #
# Por pieza, de la 1 a la 8: longitud de la raíz (mm) y anchura del cuello respecto a la de la
# corona, mesiodistal y vestibulolingual. Nelson y Ash, *Wheeler's Dental Anatomy*.
RAIZ_MM = {"upper": (13, 13, 17, 14, 14, 12.5, 11.5, 11),
           "lower": (12.5, 14, 16, 14, 14.5, 14, 13, 11)}
CUELLO = {"upper": ((.82, .86), (.77, .83), (.73, .88), (.71, .89), (.71, .89), (.80, .91),
                    (.78, .91), (.76, .95)),
          "lower": ((.70, .88), (.73, .89), (.79, .93), (.71, .87), (.71, .87), (.82, .86),
                    (.76, .90), (.75, .95))}
# Grosor del esmalte (mm) en las paredes a media corona; en las cúspides, un 40 % más. Y cuánto
# sube la línea del cuello entre dientes.
ESMALTE_MM = (0.8, 0.75, 0.95, 1.1, 1.2, 1.45, 1.5, 1.4)
FESTON_MM = (3.0, 2.5, 2.0, 1.0, 0.8, 0.5, 0.2, 0.0)
SURCO_MM = 1.0       # el esmalte sigue esto por debajo de la encía
FURCA_MM = 4.0       # a qué profundidad se separan las raíces
LIGAMENTO_MM = 0.2


def _raices(arcada: str, tipo: int) -> list[tuple[float, float, float, float, float]]:
    """`(mesial, vestibular, ancho m, ancho v, longitud)` de cada raíz, en fracciones del cuello."""
    if arcada == "upper" and tipo >= 6:
        return [(.45, .45, .50, .45, 1.0), (-.45, .45, .45, .42, .95), (0.0, -.45, .55, .45, 1.05)]
    if arcada == "lower" and tipo >= 6:
        return [(.48, 0.0, .45, .90, 1.0), (-.48, 0.0, .45, .85, .93)]
    if arcada == "upper" and tipo == 4:
        return [(0.0, .45, .85, .48, 1.0), (0.0, -.45, .85, .48, .95)]
    return [(0.0, 0.0, 1.0, 1.0, 1.0)]


class Pieza:
    """Un diente entero: la corona del escaneo y, por debajo, lo que se le inventa."""

    def __init__(self, V: np.ndarray, N: np.ndarray, borde: np.ndarray, tangente: np.ndarray,
                 fdi: int, rng: np.random.Generator) -> None:
        self.arcada, self.tipo = ("upper" if fdi // 10 in (1, 2) else "lower"), fdi % 10
        k = self.tipo - 1
        arriba = np.array([0.0, 0.0, 1.0 if self.arcada == "upper" else -1.0])
        eje = -N.sum(0) / np.linalg.norm(N.sum(0))  # perpendicular a la boca de la corona
        eje = eje + arriba
        self.a = eje / np.linalg.norm(eje)
        u = tangente - (tangente @ self.a) * self.a
        self.u = u / np.linalg.norm(u)
        self.w = np.cross(self.a, self.u)
        if self.w @ np.r_[V[:, :2].mean(0) - np.array([0.0, 8.0]), 0.0] < 0:
            self.w = -self.w  # hacia vestibular
        self.c = V.mean(0)
        self.arbol, self.V, self.N = cKDTree(V), V, N
        m, b, h = self.local(V)
        self.punta = float(np.percentile(h, 1))
        ancho = np.array([np.ptp(np.percentile(q, (1, 99))) for q in (m, b)])
        self.semi = 0.5 * ancho * np.array(CUELLO[self.arcada][k])
        # Hasta dónde llega la corona del escaneo en cada dirección alrededor del eje.
        mb, bb, hb = self.local(V[borde])
        self.centro = np.array([(m.max() + m.min()) / 2, (b.max() + b.min()) / 2])
        fi = np.arctan2(bb - self.centro[1], mb - self.centro[0])
        sector = np.arange(-np.pi, np.pi, np.pi / 12)
        cerca = np.abs(np.angle(np.exp(1j * (fi[None] - sector[:, None])))) < np.pi / 8
        margen = np.array([np.median(hb[c]) if c.any() else np.nan for c in cerca])
        margen = np.where(np.isnan(margen), np.nanmedian(margen), margen)
        self.sector, self.margen = sector, ndi.gaussian_filter1d(margen, 1.0, mode="wrap")
        libres = np.abs(np.sin(sector)) > 0.8  # por vestibular y por lingual
        self.cuello = float(np.median(self.margen[libres])) + SURCO_MM
        # Los costados que tapa la pieza de al lado se cierran con una columna que la envuelve.
        self.medio = 0.5 * ancho
        self.columna = 1.0
        self.columna = float(np.percentile(self.envuelve(m, b), 99.5))
        self.largo = RAIZ_MM[self.arcada][k] * rng.normal(1.0, 0.07)
        self.esmalte, self.feston = ESMALTE_MM[k], FESTON_MM[k]
        self.raices = _raices(self.arcada, self.tipo)

    def local(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """`(mesiodistal, vestibular, hacia la raíz)` respecto al centro de la corona."""
        q = p - self.c
        return q @ self.u, q @ self.w, q @ self.a

    def envuelve(self, m: np.ndarray, b: np.ndarray) -> np.ndarray:
        """1 en la columna que rodea la corona, menos dentro y más fuera."""
        x, y = (m - self.centro[0]) / self.medio[0], (b - self.centro[1]) / self.medio[1]
        return (x**4 + y**4) ** 0.25 / self.columna

    def raiz(self, m: np.ndarray, b: np.ndarray, h: np.ndarray, encoge: float = 1.0) -> np.ndarray:
        """Distancia con signo (negativa dentro) a lo que no se ve. `encoge`, para la pulpa."""
        x, y, t = m - self.centro[0], b - self.centro[1], (h - self.cuello) / self.largo

        def cono(cx: np.ndarray, cy: np.ndarray, sx: float, sy: float, largo: float) -> np.ndarray:
            s = np.clip(t / largo, 0.0, 0.999)
            grosor = encoge * (1 - s**2.4) ** 0.62
            ex, ey = self.semi[0] * sx * grosor, self.semi[1] * sy * grosor
            dx, dy = x - cx, y - cy
            rho = np.sqrt((dx / ex) ** 2 + (dy / ey) ** 2) + 1e-6
            pendiente = np.sqrt((dx / ex**2) ** 2 + (dy / ey**2) ** 2) / rho + 1e-6
            return np.maximum(np.maximum(rho - 1, -1.0) / pendiente * (rho > 0.05)
                              - np.minimum(ex, ey) * (rho <= 0.05),
                              (t - largo) * self.largo)

        if len(self.raices) == 1:
            return cono(0.0, 0.0, 1.0, 1.0, 1.0)
        # Tronco común hasta la furca y, desde ahí, cada raíz por su lado, abriéndose un poco.
        prof = np.clip((h - self.cuello) / FURCA_MM, 0.0, None)
        abre = np.clip(prof, 0.0, 1.0) + 0.12 * np.clip(prof - 1.0, 0.0, None)
        sueltas = np.min([cono(cx * self.semi[0] * abre, cy * self.semi[1] * abre, sx, sy, largo)
                          for cx, cy, sx, sy, largo in self.raices], axis=0)
        tronco = cono(0.0, 0.0, 1.0, 1.0, 1.0)
        if encoge < 1.0:
            return np.where(prof < 0.8, tronco, sueltas)
        return np.where(prof < 1.0, np.minimum(tronco, sueltas), sueltas)

    def solido(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """`(distancia con signo, esmalte, pulpa)` en los puntos `p` (los dos últimos, 0 o 1)."""
        m, b, h = self.local(p)
        d_raiz = self.raiz(m, b, h)
        fi = np.arctan2(b - self.centro[1], m - self.centro[0])
        margen = np.interp(fi, self.sector, self.margen, period=2 * np.pi)
        cuello = np.maximum(self.cuello - self.feston * np.cos(fi) ** 2, margen + 0.3)
        peso = np.clip((h - margen) / (cuello - margen), 0.0, 1.0)
        peso = peso * peso * (3 - 2 * peso)  # 0 en la corona vista, 1 desde el cuello
        d = d_raiz.copy()
        ve = peso < 1.0
        dist, j = self.arbol.query(p[ve], workers=2)
        plano = np.einsum("ij,ij->i", p[ve] - self.V[j], self.N[j])
        d_corona = np.maximum(np.where(dist < 0.6, plano, np.sign(plano) * dist),
                              (self.envuelve(m[ve], b[ve]) - 1.0) * self.medio.min())
        d[ve] = (1 - peso[ve]) * d_corona + peso[ve] * d_raiz[ve]
        altura = np.clip((cuello - h) / np.maximum(cuello - self.punta, 1.0), 0.0, 1.0)
        pared = np.clip(altura / 0.55, 0.0, 1.0) ** 0.8
        grosor = self.esmalte * pared * (1 + 0.4 * np.clip(altura / 0.2 - 3, 0, 1))
        esmalte = (h < cuello) & (-d < grosor)
        # La cámara, bajo la corona, y los conductos, que se afinan hacia la punta.
        prof = np.clip((h - self.cuello) / self.largo, 0.0, 1.0)
        pulpa = (self.raiz(m, b, h, encoge=0.20) < 0) & (prof < 0.12) & (
            h > self.cuello - 0.35 * (self.cuello - self.punta)) & ~esmalte
        pulpa |= (self.raiz(m, b, h, encoge=0.12) < 0) & (prof > 0.0) & (prof < 0.97)
        return d, esmalte, pulpa


def normales(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], n)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)


def piezas(V: np.ndarray, F: np.ndarray, fdi: np.ndarray, rng: np.random.Generator
           ) -> dict[int, Pieza]:
    """Los dientes de una arcada en el marco de la boca."""
    N, codigos = normales(V, F), np.unique(fdi[fdi > 0])
    centros = np.array([V[fdi == q].mean(0) for q in codigos])
    orden = np.argsort([q % 10 if q // 10 in (2, 3) else -(q % 10) for q in codigos])
    tangente = np.zeros_like(centros)
    tangente[orden] = np.gradient(centros[orden], axis=0)
    salida = {}
    for q, tg in zip(codigos, tangente, strict=True):
        suyos = fdi == q
        de_borde = np.zeros(len(V), dtype=bool)
        mixtas = F[suyos[F].any(1) & ~suyos[F].all(1)]
        de_borde[mixtas] = True
        salida[int(q)] = Pieza(V[suyos], N[suyos], de_borde[suyos], tg, int(q), rng)
    return salida


# --------------------------------------------------------------------------- #
# El volumen
# --------------------------------------------------------------------------- #
# Dos densidades por vóxel, en g/cm³, bastan para la atenuación a cualquier energía: la parte que
# atenúa como el agua y la que atenúa como la hidroxiapatita. El metal va aparte.
BLANDO, ESMALTE = (1.04, 0.0), (0.12, 2.80)
DENTINA, CORTICAL, TRABECULA = (0.64, 1.45), (0.72, 1.15), (0.95, 0.22)
PASO_FINO, PASO_BASTO = 0.25, 1.0
CAJA_MM = np.array([[-41.0, -37.0, -36.0], [41.0, 37.0, 36.0]])       # las dos arcadas
CABEZA_MM = np.array([[-90.0, -60.0, -90.0], [90.0, 140.0, 90.0]])    # lo demás, más basto


def rejilla(caja: np.ndarray, paso: float) -> list[np.ndarray]:
    return [np.arange(a + paso / 2, b, paso) for a, b in caja.T]


def cabeza(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`(agua, hidroxiapatita)` de lo que hay alrededor de las arcadas, en el marco de la boca."""
    frente = -38.0 + 1.1 * np.clip(-35.0 - z, 0, None)
    medio, fondo = (frente + 125.0) / 2, (125.0 - frente) / 2
    ancho = np.interp(z, (-60.0, -30.0, 20.0, 60.0), (52.0, 58.0, 66.0, 74.0))
    dentro = 1.0 - (np.abs(x / ancho) ** 2.4 + np.abs((y - medio) / fondo) ** 2.4) ** (1 / 2.4)
    agua = BLANDO[0] * np.clip(dentro * 60.0 + 0.5, 0.0, 1.0)
    ha = np.zeros_like(agua)

    def hueso(d: np.ndarray, cortical: float) -> None:
        """Un bloque de hueso de superficie `d` = 0 y cortical de ese grosor."""
        nonlocal agua, ha
        w, dura = np.clip(0.5 - d, 0, 1), np.clip(d + cortical + 0.5, 0, 1)
        for k, m in enumerate((agua, ha)):
            m *= 1 - w
            m += w * (dura * CORTICAL[k] + (1 - dura) * TRABECULA[k])

    lado = np.abs(x)
    hueso(np.maximum(np.abs(lado - 47.0 - 0.06 * z) - 4.0,
                     np.maximum(np.abs(y - 36.0) - 15.0, np.abs(z - 8.0) - 38.0)), 1.8)  # rama
    hueso((np.sqrt((x / 1.8) ** 2 + (y - 76.0) ** 2) - 9.5)
          + 1.5 * np.exp(-((np.mod(z, 18.0) - 9.0) / 2.0) ** 2), 1.0)                    # vértebras
    hueso(np.abs(np.sqrt((x / 1.1) ** 2 + (y - 95.0) ** 2) - 17.0) - 2.0, 1.0)
    hueso(np.maximum(np.abs(z - 62.0) - 5.0, np.hypot(x, y - 45.0) - 62.0), 1.5)         # base
    hueso(np.maximum(np.abs(np.hypot(x / 1.0, (y - 20.0) / 1.1) - 52.0) - 2.5,
                     np.maximum(np.abs(z - 34.0) - 6.0, y - 25.0)), 1.5)                 # pómulos
    aire = np.maximum.reduce([
        1.0 - np.sqrt((x / 12.0) ** 2 + ((y - 54.0) / 6.5) ** 2),                        # faringe
        1.0 - np.sqrt(((lado - 25.0) / 11.0) ** 2 + ((y - 2.0) / 15.0) ** 2
                      + ((z - 40.0) / 13.0) ** 2),                                       # senos
        1.0 - np.sqrt(((lado - 6.0) / 4.0) ** 2 + ((y - 8.0) / 30.0) ** 2
                      + ((z - 38.0) / 13.0) ** 2)])                                      # nariz
    queda = 1.0 - np.clip(aire * 8.0 + 0.5, 0.0, 1.0)
    return agua * queda, ha * queda


def _suave_min(a: np.ndarray, b: np.ndarray, k: float = 1.5) -> np.ndarray:
    w = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - w) + a * w - k * w * (1 - w)


def volumen(arcadas: list[tuple[np.ndarray, np.ndarray, np.ndarray]], R: np.ndarray, t: np.ndarray,
            metal: str | None, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """El paciente en el marco del CBCT: la caja fina de las arcadas y la cabeza, más basta.

    `R`, `t` llevan la boca al CBCT. Cada superficie entra con el vóxel parcialmente lleno, así
    que su sitio se conserva muy por debajo del tamaño del vóxel.
    """
    x, y, z = rejilla(CAJA_MM + t, PASO_FINO)
    forma = len(z), len(y), len(x)

    def boca(sz: slice, sy: slice, sx: slice) -> np.ndarray:
        g = np.stack(np.meshgrid(z[sz], y[sy], x[sx], indexing="ij")[::-1], -1).reshape(-1, 3)
        return (g - t) @ R

    todo = slice(None)
    agua, ha = np.empty(forma, np.float32), np.empty(forma, np.float32)
    for k in range(0, len(z), 24):
        s = slice(k, k + 24)
        a, h = cabeza(*boca(s, todo, todo).T)
        agua[s], ha[s] = a.reshape(agua[s].shape), h.reshape(agua[s].shape)

    def trozo(c: np.ndarray, radio: float, largo: float, eje: np.ndarray) -> tuple[slice, ...]:
        """La caja de vóxeles alrededor de una pieza."""
        puntas = np.stack([c - eje * 10, c + eje * largo]) @ R.T + t
        lo, hi = puntas.min(0) - radio, puntas.max(0) + radio
        return tuple(slice(*np.clip(np.searchsorted(e, (a, b)), 0, len(e)))
                     for e, a, b in zip((z, y, x), lo[::-1], hi[::-1], strict=True))

    dientes = [piezas(V, F, fdi, rng) for V, F, fdi in arcadas]
    con_metal = _elige_metal(dientes, metal, rng)

    # 1. El hueso: lo que rodea las raíces por debajo de la cresta, más el cuerpo del maxilar.
    d_hueso = np.full(forma, 9.0, np.float32)
    for arcada in dientes:
        apices = np.array([p.c + p.a * (p.cuello + p.largo + 3.0) for p in arcada.values()])
        codigos = np.array(list(arcada))
        orden = np.argsort([q % 10 if q // 10 in (2, 3) else -(q % 10) for q in codigos])
        apices = ndi.gaussian_filter1d(apices[orden], 1.0, axis=0, mode="nearest")
        curva = np.vstack([a + (b - a) * u for a, b in zip(apices[:-1], apices[1:], strict=True)
                           for u in np.linspace(0, 1, 12)[:, None]])
        bx, by, bz = rejilla(CAJA_MM + t, 1.0)
        g = np.stack(np.meshgrid(bz, by, bx, indexing="ij")[::-1], -1).reshape(-1, 3)
        d = cKDTree(curva).query((g - t) @ R, distance_upper_bound=16.0)[0]
        d = np.minimum(d, 16.0).reshape(len(bz), len(by), len(bx)) - 6.0
        d = ndi.zoom(d.astype(np.float32), [a / b for a, b in zip(forma, d.shape, strict=True)],
                     order=1, mode="nearest", grid_mode=True)
        d_hueso = np.minimum(d_hueso, d)
        for p in arcada.values():
            s = trozo(p.c, 11.0, p.cuello + p.largo + 5.0, p.a)
            m, b, h = p.local(boca(*s))
            d = p.raiz(m, b, h) - np.clip(1.2 + 0.17 * (h - p.cuello), 1.2, 4.0)
            d = np.maximum(d, p.cuello + 1.8 - h).reshape(d_hueso[s].shape)
            d_hueso[s] = _suave_min(d_hueso[s], d)
    textura = np.zeros(forma, np.float32)
    for sigma, parte in ((1.2, 0.6), (3.0, 0.4)):  # en vóxeles: trabéculas de 0,3 a 0,8 mm
        capa = ndi.gaussian_filter(rng.standard_normal(forma, np.float32), sigma)
        textura += parte * capa / capa.std()
    w = np.clip(0.5 - d_hueso / PASO_FINO, 0, 1)
    dura = np.clip(0.5 + (d_hueso + 1.4) / PASO_FINO, 0, 1)
    trabecula = np.clip(TRABECULA[1] * (1 + 0.6 * textura), 0.0, 1.0)
    del textura, d_hueso
    ha += w * (dura * CORTICAL[1] + (1 - dura) * trabecula - ha)
    agua += w * (dura * CORTICAL[0] + (1 - dura) * TRABECULA[0] - agua)
    del w, dura, trabecula

    # 2. El aire: poco, porque la boca va cerrada. Entre las arcadas, sobre el paladar y en
    #    algún pliegue junto a los dientes.
    gx, gy, gz = rejilla(CAJA_MM + t, 0.5)
    g = np.stack(np.meshgrid(gz, gy, gx, indexing="ij")[::-1], -1).reshape(-1, 3)
    g = (g - t) @ R
    fuera = []
    for V, F, _ in arcadas:
        d, j = cKDTree(V).query(g, distance_upper_bound=3.5, workers=2)
        ok = np.isfinite(d)
        signo = np.zeros(len(g))
        signo[ok] = np.einsum("ij,ij->i", g[ok] - V[j[ok]], normales(V, F)[j[ok]])
        fuera.append(np.where(ok & (signo > 0), d, np.where(ok, -d, 9.0)))
    arriba, abajo = fuera
    base = (len(gz), len(gy), len(gx))
    azar = ndi.gaussian_filter(rng.standard_normal(base), 6.0)
    azar = (azar / azar.std()).ravel()
    aire = (arriba > 0) & (abajo > 0) & (
        ((arriba < 1.2) & (abajo < 1.2) & (azar > -0.3))
        | ((arriba < 2.5) & (np.hypot(g[:, 0], g[:, 1] - 5) < 20) & (g[:, 2] > 3) & (azar > 0.2))
        | ((np.minimum(arriba, abajo) < 1.8) & (azar > 1.9)))
    aire = ndi.zoom(aire.reshape(base).astype(np.float32),
                    [a / b for a, b in zip(forma, base, strict=True)], order=1, mode="nearest",
                    grid_mode=True)
    agua *= 1 - aire
    ha *= 1 - aire
    del aire, g, fuera, arriba, abajo, azar

    # 3. Los dientes, encima de todo.
    d_metal = np.zeros(forma, np.float32)
    for arcada in dientes:
        for q, p in arcada.items():
            s = trozo(p.c, 9.0, p.cuello + p.largo + 2.0, p.a)
            puntos = boca(*s)
            d, esmalte, pulpa = p.solido(puntos)
            sub = agua[s].shape
            lig = np.clip(0.5 - (d - LIGAMENTO_MM) / PASO_FINO, 0, 1) * (
                p.local(puntos)[2] > p.cuello)
            w = np.clip(0.5 - d / PASO_FINO, 0, 1)
            for k, vol in enumerate((agua, ha)):
                dentro = np.where(esmalte, ESMALTE[k], np.where(pulpa, BLANDO[k], DENTINA[k]))
                v = vol[s].ravel()
                v = v + lig * (BLANDO[k] - v)
                vol[s] = (v + w * (dentro - v)).reshape(sub)
            if q in con_metal:
                m, b, h = p.local(puntos)
                if con_metal[q] == "corona":
                    es = esmalte & (d > -1.1)
                else:  # un empaste en la cara que muerde
                    es = (d < 0) & (h < p.punta + 3.2) & (
                        np.hypot((m - p.centro[0]) / p.semi[0], (b - p.centro[1]) / p.semi[1])
                        < 0.55)
                f = (w * es).reshape(sub)
                d_metal[s] = np.maximum(d_metal[s], f)
                agua[s] *= 1 - f
                ha[s] *= 1 - f

    # 4. La cabeza, sin la caja fina, que va aparte.
    cx, cy, cz = rejilla(CABEZA_MM + t, PASO_BASTO)
    g = np.stack(np.meshgrid(cz, cy, cx, indexing="ij")[::-1], -1).reshape(-1, 3)
    a, h = cabeza(*((g - t) @ R).T)
    caja = CAJA_MM + t
    hueco = ((g > caja[0]) & (g < caja[1])).all(1)
    basta = [np.where(hueco, 0.0, v).reshape(len(cz), len(cy), len(cx)) for v in (a, h)]
    return {"agua": agua.astype(np.float16), "ha": ha.astype(np.float16),
            "metal": d_metal.astype(np.float16), "origen": np.array([x[0], y[0], z[0]]),
            "agua_basta": basta[0].astype(np.float16), "ha_basta": basta[1].astype(np.float16),
            "origen_basta": np.array([cx[0], cy[0], cz[0]]),
            "piezas_con_metal": np.array(sorted(con_metal))}


METALES = ("amalgama", "cromo-cobalto", "zirconio")


def _elige_metal(dientes: list[dict[int, Pieza]], metal: str | None, rng: np.random.Generator
                 ) -> dict[int, str]:
    """Qué piezas llevan metal: empastes si es amalgama, coronas enteras si no."""
    if metal is None:
        return {}
    muelas = [q for a in dientes for q in a if q % 10 >= 4]
    cuantas = int(rng.integers(3, 8)) if metal == "amalgama" else int(rng.integers(2, 6))
    elegidas = rng.choice(muelas, size=min(cuantas, len(muelas)), replace=False)
    return {int(q): "empaste" if metal == "amalgama" else "corona" for q in elegidas}


# --------------------------------------------------------------------------- #
# El escáner
# --------------------------------------------------------------------------- #
# En nueve bocas con esferas pegadas a los caninos y a los molares, cinco escáneres se equivocaron
# 76,6 µm de media en las distancias entre ellas (Kwon et al. 2021, doi:10.4041/kjod.2021.51.2.95).
# La deformación suave a lo largo de la arcada se escala para dar esa cifra.
ERROR_DISTANCIAS_MM = 0.0766
RUIDO_MM, RIZO_MM = 0.012, 0.015


def deformacion(V: np.ndarray, fdi: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """El desplazamiento de cada vértice que deja el cosido de las tomas de una arcada entera.

    Crece hacia los extremos del recorrido: polinomios de Legendre de grado 2 a 4 en el ángulo a
    lo largo de la arcada, uno por eje. Los de grado 0 y 1 son casi un movimiento rígido.
    """
    centro = V[fdi > 0, :2].mean(0) + np.array([0.0, 14.0])
    angulo = np.arctan2(V[:, 0] - centro[0], centro[1] - V[:, 1])
    s = np.clip(angulo / np.abs(angulo[fdi > 0]).max(), -1.2, 1.2)
    coef = np.zeros((5, 3))
    coef[2:] = rng.normal(size=(3, 3)) * np.array([1.0, 0.6, 0.35])[:, None]
    return ESCALA_DEFORMACION * np.polynomial.legendre.legval(s, coef).T


# Con esta escala la media de |error de distancia| entre caninos y primeros molares sale 0,077 mm
# (`tests/test_paciente_simulado.py` lo comprueba con 400 arcadas).
ESCALA_DEFORMACION = 0.144


def escanea(V: np.ndarray, F: np.ndarray, fdi: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """La arcada como la entrega un escáner intraoral, todavía en el marco de la boca."""
    N = normales(V, F)
    d, j = cKDTree(V).query(V, k=12)
    grueso = rng.normal(size=len(V))
    for _ in range(3):  # un rizo suave, de una fracción de milímetro de ancho
        grueso = grueso[j].mean(1)
    grueso *= RIZO_MM / grueso.std()
    return (V + deformacion(V, fdi, rng)
            + N * (grueso + rng.normal(0.0, RUIDO_MM, len(V)))[:, None])


# El marco en que el escáner de los dos casos reales escribe su STL: x a la izquierda del
# paciente, y hacia arriba, z hacia delante. No está nivelado con el plano oclusal: su eje de arriba
# cae hacia delante 9 y 20 grados.
EJES_ESCANER = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])

# El cero de z de la serie: en los dos casos reales está 37 y 75 mm por debajo del centro del campo.
# Importa porque el registro clásico arranca sin centrar las dos nubes.
CERO_Z_MM = 56.0


# --------------------------------------------------------------------------- #
# Un caso
# --------------------------------------------------------------------------- #
def postura(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """`(R, t)` de la boca al CBCT, con el eje de giro en x = y = 0 y el foco en z = 0.

    En los dos casos reales, medido en el esmalte del CBCT, el plano oclusal cae hacia delante 2 y 4
    grados, y la boca está 40 y 46 mm por delante del eje y 8 y 37 por debajo del centro del campo.
    """
    cabeceo, ladeo, giro = rng.uniform(-2.0, 10.0), rng.normal(0.0, 2.0), rng.normal(0.0, 2.0)
    R = (rotacion_de_vector(np.radians([cabeceo, 0.0, 0.0]))
         @ rotacion_de_vector(np.radians([0.0, ladeo, 0.0]))
         @ rotacion_de_vector(np.radians([0.0, 0.0, giro])))
    # En milímetros enteros, para que las dos rejillas encajen sin dejar una rendija.
    return R, np.round([rng.normal(0.0, 4.0), rng.normal(-43.0, 3.0), rng.uniform(-36.0, -8.0)])


def fabrica(grupo: str, k: int) -> dict:
    """El paciente `k` de un grupo: volúmenes, escaneos y verdad."""
    superior, inferior = reparto()[grupo][k]
    rng = np.random.default_rng([SEMILLA_REPARTO, list(GRUPOS).index(grupo), k])
    sup, inf = en_boca(superior, "upper"), en_boca(inferior, "lower")
    arcadas = [sup, (cierra(sup, inf), inf[1], inf[2])]
    R, t = postura(rng)
    metal = METALES[k // 2 % 3] if k % 2 else None  # la mitad lleva metal
    return {"arcadas": arcadas, "R": R, "t": t, "metal": metal, "rng": rng,
            "origen": (superior, inferior)}


def guarda_escaneo(ruta: Path, V: np.ndarray, F: np.ndarray, sitio: np.ndarray, fdi: np.ndarray
                   ) -> dict[str, np.ndarray]:
    """Escribe el STL y devuelve la verdad en el orden en que lo leerá la ingesta."""
    write_binary_stl(ruta, V, F)
    malla = read_mesh(ruta)
    cual = cKDTree(V.astype(np.float32)).query(malla["positions"])[1]
    return {"sitio": sitio[cual].astype(np.float32), "caras": np.asarray(malla["faces"], np.int32),
            "fdi": fdi[cual].astype(np.int16)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grupo", choices=tuple(GRUPOS), required=True)
    ap.add_argument("--caso", type=int, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    args = ap.parse_args()
    c = fabrica(args.grupo, args.caso)
    R, t, rng = c["R"], c["t"], c["rng"]
    args.salida.mkdir(parents=True, exist_ok=True)
    vol = volumen(c["arcadas"], R, t, c["metal"], rng)
    np.savez(args.salida / "paciente.npz", **vol, paso=PASO_FINO, paso_basto=PASO_BASTO,
             metal_tipo=c["metal"] or "")
    # El escáner pone el origen cerca del centro de la boca y las dos arcadas en el mismo marco.
    giro = EJES_ESCANER @ rotacion_de_vector(np.radians(
        [-rng.uniform(5.0, 22.0), *rng.normal(0.0, 3.0, 2)]))
    origen = rng.normal(0.0, 5.0, 3)
    en_serie = t + np.array([0.0, 0.0, CERO_Z_MM])
    verdad = {"boca_a_cbct": np.c_[R, en_serie]}
    for nombre, (V, F, fdi) in zip(("superior", "inferior"), c["arcadas"], strict=True):
        leido = escanea(V, F, fdi, rng) @ giro.T + origen
        for clave, valor in guarda_escaneo(args.salida / f"escaneo-{nombre}.stl", leido, F,
                                           V @ R.T + en_serie, fdi).items():
            verdad[f"{nombre}_{clave}"] = valor
    np.savez_compressed(args.salida / "verdad.npz", **verdad)
    (args.salida / "caso.json").write_text(json.dumps({
        "group": args.grupo, "case": args.caso, "upper": c["origen"][0], "lower": c["origen"][1],
        "metal": c["metal"], "teeth_with_metal": vol["piezas_con_metal"].tolist(),
        "occlusal_tilt_deg": float(np.degrees(np.arccos(R[2, 2]))),
        "mouth_centre_mm": t.tolist(), "focus_height_in_series_mm": CERO_Z_MM}, indent=2) + "\n",
        encoding="utf-8")
    print(f"→ {args.salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
