"""Una boca inventada, con dientes de tamaños distintos, y sus fotos con la cámara sabida."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from gaussian_engine import foto_real as fr
from gaussian_engine.camara_foto import Caida, Camara, Encaje
from gaussian_engine.dientes_foto import DienteFoto, contorno_de
from PIL import Image, ImageDraw

#: Ancho, alto y fondo de cada corona, del incisivo central a la segunda muela.
ARRIBA = {1: (8.5, 10.5, 7.0), 2: (6.5, 9.0, 6.0), 3: (7.6, 10.0, 8.0), 4: (7.0, 8.5, 9.0),
          5: (6.8, 8.0, 9.2), 6: (10.2, 7.5, 11.0), 7: (9.4, 7.0, 10.6)}
ABAJO = {1: (5.2, 9.0, 5.8), 2: (5.9, 9.2, 6.2), 3: (6.9, 10.5, 7.6), 4: (7.1, 8.6, 7.8),
         5: (7.3, 8.2, 8.2), 6: (11.2, 7.6, 10.4), 7: (10.6, 7.2, 10.2)}


@dataclass(frozen=True)
class Malla:
    v: np.ndarray
    f: np.ndarray
    q: np.ndarray

    def __iter__(self):
        return iter((self.v, self.f, self.q))


def _bola(n: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Una esfera de radio 1 partida en triángulos."""
    u, w = np.meshgrid(np.linspace(0, 2 * np.pi, 2 * n, endpoint=False),
                       np.linspace(0.02, np.pi - 0.02, n), indexing="ij")
    v = np.column_stack([(np.cos(u) * np.sin(w)).ravel(), (np.sin(u) * np.sin(w)).ravel(),
                         np.cos(w).ravel()])
    i, j = np.meshgrid(np.arange(2 * n), np.arange(n - 1), indexing="ij")
    a, b = i * n + j, ((i + 1) % (2 * n)) * n + j
    f = np.concatenate([np.stack([a, a + 1, b], -1).reshape(-1, 3),
                        np.stack([b, a + 1, b + 1], -1).reshape(-1, 3)])
    return v, f


def arcada(arriba: bool = True, faltan: tuple[int, ...] = (), semilla: int = 0) -> Malla:
    """Las coronas sobre una parábola, y una tira de encía detrás de sus cuellos.

    `z` va hacia arriba, `y` hacia delante y la derecha del paciente es `x`.
    """
    rng = np.random.default_rng(semilla + (0 if arriba else 100))
    medidas, signo = (ARRIBA, 1.0) if arriba else (ABAJO, -1.0)
    bola, caras = _bola()
    bola = np.sign(bola) * np.abs(bola) ** 0.7
    v, f, q, n = [], [], [], 0
    hueco = 0.4
    for lado in (-1, 1):
        cuadrante = {(1, True): 1, (-1, True): 2, (-1, False): 3, (1, False): 4}[lado, arriba]
        largo = 0.0
        for k, (ancho, alto, fondo) in medidas.items():
            ancho, alto, fondo = np.array([ancho, alto, fondo]) * rng.uniform(0.94, 1.06, 3)
            largo += ancho / 2
            x, y, tx, ty = _en_la_parabola(largo, 0.0 if arriba else -1.5)
            largo += ancho / 2 + hueco
            codigo = 10 * cuadrante + k
            if codigo in faltan:
                continue
            giro = np.array([[tx, -ty, 0], [ty, tx, 0], [0, 0, 1.0]])
            p = bola * [ancho / 2, fondo / 2, alto / 2] @ giro.T
            p = p * [lado, 1, 1] + [lado * x, y, signo * (alto / 2 - 0.3) + rng.normal(0, 0.25)]
            v.append(p)
            f.append((caras if lado > 0 else caras[:, ::-1]) + n)
            q.append(np.full(len(p), codigo))
            n += len(p)
    # La encía: una tira a media altura de las coronas, que es donde tienen el cuello.
    t = np.linspace(-62, 62, 240)
    borde = np.array([_en_la_parabola(abs(s), 0.0)[:2] for s in t])
    borde[:, 0] *= np.sign(t)
    normal = np.column_stack([-np.gradient(borde[:, 1]), np.gradient(borde[:, 0])])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    normal *= np.sign((normal * (borde - [0, -20])).sum(1))[:, None]
    for cara in (-1.0, 1.0):
        filas = [np.column_stack([borde + cara * normal * (2.2 + 0.25 * k), np.full(
            len(t), signo * (7.5 + 0.8 * k))]) for k in range(10)]
        p = np.concatenate(filas)
        i, j = np.meshgrid(np.arange(9), np.arange(len(t) - 1), indexing="ij")
        a = i * len(t) + j
        tira = np.concatenate([np.stack([a, a + 1, a + len(t)], -1).reshape(-1, 3),
                               np.stack([a + 1, a + len(t) + 1, a + len(t)], -1).reshape(-1, 3)])
        v.append(p)
        f.append((tira if cara * signo > 0 else tira[:, ::-1]) + n)
        q.append(np.zeros(len(p), dtype=int))
        n += len(p)
    return Malla(np.concatenate(v), np.concatenate(f), np.concatenate(q))


def _en_la_parabola(largo: float, atras: float) -> tuple[float, float, float, float]:
    """El punto a esa distancia del centro de la arcada, y su tangente."""
    x = np.linspace(0, 30, 3000)
    y = -x**2 / 17.0
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    i = int(np.searchsorted(s, largo))
    t = np.array([1.0, -2 * x[i] / 17.0])
    t /= np.linalg.norm(t)
    return float(x[i]), float(y[i] + atras), float(t[0]), float(t[1])


def camara(hacia: tuple[float, float, float], tam: tuple[int, int] = (1500, 1000),
           escala: float = 20.0, distancia: float = 330.0, centro: tuple[float, ...] = (0, -8, 0),
           mueve: tuple[float, float] = (12.0, -9.0)) -> Camara:
    """Una cámara que mira hacia esa dirección, con lo de arriba hacia arriba."""
    d = np.array(hacia, dtype=float) / np.linalg.norm(hacia)
    arriba = np.array([0, 0, 1.0]) if abs(d[2]) < 0.8 else np.array([0, np.sign(d[2]), 0.0])
    y = -(arriba - (arriba @ d) * d)
    y /= np.linalg.norm(y)
    eje = np.array(tam) / 2
    return Camara(np.stack([np.cross(y, d), y, d]), eje + mueve, escala, 1 / distancia,
                  np.array(centro, dtype=float), eje)


DE_FRENTE = (0.05, -1.0, -0.06)
DERECHA = (-0.85, -0.55, 0.02)
POR_ABAJO = (0.02, -0.15, 1.0)


def foto(mallas: list[Malla], c: Camara, tam: tuple[int, int] = (1500, 1000),
         ) -> tuple[list[DienteFoto], np.ndarray]:
    """Lo que se ve desde esa cámara: el contorno de cada diente y el número de cada píxel.

    Pinta los triángulos de lejos a cerca; no usa nada de lo que se prueba.
    """
    caras = []
    for v, f, q in mallas:
        p, y, _ = c.lleva(v)
        t = p[f]
        a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        lado = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        for k in np.flatnonzero(lado < 0):
            caras.append((float(y[f[k], 2].mean()), t[k], int(q[f[k]].max())))
    im = Image.new("L", tam)
    d = ImageDraw.Draw(im)
    for _, t, codigo in sorted(caras, key=lambda x: -x[0]):
        d.polygon([tuple(x) for x in t.tolist()], fill=codigo or 1)
    mapa = np.asarray(im)
    dientes = []
    for codigo in np.unique(mapa[mapa > 10]):
        m = mapa == codigo
        if m.sum() > 400:
            dientes.append(DienteFoto(int(codigo), 1.0, contorno_de(m)))
    return dientes, mapa


ENCIA = np.array([150.0, 70, 75])


def colores(codigos) -> dict[int, np.ndarray]:
    """Dos dientes seguidos nunca llevan el mismo: uno tira a amarillo y el otro a azul."""
    return {int(c): np.array([190.0, 170, 130]) if c % 2 else np.array([150.0, 165, 185])
            for c in codigos}


def pinta_foto(mapa: np.ndarray, dientes, luz: float = 1.0) -> fr.Foto:
    rgb = np.zeros((*mapa.shape, 3))
    rgb[mapa == 1] = ENCIA
    for codigo, color in colores(np.unique(mapa[mapa > 10])).items():
        rgb[mapa == codigo] = color
    lineal = fr._lineal(rgb) * luz
    return fr.Foto((fr._srgb(lineal) * 255).round().astype(np.uint8), dientes)


def situada(dientes: list[DienteFoto], camara: Camara, sin: tuple[int, ...] = ()) -> fr.Situada:
    """La foto en su sitio exacto, sin buscarlo."""
    firmes = {d.fdi: i for i, d in enumerate(dientes) if d.fdi not in sin}
    e = Encaje(camara, 0.05, 0.05, {i: Caida(d.fdi, 0.05, 0.1, 1, 0, 1, 0.05)
                                    for i, d in enumerate(dientes)})
    return fr.Situada("", e, e, firmes)
