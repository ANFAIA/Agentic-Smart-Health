"""Desde dónde se hizo una foto de la boca, mirando los dientes que salen en ella.

Entran los contornos de los dientes de la foto, de la red (`dientes_foto`) o de una persona, y una
arcada del escaneo con sus dientes separados. Sale la cámara que pone cada diente del escaneo encima
del suyo, y cuánto se aparta cada uno, en milímetros.

**Los números solo proponen por dónde empezar.** Quién es quién lo decide qué diente cae encima de
cuál. En un escaneo al que le falta un diente, los de detrás pueden llevar el número corrido, y
casar por número pondría la foto un diente más allá. Que al final los números coincidan es una
comprobación aparte, y por eso vale algo.

La cámara es la de un agujero: gira, se acerca y amplía. No hay lente que deforme.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np

from .dientes_foto import DienteFoto, simplifica

#: Lo normal es hacer la foto a un palmo y medio. Solo manda cuando los dientes no lo dicen.
DISTANCIA_MM = 350.0
#: Cuánto puede variar 1/distancia sin que cueste.
ANCHO_CERCA = 1 / 300.0
#: Entre qué distancias se busca: más cerca no cabe la boca, y de más lejos no hace nadie la foto.
DISTANCIA_MINIMA_MM, DISTANCIA_MAXIMA_MM = 100.0, 1000.0

#: La cuadrícula con la que se mira el escaneo, en mm: primero a bulto y luego fino.
CELDA_GRUESA_MM = 0.5
CELDA_FINA_MM = 0.2
#: Separación de los puntos con que se cubre el escaneo.
PASO_NUBE_MM = 0.2
#: La encía que se guarda alrededor de los dientes: lo demás ni tapa ni se ve.
ENCIA_MM = 5.0

#: El borde con la encía se sabe peor que el de un diente contra otro o contra el fondo.
PESO_CUELLO = 0.35
#: Dientes que tienen que casar para buscar una cámara.
MINIMO_DIENTES = 4
#: Cámaras por las que se empieza: las que mejor casan, y las que además respetan los números. Solo
#: con las primeras a veces no se da con la buena: de lado, una arcada se parece a ella misma vista
#: desde el otro lado.
ARRANQUES, ARRANQUES_CON_NUMERO = 6, 12
#: Lo que cuenta un diente de la foto al que no le cae ninguno encima, en mm.
SIN_PAREJA_MM = 2.0
#: Parte de los dientes de la foto con los que se juzga una cámara: los que mejor caen. Los demás
#: pueden estar mal etiquetados en el escaneo, a medio salir o tapados por el labio.
PARTE_BUENA = 0.5


class _Absurda(Exception):
    """El ajuste se ha ido a una cámara que no puede ser."""


@dataclass(frozen=True)
class Camara:
    """Lleva un punto del escaneo, en mm, a un píxel de la foto."""

    giro: np.ndarray
    """`(3, 3)`, giro propio. Ejes de la cámara: a la derecha, hacia abajo y hacia dentro."""
    sitio: np.ndarray
    """`(2,)`: el píxel donde cae `centro`."""
    escala: float
    """Píxeles por milímetro a la distancia de `centro`."""
    cerca: float
    """1/distancia de la cámara a `centro`, en 1/mm."""
    centro: np.ndarray
    """`(3,)`: el punto del escaneo que hace de origen."""
    eje: np.ndarray
    """`(2,)`: el píxel al que apunta la cámara, que es el centro de la foto."""

    def lleva(self, puntos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Los píxeles, los puntos en los ejes de la cámara y cuánto encoge la distancia."""
        y = (puntos - self.centro) @ self.giro.T
        w = 1.0 + y[:, 2] * self.cerca
        return ((self.escala * y[:, :2] + self.sitio - self.eje) / w[:, None] + self.eje), y, w

    def donde(self) -> np.ndarray:
        """El ojo de la cámara, en los ejes de la cámara."""
        return np.append(-(self.sitio - self.eje) / self.escala, -1.0 / self.cerca)

    def de_frente(self, puntos: np.ndarray, normales: np.ndarray) -> np.ndarray:
        """El coseno con que la cámara ve cada punto: 1 de frente, 0 de canto, menos por detrás."""
        v = self.donde() - (puntos - self.centro) @ self.giro.T
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return np.einsum("ij,ij->i", normales @ self.giro.T, v)


def separacion(una: Camara, otra: Camara) -> float:
    """Lo más que se mueve en la foto, en mm, un punto a 15 mm del centro al cambiar de cámara."""
    p = una.centro + 15.0 * np.vstack([np.zeros(3), np.eye(3), -np.eye(3)])
    return float(np.linalg.norm(una.lleva(p)[0] - otra.lleva(p)[0], axis=1).max() / una.escala)


@dataclass(frozen=True)
class Caida:
    """Cómo cae un diente del escaneo sobre uno de la foto."""

    pieza: int
    """El número que lleva en el escaneo."""
    mm: float
    """Lo que se aparta su borde del de la foto, sin contar el de la encía."""
    todo: float
    """Lo mismo contándolo, si se sabe por dónde va. El de la encía casi no manda al ajustar: por
    eso dice si cuadra."""
    dentro: float
    """Qué parte de lo que se ve de él cae dentro del contorno de la foto."""
    ajeno: float
    """Qué parte cae dentro del contorno de otro diente."""
    parecido: float
    """Lo que comparten entre lo que ocupan los dos."""
    solo_mm: float
    """`mm` con la cámara calculada sin este diente."""


@dataclass(frozen=True)
class Encaje:
    """Una cámara y lo bien que pone los dientes del escaneo sobre los de la foto."""

    camara: Camara
    error: float
    """Media de `todo` en los dientes de la foto que mejor caen."""
    sobra: float
    """Media, en los que mejor caen, de la parte que no comparten los dos contornos."""
    caidas: dict[int, Caida]
    """Por posición en la lista de dientes de la foto. El que falta no tiene a nadie encima."""

    @property
    def nota(self) -> float:
        """Lo mal que encaja, para compararlo con un tope: 0 es perfecto.

        En la boca de otro, los bordes pueden caer cerca o los contornos taparse, pero casi nunca
        las dos cosas a la vez.
        """
        return float(np.sqrt(self.error * self.sobra))


@dataclass(frozen=True)
class Arcada:
    """Una arcada del escaneo, o las dos en mordida, lista para buscarle la cámara a una foto."""

    puntos: np.ndarray
    normales: np.ndarray
    pieza: np.ndarray
    """El número de cada punto; 0, encía."""
    centro: np.ndarray
    basta: np.ndarray
    """Los puntos con los que se mira a bulto."""
    piezas: np.ndarray
    """Los números que hay, en el orden en que están a lo largo de la arcada."""
    direcciones: np.ndarray
    """`(d, 3, 3)`: las cámaras desde las que se ha mirado de antemano."""
    centros: np.ndarray
    """`(d, n, 2)`: dónde se ve el centro de cada diente desde cada una, en mm."""
    areas: np.ndarray
    """`(d, n)`: cuánto se ve de él, en mm²."""
    sin_cuello: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    """Los dientes en los que el borde con la encía es una suposición. No se mira."""

    @cached_property
    def _fijo(self) -> tuple[np.ndarray, np.ndarray]:
        """De cada punto, visto desde `centro`: lo que avanza hacia su normal y su distancia²."""
        p = self.puntos - self.centro.astype(self.puntos.dtype)
        return np.einsum("ij,ij->i", self.normales, p), np.einsum("ij,ij->i", p, p)

    def de_cara(self, camara: Camara, cuales: np.ndarray | None = None) -> np.ndarray:
        """Los puntos, de entre `cuales`, que no dan la espalda a la cámara."""
        ojo = (camara.donde() @ camara.giro).astype(self.puntos.dtype)
        centro = self.centro.astype(self.puntos.dtype)
        p, n, (hacia_fuera, lejos) = self.puntos, self.normales, self._fijo
        if cuales is not None:
            p, n, hacia_fuera, lejos = p[cuales], n[cuales], hacia_fuera[cuales], lejos[cuales]
        lado = n @ ojo - hacia_fuera
        distancia = np.sqrt(np.maximum(ojo @ ojo - 2 * (p @ ojo - centro @ ojo) + lejos, 0.0))
        i = np.flatnonzero(lado > -0.15 * distancia)
        return i if cuales is None else cuales[i]


# ── El escaneo ──────────────────────────────────────────────────────────────────────────

def prepara_arcada(vertices: np.ndarray, caras: np.ndarray, codigos: np.ndarray,
                   centro: np.ndarray | None = None, *, sin_cuello: Collection[int] = (),
                   n_direcciones: int = 400) -> Arcada:
    """Cubre la arcada de puntos sin huecos y mira sus dientes desde todas partes."""
    codigos = np.asarray(codigos, dtype=np.int64)
    normales = _normales(vertices, caras)
    p, n, q = _densifica(vertices, caras, normales, codigos, PASO_NUBE_MM)
    from scipy.spatial import cKDTree

    dientes = p[q > 0]
    lejos, _ = cKDTree(dientes[_rejilla(dientes, 1.0)]).query(p, distance_upper_bound=ENCIA_MM)
    cerca = np.flatnonzero((q > 0) | np.isfinite(lejos))
    cerca = cerca[_rejilla(p[cerca], 0.75 * PASO_NUBE_MM)]
    p, n, q = p[cerca], n[cerca], q[cerca]
    origen = vertices[codigos > 0].mean(0) if centro is None else np.asarray(centro, dtype=float)
    piezas = _a_lo_largo(p, q)
    giros = np.stack([_mirando_hacia(d) for d in _esfera(n_direcciones)])
    ralos = _rejilla(p, 0.55)
    centros, areas = _desde_lejos(p[ralos] - origen, n[ralos], q[ralos], piezas, giros)
    return Arcada(p.astype(np.float32), n.astype(np.float32), q, origen, _rejilla(p, 0.33), piezas,
                  giros, centros, areas, np.intersect1d(piezas, list(sin_cuello)))


def junta(una: Arcada, otra: Arcada) -> Arcada:
    """Las dos arcadas en mordida como un solo cuerpo, para ajustar la cámara con las dos."""
    vacio = np.zeros((len(una.direcciones), 0))
    return Arcada(np.concatenate([una.puntos, otra.puntos]),
                  np.concatenate([una.normales, otra.normales]),
                  np.concatenate([una.pieza, otra.pieza]), una.centro,
                  np.concatenate([una.basta, len(una.puntos) + otra.basta]),
                  np.concatenate([una.piezas, otra.piezas]), una.direcciones,
                  vacio[..., None], vacio, np.concatenate([una.sin_cuello, otra.sin_cuello]))


def _normales(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cara = np.cross(b - a, c - a)
    n = np.zeros_like(v)
    for k in range(3):
        for eje in range(3):
            n[:, eje] += np.bincount(f[:, k], cara[:, eje], len(v))
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _densifica(v: np.ndarray, f: np.ndarray, n: np.ndarray, q: np.ndarray,
               paso: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Los vértices y, en los triángulos mayores que `paso`, puntos repartidos por dentro."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    lado = np.sqrt(np.max([((a - b) ** 2).sum(1), ((b - c) ** 2).sum(1),
                           ((c - a) ** 2).sum(1)], axis=0))
    trozos = np.minimum(np.ceil(lado / paso).astype(int), 40)
    p, m, r = [v], [n], [q]
    for k in np.unique(trozos[trozos >= 2]):
        i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
        arriba, abajo = i + j < k, i + j < k - 1
        u = np.concatenate([np.stack([i[arriba] + 1 / 3, j[arriba] + 1 / 3], 1),
                            np.stack([i[abajo] + 2 / 3, j[abajo] + 2 / 3], 1)]) / k
        peso = np.column_stack([1 - u.sum(1), u])
        suyas = f[trozos == k]
        p.append(np.einsum("sk,tkd->tsd", peso, v[suyas]).reshape(-1, 3))
        m.append(np.einsum("sk,tkd->tsd", peso, n[suyas]).reshape(-1, 3))
        r.append(q[suyas][:, peso.argmax(1)].reshape(-1))
    normales = np.concatenate(m)
    normales /= np.maximum(np.linalg.norm(normales, axis=1, keepdims=True), 1e-9)
    return np.concatenate(p), normales, np.concatenate(r)


def _rejilla(p: np.ndarray, paso: float) -> np.ndarray:
    """Un punto por cada celda de ese tamaño."""
    c = np.floor((p - p.min(0)) / paso).astype(np.int64)
    d = c.max(0) + 1
    return np.unique((c[:, 0] * d[1] + c[:, 1]) * d[2] + c[:, 2], return_index=True)[1]


def _esfera(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    alto = np.arccos(1 - 2 * i / n)
    vuelta = np.pi * (1 + 5 ** 0.5) * i
    return np.column_stack([np.cos(vuelta) * np.sin(alto), np.sin(vuelta) * np.sin(alto),
                            np.cos(alto)])


def _mirando_hacia(d: np.ndarray) -> np.ndarray:
    arriba = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(arriba, d)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(d, x), d])


def _a_lo_largo(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Los números que hay, ordenados de una punta a la otra de la arcada por dónde están.

    La arcada es una U: desde su centro, los dientes se ven en orden, y el hueco mayor entre dos
    seguidos es la boca de la U.
    """
    piezas = np.unique(q[q > 0])
    c = np.stack([p[q == f].mean(0) for f in piezas])
    if len(piezas) < 3:
        return piezas
    plano = np.linalg.svd(c - c.mean(0), full_matrices=False)[2][:2]
    u = (c - c.mean(0)) @ plano.T
    angulo = np.arctan2(u[:, 1], u[:, 0])
    orden = np.argsort(angulo)
    huecos = np.diff(np.append(angulo[orden], angulo[orden[0]] + 2 * np.pi))
    corte = int(huecos.argmax()) + 1
    return piezas[np.roll(orden, -corte)]


def _desde_lejos(p: np.ndarray, n: np.ndarray, q: np.ndarray, piezas: np.ndarray,
                 giros: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dónde se ve cada diente desde cada dirección, y cuánto, sin perspectiva."""
    cual = np.full(100, -1)
    cual[piezas] = np.arange(len(piezas))
    k, celda = len(piezas), 0.8
    centros, areas = np.zeros((len(giros), k, 2)), np.zeros((len(giros), k))
    for d, giro in enumerate(giros):
        ve = np.flatnonzero(n @ giro[2] < 0.15)
        y = p[ve] @ giro.T
        plano, *_ = _el_de_delante(y[:, :2], y[:, 2], celda)
        vistos = plano[plano >= 0]
        t = cual[q[ve[vistos]]]
        vistos, t = vistos[t >= 0], t[t >= 0]
        cuantos = np.bincount(t, minlength=k)
        areas[d] = cuantos * celda**2
        for eje in range(2):
            centros[d, :, eje] = (np.bincount(t, y[vistos, eje], k) / np.maximum(cuantos, 1))
    return centros, areas


# ── Lo que se ve desde una cámara ───────────────────────────────────────────────────────

def _el_de_delante(xy: np.ndarray, fondo: np.ndarray,
                   celda: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Para cada celda, el punto más cercano a la cámara (-1, ninguno), su fondo y el origen."""
    origen = xy.min(0) - 2 * celda
    i = ((xy - origen) / celda).astype(np.int64)
    ancho, alto = i.max(0) + 3
    if ancho * alto > 3_000_000:
        raise _Absurda
    celdas = i[:, 1] * ancho + i[:, 0]
    fondo = fondo.astype(np.float64)
    prof = np.full(alto * ancho, np.inf)
    np.minimum.at(prof, celdas, fondo)
    plano = np.full(alto * ancho, -1, np.int64)
    delante = np.flatnonzero(fondo == prof[celdas])
    plano[celdas[delante]] = delante
    # Por un hueco entre puntos se ve lo de detrás: lo tapa el vecino de delante.
    lejos = np.pad(prof.reshape(alto, ancho), 1, constant_values=np.inf)
    cerca = np.minimum(np.minimum(lejos[:-2], lejos[1:-1]), lejos[2:])
    cerca = np.minimum(np.minimum(cerca[:, :-2], cerca[:, 1:-1]), cerca[:, 2:]).ravel()
    dudosa = np.flatnonzero(cerca < np.minimum(prof, 1e9) - 1.0)
    alrededor = dudosa[:, None] + [a * ancho + b for a in (-1, 0, 1) for b in (-1, 0, 1)]
    vecino = prof[alrededor]
    vecino[vecino >= np.minimum(prof[dudosa], 1e9)[:, None] - 1.0] = np.inf
    tapa = np.isfinite(vecino).sum(1) >= 5
    suyo = alrededor[tapa, vecino[tapa].argmin(1)]
    plano[dudosa[tapa]], prof[dudosa[tapa]] = plano[suyo], prof[suyo]
    return plano.reshape(alto, ancho), prof.reshape(alto, ancho), origen


@dataclass(frozen=True)
class _Vista:
    """El escaneo mirado desde una cámara."""

    punto: np.ndarray
    """`(alto, ancho)`: qué punto del escaneo se ve en cada celda; -1, ninguno."""
    pieza: np.ndarray
    """Su número; 0, encía; -1, nada."""
    borde: np.ndarray
    """En las celdas de un diente: 1 si al lado hay encía, 2 otro diente, 3 nada; 0, por dentro."""
    origen: np.ndarray
    celda: float


def _mira(arcada: Arcada, camara: Camara, celda: float, a_bulto: bool = False) -> _Vista:
    ve = arcada.de_cara(camara, arcada.basta if a_bulto else None)
    tipo = arcada.puntos.dtype
    y = (arcada.puntos[ve] - camara.centro.astype(tipo)) @ camara.giro.astype(tipo).T
    w = 1.0 + y[:, 2] * camara.cerca
    if not len(w) or w.min() < 0.3 or w.max() > 3.0:
        raise _Absurda
    desvio = (camara.sitio - camara.eje) / camara.escala
    xy = (y[:, :2] + desvio) / w[:, None] - desvio
    plano, _, origen = _el_de_delante(xy, y[:, 2], celda)
    punto = np.where(plano >= 0, ve[plano], -1)
    pieza = np.where(plano >= 0, arcada.pieza[punto], -1)
    lados = np.pad(pieza, 1, constant_values=-1)
    vecino = np.stack([lados[:-2, 1:-1], lados[2:, 1:-1], lados[1:-1, :-2], lados[1:-1, 2:]])
    borde = np.zeros(pieza.shape, np.int8)
    for valor, cual in ((1, vecino == 0), (2, (vecino > 0) & (vecino != pieza)), (3, vecino < 0)):
        borde[cual.any(0)] = valor
    borde[pieza <= 0] = 0
    return _Vista(punto, pieza, borde, origen, celda)


# ── Los contornos de la foto ────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class _Poligono:
    fdi: int
    puntos: np.ndarray
    centro: np.ndarray
    area: float

    def dentro(self, p: np.ndarray) -> np.ndarray:
        """Cuáles de esos píxeles caen dentro."""
        si = np.zeros(len(p), dtype=bool)
        a, b = self.puntos, np.roll(self.puntos, -1, 0)
        cerca = np.flatnonzero(((p >= a.min(0)) & (p <= a.max(0))).all(1))
        if len(cerca):
            x, y = p[cerca, 0:1], p[cerca, 1:2]
            cruza = (a[:, 1] > y) != (b[:, 1] > y)
            with np.errstate(divide="ignore", invalid="ignore"):
                corte = (b[:, 0] - a[:, 0]) * (y - a[:, 1]) / (b[:, 1] - a[:, 1]) + a[:, 0]
            si[cerca] = ((x < corte) & cruza).sum(1) % 2 == 1
        return si

    @cached_property
    def _lados(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Las esquinas desde el centro, los lados, su largo² y hacia dónde queda fuera de ellos.

        Lo último, en cada lado y en cada esquina: en una esquina, entre sus dos lados.
        """
        a = self.puntos - self.centro
        d = np.roll(a, -1, 0) - a
        largo = np.maximum((d * d).sum(1), 1e-12)
        fuera = np.column_stack([d[:, 1], -d[:, 0]]) / np.sqrt(largo)[:, None]
        return a, d, largo, fuera, fuera + np.roll(fuera, 1, 0)

    def distancia(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Lo que hay de cada píxel al contorno, menos si está dentro, y hacia dónde queda fuera."""
        a, d, largo, fuera, esquina = self._lados
        p = p - self.centro
        # Lo que avanza cada píxel a lo largo de cada lado, y su distancia² al punto más cercano.
        avance = p @ d.T - (a * d).sum(1)
        t = np.clip(avance / largo, 0.0, 1.0)
        lejos = (p * p).sum(1)[:, None] - 2 * (p @ a.T) + (a * a).sum(1) + t * (
            t * largo - 2 * avance)
        j = lejos.argmin(1)
        t = t[np.arange(len(p)), j]
        v = p - a[j] - t[:, None] * d[j]
        mm = np.sqrt((v * v).sum(1))
        sale = np.where((t <= 0)[:, None], esquina[j],
                        np.where((t >= 1)[:, None], esquina[(j + 1) % len(a)], fuera[j]))
        signo = np.where((v * sale).sum(1) < 0, -1.0, 1.0)
        # Encima del contorno el vector se anula: vale la perpendicular del lado, hacia fuera.
        hacia = np.where((mm > 1e-6)[:, None], v / np.maximum(mm, 1e-9)[:, None] * signo[:, None],
                         fuera[j])
        return signo * mm, hacia


def _poligono(diente: DienteFoto, tam: tuple[int, int]) -> _Poligono | None:
    p = simplifica(np.asarray(diente.contorno, dtype=np.float64), 7e-4 * max(tam))
    if len(p) < 3:
        return None
    b = np.roll(p, -1, 0)
    cruz = p[:, 0] * b[:, 1] - b[:, 0] * p[:, 1]
    area = float(cruz.sum()) / 2
    if abs(area) < 3e-5 * tam[0] * tam[1]:
        return None
    centro = ((p + b) * cruz[:, None]).sum(0) / (6 * area)
    return _Poligono(diente.fdi, p if area > 0 else p[::-1], centro, abs(area))


@dataclass(frozen=True)
class _Foto:
    """Los dientes de la foto que se buscan, los que pueden taparlos y lo que mide la foto."""

    dientes: dict[int, _Poligono]
    tapan: list[_Poligono]
    tam: tuple[int, int]

    def se_ve(self, p: np.ndarray, margen: float) -> np.ndarray:
        """Los píxeles que están en la foto y que no tapa un diente de la otra arcada."""
        si = ((p > margen) & (p < np.array(self.tam) - margen)).all(1)
        for t in self.tapan:
            i = np.flatnonzero(si)
            p_i = p[i]
            cerca = ((p_i >= t.puntos.min(0) - margen) & (p_i <= t.puntos.max(0) + margen)).all(1)
            i = i[cerca]
            if len(i):
                si[i] = t.distancia(p[i])[0] > margen if margen else ~t.dentro(p[i])
        return si


def _foto(dientes: Sequence[DienteFoto], tapan: Sequence[DienteFoto],
          tam: tuple[int, int]) -> _Foto:
    suyos = {i: _poligono(d, tam) for i, d in enumerate(dientes)}
    otros = [_poligono(d, tam) for d in tapan]
    return _Foto({i: p for i, p in suyos.items() if p}, [p for p in otros if p], tam)


# ── Por dónde empezar ───────────────────────────────────────────────────────────────────

def _en_fila(fdi: np.ndarray) -> np.ndarray:
    """La posición de cada número en su arcada: 18 es la 0, 11 la 7, 21 la 8 y 28 la 15."""
    derecha = np.isin(fdi // 10, (1, 4))
    return np.where(derecha, 8 - fdi % 10, 7 + fdi % 10)


def _parejas(arcada: Arcada, foto: _Foto) -> np.ndarray:
    """Las maneras de casar los dientes: por número, y por orden, corriéndolos uno, dos…

    `(maneras, dientes de la foto)`: qué diente del escaneo le toca a cada uno; -1, ninguno. Cada
    manera va entera y también solo con un lado de la boca: donde falta un diente, los números de
    un lado pueden estar bien y los del otro no.
    """
    fdi = np.array([p.fdi for p in foto.dientes.values()])
    fila = _en_fila(fdi)
    donde = np.full(40, -1)
    suya = _en_fila(arcada.piezas) + 12
    donde[suya] = np.arange(len(arcada.piezas))
    maneras = [donde[fila + 12 + k] for k in range(-2, 3)]
    # Por orden de una punta a la otra, sin mirar los números del escaneo.
    n, m = len(arcada.piezas), len(fdi)
    sentido = 1 if np.polyfit(np.arange(n), suya, 1)[0] > 0 else -1
    puesto = np.empty(m, dtype=np.int64)
    puesto[np.argsort(fila, kind="stable")] = np.arange(m)
    for k in range(MINIMO_DIENTES - m, n - MINIMO_DIENTES + 1):
        j = puesto + k
        bien = (j >= 0) & (j < n)
        maneras.append(np.where(bien, j if sentido > 0 else n - 1 - j, -1))
    medias = [np.where(lado, x, -1) for x in maneras[:5] for lado in (fila < 9, fila > 6)]
    todas = [x for x in maneras + medias if (x >= 0).sum() >= MINIMO_DIENTES]
    return np.unique(np.stack(todas), axis=0) if todas else np.zeros((0, m), dtype=np.int64)


def _arranques(arcada: Arcada, foto: _Foto) -> list[tuple[Camara, dict[int, int]]]:
    """Las cámaras que, a bulto, ponen el centro de cada diente en su sitio.

    Prueba todas las direcciones con todas las maneras de casar. Para cada una, la escala, el giro
    en la foto y el sitio salen de una fórmula. Las que quedan se comparan sin mirar cómo se
    casaron: a cada diente de la foto le toca el del escaneo que le cae más cerca.
    """
    poligonos = list(foto.dientes.values())
    b = np.stack([p.centro for p in poligonos])
    area = np.array([p.area for p in poligonos])
    nombres = np.array(list(foto.dientes))
    propuestas = []
    for manera in _parejas(arcada, foto):
        son = np.flatnonzero(manera >= 0)
        a, bs = arcada.centros[:, manera[son]], b[son]
        visto = arcada.areas[:, manera[son]]
        base = (visto > 1.5).astype(np.float64)
        bien = base.sum(1) >= MINIMO_DIENTES
        if not bien.any():
            continue
        peso = base
        for _ in range(4):
            suma = np.maximum(peso.sum(1), 1e-9)[:, None]
            ma, mb = (a * peso[..., None]).sum(1) / suma, (bs * peso[..., None]).sum(1) / suma
            ac, bc = a - ma[:, None], bs - mb[:, None]
            re = (peso * (ac * bc).sum(2)).sum(1)
            im = (peso * (ac[..., 0] * bc[..., 1] - ac[..., 1] * bc[..., 0])).sum(1)
            escala = np.hypot(re, im) / np.maximum((peso * (ac**2).sum(2)).sum(1), 1e-9)
            escala = np.maximum(escala, 1e-6)
            vuelta = np.arctan2(im, re)
            mm = np.linalg.norm(_semejanza(ac, escala, vuelta) - bc, axis=2) / escala[:, None]
            peso = base / (1 + (mm / 2.0) ** 2)
        coste = np.where(bien, _a_bulto(mm, area[son], visto, escala).mean(1), np.inf)
        d = np.argsort(coste)[:12]
        d = d[np.isfinite(coste[d])]
        # Ahora con todos los dientes, y a cada uno el que le cae más cerca.
        cae = _semejanza(arcada.centros[d] - ma[d, None], escala[d], vuelta[d]) + mb[d, None]
        lejos = np.linalg.norm(cae[:, None] - b[:, None], axis=3) / escala[d, None, None]
        uno = _a_bulto(lejos, area[:, None], arcada.areas[d][:, None], escala[d, None])
        for k, dd in enumerate(d):
            propuestas.append((float(uno[k].min(1).mean()), int(dd), float(vuelta[dd]),
                               float(escala[dd]), ma[dd], mb[dd], uno[k]))
    propuestas.sort(key=lambda x: x[0])
    salida: list[tuple[Camara, dict[int, int]]] = []
    from scipy.optimize import linear_sum_assignment

    for _, dd, vuelta_, escala_, ma_, mb_, costes in propuestas:
        c, s = np.cos(vuelta_), np.sin(vuelta_)
        g = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        camara = Camara(g @ arcada.direcciones[dd], mb_ - escala_ * (g[:2, :2] @ ma_), escala_,
                        1 / DISTANCIA_MM, arcada.centro, np.array(foto.tam) / 2)
        if all(separacion(camara, otra) > 3.5 for otra, _ in salida):
            salida.append((camara, {int(nombres[i]): int(arcada.piezas[j]) for i, j in
                                    zip(*linear_sum_assignment(costes), strict=True)
                                    if costes[i, j] < 25.0}))
            if len(salida) == 60:
                break
    con_numero = [k for k, (_, parejas) in enumerate(salida) if _respeta(foto, parejas)]
    return [x for k, x in enumerate(salida)
            if k < ARRANQUES or k in con_numero[:ARRANQUES_CON_NUMERO]]


def _respeta(foto: _Foto, parejas: dict[int, int]) -> bool:
    """Si al menos la mitad de los dientes lleva el mismo número en la foto y en el escaneo."""
    return 2 * sum(foto.dientes[i].fdi == pieza for i, pieza in parejas.items()) >= len(parejas) > 0


def _semejanza(a: np.ndarray, escala: np.ndarray, vuelta: np.ndarray) -> np.ndarray:
    """`(n, k, 2)` puntos girados y ampliados, cada uno de los `n` grupos a su manera."""
    c, s = np.cos(vuelta)[:, None], np.sin(vuelta)[:, None]
    return escala[:, None, None] * np.stack([c * a[..., 0] - s * a[..., 1],
                                             s * a[..., 0] + c * a[..., 1]], 2)


def _a_bulto(mm: np.ndarray, area: np.ndarray, visto: np.ndarray,
             escala: np.ndarray) -> np.ndarray:
    """Lo mal que casan dos dientes por lo lejos que caen y por lo distinto de su tamaño, en mm²."""
    with np.errstate(divide="ignore"):
        forma = np.log(area / np.maximum(visto * escala[..., None] ** 2, 1e-9))
    return np.where(visto > 1.5, np.minimum(mm**2 + (2.0 * forma) ** 2, 25.0), 25.0)


# ── El ajuste ───────────────────────────────────────────────────────────────────────────

def _casa(vista: _Vista, camara: Camara, foto: _Foto) -> dict[int, tuple[int, float, float, float]]:
    """Qué diente del escaneo tiene encima cada uno de la foto.

    Uno para cada uno, los que más comparten. Da también el parecido, qué parte del diente cae
    dentro del contorno y qué parte dentro de otro.
    """
    from scipy.optimize import linear_sum_assignment

    filas, columnas = np.nonzero(vista.pieza > 0)
    donde = (np.column_stack([columnas, filas]) + 0.5) * vista.celda + vista.origen
    p = donde * camara.escala + camara.sitio
    ve = foto.se_ve(p, 0.0)
    p, pieza = p[ve], vista.pieza[filas[ve], columnas[ve]]
    suyo = np.bincount(pieza, minlength=1)
    piezas = np.flatnonzero(suyo)
    if not len(piezas):
        return {}
    suyo, cual = suyo[piezas], np.searchsorted(piezas, pieza)
    celda = (camara.escala * vista.celda) ** 2
    nombres = list(foto.dientes)
    comun = np.stack([np.bincount(cual[foto.dientes[i].dentro(p)], minlength=len(piezas))
                      for i in nombres], axis=1)
    area = np.array([foto.dientes[i].area / celda for i in nombres])
    parecido = comun / np.maximum(suyo[:, None] + area - comun, 1)
    salida = {}
    for j, i in zip(*linear_sum_assignment(-parecido), strict=True):
        if parecido[j, i] > 0.15:
            otros = np.delete(comun[j], i)
            salida[nombres[i]] = (int(piezas[j]), float(parecido[j, i]),
                                  float(comun[j, i] / suyo[j]),
                                  float(otros.max() / suyo[j]) if len(otros) else 0.0)
    return salida


@dataclass(frozen=True)
class _Borde:
    """Los puntos del escaneo que hacen de borde de un diente, con el contorno que les toca."""

    puntos: np.ndarray
    cuello: np.ndarray
    trozos: list[tuple[int, slice]]
    """De cada diente de la foto, cuáles son los suyos."""

    def tira(self, camara: Camara, foto: _Foto,
             celda: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Lo que se aparta cada uno, en mm, hacia dónde, y dónde está en los ejes de la cámara."""
        p, y, w = camara.lleva(self.puntos)
        r, g = np.empty(len(p)), np.empty((len(p), 2))
        for i, m in self.trozos:
            r[m], g[m] = foto.dientes[i].distancia(p[m])
        # El borde de verdad está media celda más afuera que el último punto que se ve.
        return r / camara.escala + 0.5 * celda, g, y, w


def _bordes(arcada: Arcada, vista: _Vista, camara: Camara, foto: _Foto, parejas: dict[int, int],
            por_diente: int) -> _Borde | None:
    borde, de_quien = vista.borde.ravel(), vista.pieza.ravel()
    sitio = np.flatnonzero(borde)
    sitio = sitio[(borde[sitio] != 1) | ~np.isin(de_quien[sitio], arcada.sin_cuello)]
    x = arcada.puntos[vista.punto.ravel()[sitio]]
    ve = foto.se_ve(camara.lleva(x)[0], 0.3 * camara.escala)
    sitio, x, pieza = sitio[ve], x[ve], de_quien[sitio[ve]]
    elegidos: list[np.ndarray] = []
    trozos: list[tuple[int, slice]] = []
    hay = 0
    for i, suya in sorted(parejas.items()):
        suyos = np.flatnonzero(pieza == suya)
        suyos = suyos[::max(len(suyos) // por_diente, 1)]
        if len(suyos):
            elegidos.append(suyos)
            trozos.append((i, slice(hay, hay + len(suyos))))
            hay += len(suyos)
    if hay < 40:
        return None
    e = np.concatenate(elegidos)
    return _Borde(x[e], borde[sitio[e]] == 1, trozos)


def _sistema(borde: _Borde, camara: Camara, foto: _Foto, celda: float,
             blando: float) -> tuple[np.ndarray, np.ndarray]:
    """Las ecuaciones de un paso, una por diente: `(dientes, 7, 7)` y `(dientes, 7)`."""
    r, g, y, w = borde.tira(camara, foto, celda)
    peso = np.where(borde.cuello, PESO_CUELLO, 1.0) / (1 + (r / blando) ** 2)
    q = y[:, :2] + (camara.sitio - camara.eje) / camara.escala
    hacia = np.einsum("ij,ij->i", g, q)
    jx, jy = g[:, 0] / w, g[:, 1] / w
    jz = -hacia * camara.cerca / w**2
    jac = np.column_stack([
        jz * y[:, 1] - jy * y[:, 2], jx * y[:, 2] - jz * y[:, 0], jy * y[:, 0] - jx * y[:, 1],
        jx, jy, jx * y[:, 0] + jy * y[:, 1], -hacia * y[:, 2] / w**2 * ANCHO_CERCA])
    h = np.zeros((len(borde.trozos), 7, 7))
    b = np.zeros((len(borde.trozos), 7))
    for k, (_, m) in enumerate(borde.trozos):
        # Todos los dientes pesan lo mismo. El que no cae en su sitio, porque su etiqueta está mal o
        # porque lo tapa algo, menos: no puede tirar de los demás.
        suyo = np.median(np.abs(r[m]))
        suya = peso[m] / (max(m.stop - m.start, 15) * (1 + (suyo / (2 * blando)) ** 2))
        pj = jac[m].T * suya
        h[k], b[k] = pj @ jac[m], -pj @ r[m]
    return h, b


def _paso(camara: Camara, h: np.ndarray, b: np.ndarray, dientes: int) -> tuple[Camara, np.ndarray]:
    h, b = h.copy(), b.copy()
    freno = 2e-3 * dientes
    h[6, 6] += freno
    b[6] -= freno * (camara.cerca - 1 / DISTANCIA_MM) / ANCHO_CERCA
    h[np.arange(7), np.arange(7)] += 1e-6
    d = np.linalg.solve(h, b)
    largo = float(np.linalg.norm(d[:3]))
    if largo > 0.3:
        d *= 0.3 / largo
    return replace(
        camara, giro=_gira(d[:3]) @ camara.giro, sitio=camara.sitio + d[3:5] * camara.escala,
        escala=float(camara.escala * np.exp(np.clip(d[5], -0.2, 0.2))),
        cerca=float(np.clip(camara.cerca + d[6] * ANCHO_CERCA, 1 / DISTANCIA_MAXIMA_MM,
                            1 / DISTANCIA_MINIMA_MM))), d


def _gira(w: np.ndarray) -> np.ndarray:
    a = float(np.linalg.norm(w))
    if a < 1e-12:
        return np.eye(3)
    x, y, z = w / a
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def _ajusta(arcada: Arcada, foto: _Foto, camara: Camara, parejas: dict[int, int] | None, *,
            celda: float, blandos: Sequence[float], por_diente: int, pasos: int,
            a_bulto: bool = False) -> Camara | None:
    """Mueve la cámara hasta que el borde de cada diente cae sobre el contorno del suyo.

    Con `parejas` empieza casando así los dos primeros intentos; después manda quién cae encima de
    quién.
    """
    for vuelta, blando in enumerate(blandos):
        vista = _mira(arcada, camara, celda, a_bulto)
        if parejas is None or vuelta >= 2:
            casados = {i: x[0] for i, x in _casa(vista, camara, foto).items()}
        else:
            casados = parejas
        if len(casados) < MINIMO_DIENTES:
            return None
        borde = _bordes(arcada, vista, camara, foto, casados, por_diente)
        if borde is None:
            return None
        for _ in range(pasos):
            h, b = _sistema(borde, camara, foto, celda, blando)
            camara, d = _paso(camara, h.sum(0), b.sum(0), len(h))
        if vuelta >= 3 and np.abs(d[:3]).max() < 2e-4 and np.abs(d[3:5]).max() < 0.01:
            break
    return camara


def _juzga(arcada: Arcada, foto: _Foto, camara: Camara, celda: float,
           a_bulto: bool = False, sin_ayuda: bool = False) -> Encaje:
    """Lo que se aparta cada diente con esa cámara.

    Con `sin_ayuda`, también lo que se apartaría si la cámara se hubiera calculado sin él.
    """
    vista = _mira(arcada, camara, celda, a_bulto)
    casados = _casa(vista, camara, foto)
    borde = _bordes(arcada, vista, camara, foto, {i: x[0] for i, x in casados.items()}, 200)
    if borde is None:
        return Encaje(camara, SIN_PAREJA_MM, 1.0, {})
    r = np.abs(borde.tira(camara, foto, celda)[0])
    sin: dict[int, float] = {}
    if sin_ayuda and len(borde.trozos) > MINIMO_DIENTES:
        h, b = _sistema(borde, camara, foto, celda, 0.3)
        for k, (i, m) in enumerate(borde.trozos):
            otra, _ = _paso(camara, h.sum(0) - h[k], b.sum(0) - b[k], len(h) - 1)
            suyo = _Borde(borde.puntos[m], borde.cuello[m], [(i, slice(None))])
            sin[i] = _media(np.abs(suyo.tira(otra, foto, celda)[0]), suyo.cuello)
    caidas = {}
    for i, m in borde.trozos:
        pieza, parecido, dentro, ajeno = casados[i]
        if m.stop - m.start < 8:
            continue
        caidas[i] = Caida(pieza, _media(r[m], borde.cuello[m]), float(r[m].mean()),
                          dentro, ajeno, parecido, sin.get(i, float("nan")))
    suyas = [caidas.get(i) for i in foto.dientes]
    return Encaje(camara, _los_mejores([min(c.todo, SIN_PAREJA_MM) if c else SIN_PAREJA_MM
                                        for c in suyas]),
                  _los_mejores([1.0 - c.parecido if c else 1.0 for c in suyas]), caidas)


def _los_mejores(x: Sequence[float]) -> float:
    """La media de los más bajos, hasta `PARTE_BUENA`."""
    return float(np.sort(x)[:max(int(np.ceil(PARTE_BUENA * len(x))), 1)].mean())


def _media(r: np.ndarray, cuello: np.ndarray) -> float:
    firme = r[~cuello]
    return float(firme.mean() if len(firme) >= 5 else r.mean())


def busca(arcada: Arcada, dientes: Sequence[DienteFoto], tam: tuple[int, int],
          tapan: Sequence[DienteFoto] = ()) -> list[Encaje]:
    """Las cámaras que mejor encajan, la primera la mejor.

    `dientes` son los de esta arcada en la foto, `tapan` los de la otra, que pueden estar delante, y
    `tam` el ancho y el alto de la foto.
    """
    foto = _foto(dientes, tapan, tam)
    if len(foto.dientes) < MINIMO_DIENTES or len(arcada.piezas) < MINIMO_DIENTES:
        return []
    vivas: list[tuple[Camara, dict[int, int] | None]] = list(_arranques(arcada, foto))
    # Primero todas a bulto; las que van peor no llegan a la segunda vuelta.
    for blandos, quedan in (((2.0, 1.2), 3), ((0.8, 0.6, 0.6), 1)):
        encajes = []
        for camara, parejas in vivas:
            try:
                c = _ajusta(arcada, foto, camara, parejas, celda=CELDA_GRUESA_MM, a_bulto=True,
                            blandos=blandos, por_diente=40, pasos=2)
                if c is not None:
                    encajes.append(_juzga(arcada, foto, c, CELDA_GRUESA_MM, a_bulto=True))
            except _Absurda:
                continue
        encajes.sort(key=lambda e: e.error)
        buenas = _distintas(encajes, 1.5)[:quedan]
        con_numero = [e for e in encajes
                      if _respeta(foto, {i: c.pieza for i, c in e.caidas.items()})]
        buenas += [c for c in _distintas(con_numero, 1.5)[:quedan]
                   if all(c is not otra for otra in buenas)]
        vivas = [(c, None) for c in buenas]
    return afina(arcada, dientes, tam, tapan, [c for c, _ in vivas])


def _distintas(encajes: Sequence[Encaje], mm: float) -> list[Camara]:
    """Las cámaras sin repetir: de dos que dan casi lo mismo, la primera."""
    salida: list[Camara] = []
    for e in encajes:
        if all(separacion(c, e.camara) > mm for c in salida):
            salida.append(e.camara)
    return salida


def afina(arcada: Arcada, dientes: Sequence[DienteFoto], tam: tuple[int, int],
          tapan: Sequence[DienteFoto], camaras: Sequence[Camara]) -> list[Encaje]:
    """Las mismas cámaras, ajustadas del todo a esta arcada y ordenadas por lo bien que encajan."""
    foto = _foto(dientes, tapan, tam)
    finas = []
    for camara in camaras:
        try:
            c = _ajusta(arcada, foto, camara, None, celda=CELDA_FINA_MM,
                        blandos=(0.6, 0.5, 0.4, 0.3, 0.3, 0.3), por_diente=90, pasos=3)
            if c is not None:
                finas.append(_juzga(arcada, foto, c, CELDA_FINA_MM, sin_ayuda=True))
        except _Absurda:
            continue
    return sorted(finas, key=lambda e: e.error)


def aparta(arcada: Arcada, camara: Camara, dientes: Sequence[DienteFoto], tam: tuple[int, int],
           tapan: Sequence[DienteFoto], parejas: dict[int, int]) -> dict[int, float]:
    """Lo que se aparta el borde de cada diente, en mm, del contorno que se le dice.

    `parejas` va de la posición en `dientes` al número en el escaneo. Sin contar el cuello.
    """
    foto = _foto(dientes, tapan, tam)
    borde = _bordes(arcada, _mira(arcada, camara, CELDA_FINA_MM), camara, foto,
                    {i: p for i, p in parejas.items() if i in foto.dientes}, 200)
    if borde is None:
        return {}
    r = np.abs(borde.tira(camara, foto, CELDA_FINA_MM)[0])
    return {i: _media(r[m], borde.cuello[m]) for i, m in borde.trozos}


# ── Las dos arcadas ─────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Boca:
    """Las arcadas que hay de un escaneo, en las mismas coordenadas."""

    arriba: Arcada | None
    abajo: Arcada | None
    juntas: Arcada | None
    """Las dos en mordida; `None` si falta una."""


@dataclass(frozen=True)
class Postura:
    """Las mejores cámaras de una foto: con cada arcada por su lado y con las dos a la vez."""

    arriba: list[Encaje]
    abajo: list[Encaje]
    juntas: list[Encaje]


Malla = tuple[np.ndarray, np.ndarray, np.ndarray]
"""Vértices, caras y el número del diente de cada vértice, con 0 en la encía."""


def prepara_boca(arriba: Malla | None, abajo: Malla | None,
                 sin_cuello: Collection[int] = ()) -> Boca:
    """Lo que hace falta del escaneo para situar fotos. Se hace una vez por paciente.

    `sin_cuello` son los dientes en los que no se sabe por dónde va el borde con la encía.
    """
    coronas = [v[np.asarray(q) > 0] for v, _, q in (x for x in (arriba, abajo) if x is not None)]
    centro = np.concatenate(coronas).mean(0)
    una, otra = (None if x is None else prepara_arcada(*x, centro, sin_cuello=sin_cuello)
                 for x in (arriba, abajo))
    return Boca(una, otra, junta(una, otra) if una is not None and otra is not None else None)


def situa(boca: Boca, dientes: Sequence[DienteFoto], tam: tuple[int, int]) -> Postura:
    """Busca desde dónde se hizo la foto. Las posiciones de `caidas` son las de `dientes`."""
    de_arriba = [i for i, d in enumerate(dientes) if d.fdi < 30]
    de_abajo = [i for i, d in enumerate(dientes) if d.fdi > 30]
    salida: list[list[Encaje]] = []
    for arcada, suyos, otros in ((boca.arriba, de_arriba, de_abajo),
                                 (boca.abajo, de_abajo, de_arriba)):
        encajes = [] if arcada is None else busca(
            arcada, [dientes[i] for i in suyos], tam, [dientes[i] for i in otros])
        salida.append([replace(e, caidas={suyos[i]: c for i, c in e.caidas.items()})
                       for e in encajes])
    juntas: list[Encaje] = []
    if boca.juntas is not None and min(len(de_arriba), len(de_abajo)) >= MINIMO_DIENTES:
        foto = _foto(dientes, (), tam)
        bastas = []
        for e in salida[0] + salida[1]:
            try:
                bastas.append(_juzga(boca.juntas, foto, e.camara, CELDA_GRUESA_MM, a_bulto=True))
            except _Absurda:
                continue
        camaras = _distintas(sorted(bastas, key=lambda e: e.error), 1.0)
        juntas = afina(boca.juntas, dientes, tam, (), camaras[:2])
    return Postura(salida[0], salida[1], juntas)
