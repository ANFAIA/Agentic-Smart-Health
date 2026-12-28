"""Bolas pegadas a un modelo dental: la verdad con la que medir el registro CBCT↔escáner.

**Por qué existe.** El pipeline declara cuánto se mueve su pose, pero no cuánto se equivoca: no
hay nada independiente con que compararla. Aquí sí. Un modelo con bolas se escanea con los dos
aparatos, el centro de cada bola sale solo en cada uno, y los centros dan la transformación del
escáner al CBCT sin usar los dientes. Diseño y límites:
`docs/research/registro-modelo-con-bolas.md`. Cómo se escanea:
`docs/spec/uos-protocolo-modelo-con-bolas.md`.

**Cómo se encuentra una bola.** Sabiendo el radio, cada trozo de superficie dice dónde estaría el
centro: un radio hacia dentro por su normal. Los votos de una bola caen en el mismo sitio y los
de un diente no. En la malla la normal es la del vértice; en el volumen, el gradiente. Después se
ajusta una esfera a sus puntos.

**En el volumen el borde no sale de un umbral.** En cada dirección es el punto a media altura
entre el gris de dentro y el de fuera, así que un gris mal calibrado no lo mueve. El radio se
ajusta libre y se compara con el real.

**Las bolas se tapan antes de registrar.** Si el registro las ve se apoya en ellas, y su error
sale menor que en una boca, donde no las hay.
"""

from __future__ import annotations

from itertools import combinations, permutations
from typing import Any, NamedTuple

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

from fusion_agents.anatomico import angulo_rotacion_grados, normales_vertice
from fusion_agents.registration import apply, kabsch

# Límites de la referencia, fijados antes de tener ningún escaneo (§4 de la nota).
MINIMO_BOLAS = 6
"""Bolas que tienen que casar entre los dos aparatos."""
TOLERANCIA_RADIO_MM = 0.2
"""Lo que el radio ajustado puede apartarse del real."""
PREDICCION_MAXIMA_MM = 0.5
"""Lo que puede fallar una bola predicha con las demás: un tercio del criterio A1."""
ESCALA_MAXIMA = 0.005
"""Diferencia de tamaño entre los dos aparatos: 0,25 mm en una arcada de 50."""

MARGEN_TAPADO_MM = 1.0
"""Lo que se tapa alrededor de cada bola: el pegamento y el desenfoque del CBCT."""
COBERTURA_MINIMA = 0.5
"""Fracción de la esfera que hay que ver. Con menos, alguna corona pasa por una bola."""
TOLERANCIA_ESFERA_MM = 0.1
"""Un punto es de la bola si está a menos de esto de la esfera."""
TOLERANCIA_PAREJA_MM = 1.0
"""Dos bolas son la misma si al superponer las constelaciones quedan a menos de esto."""
CELDA_VOTO_MM = 0.4
"""Lado de la rejilla donde se cuentan los votos, y del vóxel con el que vota el volumen."""
VOTANTES = 1_000_000
"""Vóxeles que votan como mucho: los de más gradiente, que son los bordes."""
DIRECCIONES = 600
"""Radios en los que se busca el borde de una bola del CBCT."""


class Bola(NamedTuple):
    centro: np.ndarray
    radio: float
    """El ajustado, no el real."""
    rms: float
    cobertura: float
    """Fracción de la esfera que se ve."""


# --------------------------------------------------------------------------- #
# Encontrarlas
# --------------------------------------------------------------------------- #
def _mas_votados(votos: np.ndarray, pesos: np.ndarray, cuantos: int) -> np.ndarray:
    """Los `cuantos` sitios donde se juntan más votos."""
    esquina = votos.min(axis=0)
    i = np.floor((votos - esquina) / CELDA_VOTO_MM).astype(np.int64)
    forma = tuple(i.max(axis=0) + 1)
    rejilla = np.bincount(np.ravel_multi_index(tuple(i.T), forma), weights=pesos,
                          minlength=int(np.prod(forma))).reshape(forma)
    rejilla = uniform_filter(rejilla, 3, mode="constant")
    salida = []
    for _ in range(cuantos):
        k = np.unravel_index(int(rejilla.argmax()), forma)
        salida.append(esquina + (np.array(k) + 0.5) * CELDA_VOTO_MM)
        rejilla[tuple(slice(max(0, int(a) - 4), int(a) + 5) for a in k)] = 0
    return np.array(salida)


def _ajusta_esfera(
    puntos: np.ndarray, area: np.ndarray, centro: np.ndarray, radio: float
) -> Bola | None:
    """Esfera de radio libre por mínimos cuadrados, exigiendo cada vez más a sus puntos.

    `area` es la superficie que representa cada punto. `None` si casi no hay esfera.
    """
    esfera = 4 * np.pi * radio**2
    r = radio
    for tolerancia in (0.3 * radio, 0.1 * radio, TOLERANCIA_ESFERA_MM, TOLERANCIA_ESFERA_MM):
        suyos = np.abs(np.linalg.norm(puntos - centro, axis=1) - r) < tolerancia
        if area[suyos].sum() < 0.1 * esfera:
            return None
        p, peso = puntos[suyos], np.sqrt(area[suyos])
        for _ in range(8):
            v = p - centro
            d = np.linalg.norm(v, axis=1)
            jacobiano = np.c_[v / d[:, None], np.ones(len(p))]
            paso = np.linalg.lstsq(jacobiano * peso[:, None], (d - r) * peso, rcond=None)[0]
            centro, r = centro + paso[:3], r + float(paso[3])
    residuo = np.linalg.norm(puntos - centro, axis=1) - r
    suyos = np.abs(residuo) < TOLERANCIA_ESFERA_MM
    if not suyos.any():
        return None
    return Bola(centro, r, float(np.sqrt(np.mean(residuo[suyos] ** 2))),
                min(1.0, float(area[suyos].sum() / esfera)))


def _mejores(candidatas: list[Bola | None], radio: float, cuantas: int) -> list[Bola]:
    """Las `cuantas` que más se ven, sin repetir.

    Del radio solo se descarta el disparate: que no sea el de verdad lo dice `referencia`.
    """
    salida: list[Bola] = []
    for b in sorted((b for b in candidatas if b is not None), key=lambda b: -b.cobertura):
        if (b.cobertura >= COBERTURA_MINIMA and abs(b.radio - radio) <= radio / 4
                and all(np.linalg.norm(b.centro - o.centro) > radio for o in salida)):
            salida.append(b)
    return salida[:cuantas]


def bolas_en_malla(V: np.ndarray, F: np.ndarray, radio: float, cuantas: int) -> list[Bola]:
    """Las bolas de un escaneo, en las coordenadas del STL.

    Hacia dónde miran las normales depende de quién escribió el fichero: se prueban los dos
    sentidos y se queda el que más esfera encuentra.
    """
    V, F = np.asarray(V, dtype=np.float64), np.asarray(F, dtype=np.int64)
    normales = normales_vertice(V, F)
    cara = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) / 2
    area = np.bincount(F.ravel(), weights=np.repeat(cara / 3, 3), minlength=len(V))
    arbol = cKDTree(V)
    intentos = []
    for signo in (-1.0, 1.0):
        candidatas = []
        for c in _mas_votados(V + signo * radio * normales, area, 3 * cuantas + 10):
            cerca = np.asarray(arbol.query_ball_point(c, 1.5 * radio), dtype=np.int64)
            candidatas.append(_ajusta_esfera(V[cerca], area[cerca], c, radio))
        intentos.append(_mejores(candidatas, radio, cuantas))
    return max(intentos, key=lambda bolas: sum(b.cobertura for b in bolas))


def _borde(volumen: np.ndarray, h: np.ndarray, centro: np.ndarray, radio: float) -> np.ndarray:
    """El borde de la bola en cada dirección en que lo hay, a media altura entre dentro y fuera.

    `centro` va en mm desde el primer vóxel. Hacia donde la bola toca el modelo no hay borde: esas
    direcciones tienen menos de la mitad del contraste de las demás y se descartan.
    """
    i = np.arange(DIRECCIONES) + 0.5  # repartidas por igual: espiral de Fibonacci
    polar, giro = np.arccos(1 - 2 * i / DIRECCIONES), np.pi * (1 + 5**0.5) * i
    u = np.c_[np.sin(polar) * np.cos(giro), np.sin(polar) * np.sin(giro), np.cos(polar)]
    t = np.arange(0.5 * radio, 1.6 * radio, 0.1)
    p = (centro + t[None, :, None] * u[:, None]) / h
    gris = map_coordinates(volumen, [p[..., 2], p[..., 1], p[..., 0]], order=1, mode="nearest",
                           output=np.float64)
    dentro = gris[:, t <= 0.8 * radio].mean(axis=1)
    fuera = gris[:, t >= 1.25 * radio].mean(axis=1)
    medio, contraste = (dentro + fuera) / 2, dentro - fuera
    cruza = (gris[:, :-1] >= medio[:, None]) & (gris[:, 1:] < medio[:, None])
    vale = np.flatnonzero(cruza.any(axis=1) & (contraste > 0)
                          & (contraste > 0.5 * np.percentile(contraste, 90)))
    k = cruza[vale].argmax(axis=1)
    antes, despues = gris[vale, k], gris[vale, k + 1]
    corte = t[k] + 0.1 * (antes - medio[vale]) / (antes - despues)
    return centro + corte[:, None] * u[vale]


def bolas_en_volumen(
    volumen: np.ndarray, espaciado: tuple[float, float, float],
    origen: tuple[float, float, float], radio: float, cuantas: int,
) -> list[Bola]:
    """Las bolas de un CBCT, en mm del DICOM.

    `volumen` va en (z, y, x); `espaciado` y `origen` (el centro del primer vóxel), en (x, y, z).
    """
    h = np.asarray(espaciado, dtype=np.float64)
    # Para votar sobra con un vóxel de 0,4 mm y sin ruido; el borde se afina sobre el entero.
    f = np.maximum(1, np.round(CELDA_VOTO_MM / h)).astype(int)
    n = np.array(volumen.shape) // f[::-1]
    chico = volumen[: n[0] * f[2], : n[1] * f[1], : n[2] * f[0]].reshape(
        n[0], f[2], n[1], f[1], n[2], f[0]).mean(axis=(1, 3, 5))
    gz, gy, gx = np.gradient(gaussian_filter(chico, 1.0), *(h * f)[::-1])
    fuerza = np.sqrt(gx**2 + gy**2 + gz**2)
    k = min(VOTANTES, fuerza.size // 10)
    vota = (fuerza > 0) & (fuerza >= np.partition(fuerza, -k, axis=None)[-k])
    hacia_dentro = np.c_[gx[vota], gy[vota], gz[vota]] / fuerza[vota][:, None]
    voxel = np.argwhere(vota)[:, ::-1] * f + (f - 1) / 2
    votos = voxel * h + radio * hacia_dentro

    trozo = np.full(DIRECCIONES, 4 * np.pi * radio**2 / DIRECCIONES)
    candidatas: list[Bola | None] = []
    for c in _mas_votados(votos, np.ones(len(votos)), 3 * cuantas + 10):
        bola: Bola | None = Bola(c, radio, 0.0, 0.0)
        for _ in range(4):  # el borde se vuelve a buscar desde cada centro nuevo
            if bola is not None:
                p = _borde(volumen, h, bola.centro, radio)
                bola = _ajusta_esfera(p, trozo[: len(p)], bola.centro, radio)
        candidatas.append(bola)
    desde = np.asarray(origen, dtype=np.float64)
    return [b._replace(centro=b.centro + desde) for b in _mejores(candidatas, radio, cuantas)]


# --------------------------------------------------------------------------- #
# La referencia
# --------------------------------------------------------------------------- #
def empareja(A: np.ndarray, B: np.ndarray) -> tuple[list[tuple[int, int]], int]:
    """`(parejas, alternativa)`: qué punto de `A` es cuál de `B`, sin orden ni etiquetas.

    Cada trío de `A` se prueba sobre los tríos de `B` con los mismos lados, y gana la pose que más
    puntos casa. `alternativa` es cuántos casa la mejor pose con otro reparto: si son casi tantos,
    la colocación es simétrica y no se sabe cuál es la buena.
    """
    if min(len(A), len(B)) < 3:
        return [], 0
    trios_a = np.array(list(combinations(range(len(A)), 3)))
    trios_b = np.array(list(permutations(range(len(B)), 3)))
    lados_a, lados_b = (np.linalg.norm(P[t] - P[t[:, [1, 2, 0]]], axis=2)
                        for P, t in ((A, trios_a), (B, trios_b)))
    hipotesis = set()
    for trio, lados in zip(trios_a, lados_a, strict=True):
        for otro in trios_b[(np.abs(lados_b - lados) < TOLERANCIA_PAREJA_MM).all(axis=1)]:
            movidos = apply(*kabsch(A[trio], B[otro]), A)
            d = np.linalg.norm(movidos[:, None] - B[None], axis=2)
            hipotesis.add(frozenset((int(i), int(j))
                                    for i, j in np.argwhere(d < TOLERANCIA_PAREJA_MM)))
    mejor: frozenset[tuple[int, int]] = max(hipotesis, key=len, default=frozenset())
    otras = [len(h) for h in hipotesis if any((i == a) != (j == b) for i, j in h for a, b in mejor)]
    return sorted(mejor), max(otras, default=0)


def referencia(malla: list[Bola], cbct: list[Bola], radio: float, cuantas: int) -> dict[str, Any]:
    """La transformación del escáner al CBCT según las bolas, y si vale como verdad.

    Con `reasons` vacío, vale. Si no, no se debe medir nada contra ella. `uncertainty_mm` es lo
    peor que falla al predecir una bola con las demás: un error menor no se distingue de cero.
    """
    A = np.array([b.centro for b in malla]).reshape(-1, 3)
    B = np.array([b.centro for b in cbct]).reshape(-1, 3)
    parejas, alternativa = empareja(A, B)
    en_espejo = len(empareja(A * [-1.0, 1.0, 1.0], B)[0])
    n = len(parejas)
    motivos: list[str] = []
    salida: dict[str, Any] = {"reasons": motivos, "pairs": parejas, "n_mirrored": en_espejo,
                              "n_alternative": alternativa}
    if en_espejo > n and en_espejo >= MINIMO_BOLAS:
        motivos.append(f"uno de los dos ficheros está en espejo: {en_espejo} bolas casan al "
                       f"reflejarlo y {n} sin reflejarlo")
    elif n < MINIMO_BOLAS:
        motivos.append(f"solo casan {n} bolas ({len(malla)} en el escaneo, {len(cbct)} en el "
                       f"CBCT) y hacen falta {MINIMO_BOLAS}")
    elif max(en_espejo, alternativa) >= n - 1:
        motivos.append("la colocación de las bolas es simétrica o plana: casan igual de otra "
                       "manera y no se sabe cuál es la buena")
    if motivos:
        return salida

    a, b = A[[i for i, _ in parejas]], B[[j for _, j in parejas]]
    R, t = kabsch(a, b)
    residuo = np.linalg.norm(apply(R, t, a) - b, axis=1)
    prediccion = []
    for k in range(n):
        resto = np.arange(n) != k
        prediccion.append(float(np.linalg.norm(apply(*kabsch(a[resto], b[resto]), a[k]) - b[k])))
    peor = int(np.argmax(prediccion))
    da, db = pdist(a), pdist(b)
    escala = float((da * db).sum() / (da**2).sum())
    radios = {"scan": float(np.median([x.radio for x in malla])),
              "cbct": float(np.median([x.radio for x in cbct]))}
    salida.update(
        rotation=R, translation=t, residual_rms_mm=float(np.sqrt(np.mean(residuo**2))),
        leave_one_out_mm=prediccion, uncertainty_mm=prediccion[peor], scale=escala,
        max_distance_difference_mm=float(np.abs(da - db).max()), fitted_radius_mm=radios,
    )
    for donde, r in (("el escaneo", radios["scan"]), ("el CBCT", radios["cbct"])):
        if abs(r - radio) > TOLERANCIA_RADIO_MM:
            motivos.append(f"el radio de las bolas sale {r:.2f} mm en {donde} y es {radio:.2f}")
    if prediccion[peor] > PREDICCION_MAXIMA_MM:
        sitio = ", ".join(f"{x:.0f}" for x in a[peor])
        motivos.append(f"la bola del escaneo en ({sitio}) mm se aparta {prediccion[peor]:.2f} mm "
                       "de donde la ponen las demás: se movió o se ve mal")
    if abs(escala - 1) > ESCALA_MAXIMA:
        motivos.append(f"los dos aparatos no miden lo mismo: factor de escala {escala:.4f}")
    sin_ver = cuantas - (len(malla) + len(cbct) - n)
    if sin_ver > 0:
        motivos.append(f"{sin_ver} de las {cuantas} bolas no se ven en ninguno de los dos "
                       "aparatos: quedarían sin tapar")
    return salida


# --------------------------------------------------------------------------- #
# Taparlas y medir
# --------------------------------------------------------------------------- #
def centros_a_tapar(
    malla: list[Bola], cbct: list[Bola], pose: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Los centros de todas las bolas en el escaneo y en el CBCT.

    La que un aparato no llegó a ver bien también se tapa ahí, donde la pone la referencia.
    """
    (R, t), (A, B) = pose, (np.array([b.centro for b in bolas]) for bolas in (malla, cbct))
    return np.vstack([A, (B - t) @ R]), np.vstack([B, apply(R, t, A)])


def tapa_malla(
    V: np.ndarray, F: np.ndarray, centros: np.ndarray, radio: float
) -> tuple[np.ndarray, np.ndarray]:
    """`(V, F)` sin los vértices de las bolas ni las caras que los usaban."""
    queda = cKDTree(centros).query(V)[0] > radio + MARGEN_TAPADO_MM
    return V[queda], (np.cumsum(queda) - 1)[F[queda[F].all(axis=1)]]


def tapa_volumen(
    volumen: np.ndarray, espaciado: tuple[float, float, float],
    origen: tuple[float, float, float], centros: np.ndarray, radio: float,
) -> None:
    """Pone aire donde están las bolas. Cambia `volumen`, que está en memoria: no los DICOM."""
    h, tope = np.asarray(espaciado, dtype=np.float64), np.array(volumen.shape)[::-1]
    aire, fuera = volumen.min(), radio + MARGEN_TAPADO_MM
    for c in centros - np.asarray(origen, dtype=np.float64):
        d = np.clip(np.floor((c - fuera) / h), 0, tope).astype(int)
        a = np.clip(np.ceil((c + fuera) / h) + 1, 0, tope).astype(int)
        z, y, x = np.ogrid[d[2]:a[2], d[1]:a[1], d[0]:a[0]]
        lejos2 = (x * h[0] - c[0]) ** 2 + (y * h[1] - c[1]) ** 2 + (z * h[2] - c[2]) ** 2
        volumen[d[2]:a[2], d[1]:a[1], d[0]:a[0]][lejos2 <= fuera**2] = aire


def error_de_pose(
    V: np.ndarray, pose: tuple[np.ndarray, np.ndarray], verdad: tuple[np.ndarray, np.ndarray],
    hacia_raiz: np.ndarray,
) -> dict[str, float]:
    """Cuánto se aparta `pose` de `verdad` en los vértices `V` del escáner.

    `hacia_raiz` es la dirección de la raíz en el marco del CBCT. `vertical_mm` positivo: la pose
    deja las coronas demasiado hacia la raíz.
    """
    d = apply(*pose, V) - apply(*verdad, V)
    norma = np.linalg.norm(d, axis=1)
    return {"median_mm": float(np.median(norma)), "p95_mm": float(np.percentile(norma, 95)),
            "max_mm": float(norma.max()), "vertical_mm": float(np.median(d @ hacia_raiz)),
            "rotation_deg": angulo_rotacion_grados(pose[0] @ verdad[0].T)}
