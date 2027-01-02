"""Registrar el escáner poniendo la corona donde el gris del CBCT baja más al cruzarla.

**Por qué existe.** En un simulador que da la respuesta exacta
(`docs/research/registro-simulado.md`), los registros anteriores dejan las coronas a varios
milímetros de su sitio, y no solo por el arranque: puestos en la pose correcta, se van de ella. El
ICP clásico tira también de la encía y del paladar, que en el CBCT no tienen pareja, y el registro
por cortes, que ya no está, colocaba mal el plano oclusal, del que salía la banda que usaba.

**Cómo registra.** Con una sola medida: cuánto baja el gris al cruzar la superficie de la corona de
dentro afuera, de media en toda ella. Donde la corona está en su sitio, su superficie es el borde de
los dientes y el gris cae de golpe; en cualquier otro, no.

1 · **Prueba todas las poses.** Para cada giro alrededor de la orientación anatómica puntúa a la vez
todas las traslaciones, en el volumen emborronado. No arranca de ningún sitio y no hay semilla.

2 · **Afina las mejores**, mirando cada vez más de cerca. Esto sí es local: si ninguna anda cerca,
no llega. No hay ningún umbral: a uno fijo, el contorno cae dentro del diente, y más cuanto menos
denso es el esmalte.

3 · **Busca otro sitio** alrededor de la mejor, por si lo hay igual de bueno o mejor.

4 · **Gana la pose en que más baja.**

**Con una serie incompleta** es lo mismo. Entre dos cortes el volumen se interpola solo mientras se
mira de lejos; al final cuenta lo que cae en un corte y nada más. Emparejar cada vértice con su
borde, que es lo que hace un ICP, ahí no sirve: con pocos cortes la altura casi no se ve, y desde la
pose correcta el ajuste se iba hasta 4 mm hacia la raíz.

**Si el CBCT se acaba a media corona**, el paso 2 hace trampa: lo que baja el gris es la media de lo
que cae dentro, y sube empujando fuera lo que peor se ve. La pose se iba hasta 2 mm. Ahí, al final,
cada punto tira hacia su borde, se marque mucho o poco, y nadie gana nada porque otro salga.

**Lo que supone.** Que la cabeza está más o menos derecha en el equipo: hasta 30 grados de cabeceo y
unos 15 de ladeo o de giro. Y que hay etiquetas FDI del escáner: dicen qué es corona y hacia dónde
mira el paciente. Que incluyan algo de encía no importa, porque ahí no hay borde.

**Si las dos pruebas no miden lo mismo, lo dice y no lo arregla.** Con la pose ya puesta mira qué
tamaño del escaneo encajaría mejor. Cuál de las dos está mal no se puede saber desde aquí.

**Lo que declara no es el error de este paciente.** Es una estimación: lo que se movería cada
diente si se le dejara buscar su sitio solo, más `SISTEMATICO_MM`, que es lo que en el simulador se
mueve la boca entera sin que ningún cálculo sobre la imagen lo pueda ver. Cuando todo va bien es
casi solo esa constante, y cuando algo va mal se queda corta.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.optimize import minimize

from fusion_agents.marco import EJES_LPS, pose_inicial
from fusion_agents.registration import (
    DEFAULT_OVERLAP_MM,
    Registrar,
    RegistrationResult,
    matrix_to_quaternion,
    rotacion_de_vector,
)

# --- la búsqueda ------------------------------------------------------------ #
CELDA_MM, EMBORRONADO_MM = 1.5, 1.2
# Giros desde la orientación anatómica, en grados. El ajuste alcanza algo más allá del último.
CABECEOS = np.arange(-30.0, 31.0, 7.5)
LADEOS = GIROS = (-10.0, 0.0, 10.0)
CANDIDATAS = 8
VERTICES_BUSQUEDA = 3000

# --- el ajuste -------------------------------------------------------------- #
# Cuántos mm a cada lado de la superficie se compara el gris, y si entre dos cortes se interpola.
SALTOS = ((1.2, True), (0.6, True), (0.3, False))
# El campo solo guarda lo que pasa de 300: lo que falta se toma a medio camino de cero.
FUERA = 150.0
# Entre dos cortes separados más de `HUECO_MM` solo vale lo que está pegado a uno de ellos.
HUECO_MM, PEGADO_MM = 1.25, 0.16
INCLINADA = 0.35  # por debajo, la superficie va casi a lo largo del corte y no deja contorno en él
MINIMO_VERTICES, MINIMO_VERTICES_DIENTE = 200, 30
BRAZO_MM = 25.0  # media arcada: a esa distancia, girar 1/25 de radián mueve 1 mm
TOL_MM = 0.01

# --- el residuo ------------------------------------------------------------- #
PASO_MM = 0.15
MEDIA_PENDIENTE = 2  # pasos a cada lado: la pendiente se mide sobre 0,6 mm
# En gris por mm. Un borde de esmalte da unos 1500, y uno de dentina, 1000.
PENDIENTE_MINIMA = 400.0

# --- si el CBCT se acaba a media corona ------------------------------------- #
# Si queda fuera más parte de las coronas que `CORTADA`, el último ajuste lo hace `pega_al_borde`:
# con menos no se nota, y con la boca abierta las puntas de las cúspides también se salen. Si es más
# que `SIN_CORONAS`, con lo que queda no se sabe a qué altura van, y el registro se veta.
CORTADA, SIN_CORONAS = 0.1, 0.6
# Cada punto busca su borde a `BUSCA_MM` como mucho, y a más de `LEJOS_MM` cuenta cada vez menos. A
# menos de `FINAL_MM` del final no se mira: ahí el borde puede ser el del volumen.
BUSCA_MM, LEJOS_MM, FINAL_MM = 1.0, 0.15, 0.5
VUELTAS, QUIETO_MM = 60, 0.05

# --- la escala -------------------------------------------------------------- #
# A partir de aquí se avisa de que las dos pruebas no miden lo mismo. En los treinta pacientes del
# simulador sí miden lo mismo, y de sus 120 medidas la que más se aparta es un 0,8 %.
ESCALA_MAXIMA = 0.01
VERTICES_ESCALA = 12000

# --- lo que se declara ------------------------------------------------------ #
# Lo que el paciente se mueve durante la toma y el desenfoque de las cúspides desplazan la boca
# entera, en los seis pacientes de diseño del simulador (`docs/research/registro-simulado.md`).
SISTEMATICO_MM = 0.25
# Hasta dónde se deja ir a un diente suelto, y a partir de cuánto se nombra: menos de 1 mm lo mueve
# también la deformación de un escaneo de arcada completa.
DIENTE_ALCANCE_MM, DIENTE_SUELTO_MM = 2.0, 1.0
# Si ni en su mejor sitio el gris baja esto, ahí no hay diente. Los de verdad pasan de 400.
DIENTE_SIN_BORDE = 250.0
# Dos poses a más de `OTRA_POSE_MM` que encajan casi igual: los datos no deciden cuál es.
OTRA_POSE_MM, EMPATE = 2.0, 0.9
# Si el paciente se movió a media toma, cada diente sale dos veces, y el escaneo también encaja al
# lado, a entre `LADO_MM`. En un CBCT bueno ahí encaja un tercio de lo que en su sitio. A partir de
# `SE_MOVIO` se avisa, y a partir de `DOS_BOCAS`, con dos copias casi iguales, se veta. Si faltan
# cortes solo se veta, porque al subir o bajar el escaneo encaja casi igual aunque nadie se mueva.
LADO_MM, SE_MOVIO, DOS_BOCAS = (1.5, 3.9), 0.42, 0.75
# Si no encaja al menos uno de cada tres dientes, puede que el escaneo no sea de esa boca. En los
# pacientes de diseño pasa siempre con el escaneo de otra persona, y nunca con el suyo. Con
# ortodoncia entre las dos pruebas también pasa, y ahí la pose puede estar bien.
NO_ENCAJAN = 1 / 3
# Si dentro del CBCT cae menos parte de las coronas que esta, encajan en cualquier sitio: en uno
# cortado solo se veía la punta de cinco dientes, y bastaba.
DENTRO_MINIMO = 0.2

# --- si se han movido dientes entre las dos pruebas --------------------------- #
# Un diente está en su sitio si él solo no se iría a más de `EN_SU_SITIO_MM`. Con `LA_MITAD` o más
# en su sitio el registro se apoya en ellos, y los demás se han movido respecto a ellos: cuáles se
# han movido en el hueso no se puede saber. Con el escaneo de otra persona nunca llegan: en 223
# parejas del conjunto público encajan como mucho 6 de 14.
EN_SU_SITIO_MM, LA_MITAD = 0.5, 0.5
# Los que están en su sitio no encajan en otro. Si encajan, se movió el paciente, o no se sabe.
TAMPOCO_EN_OTRO = 0.6
VUELTAS_APOYO = 5


def _paso(q: np.ndarray) -> float:
    """Cuántos mm hay de una fila de vóxeles a la siguiente, aunque falten algunas.

    Tiene que salir exacto. Redondeado a la centésima, un vóxel de 0,249 mm pasaba por 0,25, y la
    imagen quedaba corrida hasta medio vóxel, o con planos vacíos por medio.
    """
    q = np.unique(q)
    largo, saltos = q[-1] - q[0], np.diff(q)
    uno = np.median(saltos[saltos > 0.01])  # menos no es otra fila: son decimales de la misma
    return float(np.round(largo / np.round(largo / uno), 6))


@dataclass(frozen=True)
class Rejilla:
    """El campo del CBCT como volumen: regular en el plano y con los cortes donde estén."""

    gris: np.ndarray  # (cortes, filas, columnas)
    z: np.ndarray
    origen: np.ndarray  # (y, x)
    paso: np.ndarray  # (y, x)

    @classmethod
    def del_campo(cls, campo: Mapping[str, np.ndarray], hu: np.ndarray) -> Rejilla:
        p = np.asarray(campo["centers"], dtype=np.float64) + campo.get("origin", 0.0)
        z, k = np.unique(np.round(p[:, 2], 3), return_inverse=True)
        yx = p[:, 1::-1]
        paso, origen = np.array([_paso(q) for q in yx.T]), yx.min(axis=0)
        i, j = np.round((yx - origen) / paso).astype(int).T
        gris = np.full((len(z), i.max() + 1, j.max() + 1), FUERA, dtype=np.float32)
        gris[k, i, j] = hu
        return cls(gris, z, origen, paso)

    def en(self, q: np.ndarray, rellena: bool = False) -> np.ndarray:
        """El gris en los puntos `q` (…, 3), en mm. Donde faltan cortes, NaN; o con `rellena`, lo
        que sale de interpolar entre los dos que haya."""
        z = q[..., 2]
        indices = [np.interp(z, self.z, np.arange(len(self.z))),
                   (q[..., 1] - self.origen[0]) / self.paso[0],
                   (q[..., 0] - self.origen[1]) / self.paso[1]]
        gris = map_coordinates(self.gris, indices, order=1, cval=FUERA)
        if rellena:
            return np.where((z >= self.z[0]) & (z <= self.z[-1]), gris, FUERA)
        k = np.clip(np.searchsorted(self.z, z), 1, len(self.z) - 1)
        a, b = self.z[k - 1], self.z[k]
        pegado = np.minimum(np.abs(z - a), np.abs(z - b)) <= PEGADO_MM
        return np.where(pegado | ((b - a <= HUECO_MM) & (z >= a) & (z <= b)), gris, np.nan)

    def contiene(self, q: np.ndarray) -> np.ndarray:
        """Qué puntos caen dentro del volumen, aunque sea donde falta un corte."""
        return self.abarca(q) & self.entre_cortes(q)

    def entre_cortes(self, q: np.ndarray, margen: float = 0.0) -> np.ndarray:
        """Qué puntos quedan entre el primer corte y el último, a más de `margen` mm de ellos."""
        return (q[..., 2] >= self.z[0] + margen) & (q[..., 2] <= self.z[-1] - margen)

    def corta(self, corona: np.ndarray) -> float:
        """Qué parte de la corona queda más allá del último corte, o del primero."""
        return float(1 - self.entre_cortes(corona).mean())

    def abarca(self, q: np.ndarray) -> np.ndarray:
        """Qué puntos caen, en planta, dentro de lo que el CBCT tiene."""
        yx = (q[..., 1::-1] - self.origen) / self.paso
        return ((yx >= 0) & (yx <= np.array(self.gris.shape[1:]) - 1)).all(-1)

    def gradiente(self) -> tuple[np.ndarray, np.ndarray]:
        """`(gradiente (3, z, y, x), dónde está la primera celda)`, emborronado y en celdas de
        `CELDA_MM`. Aquí sí se rellenan los huecos entre cortes: solo sirve para empezar."""
        lados = (self.z[-1] - self.z[0], *(np.array(self.gris.shape[1:]) * self.paso))
        z, y, x = (np.arange(0.0, lado, CELDA_MM) for lado in lados)
        suave = gaussian_filter(self.gris, (0.0, *(EMBORRONADO_MM / self.paso)), mode="nearest")
        indices = (np.interp(z + self.z[0], self.z, np.arange(len(self.z))),
                   y / self.paso[0], x / self.paso[1])
        v = map_coordinates(suave, np.meshgrid(*indices, indexing="ij"), order=1, cval=FUERA)
        v = gaussian_filter1d(v, EMBORRONADO_MM / CELDA_MM, axis=0, mode="nearest")
        return np.stack(np.gradient(v, CELDA_MM)), np.array([self.z[0], *self.origen])


def busca(
    rejilla: Rejilla, P: np.ndarray, N: np.ndarray, rot0: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Las `CANDIDATAS` mejores poses `(R, t)`, probando todos los giros y todos los sitios.

    Para un giro dado, la puntuación de todas las traslaciones a la vez es la correlación de las
    normales de la corona con el gradiente del CBCT, y se calcula con FFT.
    """
    grad, primera = rejilla.gradiente()
    centro = P.mean(axis=0)
    largo = int(2 * np.linalg.norm(P - centro, axis=1).max() / CELDA_MM) + 2
    forma = [fft.next_fast_len(n + largo, real=True) for n in grad.shape[1:]]
    espectro = fft.rfftn(-grad, forma, axes=(1, 2, 3))
    derecha, anterior, superior = EJES_LPS
    poses = []
    for grados in product(CABECEOS, LADEOS, GIROS):
        cabeceo, ladeo, giro = np.radians(grados)
        rot = (rotacion_de_vector(derecha * cabeceo) @ rotacion_de_vector(anterior * ladeo)
               @ rotacion_de_vector(superior * giro) @ rot0)
        p, n = ((P - centro) @ rot.T)[:, ::-1], (N @ rot.T)[:, ::-1]  # en (z, y, x)
        esquina = p.min(axis=0)
        celda = np.ravel_multi_index(np.round((p - esquina) / CELDA_MM).astype(int).T, forma)
        corona = np.stack([np.bincount(celda, q, np.prod(forma)).reshape(forma) for q in n.T])
        puntos = fft.irfftn((espectro * np.conj(fft.rfftn(corona, axes=(1, 2, 3)))).sum(0), forma)
        mejor = np.array(np.unravel_index(int(np.argmax(puntos)), forma))
        mejor = np.where(mejor >= grad.shape[1:], mejor - forma, mejor)  # la FFT da la vuelta
        t = (primera + mejor * CELDA_MM - esquina)[::-1] - rot @ centro
        poses.append((float(puntos.max()), rot, t))
    poses.sort(key=lambda q: -q[0])
    return [(rot, t) for _, rot, t in poses[:CANDIDATAS]]


def caida(
    rejilla: Rejilla, p: np.ndarray, n: np.ndarray, salto: float, rellena: bool = False
) -> tuple[float, float]:
    """`(cuánto baja el gris por mm al cruzar la superficie, qué parte de ella se ha medido)`."""

    def cruza(p: np.ndarray, n: np.ndarray) -> np.ndarray:
        dentro, fuera = (rejilla.en(p + lado * salto * n, rellena) for lado in (-1, 1))
        return (dentro - fuera) / (2 * salto)

    baja = cruza(p, n)
    # En un corte suelto la normal se sale de él: ahí se cruza el contorno dentro del corte.
    falta = np.flatnonzero(np.isnan(baja))
    en_corte = n[falta] * (1.0, 1.0, 0.0)
    largo = np.linalg.norm(en_corte, axis=1)
    vale = largo > INCLINADA
    baja[falta[vale]] = cruza(p[falta[vale]], en_corte[vale] / largo[vale, None])
    medido = np.isfinite(baja)
    return float(baja[medido].mean()) if medido.any() else 0.0, float(medido.mean())


@dataclass(frozen=True)
class Pose:
    rot: np.ndarray
    tras: np.ndarray
    caida: float
    evaluaciones: int
    convergida: bool

    def lleva(self, P: np.ndarray) -> np.ndarray:
        return P @ self.rot.T + self.tras


def _mueve(
    x: np.ndarray, centro: np.ndarray, rot: np.ndarray, tras: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """La pose tras girar `x[:3]` alrededor de `centro` y desplazar `x[3:]`, todo en mm."""
    giro = rotacion_de_vector(x[:3] / BRAZO_MM)
    return giro @ rot, giro @ (tras - centro) + centro + x[3:]


def afina(
    rejilla: Rejilla, P: np.ndarray, N: np.ndarray, rot: np.ndarray, tras: np.ndarray,
    saltos: tuple[tuple[float, bool], ...] = SALTOS,
) -> Pose:
    """Mueve y gira la corona hasta que el gris baja lo más posible al cruzarla."""

    def sube(x: np.ndarray, *args: Any) -> float:
        salto, rellena, *pose = args
        r, t = _mueve(x, *pose)
        baja, medido = caida(rejilla, P @ r.T + t, N @ r.T, salto, rellena)
        return -baja if medido * len(P) >= MINIMO_VERTICES else 0.0

    veces, bien = 0, True
    for salto, rellena in saltos:
        pose = (P.mean(axis=0) @ rot.T + tras, rot, tras)
        r = minimize(sube, np.zeros(6), args=(salto, rellena, *pose), method="Powell",
                     options={"xtol": TOL_MM, "ftol": 1e-4, "direc": np.eye(6) * salto})
        rot, tras = _mueve(r.x, *pose)
        veces, bien = veces + r.nfev, bien and bool(r.success)
    return Pose(rot, tras, -float(r.fun), veces, bien)


def otro_sitio(rejilla: Rejilla, P: np.ndarray, N: np.ndarray, pose: Pose) -> Pose:
    """La mejor pose a más de `OTRA_POSE_MM` de `pose`, con su mismo giro y a 8 mm como mucho. Las
    candidatas de `busca` suelen ser ocho giros del mismo sitio, y entre ellas no hay ninguna."""
    p, n = pose.lleva(P)[::3], (N @ pose.rot.T)[::3]
    lejos = [np.array(d) for d in product(np.arange(-8.0, 9.0), repeat=3)
             if OTRA_POSE_MM < np.linalg.norm(d) <= 8]
    d = max(lejos, key=lambda d: caida(rejilla, p + d, n, SALTOS[1][0], True)[0])
    return afina(rejilla, P, N, pose.rot, pose.tras + d, SALTOS[1:])


def al_lado(rejilla: Rejilla, p: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """`(a cuántos mm, qué parte de lo que encaja aquí)` del mejor sitio de alrededor, a entre
    `LADO_MM` y con el mismo giro."""
    cada = slice(None, None, max(1, len(p) // (VERTICES_BUSQUEDA // 2)))

    def encaja(d: np.ndarray) -> float:
        return caida(rejilla, p[cada] + d, n[cada], SALTOS[-1][0])[0]

    def vale(d: np.ndarray) -> bool:
        return bool(LADO_MM[0] - 1e-6 < np.linalg.norm(d) < LADO_MM[1] + 1e-6)

    lejos = [d for q in product(np.arange(-3.6, 3.7, 0.6), repeat=3) if vale(d := np.array(q))]
    mejores = sorted(lejos, key=encaja)[-5:]
    cerca = [d for m in mejores for q in product((-0.3, 0.0, 0.3), repeat=3)
             if vale(d := m + np.array(q))]
    mejor = max(cerca, key=encaja)
    return float(np.linalg.norm(mejor)), encaja(mejor) / encaja(np.zeros(3))


def busca_borde(
    rejilla: Rejilla, p: np.ndarray, n: np.ndarray, alcance: float = DEFAULT_OVERLAP_MM
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(a cuántos mm está el borde, si lo hay, si se ha podido medir)` de cada punto.

    El borde es donde el gris baja más deprisa hacia fuera del diente, a `alcance` mm como mucho.
    """
    k, m = round(alcance / PASO_MM), MEDIA_PENDIENTE
    pasos = np.arange(-k - m, k + m + 1) * PASO_MM
    perfil = rejilla.en(p[:, None] + pasos[:, None] * n[:, None])
    baja = (perfil[:, :-2 * m] - perfil[:, 2 * m:]) / (2 * m * PASO_MM)
    medido = np.isfinite(baja[:, k])
    baja = np.nan_to_num(baja, nan=-1e6)
    filas = np.arange(len(p))
    i = np.argmax(baja, axis=1)
    # Entre dos pasos, el vértice de la parábola que pasa por el máximo y sus dos vecinos.
    j = np.clip(i, 1, baja.shape[1] - 2)
    a, b, c = (baja[filas, j + q] for q in (-1, 0, 1))
    curva = np.minimum(a - 2 * b + c, -1e-9)
    fino = np.where(i == j, np.clip(0.5 * (a - c) / curva, -0.5, 0.5), 0.0)
    return (i - k + fino) * PASO_MM, baja[filas, i] >= PENDIENTE_MINIMA, medido


def pega_al_borde(
    rejilla: Rejilla, p: np.ndarray, n: np.ndarray, alcance: float, gira: bool = True
) -> tuple[np.ndarray, np.ndarray, bool]:
    """`(giro, desplazamiento, si ha parado)` que llevan cada punto de `p` a su borde, a `alcance`
    mm como mucho. Sin `gira`, solo se desplaza, y únicamente hacia donde algún borde tira."""
    rot, tras, paso = np.eye(3), np.zeros(3), np.inf
    for _ in range(VUELTAS):
        q, m = p @ rot.T + tras, n @ rot.T
        r, hay, _ = busca_borde(rejilla, q, m, alcance)
        # En el tope no hay un borde: el gris todavía bajaba más allá.
        vale = hay & (np.abs(r) < 0.98 * alcance) & rejilla.entre_cortes(q, FINAL_MM)
        if vale.sum() < (MINIMO_VERTICES if gira else MINIMO_VERTICES_DIENTE):
            return rot, tras, False
        q, m, r = q[vale], m[vale], r[vale]
        centro = q.mean(axis=0)
        J = np.hstack([np.cross(q - centro, m) / BRAZO_MM, m]) if gira else m
        pesada = J / ((1 + (r / LEJOS_MM) ** 2) ** 2)[:, None]
        H = pesada.T @ J
        x = np.linalg.solve(H + np.eye(len(H)) * np.trace(H) * (1e-6 if gira else 0.02),
                            pesada.T @ r)
        giro = rotacion_de_vector(x[:3] / BRAZO_MM) if gira else np.eye(3)
        rot, tras = giro @ rot, giro @ (tras - centro) + centro + x[-3:]
        paso = float(np.linalg.norm(x))
        if paso < TOL_MM / 3:
            break
    return rot, tras, paso < QUIETO_MM


def suelta_cada_diente(
    rejilla: Rejilla, P: np.ndarray, N: np.ndarray, fdi: np.ndarray
) -> dict[int, float | None]:
    """Cuántos mm se movería cada diente si buscara su sitio él solo, sin girar. `inf` si no lo
    encuentra a menos de `DIENTE_ALCANCE_MM`, y `None` si cae donde no hay imagen que mirar. `P` y
    `N`, ya en el CBCT."""
    salto, _ = SALTOS[-1]
    cortado = rejilla.corta(P) > CORTADA

    def sube(d: np.ndarray, p: np.ndarray, n: np.ndarray) -> float:
        return -caida(rejilla, p + d, n, salto)[0]

    salida: dict[int, float | None] = {}
    for diente in np.unique(fdi):
        suyos = np.flatnonzero(fdi == diente)
        suyos = suyos[:: max(1, len(suyos) // (1600 if cortado else 400))]
        p, n = P[suyos], N[suyos]
        medidos = caida(rejilla, p, n, salto)[1] * rejilla.abarca(p).sum()
        if medidos < MINIMO_VERTICES_DIENTE:
            salida[int(diente)] = None
            continue
        if cortado:
            _, d, para = pega_al_borde(rejilla, p, n, DIENTE_ALCANCE_MM, gira=False)
            salida[int(diente)] = float(np.linalg.norm(d)) if para else np.inf
            continue
        r = minimize(sube, np.zeros(3), args=(p, n), method="Powell",
                     bounds=[(-DIENTE_ALCANCE_MM, DIENTE_ALCANCE_MM)] * 3,
                     options={"xtol": TOL_MM, "ftol": 1e-3})
        # Si acaba en el tope no ha encontrado su sitio: se iba hacia el borde de un vecino.
        lo_ve = -r.fun > DIENTE_SIN_BORDE and np.abs(r.x).max() < 0.95 * DIENTE_ALCANCE_MM
        salida[int(diente)] = float(np.linalg.norm(r.x)) if lo_ve else np.inf
    return salida


def _no_encajan(sueltos: Mapping[int, float | None]) -> tuple[int, int]:
    """Cuántos dientes no encajan donde están, y de cuántos se sabe."""
    con_cortes = [s for s in sueltos.values() if s is not None]
    return sum(s > DIENTE_SUELTO_MM for s in con_cortes), len(con_cortes)


@dataclass(frozen=True)
class Apoyo:
    """El registro cuando parte de los dientes se han movido: apoyado solo en los demás."""
    pose: Pose
    quietos: tuple[int, ...]
    sueltos: dict[int, float | None]


def apoya_en_los_quietos(
    rejilla: Rejilla, P: np.ndarray, N: np.ndarray, fdi: np.ndarray, pose: Pose,
    sueltos: dict[int, float | None],
) -> Apoyo | None:
    """La pose que dan los dientes que siguen en su sitio, o `None` si no basta con ellos o si no
    se ha movido ninguno.

    Distingue una ortodoncia de un paciente que se movió a media toma. En los dos casos el escaneo
    encaja en dos sitios, pero con la ortodoncia cada diente encaja solo en uno.
    """
    def en_su_sitio(sueltos: Mapping[int, float | None]) -> tuple[int, ...]:
        return tuple(d for d, s in sueltos.items() if s is not None and s <= EN_SU_SITIO_MM)

    quietos = en_su_sitio(sueltos)
    for _ in range(VUELTAS_APOYO):
        ninguno_se_ha_movido = all(s is None or s <= EN_SU_SITIO_MM for s in sueltos.values())
        if ninguno_se_ha_movido or len(quietos) < LA_MITAD * len(sueltos):
            return None
        suyos = np.isin(fdi, quietos)
        pose = afina(rejilla, P[suyos], N[suyos], pose.rot, pose.tras, SALTOS[-1:])
        sueltos = suelta_cada_diente(rejilla, pose.lleva(P), N @ pose.rot.T, fdi)
        antes, quietos = quietos, en_su_sitio(sueltos)
        if quietos == antes:
            break
    else:
        return None  # los de un grupo y los del otro se reparten la pose
    P, N = P[suyos], N[suyos]
    if al_lado(rejilla, pose.lleva(P), N @ pose.rot.T)[1] >= SE_MOVIO:
        return None
    pocos = slice(None, None, max(1, len(P) // VERTICES_BUSQUEDA))
    otro = otro_sitio(rejilla, P[pocos], N[pocos], pose)
    # Desde el otro sitio puede haber vuelto a este.
    lejos = float(np.linalg.norm(otro.lleva(P) - pose.lleva(P), axis=1).mean()) > OTRA_POSE_MM
    if lejos and otro.caida >= TAMPOCO_EN_OTRO * pose.caida:
        return None
    return Apoyo(pose, quietos, sueltos)


def _encaja_con_otro_tamano(
    rejilla: Rejilla, k: float, p: np.ndarray, n: np.ndarray, fdi: np.ndarray
) -> bool:
    """Si los dientes encajan al cambiar de tamaño el escaneo: `k`, `p` y `n`, de `mide_escala`."""
    if abs(k - 1) <= ESCALA_MAXIMA:
        return False
    no_encajan, de = _no_encajan(suelta_cada_diente(rejilla, p, n, fdi))
    return no_encajan < NO_ENCAJAN * de


def mide_escala(
    rejilla: Rejilla, p: np.ndarray, n: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """`(k, p, n)`: por cuánto hay que multiplicar el escaneo para que encaje lo mejor posible en el
    CBCT, y dónde quedaría entonces la corona. `p` y `n`, ya en el CBCT.

    Se ajustan a la vez el tamaño, el giro y el sitio. La pose del registro no se toca: si el
    registro cambiara de tamaño la boca, nadie sabría que una de las dos pruebas está mal.
    """
    centro, (salto, _) = p.mean(axis=0), SALTOS[-1]
    cada = slice(None, None, max(1, len(p) // VERTICES_ESCALA))

    def lleva(x: np.ndarray, p: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        giro = rotacion_de_vector(x[:3] / BRAZO_MM)
        return (1 + x[6] / BRAZO_MM) * (p - centro) @ giro.T + centro + x[3:6], n @ giro.T

    def sube(x: np.ndarray) -> float:
        baja, medido = caida(rejilla, *lleva(x, p[cada], n[cada]), salto)
        return -baja if medido * len(p[cada]) >= MINIMO_VERTICES else 0.0

    x = minimize(sube, np.zeros(7), method="Powell",
                 options={"xtol": TOL_MM / 2, "ftol": 1e-5, "direc": np.eye(7) * salto}).x
    p, n = lleva(x, p, n)
    return float(1 + x[6] / BRAZO_MM), p, n


def corona_del_escaner(
    V: np.ndarray, F: np.ndarray, etiquetas: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(vértices, normales hacia fuera, código FDI)` de la corona.

    El sentido de las normales de un STL lo pone quien lo escribe. Aquí se mira si se alejan del
    centro de cada diente, y si no, se les da la vuelta.
    """
    cara = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N: np.ndarray = np.stack(
        [np.bincount(F.ravel(), np.repeat(q, 3), len(V)) for q in cara.T], axis=1)
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    corona = etiquetas > 0
    P, N, fdi = V[corona], N[corona], etiquetas[corona]
    centros = {int(d): P[fdi == d].mean(axis=0) for d in np.unique(fdi)}
    hacia_fuera = P - np.stack([centros[int(d)] for d in fdi])
    return P, N if np.einsum("ij,ij->", hacia_fuera, N) > 0 else -N, fdi


def prepara_bordes(
    campo: Mapping[str, np.ndarray], hu: np.ndarray, V: np.ndarray, F: np.ndarray,
    etiquetas: np.ndarray, ejes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, Registrar, dict[str, Any]]:
    """`(origen, destino, registrador, informe)` para `GeometricFusionAgent`.

    `ejes` tiene por filas derecha, anterior y superior del paciente en el marco del escáner. El
    registro ya está hecho al volver: el registrador solo lo entrega. Lanza `ValueError` si no se
    puede, y quien llama decide qué hacer entonces.
    """
    P, N, fdi = corona_del_escaner(np.asarray(V, dtype=np.float64), np.asarray(F), etiquetas)
    rejilla = Rejilla.del_campo(campo, hu)
    pocos = slice(None, None, max(1, len(P) // VERTICES_BUSQUEDA))
    poses = [afina(rejilla, P[pocos], N[pocos], *pose)
             for pose in busca(rejilla, P[pocos], N[pocos], pose_inicial(ejes))]
    mejor = max(poses, key=lambda q: q.caida)
    while True:  # si el otro sitio es mejor, se elige ese y se busca alrededor de él
        poses.append(otro_sitio(rejilla, P[pocos], N[pocos], mejor))
        if poses[-1].caida <= mejor.caida:
            break
        mejor = poses[-1]
    if mejor.caida <= 0:  # con uno o dos cortes en las coronas, ninguna pose llega al mínimo
        raise ValueError("casi nada de la corona cae en algún corte del CBCT")
    final = afina(rejilla, P, N, mejor.rot, mejor.tras, SALTOS[-1:])
    cortado = rejilla.corta(final.lleva(P)) > CORTADA
    if cortado:
        cada = slice(None, None, max(1, len(P) // VERTICES_ESCALA))
        giro, mueve, para = pega_al_borde(
            rejilla, final.lleva(P[cada]), N[cada] @ final.rot.T, BUSCA_MM)
        rot, tras = giro @ final.rot, giro @ final.tras + mueve
        baja, _ = caida(rejilla, P @ rot.T + tras, N @ rot.T, SALTOS[-1][0])
        final = Pose(rot, tras, baja, final.evaluaciones, para)
    p, n = final.lleva(P), N @ final.rot.T
    r, hay, medido = busca_borde(rejilla, p, n)
    if hay.sum() < MINIMO_VERTICES:
        raise ValueError(f"solo {int(hay.sum())} vértices de corona tienen un borde en el CBCT")

    # (a cuántos mm está, qué parte de la caída de la elegida tiene)
    otras = [(float(np.linalg.norm(q.lleva(P) - p, axis=1).mean()), q.caida / mejor.caida)
             for q in poses]
    rival = max((o for o in otras if o[0] > OTRA_POSE_MM), key=lambda o: o[1], default=None)
    # Con las coronas a medias tampoco se sabe: subiendo un poco el escaneo encaja igual.
    lado = None if cortado else al_lado(rejilla, p, n)
    se_movio = lado is not None and lado[1] >= SE_MOVIO and bool(medido.mean() > 0.9)
    sueltos = suelta_cada_diente(rejilla, p, n, fdi)
    no_encajan, con_cortes = _no_encajan(sueltos)
    con_borde = [s for s in sueltos.values() if s is not None and np.isfinite(s)]
    if not con_borde:
        raise ValueError("no se ve el borde de ningún diente en el CBCT")
    veto, escala, dentro, fuera = None, None, rejilla.contiene(p).mean(), rejilla.corta(p)
    # Que se hayan movido dientes explica que no encajen, y que el escaneo encaje en dos sitios.
    puede_ser_ortodoncia = not cortado
    if dentro < DENTRO_MINIMO:
        puede_ser_ortodoncia = False
        veto = (f"solo el {dentro:.0%} de las coronas del escaneo cae dentro del CBCT: con tan "
                "poco no se sabe dónde va")
    elif fuera > SIN_CORONAS:
        veto = (f"el CBCT se acaba a media corona y deja fuera el {fuera:.0%} de las coronas del "
                "escaneo: con lo que queda no se sabe a qué altura van")
    elif rival is not None and rival[1] >= EMPATE:
        veto = (f"otra pose a {rival[0]:.1f} mm encaja casi igual ({rival[1]:.0%}): los datos no "
                "dicen cuál es la buena")
    elif lado is not None and lado[1] >= DOS_BOCAS:
        veto = (f"en el CBCT la boca sale dos veces, a {lado[0]:.1f} mm una de otra, y no se sabe "
                "cuál vale: lo más probable es que el paciente se moviera durante la toma, o que "
                "parte de los dientes se hayan movido desde entonces")
    else:
        # Con las coronas a medias no se puede saber el tamaño.
        k, p_k, n_k = (1.0, p, n) if cortado else mide_escala(rejilla, p, n)
        centro = p.mean(axis=0)
        lejos, ultimo = max((float(np.linalg.norm(p[fdi == d].mean(axis=0) - centro)), int(d))
                            for d in np.unique(fdi))
        escala = None if cortado else {"cbct_over_scan": k, "farthest_tooth": str(ultimo),
                                       "farthest_tooth_mm": abs(k - 1) * lejos}
        if no_encajan >= NO_ENCAJAN * con_cortes:
            veto = f"{no_encajan} de {con_cortes} dientes no encajan donde los pone el registro"
            if _encaja_con_otro_tamano(rejilla, k, p_k, n_k, fdi):
                puede_ser_ortodoncia = False
                veto += (f", pero con el escaneo un {abs(k - 1):.1%} más "
                         f"{'grande' if k > 1 else 'pequeño'} sí: puede que una de las dos pruebas "
                         "tenga mal el tamaño, o que no sean de la misma boca o de la misma época")
            else:
                veto += (": puede que el escaneo y el CBCT no sean de la misma boca o de la misma "
                         "época")
                escala = None  # de una pose que no vale no sale ningún tamaño
    apoyo = (apoya_en_los_quietos(rejilla, P, N, fdi, final, sueltos)
             if puede_ser_ortodoncia and (veto or se_movio) else None)
    # Si el veto era por los dos sitios, el tamaño está sin mirar.
    if apoyo and (escala or not _encaja_con_otro_tamano(
            rejilla, *mide_escala(rejilla, p, n), fdi)):
        final, sueltos, veto, escala, se_movio = apoyo.pose, apoyo.sueltos, None, None, False
        p, n = final.lleva(P), N @ final.rot.T
        r, hay, medido = busca_borde(rejilla, p, n)
        suyos = np.isin(fdi, apoyo.quietos)
        hay, medido = hay & suyos, medido & suyos
        con_borde = [s for d in apoyo.quietos if (s := sueltos[d]) is not None]
    else:
        apoyo = None
    rms = float(np.sqrt(np.mean(r[hay] ** 2)))
    resultado = RegistrationResult(
        rotation=matrix_to_quaternion(final.rot),
        translation=(float(final.tras[0]), float(final.tras[1]), float(final.tras[2])),
        rms_mm=rms, rms_overlap_mm=rms, overlap_fraction=float(hay[medido].mean()),
        iterations=final.evaluaciones, converged=final.convergida, veto=veto,
    )
    sueltos = {d: s if s is None or np.isfinite(s) else None for d, s in sueltos.items()}
    declara = {d: None if s is None else float(np.hypot(s, SISTEMATICO_MM))
               for d, s in sueltos.items()}
    u = float(np.hypot(np.median(con_borde), SISTEMATICO_MM))
    informe = {
        "method": "fusion_agents.bordes",
        "edge_slope": final.caida, "edges": int(hay.sum()), "crown_vertices": len(P),
        "measured_fraction": float(medido.mean()), "crowns_cut_off": fuera, "veto": veto,
        "runner_up": None if rival is None else {"apart_mm": rival[0], "relative_fit": rival[1]},
        "second_image": None if lado is None else {
            "apart_mm": lado[0], "relative_fit": lado[1], "moved": se_movio},
        "tooth_shift_mm": {str(d): s for d, s in sueltos.items()}, "scale": escala,
        "supported_by": None if apoyo is None else [str(d) for d in apoyo.quietos],
        "uncertainty": {"U_median_mm": max(u, lado[0]) if lado and se_movio else u,
                        "systematic_mm": SISTEMATICO_MM,
                        "per_tooth": {str(d): u for d, u in declara.items()}},
    }
    return P, (p + r[:, None] * n)[hay], lambda *_: resultado, informe


def motivos(informe: Mapping[str, Any]) -> list[str]:
    """Lo que el gate tiene que saber de un registro por bordes."""
    u = informe["uncertainty"]["U_median_mm"]
    salida = []
    if informe.get("veto"):
        pass  # no hay estimación que valga, y la leería primero quien recibe el caso
    elif (informe.get("second_image") or {}).get("moved"):
        salida.append(
            "registro escáner↔CBCT por el borde de cada diente: las coronas pueden quedar hasta a "
            f"{u:.1f} mm de su sitio, porque ahí también encajan. Puede que el paciente se moviera "
            "durante la toma, o que parte de los dientes se hayan movido desde entonces. Antes de "
            "planificar con este CBCT hay que mirar si los dientes salen con el contorno doble")
    else:
        salida.append(
            "registro escáner↔CBCT por el borde de cada diente: se estima que las coronas quedan a "
            f"{u:.2f} mm de su sitio, de mediana. Es una estimación hecha con un simulador, no el "
            "error medido en este paciente")
    if apoyo := informe.get("supported_by"):
        salida.append(
            f"el registro se apoya solo en {len(apoyo)} de los {len(informe['tooth_shift_mm'])} "
            f"dientes del escaneo ({', '.join(apoyo)}), que encajan juntos en el CBCT. Los demás "
            "se han movido respecto a ellos entre las dos pruebas, como con una ortodoncia: sobre "
            "esos no se puede planificar juntando las dos")
    fuera = informe.get("crowns_cut_off", 0.0)
    if fuera > CORTADA and not informe.get("veto"):
        salida.append(
            f"el CBCT se acaba a media corona y deja fuera el {fuera:.0%} de las coronas del "
            "escaneo: a qué altura quedan es menos seguro, y el tamaño no se ha podido comprobar")
    escala = informe.get("scale")
    k = escala["cbct_over_scan"] if escala else 1.0
    no_miden_lo_mismo = abs(k - 1) > ESCALA_MAXIMA
    if escala and no_miden_lo_mismo and not informe.get("veto"):
        salida.append(
            f"el CBCT mide un {abs(k - 1):.1%} {'más' if k > 1 else 'menos'} que el escaneo: una "
            "de las dos pruebas tiene mal el tamaño, y no se sabe cuál. El registro no lo corrige: "
            f"el {escala['farthest_tooth']}, el diente más alejado del centro, queda a "
            f"{escala['farthest_tooth_mm']:.1f} mm de su sitio. Antes de planificar con medidas, "
            "como en una guía quirúrgica, hay que comprobarlas con algo de tamaño conocido")
    desplazados = {d: s for d, s in informe["tooth_shift_mm"].items()
                   if s is not None and s > DIENTE_SUELTO_MM}
    if desplazados:
        salida.append(
            "estos dientes no encajan donde los pone el registro, y por su cuenta se irían a "
            + ", ".join(f"{s:.1f} mm ({d})" for d, s in desplazados.items())
            + f": {'o es por el tamaño, ' if no_miden_lo_mismo else ''}o se han movido entre el "
            "escaneo y el CBCT, o están mal etiquetados")
    sin_borde = [d for d, s in informe["tooth_shift_mm"].items() if s is None]
    if sin_borde:
        salida.append(
            f"en el CBCT no se ve ningún diente donde el escáner tiene {', '.join(sin_borde)}: o "
            "se han movido más de 2 mm, o no son dientes, o no estaban cuando se hizo, o caen "
            "donde faltan cortes")
    return salida
