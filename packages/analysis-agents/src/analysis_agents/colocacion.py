"""Colocar en el escaneo los dientes que dice la lista, en orden y con su anchura.

**Por qué existe.** El modelo FDI cuenta posiciones, así que donde falta un diente corre el
número de los de detrás. Prohibirle los números que faltan (`denticion.anula_codigos`) lo
arregla a medias: mueve el diente que llevaba el número prohibido y deja corridos los demás.
Pero la lista dice más que qué falta: dice **cuántos dientes hay y en qué orden**, y una tabla
anatómica dice **cuánto mide cada uno**. Con eso ya no hay que adivinar números. Hay que colocar
unos dientes conocidos a lo largo de un arco.

**Con qué se colocan.**

- **La anchura** de cada pieza (`dental.ancho_admitido`), a la talla del paciente. En Poseidon3D
  los dientes marcados por el experto miden entre 0,79 y 1,19 veces la tabla.
- **La altura.** Un diente llega al plano de mordida; un reborde sin diente se queda entre 6 y
  13 mm por debajo. Es solo geometría, y separa el hueco del diente mejor que el modelo, que a
  menudo pinta dientes sobre el reborde.
- **Las etiquetas del modelo.** Sirve sobre todo dónde acaba una y empieza otra, aunque el
  número esté mal. El número pesa poco, y pesa donde el modelo empieza a contar: en la línea
  media. Un corrimiento se paga una vez, donde empieza, y casi nada si empieza en un hueco.
- **Lo seguro que está el modelo**, si lo dice (`denticion.Seguridad`). Lo que él mismo cree que
  es encía no cuenta como diente, por alto que esté. Y cambiarle el número a un diente cuesta más
  cuanto más cree el modelo en otro. Así, antes de correr cinco dientes de los que está seguro,
  quita el trozo de encía del que dudaba. C3 no lo dice, y con él esto no cuenta.

**Qué no se toca.** Un cuadrante se deja como lo ve el modelo:

- si ya cuadra con la lista. Hace de ancla para el otro;
- si la lista no dice qué pasa con alguna pieza de la 1 a la 7, porque sin el número de dientes
  no hay nada que contar, o si hay dientes de leche, que miden otra cosa;
- si el escaneo contradice a la lista. Cuando siguiéndola se queda sin nombre un diente entero,
  o la lista se ha saltado uno o el modelo ha visto uno de más, y eso lo decide una persona. Sin
  esta regla, una errata en la lista corría todos los dientes de detrás.

Un número que falta, pintado sobre el reborde, se borra; y si con eso ya cuadra, no se hace más.

⚠️ No crea dientes: solo cambia el número de lo que el modelo ya llama diente, o lo devuelve a
la encía. Y si la lista confunde qué pieza falta, las cuentas salen igual y el número saldrá
mal. Por eso el aviso de `denticion.compara` mira la salida de antes de colocar.

Método y pesos se eligieron en 53 arcadas de Poseidon3D y se midieron una vez en otras 106, con
C3: los cuadrantes con hueco bien numerados pasan de 33 a 56 de 68 y no se estropea ninguno de los
que ya lo estaban (`docs/research/numeracion-con-huecos.md` §6 y §7). ⚠️ Cambiar lo que se hace sin
`seguridad` deja esa cifra sin valor, y esas arcadas ya no sirven para volver a medir. Lo de la
seguridad se eligió con arcadas ya usadas (`docs/research/modelo-fdi-abierto.md`). Todo es numpy y
scipy, sin torch.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from core_schemas import Denticion, EstadoPieza
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from analysis_agents.dental import ancho_admitido
from analysis_agents.denticion import (
    CUADRANTES,
    TALLAS_TEETH3DS,
    Seguridad,
    Tallas,
    area_minima,
    codigos_de_arcada,
    codigos_prohibidos,
    de_leche_en,
)
from analysis_agents.margen_metricas import area_por_vertice
from analysis_agents.orientacion import marco_orientado

# El arco se recorre en tramos de esta longitud.
TRAMO_MM = 0.5
# Por encima de esto, respecto al plano de mordida, hay un diente. En `diseno` el 99 % de los
# tramos de diente están por encima de −3,8 mm y el 99 % de los de reborde, por debajo de −4,6.
ALTURA_DE_DIENTE_MM = -4.5
DUDA_ALTURA_MM = 0.5
# A qué distancia de la línea del arco, en planta, se busca el punto más alto de un tramo.
RADIO_CRESTA_MM = 5.0
# Un diente que mida menos o más que esto respecto a su tabla no es ese diente.
ANCHURA_MINIMA, ANCHURA_MAXIMA = 0.55, 1.6
# Cuántos puestos puede estar corrido el número del modelo.
CORRIMIENTO_MAXIMO = 3
# Una etiqueta del modelo que cae casi entera en un diente se lleva su nombre sin cortarla; un
# trozo más pequeño que esto no decide nada.
CASI_ENTERA, TROZO = 0.75, 0.15
# Cuánto se estira cada diente colocado sobre lo que queda sin nombre a su lado, antes de repartir
# las etiquetas: la tabla no acierta el milímetro, y sin esto se pierde el borde de la corona.
HOLGURA_MM = 2.0
DIENTE_TIPICO_MM = 7.0
# Lo que mide la corona de un premolar. Si al seguir la lista se queda sin nombre algo así de
# grande que llega a la mordida, sobra un diente: el escaneo contradice a la lista.
UN_DIENTE_MM2 = 110.0
# En cuánta probabilidad de encía se pasa de creerse un diente a no creérselo.
DUDA_ENCIA = 0.02


@dataclass(frozen=True)
class Pesos:
    """Lo que cuesta cada cosa que no cuadra. Uno es, más o menos, «un diente raro».

    En `diseno`, con cualquiera de ellos a la mitad o al doble quedan bien entre 90 y 95
    cuadrantes de 106 y se estropean dos como mucho: no hace falta afinarlos. `sin_altura` y
    `no_encontrado` están puestos para que un diente que ya no está salga como no encontrado, y
    no encima del reborde.
    """

    anchura: float = 0.3           # desviación típica de la anchura respecto a la tabla
    sin_altura: float = 4.0        # un diente puesto donde no hay nada que llegue a la mordida
    sin_nombre: float = 2.0        # algo con altura de diente entre dos dientes, sin nombre
    sin_nombre_detras: float = 0.5  # lo mismo tras el último: ahí la encía también sube
    no_encontrado: float = 1.25    # un diente de la lista que no aparece
    mezcla: float = 1.0            # un diente que coge trozos de varias etiquetas del modelo
    corrimiento: float = 0.75      # que el número del modelo se corra entre dos dientes seguidos
    corrimiento_en_hueco: float = 0.1  # … o donde la lista dice que falta uno, que es lo normal
    linea_media: float = 1.0       # que ya venga corrido en el incisivo central
    # Con un modelo que dice lo seguro que está, además:
    otro_numero: float = 0.15      # por diente: cuánto más cree en otro número, en logaritmos
    otro_numero_maximo: float = 4.0    # … y desde aquí da igual: a veces se equivoca muy seguro
    detras_seguro: float = 1.0     # en vez de `sin_nombre_detras`: ya se sabe lo que es encía


@dataclass(frozen=True)
class Arco:
    """La arcada desplegada: dónde cae cada vértice a lo largo de ella, y qué altura tiene."""

    s: np.ndarray        # mm por vértice, de la derecha a la izquierda del paciente
    altura: np.ndarray   # por tramo: el punto más alto respecto al plano de mordida, en mm


@dataclass(frozen=True)
class Colocacion:
    """Las etiquetas que siguen la lista, y qué se hizo para llegar a ellas."""

    etiquetas: np.ndarray
    cuadrantes: tuple[int, ...] = ()       # los que no cuadraban y se recolocaron
    no_encontrados: tuple[int, ...] = ()   # de la lista, sin sitio en el escaneo
    contradichos: tuple[int, ...] = ()     # siguiendo la lista sobra un diente: se dejan
    sin_contar: tuple[int, ...] = ()       # la lista no da para colocar: se dejan
    talla: float = 1.0                     # de los dientes del paciente respecto a la tabla

    def como_dict(self, antes: np.ndarray) -> dict[str, Any]:
        """Para el registro que viaja con las etiquetas: qué número llevaba antes cada diente."""
        cambiados = {}
        for c in sorted(int(c) for c in np.unique(self.etiquetas) if c > 0):
            codigos, veces = np.unique(antes[self.etiquetas == c], return_counts=True)
            previo = int(codigos[np.argmax(veces)])
            if previo != c:
                cambiados[str(c)] = previo
        return {"quadrants": list(self.cuadrantes), "renumbered_from": cambiados,
                "not_found": list(self.no_encontrados), "contradicted": list(self.contradichos),
                "not_countable": list(self.sin_contar), "tooth_scale": round(self.talla, 2)}


# ── El arco ─────────────────────────────────────────────────────────────────────

def despliega(pos: np.ndarray, tri: np.ndarray, dientes: np.ndarray, area: np.ndarray,
              arcada: str) -> Arco | None:
    """El arco de una arcada a partir de lo que el modelo llama diente, o `None` si no hay casi.

    La línea del arco une los centros de los dientes por sectores de ángulo, vistos desde el
    fondo de la boca. `s` es la distancia recorrida sobre ella.
    """
    centro, R, _, _ = marco_orientado(pos, tri)
    Q = (pos - centro) @ R.T                       # lateral, anterior, oclusal
    T, w = Q[dientes], area[dientes]
    if len(T) < 100:
        return None
    # `marco_canonico` puede dejar el frente detrás; la parábola de los dientes lo dice.
    frente = -np.sign(np.polyfit(T[:, 0], T[:, 1], 2, w=np.sqrt(w))[0]) or 1.0
    planta = np.c_[Q[:, 0], Q[:, 1] * frente]
    t = planta[dientes]
    fondo = np.array([np.percentile(t[:, 0], [2, 98]).mean(), np.percentile(t[:, 1], 2)])
    angulo = np.arctan2(t[:, 1] - fondo[1], t[:, 0] - fondo[0])
    angulo = np.where(angulo < -np.pi / 2, angulo + 2 * np.pi, angulo)
    sector = np.digitize(angulo, np.linspace(-np.pi / 2, 1.5 * np.pi, 121))
    linea = [(np.average(angulo[m], weights=w[m]), *np.average(t[m], axis=0, weights=w[m]))
             for m in (sector == b for b in np.unique(sector)) if w[m].sum() > 5.0]
    if len(linea) < 5:
        return None
    P = np.array(sorted(linea))[:, 1:]
    for _ in range(3):
        P[1:-1] = (P[:-2] + 2 * P[1:-1] + P[2:]) / 4
    # Se prolonga por los dos lados: el último molar no acaba en su centro.
    ini, fin = P[0] - P[3], P[-1] - P[-4]
    P = np.r_[[P[0] + 15 * ini / np.linalg.norm(ini)], P, [P[-1] + 15 * fin / np.linalg.norm(fin)]]
    largo = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    fino = np.arange(0.0, largo[-1], 0.1)
    curva = np.c_[np.interp(fino, largo, P[:, 0]), np.interp(fino, largo, P[:, 1])]
    s = fino[cKDTree(curva).query(planta)[1]]
    # De la derecha a la izquierda del paciente, visto desde los dientes con el frente arriba.
    derecha_primero = (arcada == "upper") == (frente > 0)
    if (curva[0, 0] < curva[-1, 0]) != derecha_primero:
        s = largo[-1] - s
    return Arco(s=s, altura=_altura(Q, s, dientes, area))


def _altura(Q: np.ndarray, s: np.ndarray, dientes: np.ndarray, area: np.ndarray) -> np.ndarray:
    """El punto más alto de cada tramo respecto al plano de mordida.

    El plano se ajusta a los puntos altos de los tramos con diente por mínimos cuadrados
    asimétricos: lo que queda por debajo —un reborde que el modelo llama diente— pesa poco.
    """
    n = int(np.ceil(s.max() / TRAMO_MM)) + 1
    b = np.clip((s / TRAMO_MM).astype(int), 0, n - 1)
    w = area * dientes
    peso = np.bincount(b, weights=w, minlength=n)
    hay, k = peso > 1.0, np.arange(n)
    if hay.sum() < 10:
        return np.full(n, np.nan)
    linea = [np.interp(k, k[hay], (np.bincount(b, weights=w * Q[:, i], minlength=n)[hay]
                                   / peso[hay])) for i in (0, 1)]
    cerca = np.hypot(Q[:, 0] - linea[0][b], Q[:, 1] - linea[1][b]) < RADIO_CRESTA_MM
    orden = np.argsort(b[cerca])
    bb, zz = b[cerca][orden], Q[cerca, 2][orden]
    corte = np.searchsorted(bb, np.arange(n + 1))
    alto = np.full(n, np.nan)
    for i in range(n):
        if corte[i + 1] - corte[i] > 5:
            alto[i] = np.percentile(zz[corte[i]:corte[i + 1]], 97)
    A = np.c_[np.ones(n), linea[0], linea[1]]
    vale = hay & ~np.isnan(alto)
    x, z, W = A[vale], alto[vale], np.ones(int(vale.sum()))
    for _ in range(30):
        plano = np.linalg.lstsq(x * W[:, None], z * W, rcond=None)[0]
        r = z - x @ plano
        W = np.sqrt(np.where(r > 0, 1.0, np.clip(1 / (1 + (r / 1.5) ** 2), 0.02, 1.0)))
    return np.asarray(alto - A @ plano)


# ── Qué hay que recolocar ───────────────────────────────────────────────────────

def cuadrantes_que_no_cuadran(areas: dict[int, float], denticion: Denticion,
                              arcada: str, tallas: Tallas = TALLAS_TEETH3DS) -> set[int]:
    """Donde falta medio diente que la lista da por presente, o sobra uno que da por ausente.

    ⚠️ Los terceros molares sí cuentan aquí, al revés que en el aviso (`denticion.compara`): un 8
    inventado no merece molestar a nadie, pero si está puesto hay que quitarlo.
    """
    fuera = set()
    for c in codigos_de_arcada(arcada):
        estado = denticion.estado(c)
        entero = areas.get(c, 0.0) >= area_minima(c, tallas)
        if (estado is EstadoPieza.AUSENTE and entero) or (
                estado is EstadoPieza.PRESENTE and not entero):
            fuera.add(c // 10)
    return fuera


def cuadrantes_contables(denticion: Denticion, arcada: str) -> set[int]:
    """Los cuadrantes en que la lista dice todo lo que hace falta para colocar sus dientes."""
    return {q for q in CUADRANTES[arcada] if all(
        denticion.estado(10 * q + p) is not EstadoPieza.NO_EXAMINADA
        and de_leche_en(denticion, 10 * q + p) is None for p in range(1, 8))}


def _extremos(s: np.ndarray, area: np.ndarray) -> tuple[float, float]:
    """Entre qué puntos del arco está una etiqueta, sin contar el 3 % de cada lado."""
    orden = np.argsort(s)
    a = np.cumsum(area[orden])
    i, j = np.searchsorted(a / a[-1], (0.03, 0.97))
    return float(s[orden][i]), float(s[orden][min(j, len(s) - 1)])


def _talla(etiquetas: np.ndarray, s: np.ndarray, area: np.ndarray, nombres: list[int],
           tallas: Tallas) -> float:
    """Cuánto miden los dientes de este paciente respecto a la tabla, por los bien separados."""
    razones = []
    for c in nombres:
        v = etiquetas == c
        if area[v].sum() < area_minima(c, tallas):
            continue
        a, b = _extremos(s[v], area[v])
        razon = (b - a + 0.4) / float(ancho_admitido(c) or 1.0)
        if 0.7 < razon < 1.4:                      # más ancha, son dos dientes; menos, un trozo
            razones.append(razon)
    return float(np.clip(np.median(razones), 0.85, 1.25)) if len(razones) >= 4 else 0.97


# ── La colocación ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class _Perfil:
    """Lo que hay en cada tramo del arco: si llega a la mordida y qué códigos puso el modelo."""

    tramo: np.ndarray      # el tramo de cada vértice
    diente: np.ndarray     # cuánto parece diente cada tramo, por altura, de 0 a 1
    codigos: list[int]     # los códigos posibles, en el orden en que se recorre el arco
    area: np.ndarray       # área acumulada de cada código hasta cada tramo
    creida: np.ndarray | None = None   # lo mismo, repartida según lo que el modelo cree


def _perfil(etiquetas: np.ndarray, s: np.ndarray, area: np.ndarray, codigos: list[int],
            diente: np.ndarray, seguridad: Seguridad | None = None) -> _Perfil:
    n = len(diente)
    b = np.clip((s / TRAMO_MM).astype(int), 0, n - 1)

    def acumula(v: np.ndarray, peso: np.ndarray) -> np.ndarray:
        return np.r_[0.0, np.cumsum(np.bincount(b[v], weights=peso[v], minlength=n))]

    suyas = np.isin(etiquetas, codigos)
    return _Perfil(
        b, diente, codigos, np.stack([acumula(etiquetas == c, area) for c in codigos], axis=1),
        None if seguridad is None else np.stack(
            [acumula(suyas, area * seguridad.de(c)) for c in codigos], axis=1))


def _coloca(nombres: list[tuple[int, bool]], p: _Perfil, talla: float, pesos: Pesos,
            sin_nombre_antes: float) -> dict[int, tuple[int, int]]:
    """`diente → (tramo inicial, tramo final)`, con el menor coste total.

    `nombres` son los dientes en orden, y si hay que encontrarlos o solo pueden estar. Es
    programación dinámica: `G[k][d][i]` es lo mejor que se puede hacer con los `k` primeros en
    los `i` primeros tramos, si el número del modelo iba corrido `d` puestos en el último.
    """
    n, K, D = len(p.diente), len(nombres), 2 * CORRIMIENTO_MAXIMO + 1
    lugar = {c: i for i, c in enumerate(p.codigos)}
    alto, total = np.r_[0.0, np.cumsum(p.diente)], p.area.sum(axis=1)
    por_mm = TRAMO_MM / DIENTE_TIPICO_MM
    G = np.full((K + 1, D, n + 1), np.inf)
    G[0] = sin_nombre_antes * por_mm * alto
    puesto = np.full((K + 1, D, n + 1), np.inf)      # el diente k acaba justo en el tramo i
    empieza = np.zeros((K + 1, D, n + 1), dtype=int)
    venia = np.zeros((K + 1, D, n + 1), dtype=int)   # el corrimiento del diente anterior
    acaba = np.zeros((K + 1, D, n + 1), dtype=int)   # dónde acabó el último, si luego hay hueco
    saltado = np.zeros((K + 1, D, n + 1), dtype=bool)
    paso = np.abs(np.arange(D)[:, None] - np.arange(D)[None])
    for k, (c, obligado) in enumerate(nombres, 1):
        hueco = k > 1 and lugar[c] - lugar[nombres[k - 2][0]] > 1
        cambio = paso * (0.0 if k == 1 else pesos.corrimiento_en_hueco if hueco
                         else pesos.corrimiento)
        llegar = G[k - 1][:, None, :] + cambio[:, :, None]
        previo, de = llegar.min(axis=0), llegar.argmin(axis=0)
        ancho = talla * float(ancho_admitido(c) or DIENTE_TIPICO_MM)
        media = pesos.linea_media if c % 10 == 1 else 0.0
        for a in range(int(ANCHURA_MINIMA * ancho / TRAMO_MM),
                       int(np.ceil(ANCHURA_MAXIMA * ancho / TRAMO_MM)) + 1):
            j = np.arange(a, n + 1)
            i = j - a
            dentro = p.area[j] - p.area[i]
            suma = total[j] - total[i]
            manda = dentro.argmax(axis=1)
            d = manda - lugar[c]
            vale = (np.abs(d) <= CORRIMIENTO_MAXIMO) & (suma > 1e-6)
            j, i, d, manda = j[vale], i[vale], d[vale], manda[vale]
            pureza = dentro[vale, manda] / suma[vale]
            coste = (previo[d + CORRIMIENTO_MAXIMO, i]
                     + ((a * TRAMO_MM / ancho - 1) / pesos.anchura) ** 2 / 2
                     + pesos.sin_altura * (a - (alto[j] - alto[i])) * TRAMO_MM / ancho
                     + pesos.mezcla * (1 - pureza) + media * np.abs(d))
            if p.creida is not None:
                cree = p.creida[j] - p.creida[i] + 1e-9
                coste += pesos.otro_numero * np.minimum(
                    np.log(cree.max(axis=1) / cree[:, lugar[c]]), pesos.otro_numero_maximo)
            d = d + CORRIMIENTO_MAXIMO
            mejor = coste < puesto[k][d, j]
            d, j, i = d[mejor], j[mejor], i[mejor]
            puesto[k][d, j], empieza[k][d, j], venia[k][d, j] = coste[mejor], i, de[d, i]
        sin_el = G[k - 1] + (pesos.no_encontrado if obligado else 0.0)
        saltado[k] = sin_el < puesto[k]
        hueco_despues = por_mm * alto * (pesos.sin_nombre_detras if k == K else pesos.sin_nombre)
        base = np.minimum(puesto[k], sin_el) - hueco_despues
        minimo = np.minimum.accumulate(base, axis=1)
        G[k] = minimo + hueco_despues
        acaba[k] = np.maximum.accumulate(np.where(base == minimo, np.arange(n + 1), 0), axis=1)
    fuera: dict[int, tuple[int, int]] = {}
    corrido, fin = int(G[K][:, n].argmin()), n
    for k in range(K, 0, -1):
        fin = int(acaba[k][corrido, fin])
        if saltado[k][corrido, fin]:
            continue
        inicio = int(empieza[k][corrido, fin])
        fuera[nombres[k - 1][0]] = (inicio, fin)
        corrido, fin = int(venia[k][corrido, fin]), inicio
    return fuera


def _reetiqueta(etiquetas: np.ndarray, tramos: dict[int, tuple[int, int]], p: _Perfil,
                area: np.ndarray) -> np.ndarray:
    """Cada etiqueta del modelo se lleva el nombre del diente en el que cae.

    Antes cada diente se estira `HOLGURA_MM` por los lados donde no hay otro. Si la etiqueta cae
    casi entera en uno, no se corta: la frontera entre dientes la pone mejor el modelo que un
    corte recto. Si cubre varios, se parte por la coordenada del arco. Lo que no cae en ninguno
    vuelve a la encía.
    """
    dueno, holgura = np.zeros(len(p.diente), dtype=np.int64), int(HOLGURA_MM / TRAMO_MM)
    en_orden = sorted(tramos.items(), key=lambda x: x[1])
    for k, (c, (i, j)) in enumerate(en_orden):
        if k:                                       # con el de al lado, a medias
            i = max(i - holgura, (en_orden[k - 1][1][1] + i + 1) // 2)
        else:
            i = max(i - holgura, 0)
        if k + 1 < len(en_orden):
            j = min(j + holgura, (j + en_orden[k + 1][1][0]) // 2)
        else:
            j += holgura
        dueno[i:j] = c
    suyo = dueno[p.tramo]
    fuera = np.zeros_like(etiquetas)
    for c in np.unique(etiquetas[etiquetas > 0]):
        v = etiquetas == c
        nombres, inverso = np.unique(suyo[v], return_inverse=True)
        parte = np.bincount(inverso, weights=area[v]) / area[v].sum()
        if parte.max() >= CASI_ENTERA:
            fuera[v] = nombres[parte.argmax()]
            continue
        z, tramo = suyo[v].copy(), p.tramo[v]
        grandes = nombres[parte >= TROZO]
        suelto = ~np.isin(z, grandes)
        if suelto.any() and len(grandes):           # sin ninguno, cubre media boca: tal cual
            centros = np.array([tramo[z == g].mean() for g in grandes])
            z[suelto] = grandes[np.abs(tramo[suelto][:, None] - centros).argmin(axis=1)]
        fuera[v] = z
    return fuera


def _sigue_la_lista(antes: np.ndarray, quietas: np.ndarray, cuadrantes: set[int], arco: Arco,
                    diente: np.ndarray, area: np.ndarray, denticion: Denticion, arcada: str,
                    talla: float, pesos: Pesos, tallas: Tallas, seguridad: Seguridad | None
                    ) -> np.ndarray:
    """Las etiquetas con los dientes de la lista en `cuadrantes`; el resto, de `quietas`."""
    derecha, izquierda = CUADRANTES[arcada]
    codigos = codigos_de_arcada(arcada)
    nombres = [(c, denticion.estado(c) is EstadoPieza.PRESENTE) for c in codigos
               if denticion.estado(c) is not EstadoPieza.AUSENTE]
    if len(cuadrantes) == 2:
        p = _perfil(antes, arco.s, area, codigos, diente, seguridad)
        return _reetiqueta(
            antes, _coloca(nombres, p, talla, pesos, pesos.sin_nombre_detras), p, area)
    # Un solo lado. El otro no se mueve: se trabaja desde donde acaba hacia atrás.
    [q] = cuadrantes
    otro = (quietas > 0) & (quietas // 10 != q)
    cantos = [_extremos(arco.s[quietas == c], area[quietas == c]) for c in codigos
              if c // 10 != q and area[quietas == c].sum() >= area_minima(c, tallas)]
    if q == izquierda:
        limite = max((b for _, b in cantos), default=0.0)
    else:
        limite = min((a for a, _ in cantos), default=(len(diente) - 1) * TRAMO_MM)
    k = int(round(limite / TRAMO_MM))
    if q == izquierda:
        s, lado = np.clip(arco.s - k * TRAMO_MM, 0.0, None), diente[k:]
    else:
        s, lado = np.clip(k * TRAMO_MM - arco.s - 1e-6, 0.0, None), diente[:k][::-1]
    suyos = [c for c in codigos if c // 10 == q]
    mios = [x for x in nombres if x[0] // 10 == q]
    if q == derecha:
        suyos, mios = suyos[::-1], mios[::-1]        # siempre de la línea media hacia atrás
    propias = np.where(antes // 10 == q, antes, 0)
    p = _perfil(propias, s, area, suyos, lado, seguridad)
    # Junto a la línea media, algo sin nombre se paga como entre dos dientes.
    puestos = _coloca(mios, p, talla, pesos, pesos.sin_nombre)
    return np.where(otro, quietas, _reetiqueta(propias, puestos, p, area))


def _se_lo_cree(etiquetas: np.ndarray, s: np.ndarray, area: np.ndarray, n: int,
                seguridad: Seguridad) -> np.ndarray:
    """Por tramo, de 0 a 1: cuánto se cree el modelo que lo que pinta ahí es un diente y no encía.

    Se decide por diente y no por vértice: cerca del margen duda siempre.
    """
    b = np.clip((s / TRAMO_MM).astype(int), 0, n - 1)
    encia, cree = seguridad.de(0), np.ones(len(s))
    for c in np.unique(etiquetas[etiquetas > 0]):
        v = etiquetas == c
        duda = np.average(encia[v], weights=area[v])
        cree[v] = 1 / (1 + np.exp((duda - seguridad.limites.encia) / DUDA_ENCIA))
    peso = np.where(etiquetas > 0, area, 0.0)
    suma = np.bincount(b, weights=peso, minlength=n)
    return np.where(suma > 0, np.bincount(b, weights=peso * cree, minlength=n)
                    / np.maximum(suma, 1e-9), 1.0)


def _hay_un_diente(tri: np.ndarray, area: np.ndarray, suelto: np.ndarray) -> bool:
    """Si en `suelto` hay un trozo de una pieza del tamaño de un diente."""
    lados = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    lados = lados[suelto[lados].all(axis=1)]
    grafo = coo_matrix((np.ones(len(lados)), (lados[:, 0], lados[:, 1])), shape=(len(area),) * 2)
    _, trozo = connected_components(grafo, directed=False)
    return bool(np.bincount(trozo, weights=area * suelto).max() >= UN_DIENTE_MM2)


def coloca(pos: np.ndarray, tri: np.ndarray, etiquetas: np.ndarray, denticion: Denticion,
           arcada: str, pesos: Pesos | None = None, tallas: Tallas = TALLAS_TEETH3DS,
           seguridad: Seguridad | None = None) -> Colocacion:
    """Las etiquetas del modelo, con los números de la lista.

    `etiquetas` son las de siempre, sin prohibir nada, ya limpias. Lo que devuelve necesita otra
    pasada de limpieza: puede dejar un agujero donde había un trocito con un número que falta.
    """
    pesos = pesos or Pesos()
    if seguridad is not None:
        pesos = replace(pesos, sin_nombre_detras=pesos.detras_seguro)
    pos, tri = np.asarray(pos, dtype=np.float64), np.asarray(tri, dtype=np.int64)
    antes = np.array(etiquetas, dtype=np.int64)
    area = area_por_vertice(pos, tri)
    prohibidos = codigos_prohibidos(denticion, arcada)

    def tamano(e: np.ndarray) -> dict[int, float]:
        return {int(c): float(area[e == c].sum()) for c in np.unique(e) if c > 0}

    malos = cuadrantes_que_no_cuadran(tamano(antes), denticion, arcada, tallas)
    arco = despliega(pos, tri, antes > 0, area, arcada) if malos else None
    if arco is not None:
        diente = np.nan_to_num(1 / (1 + np.exp(-(arco.altura - ALTURA_DE_DIENTE_MM)
                                               / DUDA_ALTURA_MM)), nan=0.0)
        if seguridad is not None:
            diente = diente * _se_lo_cree(antes, arco.s, area, len(diente), seguridad)
        alto = diente[np.clip((arco.s / TRAMO_MM).astype(int), 0, len(diente) - 1)]
        # Un número que falta, pintado sobre el reborde, se borra. A veces basta con eso.
        for c in prohibidos:
            v = antes == c
            if v.any() and np.average(alto[v], weights=area[v] + 1e-9) < 0.5:
                antes[v] = 0
        malos = cuadrantes_que_no_cuadran(tamano(antes), denticion, arcada, tallas)
    # También los trozos sueltos con un número que falta. Un diente entero que está ahí, no: si
    # la lista no lo explica, se deja como lo ve el modelo y decide una persona.
    grande = tamano(antes)
    trozos = [c for c in prohibidos if grande.get(c, 0.0) < area_minima(c, tallas)]
    quietas = np.where(np.isin(antes, trozos), 0, antes)
    contables = cuadrantes_contables(denticion, arcada)
    presentes = [c for c in codigos_de_arcada(arcada)
                 if denticion.estado(c) is EstadoPieza.PRESENTE]
    fuera, talla, contradichos = quietas, 1.0, set[int]()
    seguidos = malos & contables
    if arco is not None and seguidos:
        talla = _talla(antes, arco.s, area, presentes, tallas)
        while seguidos:
            fuera = _sigue_la_lista(antes, quietas, seguidos, arco, diente, area, denticion,
                                    arcada, talla, pesos, tallas, seguridad)
            sobra = {q for q in seguidos if _hay_un_diente(
                tri, area, (antes // 10 == q) & (fuera == 0) & (alto > 0.5))}
            if not sobra:
                break
            seguidos, contradichos, fuera = seguidos - sobra, contradichos | sobra, quietas
    final = tamano(fuera)
    faltan = tuple(c for c in presentes
                   if c // 10 in seguidos and final.get(c, 0.0) < area_minima(c, tallas))
    return Colocacion(fuera.astype(etiquetas.dtype),
                      tuple(sorted(seguidos)) if arco is not None else (), faltan,
                      tuple(sorted(contradichos)), tuple(sorted(malos - contables)), talla)
