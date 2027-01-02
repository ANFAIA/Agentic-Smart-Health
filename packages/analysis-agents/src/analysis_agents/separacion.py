"""Que cada diente del escaneo sea uno solo: la frontera entre dos vecinos, en su surco.

**Qué falla sin esto.** El modelo le pone un número a cada punto, y la frontera entre dos dientes
cae a veces en mitad de una corona: media muela lleva su número y la otra media, el de la vecina.
Todo lo de detrás lo hereda: el fichero de ese diente sale partido, y el CBCT reparte la raíz
entre los dos números.

**Qué se hace.** Entre dos coronas hay un surco que da la vuelta al contacto. Para cada pareja de
números que se tocan se dejan fijas las dos puntas de fuera, y lo de en medio se reparte por el
corte más barato, con el surco casi gratis. Es el mismo corte mínimo que lleva el margen de la
encía al pliegue (`frontera.ancla_al_pliegue`), y como aquel **sabe declinar**: si el corte no cae
en un surco, la frontera se queda donde estaba.

**Entre dos surcos, el de cerca y el recto.** Con un número encima de dos dientes hay dos sitios
donde cortar, y una muela tiene además su fisura. Se coge el que menos superficie cambia de número;
si ese corre a lo largo de la arcada va por una fisura, y se prueba el otro.

**Y puede que no haya dos dientes.** Donde falta una pieza el modelo cuenta posiciones, y le pone el
número que falta a un trozo de la de al lado. Si los dos trozos juntos caben en un solo diente, lo
son, aunque haya un surco entre ellos: es la fisura de la muela. Delante no hay fisuras, y ahí un
surco sí separa dos dientes.

No corrige la numeración: eso es de `colocacion`, con la lista de piezas del paciente. De dónde sale
cada umbral, y qué da en las arcadas con etiqueta de experto: `docs/research/dientes-partidos.md`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from analysis_agents import frontera
from analysis_agents.dental import ancho_admitido
from analysis_agents.margen_metricas import area_por_vertice

# Qué parte de cada diente, la más alejada del otro, no cambia nunca de número.
PUNTA_FIJA = 0.4

# Por debajo de esto dos números se rozan y no hay frontera que mover, en mm.
CONTACTO_MINIMO_MM = 2.0

# Lo que cuesta que un vértice cambie de diente, en mm de frontera por mm² de superficie. Decide
# entre dos surcos: con un número encima de dos dientes, el corte más barato puede ser el que le
# da al vecino una corona entera.
PESO_AREA = 0.05

# La frontera entre dos dientes cruza la arcada. Una que corre a lo largo de ella más de esto, en
# mm, va por la fisura de una muela y la parte en dos.
RECTA_MM = 2.0

# Un corte vale si de media va por un surco (`frontera.UMBRAL_PLIEGUE`), con la mitad de su largo
# dentro, y si va mejor que la frontera de antes.
MITAD_EN_SURCO = 0.5
MEJORA_MINIMA = 0.15

# Dos trozos son el mismo diente si juntos no pasan de esto por el ancho medio de tabla de sus dos
# números. Dos vecinos de verdad miden unas dos veces ese ancho, y los más apretados, 1,4.
CABEN_EN_UNO = 1.35

# Por debajo de esto tampoco se ve sitio para dos dientes, y conviene que alguien lo mire. Ni si uno
# de los dos no llega a esta parte de su ancho de tabla, que es lo que mide media muela.
SITIO_PARA_DOS = 1.5
ANCHO_DE_DIENTE = 0.6

# La frontera entre dos dientes mide de 8 a 25 mm y corre a lo largo de la arcada menos de 4. Si la
# que queda es más larga o corre más, va por encima de una corona y conviene que alguien la mire.
FRONTERA_LARGA_MM = 30.0
CORRE_MUCHO_MM = 5.0

# Mover una frontera cambia dónde empieza la siguiente, así que se repasa una vez.
PASADAS = 2

# Dos vecinos de verdad no se llevan más de esto en ancho, cada uno en veces el suyo de tabla y en
# logaritmo: 1,57 veces. Se mide en los últimos mm de la corona, que es donde la etiqueta no se
# desborda por la encía. Dos números más lejos de `VECINOS_MM` no son vecinos: falta algo en medio.
DESIGUALES = 0.45
PUNTA_MM = 3.5
VECINOS_MM = 15.0
MINIMO_DE_VERTICES = 100


def separa_piezas(
    pos: np.ndarray, tri: np.ndarray, etq: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """`(etiquetas, parejas)`. La encía no se toca: solo cambian vértices de un diente a otro.

    `parejas` dice qué ha pasado con cada dos números que se tocaban: `cut` (la frontera se ha ido
    al surco), `joined` (eran trozos de un diente y se quedan con `kept_code`) o `kept` (como
    estaba). `review` marca las que tiene que mirar una persona, y `narrow` aquellas en las que no
    hay sitio para dos dientes.
    """
    pos, tri = np.asarray(pos, np.float64), np.asarray(tri, np.int64)
    salida = np.asarray(etq, np.int64).copy()
    c = frontera.concavidad(pos, tri)
    surco = c / max(float(np.abs(c).mean()), 1e-12)
    aristas, dual = frontera._aristas_con_dual(pos, tri)
    en_surco = 0.5 * (surco[aristas[:, 0]] + surco[aristas[:, 1]])
    medida = float(np.median(dual)) or 1.0
    coste = frontera._entero(
        dual * np.exp(-frontera.PESO_PLIEGUE * np.clip(en_surco, 0.0, 4.0)), medida)
    cambiar = frontera._entero(PESO_AREA * area_por_vertice(pos, tri), medida)
    parejas: dict[tuple[int, int], dict[str, Any]] = {}
    for _ in range(PASADAS):
        for a, b in _se_tocan(salida, aristas):
            hecho = _una_pareja(pos, salida, aristas, dual, en_surco, coste, cambiar, a, b)
            if hecho is None:
                continue
            previo = parejas.get((a, b))
            if previo and hecho["action"] == "kept" and previo["action"] == "cut":
                hecho = previo  # ya estaba en su sitio
            elif previo:
                hecho["moved"] += previo["moved"]
                hecho["crease_before"] = previo["crease_before"]
            parejas[a, b] = hecho
    for (a, b), hecho in parejas.items():
        hecho["narrow"], mala = _como_queda(pos, salida, aristas, dual, en_surco, a, b)
        hecho["review"] = hecho["action"] == "joined" or hecho["narrow"] or mala
    return salida, list(parejas.values())


def desiguales(pos: np.ndarray, etq: np.ndarray) -> list[tuple[int, int]]:
    """Las parejas de vecinos en las que una corona es mucho más ancha que la otra para lo que son.

    Ve lo que el surco no puede ver. Si la frontera se ha ido a la fisura de una muela, los dos
    trozos quedan separados por un surco y parecen dos dientes, pero uno mide de más y otro de
    menos. Pasa igual con un número que abarca dos dientes, con uno puesto sobre la encía y donde
    los números van corridos. No dice cuál de las cuatro cosas es.
    """
    pos, etq = np.asarray(pos, np.float64), np.asarray(etq, np.int64)
    cuales, cuantos = np.unique(etq[etq > 0], return_counts=True)
    # De la 18 a la 28, o de la 48 a la 38.
    fila = sorted((int(q) for q, n in zip(cuales, cuantos, strict=True)
                   if n > MINIMO_DE_VERTICES and ancho_admitido(q)),
                  key=lambda q: 8 - q % 10 if q // 10 in (1, 4) else 7 + q % 10)
    if len(fila) < 4 or not (etq == 0).any():
        return []  # sin arco o sin encía no se sabe hacia dónde se muerde
    centros = np.stack([pos[etq == q].mean(axis=0) for q in fila])
    morder = np.linalg.svd(centros - centros.mean(axis=0))[2][2]
    morder = morder * np.sign((pos[etq > 0].mean(axis=0) - pos[etq == 0].mean(axis=0)) @ morder)
    puntas = []
    for q in fila:
        suyos = pos[etq == q]
        alto = suyos @ morder
        puntas.append(suyos[alto >= np.quantile(alto, 0.98) - PUNTA_MM])
    centros = np.stack([p.mean(axis=0) for p in puntas])
    anchos = []
    for k, (q, p) in enumerate(zip(fila, puntas, strict=True)):
        rumbo = centros[min(k + 1, len(fila) - 1)] - centros[max(k - 1, 0)]
        rumbo = rumbo - (rumbo @ morder) * morder
        x = p @ (rumbo / max(float(np.linalg.norm(rumbo)), 1e-12))
        anchos.append(float(np.ptp(np.quantile(x, [0.01, 0.99]))) / (ancho_admitido(q) or 1.0))
    distinto = np.abs(np.diff(np.log(np.maximum(anchos, 1e-3))))
    cerca = np.linalg.norm(np.diff(centros, axis=0), axis=1) < VECINOS_MM
    return [(fila[k], fila[k + 1]) for k in np.flatnonzero((distinto >= DESIGUALES) & cerca)]


def _una_pareja(
    pos: np.ndarray, salida: np.ndarray, aristas: np.ndarray, dual: np.ndarray,
    en_surco: np.ndarray, coste: np.ndarray, cambiar: np.ndarray, a: int, b: int,
) -> dict[str, Any] | None:
    """Reparte `a` y `b` en `salida`, o los deja como están. `None` si solo se rozan."""
    lados = salida[aristas]
    dentro = np.isin(lados, (a, b)).all(axis=1)
    if dual[dentro & (lados[:, 0] != lados[:, 1])].sum() < CONTACTO_MINIMO_MM:
        return None
    suyos = np.flatnonzero(np.isin(salida, (a, b)))
    nodo = np.full(len(salida), -1, dtype=np.int64)
    nodo[suyos] = np.arange(len(suyos))
    i, j = nodo[aristas[dentro]].T
    es_a, area = salida[suyos] == a, cambiar[suyos]

    # Las dos puntas, a lo largo de la línea que une los dos centros.
    rumbo = pos[suyos[~es_a]].mean(axis=0) - pos[suyos[es_a]].mean(axis=0)
    x = pos[suyos] @ (rumbo / max(float(np.linalg.norm(rumbo)), 1e-12))
    punta_a = np.flatnonzero(es_a & (x <= np.quantile(x[es_a], PUNTA_FIJA)))
    punta_b = ~es_a & (x >= np.quantile(x[~es_a], 1.0 - PUNTA_FIJA))

    def corta(precio: np.ndarray) -> np.ndarray:
        return frontera._corte_minimo(
            len(suyos), i, j, coste[dentro], punta_a,
            np.where(punta_b, frontera._CAPACIDAD_INFINITA, np.where(es_a, 0, precio)),
            np.where(es_a, precio, 0))

    def mide(lado: np.ndarray) -> tuple[float, float, float]:
        return _como_es(lado[i] != lado[j], dual[dentro], en_surco[dentro], (x[i] + x[j]) / 2)

    def vale(surco: float, parte: float) -> bool:
        return surco >= frontera.UMBRAL_PLIEGUE and parte >= MITAD_EN_SURCO

    antes = mide(es_a)[0]
    lado = corta(area)
    surco, parte, corre = mide(lado)
    if corre > RECTA_MM:
        # Va a lo largo de una muela. Se prueba el surco más barato, esté donde esté, y se coge si
        # es recto y el que crece sigue siendo un solo diente. El precio no es cero para que un
        # trozo suelto, que no toca ninguna punta, se quede con su número.
        otro = corta(np.ones_like(area))
        s, p, r = mide(otro)
        crece, n = (otro, a) if area[otro].sum() > area[es_a].sum() else (~otro, b)
        if vale(s, p) and r <= RECTA_MM and _dientes(x[crece], n) <= CABEN_EN_UNO:
            lado, surco, parte = otro, s, p

    hecho: dict[str, Any] = {
        "pair": [a, b], "action": "kept", "crease_before": round(antes, 2), "crease_after": None,
        "moved": 0,
    }
    sin_surco = max(antes, surco) < frontera.UMBRAL_PLIEGUE
    queda = a if area[es_a].sum() >= area[~es_a].sum() else b
    if a // 10 == b // 10 and b % 10 == 8 and sin_surco:
        queda = a  # una muela del juicio sin surco que la separe es un trozo de la de delante
    # En una muela o una premolar, el surco entre los dos trozos puede ser su fisura.
    con_fisura = max(a % 10, b % 10) >= 4
    if _dientes(x, a, b) <= CABEN_EN_UNO and (con_fisura or sin_surco):
        salida[suyos] = queda
        return hecho | {"action": "joined", "kept_code": queda,
                        "moved": min(int(es_a.sum()), int((~es_a).sum()))}
    if vale(surco, parte) and surco > antes + MEJORA_MINIMA:
        salida[suyos] = np.where(lado, a, b)
        return hecho | {"action": "cut", "crease_after": round(surco, 2),
                        "moved": int((lado != es_a).sum())}
    return hecho


def _dientes(x: np.ndarray, *numeros: int) -> float:
    """Cuántos dientes de ancho ocupa `x`, sin sus puntos más sueltos: en veces el ancho medio de
    tabla de esos números."""
    tabla = sum(ancho_admitido(q) or 0.0 for q in numeros) / len(numeros)
    ancho = float(np.ptp(np.quantile(x, [0.02, 0.98]))) if len(x) else 0.0
    return ancho / tabla if tabla else float("inf")


def _como_es(
    cruza: np.ndarray, largo: np.ndarray, en_surco: np.ndarray, x: np.ndarray,
) -> tuple[float, float, float]:
    """De una frontera: su surco medio, qué parte va por un surco y cuánto corre a lo largo de `x`.

    Lo último, en mm y sin el 20 % de cada extremo, que suele ir ya por la encía.
    """
    if not cruza.any():
        return float("-inf"), 0.0, 0.0
    largo, en_surco, x = largo[cruza], en_surco[cruza], x[cruza]
    orden = np.argsort(x)
    hasta = np.cumsum(largo[orden]) / largo.sum()
    desde, fin = x[orden][np.searchsorted(hasta, [0.2, 0.8])]
    parte = largo[en_surco >= frontera.UMBRAL_PLIEGUE].sum() / largo.sum()
    return float(np.average(en_surco, weights=largo)), float(parte), float(fin - desde)


def _como_queda(
    pos: np.ndarray, etq: np.ndarray, aristas: np.ndarray, dual: np.ndarray, en_surco: np.ndarray,
    a: int, b: int,
) -> tuple[bool, bool]:
    """Al final, entre `a` y `b`: si no hay sitio para dos dientes, y si la frontera que queda es
    demasiado larga o corre por la arcada, que es ir por encima de una corona."""
    cruza = (np.sort(etq[aristas], axis=1) == (a, b)).all(axis=1)
    if dual[cruza].sum() < CONTACTO_MINIMO_MM:
        return False, False
    de_a, de_b = etq == a, etq == b
    rumbo = pos[de_b].mean(axis=0) - pos[de_a].mean(axis=0)
    x = pos @ (rumbo / max(float(np.linalg.norm(rumbo)), 1e-12))
    corre = _como_es(cruza, dual, en_surco, x[aristas].mean(axis=1))[2]
    justo = (_dientes(x[de_a | de_b], a, b) < SITIO_PARA_DOS
             or min(_dientes(x[de_a], a), _dientes(x[de_b], b)) < ANCHO_DE_DIENTE)
    return justo, float(dual[cruza].sum()) > FRONTERA_LARGA_MM or corre > CORRE_MUCHO_MM


def _se_tocan(etq: np.ndarray, aristas: np.ndarray) -> list[tuple[int, int]]:
    """Las parejas de números con alguna arista en común."""
    lados = np.sort(etq[aristas], axis=1)
    pares = np.unique(lados[(lados[:, 0] > 0) & (lados[:, 0] != lados[:, 1])], axis=0)
    return [(int(a), int(b)) for a, b in pares]
