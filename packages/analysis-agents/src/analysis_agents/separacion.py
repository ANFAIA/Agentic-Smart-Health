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

**Y si no hay surco, puede que no haya dos dientes.** Donde falta una pieza el modelo cuenta
posiciones, y le pone el número que falta a un trozo de la de al lado. Si los dos trozos juntos
caben en un solo diente, se quedan con el número del mayor.

No corrige la numeración: eso es de `colocacion`, con la lista de piezas del paciente. Los umbrales
se eligieron en 61 arcadas y se midió en otras 98: `docs/research/dientes-partidos.md`.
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

# Dos trozos sin surco entre ellos son el mismo diente si juntos no pasan de esto por el ancho de
# tabla del que se queda. Dos vecinos de verdad suman como poco 1,6 (segunda premolar y muela).
CABEN_EN_UNO = 1.35

# La frontera entre dos dientes mide de 8 a 25 mm y corre a lo largo de la arcada menos de 4. Si la
# que queda es más larga o corre más, va por encima de una corona y conviene que alguien la mire.
FRONTERA_LARGA_MM = 30.0
CORRE_MUCHO_MM = 5.0

# Mover una frontera cambia dónde empieza la siguiente, así que se repasa una vez.
PASADAS = 2


def separa_piezas(
    pos: np.ndarray, tri: np.ndarray, etq: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """`(etiquetas, parejas)`. La encía no se toca: solo cambian vértices de un diente a otro.

    `parejas` dice qué ha pasado con cada dos números que se tocaban: `cut` (la frontera se ha ido
    al surco), `joined` (eran trozos de un diente y se quedan con `kept_code`) o `kept` (como
    estaba). `review` marca las que tiene que mirar una persona.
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
        hecho["review"] = hecho["action"] == "joined" or _por_encima_de_una_corona(
            pos, salida, aristas, dual, en_surco, a, b)
    return salida, list(parejas.values())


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

    def ancho(quien: np.ndarray) -> float:
        return float(np.ptp(np.quantile(x[quien], [0.02, 0.98])))

    def vale(surco: float, parte: float) -> bool:
        return surco >= frontera.UMBRAL_PLIEGUE and parte >= MITAD_EN_SURCO

    antes = mide(es_a)[0]
    lado = corta(area)
    surco, parte, corre = mide(lado)
    if corre > RECTA_MM:
        # Va a lo largo de una muela. Se prueba el surco más barato, esté donde esté, y se coge si
        # es recto y el que crece sigue siendo un solo diente.
        otro = corta(np.zeros_like(area))
        s, p, r = mide(otro)
        crece, n = (otro, a) if area[otro].sum() > area[es_a].sum() else (~otro, b)
        if vale(s, p) and r <= RECTA_MM and ancho(crece) <= CABEN_EN_UNO * (ancho_admitido(n) or 0):
            lado, surco, parte = otro, s, p

    hecho: dict[str, Any] = {
        "pair": [a, b], "action": "kept", "crease_before": round(antes, 2), "crease_after": None,
        "moved": 0,
    }
    queda = a if area[es_a].sum() >= area[~es_a].sum() else b
    if a // 10 == b // 10 and b % 10 == 8:
        queda = a  # una muela del juicio sin surco que la separe es un trozo de la de delante
    if vale(surco, parte) and surco > antes + MEJORA_MINIMA:
        salida[suyos] = np.where(lado, a, b)
        hecho |= {"action": "cut", "crease_after": round(surco, 2),
                  "moved": int((lado != es_a).sum())}
    elif (max(antes, surco) < frontera.UMBRAL_PLIEGUE
          and ancho(np.ones_like(es_a)) <= CABEN_EN_UNO * (ancho_admitido(queda) or 0)):
        salida[suyos] = queda
        hecho |= {"action": "joined", "kept_code": queda,
                  "moved": min(int(es_a.sum()), int((~es_a).sum()))}
    return hecho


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


def _por_encima_de_una_corona(
    pos: np.ndarray, etq: np.ndarray, aristas: np.ndarray, dual: np.ndarray, en_surco: np.ndarray,
    a: int, b: int,
) -> bool:
    """¿La frontera que ha quedado entre `a` y `b` es demasiado larga o corre por la arcada?"""
    cruza = (np.sort(etq[aristas], axis=1) == (a, b)).all(axis=1)
    if not cruza.any():
        return False
    rumbo = pos[etq == b].mean(axis=0) - pos[etq == a].mean(axis=0)
    x = pos[aristas].mean(axis=1) @ (rumbo / max(float(np.linalg.norm(rumbo)), 1e-12))
    corre = _como_es(cruza, dual, en_surco, x)[2]
    return float(dual[cruza].sum()) > FRONTERA_LARGA_MM or corre > CORRE_MUCHO_MM


def _se_tocan(etq: np.ndarray, aristas: np.ndarray) -> list[tuple[int, int]]:
    """Las parejas de números con alguna arista en común."""
    lados = np.sort(etq[aristas], axis=1)
    pares = np.unique(lados[(lados[:, 0] > 0) & (lados[:, 0] != lados[:, 1])], axis=0)
    return [(int(a), int(b)) for a, b in pares]
