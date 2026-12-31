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

# Qué parte de cada diente, la más alejada del otro, no cambia nunca de número.
PUNTA_FIJA = 0.4

# Por debajo de esto dos números se rozan y no hay frontera que mover, en mm.
CONTACTO_MINIMO_MM = 2.0

# Un corte vale si de media va por un surco (`frontera.UMBRAL_PLIEGUE`), con la mitad de su largo
# dentro, y si va mejor que la frontera de antes.
MITAD_EN_SURCO = 0.5
MEJORA_MINIMA = 0.15

# Dos trozos sin surco entre ellos son el mismo diente si juntos no pasan de esto por el ancho de
# tabla del mayor. Dos vecinos de verdad suman como poco 1,6 (una segunda premolar y una muela).
CABEN_EN_UNO = 1.35

# La frontera entre dos dientes mide entre 8 y 25 mm. Una más larga va a trompicones por encima de
# una corona, y conviene que alguien la mire.
FRONTERA_LARGA_MM = 35.0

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
    coste = frontera._entero(dual * np.exp(-frontera.PESO_PLIEGUE * np.clip(en_surco, 0.0, 4.0)),
                             float(np.median(dual)) or 1.0)
    parejas: dict[tuple[int, int], dict[str, Any]] = {}
    for _ in range(PASADAS):
        for a, b in _se_tocan(salida, aristas):
            hecho = _una_pareja(pos, salida, aristas, dual, en_surco, coste, a, b)
            if hecho is None:
                continue
            previo = parejas.get((a, b))
            if previo and hecho["action"] == "kept" and previo["action"] == "cut":
                hecho = {**previo, "review": hecho["review"]}  # ya estaba en su sitio
            elif previo:
                hecho["moved"] += previo["moved"]
                hecho["crease_before"] = previo["crease_before"]
            parejas[a, b] = hecho
    return salida, list(parejas.values())


def _una_pareja(
    pos: np.ndarray, salida: np.ndarray, aristas: np.ndarray, dual: np.ndarray,
    en_surco: np.ndarray, coste: np.ndarray, a: int, b: int,
) -> dict[str, Any] | None:
    """Reparte `a` y `b` en `salida`, o los deja como están. `None` si solo se rozan."""
    lados = salida[aristas]
    dentro = np.isin(lados, (a, b)).all(axis=1)
    cruza = dentro & (lados[:, 0] != lados[:, 1])
    largo = float(dual[cruza].sum())
    if largo < CONTACTO_MINIMO_MM:
        return None
    antes = float(np.average(en_surco[cruza], weights=dual[cruza]))
    suyos = np.flatnonzero(np.isin(salida, (a, b)))
    nodo = np.full(len(salida), -1, dtype=np.int64)
    nodo[suyos] = np.arange(len(suyos))
    i, j = nodo[aristas[dentro]].T
    es_a = salida[suyos] == a

    # Las dos puntas, a lo largo de la línea que une los dos centros.
    rumbo = pos[suyos[~es_a]].mean(axis=0) - pos[suyos[es_a]].mean(axis=0)
    x = pos[suyos] @ (rumbo / max(float(np.linalg.norm(rumbo)), 1e-12))
    punta_a = es_a & (x <= np.quantile(x[es_a], PUNTA_FIJA))
    punta_b = ~es_a & (x >= np.quantile(x[~es_a], 1.0 - PUNTA_FIJA))
    lado = frontera._corte_minimo(
        len(suyos), i, j, coste[dentro], np.flatnonzero(punta_a),
        np.where(punta_b, float(frontera._CAPACIDAD_INFINITA), 0.0))

    corta = lado[i] != lado[j]
    despues, parte = float("-inf"), 0.0
    if corta.any():
        peso, por = dual[dentro][corta], en_surco[dentro][corta]
        despues = float(np.average(por, weights=peso))
        parte = float(peso[por >= frontera.UMBRAL_PLIEGUE].sum() / peso.sum())
    hecho: dict[str, Any] = {
        "pair": [a, b], "action": "kept", "crease_before": round(antes, 2), "crease_after": None,
        "moved": 0, "review": largo > FRONTERA_LARGA_MM,
    }
    mayor = a if 2 * int(es_a.sum()) >= len(es_a) else b
    ancho = float(np.ptp(np.quantile(x, [0.02, 0.98])))
    if (despues >= frontera.UMBRAL_PLIEGUE and parte >= MITAD_EN_SURCO
            and despues > antes + MEJORA_MINIMA):
        salida[suyos] = np.where(lado, a, b)
        hecho |= {"action": "cut", "crease_after": round(despues, 2),
                  "moved": int((lado != es_a).sum()), "review": False}
    elif (max(antes, despues) < frontera.UMBRAL_PLIEGUE
          and ancho <= CABEN_EN_UNO * float(ancho_admitido(mayor) or 0.0)):
        salida[suyos] = mayor
        hecho |= {"action": "joined", "kept_code": mayor, "review": True,
                  "moved": min(int(es_a.sum()), int((~es_a).sum()))}
    return hecho


def _se_tocan(etq: np.ndarray, aristas: np.ndarray) -> list[tuple[int, int]]:
    """Las parejas de números con alguna arista en común."""
    lados = np.sort(etq[aristas], axis=1)
    pares = np.unique(lados[(lados[:, 0] > 0) & (lados[:, 0] != lados[:, 1])], axis=0)
    return [(int(a), int(b)) for a, b in pares]
