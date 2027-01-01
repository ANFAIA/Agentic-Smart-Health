"""Resolver un frame hasta el canonico: que significa recorrer el grafo de registraciones.

El grafo se recorre como NO DIRIGIDO —una registracion `A -> B` tambien coloca lo que
esta en `B` respecto de `A`— y hasta ahora el formato no decia lo unico que hace falta
para hacerlo bien: que cruzar una arista al reves es **invertir su matriz**, en que orden
se componen dos saltos, y que hacer cuando hay dos caminos que no coinciden.

⚠️ **Dos caminos que discrepan no se promedian ni se eligen en silencio.** Es exactamente
el caso que la disciplina del formato prohibe: dos cosas que no son iguales pareciendo
iguales. Se elige uno de forma determinista —el mas corto, y a igualdad el de ids menores,
como convencion reproducible— y la
discrepancia se DECLARA como aviso en vez de esconderse en la media. Elegir menos
saltos es una convencion reproducible, no una garantia de menor incertidumbre.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, TypeAlias

if TYPE_CHECKING:
    from uos.manifiesto import Manifest, Registration

#: Una registracion y si se cruza al reves.
Salto: TypeAlias = "tuple[Registration, bool]"

#: Umbral algebraico sobre coeficientes de matrices, NO una distancia ni un TRE.
#: Mezcla entradas rotacionales y traslacionales; solo detecta poses discrepantes.
TOLERANCIA_COEFICIENTES = 1e-3
# Alias conservado para consumidores existentes; el nombre antiguo era incorrecto.
TOLERANCIA_MM = TOLERANCIA_COEFICIENTES
#: Cuanto se puede apartar de un giro la parte rotacional de una matriz. Un giro escrito con tres
#: decimales se queda en 1,73e-3; una escala del 0,1 %, que son 0,1 mm en una arcada, llega a 2e-3.
TOLERANCIA_RIGIDEZ = 2e-3


#: Cuantos saltos se prueban, como mucho, buscando los caminos de un frame. Con doce frames unidos
#: todos con todos hay millones de caminos, y el validador abre ficheros que nadie ha mirado.
TOPE_SALTOS = 20_000


def _vecinos(m: Manifest) -> dict[str, list[tuple[str, Salto]]]:
    """A que frames se llega desde cada uno con una sola registracion."""
    vecinos: dict[str, list[tuple[str, Salto]]] = defaultdict(list)
    for r in m.registrations:
        vecinos[r.source_frame].append((r.target_frame, (r, False)))
        vecinos[r.target_frame].append((r.source_frame, (r, True)))
    return vecinos


def conectados(m: Manifest) -> set[str]:
    """Los frames desde los que se llega al canonico."""
    vecinos, vistos = _vecinos(m), {m.canonical_frame.id}
    pila = [m.canonical_frame.id]
    while pila:
        for otro, _ in vecinos[pila.pop()]:
            if otro not in vistos:
                vistos.add(otro)
                pila.append(otro)
    return vistos


def caminos_al_canonico(m: Manifest, frame: str) -> tuple[list[list[Salto]], bool]:
    """Los caminos SIMPLES de `frame` al canonico, y si estan todos (`TOPE_SALTOS`).

    Sin repetir frame, que es lo que hace que la lista sea finita: un ciclo no aporta un
    camino nuevo, aporta el mismo camino con una vuelta de mas.
    """
    canonico, vecinos = m.canonical_frame.id, _vecinos(m)
    if frame == canonico:
        return [[]], True
    salida: list[list[Salto]] = []
    camino: list[Salto] = []
    visitados = {frame}
    pila = [(frame, iter(vecinos[frame]))]
    saltos = 0
    while pila:
        aqui, quedan = pila[-1]
        siguiente = next(quedan, None)
        if siguiente is None:
            pila.pop()
            visitados.discard(aqui)
            if camino:
                camino.pop()
            continue
        saltos += 1
        if saltos > TOPE_SALTOS:
            return salida, False
        hacia, salto = siguiente
        if hacia == canonico:
            salida.append([*camino, salto])
        elif hacia not in visitados:
            visitados.add(hacia)
            camino.append(salto)
            pila.append((hacia, iter(vecinos[hacia])))
    return salida, True


def _matriz(camino: list[Salto]):
    """La composicion del camino, como matriz 4x4 fila-mayor.

    `transform_4x4_row_major` lleva puntos de `source` a `target` con los puntos como
    vectores columna, o sea `p_target = T . p_source`. Encadenar `F -> A -> C` es por
    tanto `T_AC . T_FA`: el primer salto se aplica primero, asi que va a la DERECHA.
    """
    import numpy as np

    acumulada = np.eye(4, dtype=np.float64)
    for reg, invertida in camino:
        t = np.asarray(reg.transform_4x4_row_major, dtype=np.float64).reshape(4, 4)
        acumulada = (np.linalg.inv(t) if invertida else t) @ acumulada
    return acumulada


def _ids(camino: list[Salto]) -> list[str]:
    return [r.id for r, _ in camino]


def resuelve_al_canonico(m: Manifest, frame: str) -> list[float] | None:
    """La transformada que lleva puntos de `frame` al canonico, o `None` si no conecta.

    Determinista: el camino con MENOS aristas, y a igualdad el de la secuencia de ids mas
    pequeña. Esta convencion evita depender del orden de iteracion, pero no selecciona
    el camino de menor incertidumbre: no se propagan covarianzas.
    """
    canonico, vecinos = m.canonical_frame.id, _vecinos(m)
    # Por capas: de cada frame, el mejor camino con ese numero de aristas.
    capa: dict[str, list[Salto]] = {frame: []}
    vistos = {frame}
    while capa and canonico not in capa:
        siguiente: dict[str, list[Salto]] = {}
        for aqui, camino in capa.items():
            for hacia, salto in vecinos[aqui]:
                nuevo = [*camino, salto]
                if hacia not in vistos and (
                        hacia not in siguiente or _ids(nuevo) < _ids(siguiente[hacia])):
                    siguiente[hacia] = nuevo
        vistos |= siguiente.keys()
        capa = siguiente
    return [float(x) for x in _matriz(capa[canonico]).ravel()] if canonico in capa else None


def discrepancia_maxima(m: Manifest, frame: str) -> tuple[float | None, bool]:
    """Maxima diferencia absoluta de coeficientes entre los caminos, y si se han mirado todos.

    No es distancia espacial, ni tiene unidades fisicas uniformes. `None` cuando hay
    un camino o ninguno: no hay nada que comparar.
    """
    import numpy as np

    caminos, todos = caminos_al_canonico(m, frame)
    if len(caminos) < 2:
        return None, todos
    matrices = np.array([_matriz(c) for c in caminos])
    return float((matrices.max(axis=0) - matrices.min(axis=0)).max()), todos
