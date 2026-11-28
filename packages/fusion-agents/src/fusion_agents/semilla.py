"""Cuánto depende de la semilla la pose del camino clásico: declarado, sin cambiar la pose.

**El camino clásico** es el registro de las series densas: `nubes_para_registro` submuestrea
4000 vértices del escaneo y el objetivo, el árbitro elige el umbral del objetivo registrando
una vez por candidato, y `icp` registra desde la identidad, en tres escalas, las dos primeras
sobre submuestras. Todo ese azar sale de una semilla, y el pipeline usa siempre la 0
(`SEMILLA_CLASICA`): ni `nubes_para_registro` ni el `icp` del agente reciben otra.

**Por qué se declara.** En el caso B la medida 3 (`docs/research/registro-navaja-arranques.md`
§9.2) registró 20 veces desde cero con 20 semillas: 7 dan una pose a más de 5 mm de mediana
de la de la semilla 0, y las demás quedan a 0,3–2,1 mm (mediana de las coronas) de esa pose.
El residuo sobre los puntos con pareja, el que da la confianza (`rms_overlap_mm`), no lo ve:
0,63–0,70 mm en todas, vueltas incluidas (el `rms_mm` de toda la nube sí las separa, pero no
entra en la confianza). Es el mismo diagnóstico que la medida 1: la pose de ese camino no está
fijada por los datos. Lo honesto no es cambiar la pose (los registros guardados dejarían de ser
reproducibles y no hay verdad con que elegir otra), es **decirlo**, como `por_cortes` ya dice
cuánto se mueve su pose con el umbral y con el arranque.

**Qué hace.** `prepara_clasico` prepara las nubes **exactamente** como antes y, con
`mide_semilla` (por defecto), registra además `N_SEMILLAS_DISPERSION` veces con las semillas
`SEMILLA_CLASICA + 1 … + 8`, cada una en los mismos dos sitios que la medida 3: el submuestreo
de `nubes_para_registro` (y el ICP del árbitro) y el `icp` final. Compara cada pose con la que
devuelve el pipeline, vértice a vértice, y deja en `informe["seed_spread_mm"]` la mediana, el
máximo y la altura de todos esos desplazamientos juntos, cuántas semillas dan una pose a más
de `VUELTA_SEMILLA_MM` (la regla de la mediana de la medida 3) y cuántas no convergen.

**Lo que no cambia.** Lo que se devuelve (`origen`, `destino`, el resto del informe) es lo
mismo con la medida y sin ella: los registros de más usan cada uno su propio generador y no
tocan ninguna entrada. La pose la sigue calculando el `GeometricFusionAgent` sobre esas dos
nubes, así que es la misma bit a bit, y la confianza también.

⚠️ **Es precisión, no exactitud.** Ocho semillas que caen todas en la misma pose errónea dan
una dispersión pequeña: lo que comparten todas las poses no se ve.

⚠️ **Solo vale para el `icp` por defecto.** Las semillas repiten `icp`; si el agente registrara
con otro registrador, la dispersión compararía dos algoritmos. Por eso `prepara_clasico` no mide
con otro y lo dice (`sin_dispersion_semilla`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any

import numpy as np

from fusion_agents import registration as _registration
from fusion_agents.preparacion import nubes_para_registro
from fusion_agents.registration import Registrar, RegistrationResult, icp, quaternion_to_matrix

# La semilla del camino clásico en el pipeline. `prepara_clasico` la pasa explícita a
# `nubes_para_registro`; el `icp` del agente (y el del árbitro) la reciben por su valor por
# defecto, que nadie cambia, y un test comprueba que ese defecto es este. Las de la medida son
# las siguientes.
SEMILLA_CLASICA = 0

# Cuántos registros de más. Son tantos como arranques mide `por_cortes`, y en el caso B cada
# uno cuesta unos 2 s (medida 3): unos 16 s por caso denso.
N_SEMILLAS_DISPERSION = 8

# Una semilla cuya pose deja la MEDIANA del desplazamiento por encima de esto es una vuelta.
# Es `VUELTA_MM` de `scripts/precision_registro.py` aplicado a la mediana, como la regla de
# vuelta de la medida 3 (`registro-navaja-arranques.md` §3.5); allí se aplica al máximo.
VUELTA_SEMILLA_MM = 5.0


def semillas_de_dispersion(semilla_base: int = SEMILLA_CLASICA) -> tuple[int, ...]:
    """Las semillas de la medida: las `N_SEMILLAS_DISPERSION` siguientes a la del pipeline."""
    return tuple(range(semilla_base + 1, semilla_base + 1 + N_SEMILLAS_DISPERSION))


def poblacion(
    vertices: np.ndarray, etiquetas: np.ndarray | None
) -> tuple[np.ndarray, str, str | None]:
    """`(puntos, "crown" | "all", motivo)`: sobre qué vértices del escaneo se mide.

    Las coronas (FDI > 0) si hay etiquetas de **ese** escaneo y alguna es de diente; si no,
    todos los vértices, encía incluida, y `motivo` dice por qué. En el camino clásico nadie
    comprueba antes la longitud de las etiquetas, así que se comprueba aquí."""
    V = np.asarray(vertices, dtype=np.float64)
    if etiquetas is None:
        return V, "all", "sin etiquetas FDI del escáner"
    etq = np.asarray(etiquetas)
    if len(etq) != len(V):
        return V, "all", (f"las etiquetas del escáner ({len(etq)}) no corresponden a sus "
                          f"{len(V)} vértices")
    corona = etq > 0
    if not corona.any():
        return V, "all", "ninguna etiqueta del escáner es de diente"
    return V[corona], "crown", None


def _mueve(r: RegistrationResult, X: np.ndarray) -> np.ndarray:
    """`X` con la pose de `r`, por el mismo cuaternión que guarda el pipeline."""
    return X @ quaternion_to_matrix(r.rotation).T + np.asarray(r.translation, dtype=np.float64)


def dispersion_semilla(
    campo: dict[str, np.ndarray],
    vertices: np.ndarray,
    origen: np.ndarray,
    destino: np.ndarray,
    *,
    arcada: str | None,
    hu: np.ndarray | None = None,
    plano: float | None = None,
    dos_arcadas: bool = False,
    corona_origen: np.ndarray | None = None,
    etiquetas: np.ndarray | None = None,
    semillas: Sequence[int] | None = None,
    registrar: Registrar | None = None,
) -> dict[str, Any]:
    """`seed_spread_mm`: cuánto se mueve la pose del camino clásico con la semilla.

    La pose de referencia es la del pipeline: `registrar` (por defecto `icp`, el del agente)
    sobre `origen` y `destino`, las nubes que se devuelven. Solo tiene sentido con el `icp` por
    defecto, porque las semillas repiten `icp`: `registrar` existe para que los tests inyecten
    la referencia, y `prepara_clasico` no llama aquí con otro. Cada semilla `s` repite la
    preparación con `semilla=s` y el árbitro con `icp(seed=s)`, y registra con
    `icp(seed=s)`: lo que hace la medida 3 (`registra_b`). Con `s = SEMILLA_CLASICA` daría la
    referencia bit a bit.

    `median` y `max` son de todos los desplazamientos juntos (las semillas sobre los mismos
    vértices), **vueltas incluidas**, y `vertical` el mayor, entre semillas, del valor
    absoluto de la media de Δz; todo redondeado a 0,01 mm como `threshold_spread_mm`. Una
    semilla que no converge entra y se cuenta. `flips` cuenta las semillas cuya MEDIANA pasa
    de `VUELTA_SEMILLA_MM`. Lanza `ValueError` si el ICP no puede registrar (menos de tres
    puntos), igual que lo haría el agente."""
    X, nombre, motivo = poblacion(vertices, etiquetas)
    lista = list(semillas_de_dispersion() if semillas is None else semillas)
    referencia = _mueve((registrar or icp)(origen, destino), X)
    V = np.asarray(vertices)
    movidas, alturas, medianas, umbrales = [], [], [], []
    vueltas = sin_converger = 0
    for s in lista:
        o_s, d_s, inf_s = nubes_para_registro(
            campo, V, arcada=arcada, hu=hu, plano=plano, dos_arcadas=dos_arcadas,
            corona_origen=corona_origen, registrar=partial(icp, seed=s), semilla=s,
        )
        r = icp(o_s, d_s, seed=s)
        diferencia = _mueve(r, X) - referencia
        norma = np.linalg.norm(diferencia, axis=1)
        mediana = float(np.median(norma))
        movidas.append(norma)
        alturas.append(abs(float(diferencia[:, 2].mean())))
        medianas.append(round(mediana, 2))
        umbrales.append(inf_s.get("hu_objetivo"))
        vueltas += int(mediana > VUELTA_SEMILLA_MM)
        sin_converger += int(not r.converged)
    todas = np.concatenate(movidas)
    salida: dict[str, Any] = {
        "seeds": [int(s) for s in lista],
        "population": nombre,
        "n_vertices": int(len(X)),
        "median": round(float(np.median(todas)), 2),
        "max": round(float(todas.max()), 2),
        "vertical": round(max(alturas), 2),
        "flips": vueltas,
        "flip_median_mm": VUELTA_SEMILLA_MM,
        "not_converged": sin_converger,
        "per_seed_median": medianas,
        "per_seed_target_hu": umbrales,
    }
    if motivo is not None:
        salida["population_reason"] = motivo
    return salida


def prepara_clasico(
    campo: dict[str, np.ndarray],
    vertices: np.ndarray,
    *,
    arcada: str | None,
    hu: np.ndarray | None = None,
    plano: float | None = None,
    dos_arcadas: bool = False,
    corona_origen: np.ndarray | None = None,
    etiquetas: np.ndarray | None = None,
    mide_semilla: bool = True,
    registrar: Registrar | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """`(origen, destino, informe)` del camino clásico, como `IngestionPipeline` lo prepara.

    Las nubes son las de `nubes_para_registro(..., registrar=icp)` con la semilla del pipeline,
    exactamente como antes: `plano` existe solo para los fantasmas (el pipeline no lo pasa).
    Con `mide_semilla` se añade `informe["seed_spread_mm"]` (ver `dispersion_semilla`); si no
    se puede medir, `informe["sin_dispersion_semilla"]` dice por qué y el resto no cambia.
    Quien no quiera pagar los `N_SEMILLAS_DISPERSION` registros lo apaga. `registrar` es el
    del agente que registrará estas nubes (por defecto `icp`): da la pose de referencia. Si no
    es el `icp` por defecto, no se mide (las semillas repiten `icp` y compararían dos
    algoritmos) y `sin_dispersion_semilla` lo dice."""
    V = np.asarray(vertices)
    origen, destino, informe = nubes_para_registro(
        campo, V, arcada=arcada, hu=hu, plano=plano, dos_arcadas=dos_arcadas,
        corona_origen=corona_origen, registrar=icp, semilla=SEMILLA_CLASICA,
    )
    if mide_semilla and registrar is not None and registrar is not _registration.icp:
        informe["sin_dispersion_semilla"] = (
            "no se midió cuánto cambia la pose con la semilla: el agente no registra con el "
            "`icp` por defecto y la medida solo sabe repetir ese; el camino clásico varía con "
            "la semilla y puede dar la vuelta sin que el residuo lo note"
        )
    elif mide_semilla:
        try:
            informe["seed_spread_mm"] = dispersion_semilla(
                campo, V, origen, destino, arcada=arcada, hu=hu, plano=plano,
                dos_arcadas=dos_arcadas, corona_origen=corona_origen, etiquetas=etiquetas,
                registrar=registrar,
            )
        except Exception as exc:  # noqa: BLE001 — una medida de más nunca tumba la fusión
            # Fail-loud, never fail-fast (AGENTS.md): la medida es una declaración añadida y
            # la pose ya está calculada, así que cualquier fallo suyo se declara, no se lanza.
            informe["sin_dispersion_semilla"] = (
                f"no se pudo medir cuánto cambia la pose con la semilla "
                f"({type(exc).__name__}: {exc}): el camino "
                "clásico varía con ella y puede dar la vuelta sin que el residuo lo note"
            )
    return origen, destino, informe


def motivos(informe: Mapping[str, Any]) -> list[str]:
    """Lo que el gate tiene que saber de la semilla: una línea siempre que se midió, y otra si
    alguna semilla da la vuelta."""
    d = informe.get("seed_spread_mm")
    if not d:
        return []
    n = len(d["seeds"])
    sujeto = ("las coronas" if d["population"] == "crown"
              else "los vértices del escaneo (sin etiquetas FDI: encía incluida)")
    texto = (
        f"la pose cambia con la semilla del submuestreo ({n} semillas): {sujeto} se mueven "
        f"{d['median']} mm de mediana y {d['max']} de máximo, {d['vertical']} mm en altura"
    )
    if d.get("not_converged"):
        texto += f"; {d['not_converged']} de esas semillas no convergen"
    salida = [texto + ". Es precisión: no acota el error"]
    if d.get("flips"):
        salida.append(
            f"{d['flips']} de {n} semillas dan una pose a más de "
            f"{d['flip_median_mm']:g} mm de la elegida: la pose no está fijada por los datos"
        )
    return salida
