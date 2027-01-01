"""Emite el campo ajustado como un artefacto más del twin, declarado como DERIVADO.

No sustituye al campo semilla. Escribe uno nuevo, con su propio `perfil_campo`, y deja
dicho en el esquema qué significan ahora `scale_*` — que es lo único que cambia de verdad
entre los dos ficheros: en el semilla la escala es el vóxel que produjo la gaussiana, y
aquí es la forma que hace que la densidad se reconstruya. Mismo nombre, distinta cosa. Es
la misma colisión que obliga a declarar el perfil entre el PLY del twin y el del visor.
"""

from __future__ import annotations

from functools import partial
from typing import Any, Protocol

import numpy as np
from core_schemas import ColumnaCampo, TwinSnapshot

from gaussian_engine.ajuste import (
    COMPRESION_FONDO,
    COMPRESION_REGION,
    ITERACIONES,
    TASA,
    Ajuste,
    ajusta,
    ajusta_por_region,
)

PERFIL = "uos-twin-fitted/1.0"


class CampoStore(Protocol):
    """Lo mínimo del almacén. Protocolo y no importación: igual que en `analysis-agents`."""

    def load(self, ref: str) -> dict[str, np.ndarray]: ...
    def put(self, **arrays: np.ndarray) -> str: ...


def esquema(rmse: float) -> list[ColumnaCampo]:
    """Qué es cada columna del campo ajustado, en el formato que ya usa el contrato.

    Ninguna es una medida: el ajuste mueve, gira y estira cada elipsoide, y le cambia la amplitud.
    `scale_*` lleva además el aviso porque es donde está la trampa: quien mida sobre estas
    escalas está midiendo un ajuste, no un tejido.

    ⚠️ **El error va en la unidad del CAMPO y no en HU (D-7).** Decía `±N HU`, y un CBCT
    **no mide unidades Hounsfield**: sus grises dependen del equipo, del campo de visión y
    de la posición dentro del volumen, y no son convertibles a HU sin un fantoma de
    calibración. El número era el mismo residuo reescalado por `hu_range`, así que
    nombrarlo HU le daba una autoridad que no tiene — y en un `.uos` la lee alguien que no
    sabe de qué equipo salió.
    """
    forma = (
        f"ellipsoid semi-axis in mm — FITTED to reconstruct the density "
        f"(±{rmse:.4f} in normalised sigma; NOT HU: a CBCT is not calibrated in "
        f"Hounsfield units), NOT measured on the tissue"
    )
    columna = partial(ColumnaCampo, medido=False, derivado_de="gaussian-engine")
    return [
        *(columna(nombre=n, unidad="mm", significado="Gaussian centre, moved by the fit")
          for n in ("x", "y", "z")),
        *(columna(nombre=f"scale_{i}", unidad="mm", significado=forma)
          for i in range(3)),
        *(columna(
            nombre=f"rot_{i}", unidad="",
            significado="normalised quaternion (w, x, y, z) — ellipsoid orientation",
        ) for i in range(4)),
        columna(
            nombre="density", unidad="normalised_sigma",
            significado="Gaussian amplitude; summed with its neighbours it gives the density",
        ),
    ]


def descriptor(
    aj: Ajuste, *, semilla: int, compresion: float, compresion_region: float,
) -> dict[str, Any]:
    """El `.gs.json` del campo ajustado, con lo que sabe quien lo ajustó.

    Quien escribe el `.uos` le pone el marco y cómo se lee la densidad. De qué vóxeles sale lo dice
    el descriptor de la semilla.
    """
    return {
        "role": "density field fitted to the measured one",
        "measured": False,
        "note": "ellipsoids optimised against the density of the CBCT: their scale is a fit, NOT a "
                "measurement of the tissue",
        "profile": PERFIL,
        "units": "mm",
        "n_primitives": len(aj.centers),
        "columns": [
            {"name": c.nombre, "unit": c.unidad, "scale": c.escala, "measured": c.medido,
             "derived_from": c.derivado_de, "meaning": c.significado, "vocabulary": c.vocabulario}
            for c in esquema(aj.rmse)
        ],
        # En los grises del volumen de origen. No son HU.
        "reconstruction_error_grey": aj.rmse_hu,
        "compression": aj.compresion,
        "processing": {
            "operation": "Gaussian-density-optimization",
            "agent": "gaussian-engine.ajuste",
            "reproducibility": "unknown",
            "software": {"numpy": np.__version__},
            "seeds": {"numpy": semilla, "torch": semilla},
            "parameters": {"iterations": aj.iteraciones,
                           "refinement_iterations": aj.iteraciones_finas,
                           "compression": compresion, "tooth_compression": compresion_region},
        },
    }


def ajusta_campo(
    snapshot: TwinSnapshot,
    store: CampoStore,
    *,
    n_objetivo: int | None = None,
    compresion: float = COMPRESION_FONDO,
    compresion_region: float = COMPRESION_REGION,
    iteraciones: int = ITERACIONES,
    tasa: float = TASA,
    dispositivo: str | None = None,
) -> tuple[TwinSnapshot, Ajuste]:
    """Snapshot **nuevo** apuntando al campo ajustado. El original no se toca.

    Si el campo trae `region_id` se ajusta por región y `n_objetivo` sobra: el tamaño sale
    de `compresion`, que reparte por ocupación en vez de por prioridad. Sin `region_id`
    hace falta `n_objetivo`.

    Devuelve también el `Ajuste` para que quien lo llame pueda declarar el error: un campo
    derivado sin su error de reconstrucción al lado no se puede auditar.
    """
    if snapshot.gaussian_field_ref is None:
        raise ValueError(
            "El snapshot no tiene campo gaussiano que ajustar. El ajuste refina un campo "
            "existente; no lo crea desde el volumen."
        )
    campo = store.load(snapshot.gaussian_field_ref)
    for clave in ("centers", "density"):
        if clave not in campo:
            raise ValueError(f"El campo referenciado no trae `{clave}`: no es ajustable.")

    hu = campo.get("hu_range", np.asarray([0.0, 1.0]))
    # Si el campo viene segmentado se ajusta REGION A REGION, y no por eficiencia: es lo
    # que hace que la etiqueta de cada elipsoide sea exacta en vez de heredada del vecino
    # mas cercano. Sin `region_id` el visor no puede seleccionar por pieza, y con una
    # etiqueta inferida seleccionaria mal sin decirlo. Ver `ajusta_por_region`.
    if "region_id" in campo:
        r = ajusta_por_region(
            campo["centers"], campo["density"], campo["region_id"],
            compresion=compresion, compresion_region=compresion_region,
            hu_range=hu, iteraciones=iteraciones, tasa=tasa, dispositivo=dispositivo,
        )
    elif n_objetivo is not None:
        r = ajusta(
            campo["centers"], campo["density"], n_objetivo=n_objetivo, hu_range=hu,
            iteraciones=iteraciones, tasa=tasa, dispositivo=dispositivo,
        )
    else:
        raise ValueError(
            "El campo no trae `region_id` y no se dio `n_objetivo`: sin una de las dos "
            "cosas no hay forma de saber cuantas gaussianas se piden."
        )

    arrays = r.como_artefacto()
    # `origin` y `hu_range` viajan tal cual: son lo que hace REVERSIBLE el campo —
    # deshacen el centrado y la normalizacion— y perderlos al derivar dejaria el fichero
    # sin forma de volver a las coordenadas y las unidades del CBCT.
    for clave in ("origin", "hu_range"):
        if clave in campo:
            arrays[clave] = campo[clave]
    # `paso` y `n_origen` viajan con el artefacto para que se sepa de cuantos voxeles sale:
    # un campo de 100K gaussianas y paso (3,3,1) indica que el volumen original tenia ~2,7M.
    for clave in ("paso", "n_origen"):
        if clave in campo:
            arrays[clave] = campo[clave]

    nuevo = snapshot.model_copy(update={
        "gaussian_field_ref": store.put(**arrays),
        "perfil_campo": PERFIL,
        "esquema_campo": esquema(r.rmse),
    })
    return nuevo, r
