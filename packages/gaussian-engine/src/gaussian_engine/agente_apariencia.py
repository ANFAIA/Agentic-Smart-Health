"""Emite la capa de apariencia real desde fotos intraorales.

El `agente.py` del mismo paquete ajusta la densidad del CBCT — mismos números, distinto
nombre —. Este adapter hace algo distinto: optimiza contra **renders de Blender** de la
malla pintada con colores de las fotos: el de cada diente, o dos tonos generales si no se
sabe de qué diente es cada color. Los dos usan la misma representación (gaussianas
anisótropas), pero la función de pérdida, los datos de entrada y la semántica del
resultado son distintos.

El adapter es deliberadamente delgado: toda la lógica vive en `apariencia.py`. Esto
permite testear el entrenamiento sin el orquestador y el orquestador sin CUDA.
"""

from __future__ import annotations

from collections.abc import Iterable

from core_schemas import ColumnaCampo

from gaussian_engine.apariencia import (
    FUERZA_RELIEVE,
    GANANCIA_OCLUSION,
    OCLUSION_MINIMA,
    PERFIL,
    PROPIEDADES_INRIA,
    RADIO_OCLUSION_MM,
    RASANTE_GRADOS,
    RELLENO_GRADOS,
    RELLENO_RELIEVE,
    VECINOS_OCLUSION,
    ganancia_de_frente,
)

PERFIL_APARIENCIA = PERFIL

_RELIEVE = (
    "degree-1 SH coefficient COMPUTED by the writer, not trained: it equals "
    f"{abs(FUERZA_RELIEVE):g}*albedo*(n' . v), with n' the normal in nx,ny,nz turned "
    f"{RASANTE_GRADOS:g} degrees about the up axis of the arch plus {RELLENO_RELIEVE:.2f} times "
    f"that normal turned {RELLENO_GRADOS:g}. It is a shape cue so the tooth reads with volume; "
    "NOT measured. Zero when there was no mesh to compute normals from. "
)

# Qué es cada propiedad del PLY INRIA, **en máquina**. Es una tabla y no una lista porque
# el fichero no siempre lleva las mismas columnas: `region_id` solo viaja si alguien
# segmentó, igual que en el campo de densidad (ver `export_agents.field.ESQUEMA_COLUMNAS`).
#
# ⚠️ `medido=False` en TODAS. El optimizador movió las posiciones, dividió gaussianas y
# podó: no hay correspondencia 1:1 con los vértices del escaneo ni con los vóxeles del
# CBCT. Lo que midió el instrumento fue alterado por la optimización.
ESQUEMA_INRIA: dict[str, dict] = {
    **{n: {
        "unidad": "mm",
        "significado": "Gaussian centre (moved by the optimiser)",
        "medido": False,
    } for n in ("x", "y", "z")},
    # ⚠️ Las normales las reserva el perfil INRIA y **antes iban a cero**. Ahora llevan la
    # normal del vértice de malla más cercano, porque de ahí sale el relieve de `f_rest_*`
    # y un lector tiene que poder recalcularlo o contradecirlo en vez de creérselo.
    **{n: {
        "unidad": "",
        "significado": (
            "normal of the nearest mesh vertex; 0 when there was no mesh to compute "
            "it from. It is what generates the relief declared in f_rest_*"
        ),
        "medido": False,
    } for n in ("nx", "ny", "nz")},
    # ⚠️ **El grado 1 no lo aprendió nadie: lo escribe este emisor.** El campo se entrena
    # contra renders de albedo plano para que `f_dc` sea el color del paciente y no el de
    # una iluminación que nos inventamos; el precio es que un albedo puro se dibuja plano.
    # El grado 1 de los armónicos es exactamente una función lineal de la dirección de
    # vista, así que un `n·v` cabe ahí exacto y devuelve el volumen sin tocar el grado 0.
    # ⚠️ **La oclusión va aquí y NO dentro de `f_dc_*`, y ésa es toda la decisión.**
    # Un surco está oscuro se mire desde donde se mire, así que dentro de los armónicos
    # sólo cabría en el grado 0, que es el color. Meterla ahí contaminaría el tono que
    # el `.uos` declara al lado — y una lectura de color no debe
    # oscurecerse porque la pieza tenga una fisura pegada.
    "ao": {
        "unidad": "",
        "significado": (
            # ⚠️ **Los numeros salen de las constantes, no del teclado.** Este texto ya
            # se quedo describiendo el metodo ANTERIOR —contar cuantos vecinos caen por
            # delante del plano tangente— despues de que se midiera que ese metodo daba
            # 0,5 en toda la superficie y se sustituyera. Un descriptor que se escribe a
            # mano se desincroniza del codigo que describe; uno que se compone de las
            # mismas constantes que el calculo, no puede.
            "ambient occlusion COMPUTED by the writer: mean |sin| of the angle between "
            f"the normal and the direction to each of the {VECINOS_OCLUSION} neighbours "
            f"within {RADIO_OCLUSION_MM:g} mm, amplified by {GANANCIA_OCLUSION:g} and "
            f"floored at {OCLUSION_MINIMA:g}. Computed ON THE MESH and transferred to "
            "each Gaussian by nearest neighbour, because the optimiser moves the centres "
            "off the surface. A DISPLAY factor in [0,1] that the renderer multiplies into "
            "the colour. It is not ray-traced occlusion and is not declared as such: it "
            "agrees only in that crevices darken and cusps do not. 1 = no mesh to compute "
            "it from, that is, do not darken"
        ),
        "medido": False,
    },
    **{f"f_rest_{i}": {
        "unidad": "",
        "significado": _RELIEVE + (
            "The colour lives entirely in degree 0: f_dc_* alone is the albedo with nothing baked "
            "in. Drawing both degrees shows a face seen head-on, with its normal square to that "
            f"axis, {100 * (ganancia_de_frente() - 1):.0f} % lighter than its colour"
        ),
        "medido": False,
    } for i in range(9)},
    **{f"f_dc_{i}": {
        "unidad": "",
        # ⚠️ De donde sale el color lo dice cada fichero en su cabecera, no esta lista: hay
        # PLY de apariencia con falso color por diente, y aqui decia que era el de la foto.
        "significado": (
            "SH DC coefficient — the colour of the renders the optimiser was trained on. "
            "`note` says where that colour comes from. `measured: false` because the "
            "optimiser moved, split and pruned the Gaussians: there is no 1:1 "
            "correspondence with the vertex that received the colour"
        ),
        "medido": False,
        "derivado_de": "3DGS optimisation",
    } for i in range(3)},
    "opacity": {
        "unidad": "logit",
        "significado": "display opacity (logit), NOT radiological attenuation",
        "medido": False,
    },
    **{f"scale_{i}": {
        "unidad": "log(mm)",
        "escala": "log",
        "significado": "ellipsoid scale (logarithm, INRIA convention), optimised",
        "medido": False,
    } for i in range(3)},
    **{f"rot_{i}": {
        "unidad": "",
        "significado": "normalised quaternion (w, x, y, z) — ellipsoid orientation",
        "medido": False,
    } for i in range(4)},
    # No sale del optimizador: sale de preguntar, por cada gaussiana, la etiqueta del
    # vértice de corona más cercano. Decir «vecino más cercano» es exacto y auditable;
    # decir «etiqueta aprendida» sería falso.
    "region_id": {
        "unidad": "",
        "significado": (
            "FDI code of the crown NEAREST to the Gaussian; 0 = gingiva or unassigned. "
            "Not a learned label: the optimiser preserves no correspondence"
        ),
        "vocabulario": "ISO-3950",
        "medido": False,
        "derivado_de": "segmentation-agent (nearest neighbour)",
    },
}

#: Lo que cambia cuando estas gaussianas viajan como primitiva `KHR_gaussian_splatting`: la
#: extension guarda la opacidad y la escala en lineal, y el cuaternion en el orden de glTF. Y el
#: color va dividido por lo que el relieve aclara, para que cualquier programa lo enseñe bien.
_EN_GLTF: dict[str, dict] = {
    **{f"f_dc_{i}": {
        "significado": (
            "SH DC coefficient. The colour this Gaussian was given, which is that of the renders "
            "the optimiser was trained on, is `color_gain` times (0.5 + 0.28209479*f_dc); with no "
            "`color_gain` in this descriptor, it is 1. `note` says where that colour comes from. "
            "`measured: false` because the optimiser moved, split and pruned the Gaussians: there "
            "is no 1:1 correspondence with the vertex that received the colour"
        ),
    } for i in range(3)},
    **{f"f_rest_{i}": {
        "significado": _RELIEVE + (
            "It lights a face seen head-on, with its normal square to that axis, by "
            f"{100 * (ganancia_de_frente() - 1):.0f} %, so both degrees are stored divided by "
            "`color_gain`: drawn as they are, that face shows the colour it was given"
        ),
    } for i in range(9)},
    "opacity": {
        "unidad": "",
        "significado": "display opacity in [0, 1], NOT radiological attenuation",
    },
    **{f"scale_{i}": {
        "unidad": "mm",
        "escala": "linear",
        "significado": "ellipsoid scale in linear millimetres, optimised",
    } for i in range(3)},
    **{f"rot_{i}": {
        "significado": "normalised quaternion (x, y, z, w) — ellipsoid orientation",
    } for i in range(4)},
}

#: Lo que cambia cuando el color se ha cogido de las fotos punto a punto (`apariencia_foto`): las
#: gaussianas son puntos de la superficie escaneada y no se ha entrenado nada.
_PROYECTADA: dict[str, dict] = {
    **{n: {"significado": "Gaussian centre: a point of the scanned surface, not moved"}
       for n in ("x", "y", "z")},
    **{n: {"significado": "normal of the scanned surface at that point. It is what generates the "
                          "relief declared in f_rest_*"} for n in ("nx", "ny", "nz")},
    **{f"f_dc_{i}": {
        "significado": (
            "SH DC coefficient — the colour of the pixel of a photograph that this point of the "
            "scan is seen at, or what `note` says where no photograph sees it. Which pixels are of "
            "which tooth was read by a network, so this is not a measurement"
        ),
        "derivado_de": "photo projection",
    } for i in range(3)},
    **{f"scale_{i}": {"significado": "ellipsoid scale: flat on the surface and as wide as the "
                                     "distance to its neighbours"} for i in range(3)},
}
_PROYECTADA_EN_GLTF: dict[str, dict] = {
    f"f_dc_{i}": {"significado": (
        "SH DC coefficient. The colour of this Gaussian is `color_gain` times (0.5 + "
        "0.28209479*f_dc); with no `color_gain` in this descriptor, it is 1. It is that of the "
        "pixel of a photograph that this point of the scan is seen at, or what `note` says where "
        "no photograph sees it. Which pixels are of which tooth was read by a network, so this is "
        "not a measurement"
    )} for i in range(3)
}


def esquema_apariencia(
    propiedades: Iterable[str] | None = None, *, en_gltf: bool = False, proyectada: bool = False,
) -> list[ColumnaCampo]:
    """Esquema de columnas de la capa de apariencia, **derivado de lo que trae el fichero**.

    Las columnas son **distintas** a las del campo de densidad: no hay `density`, hay
    `f_dc_*` (color aprendido, NO medido) y `opacity` (visualización, no física),
    y la escala está en logaritmo (convención INRIA), no en mm lineales. Con `en_gltf` se
    describen como van en un glTF, que las guarda de otra manera. Con `proyectada`, como son
    cuando el color se ha cogido de las fotos punto a punto y no se ha entrenado nada.

    ⚠️ **Se pasa la lista de propiedades del PLY, no se supone.** Esta función enumeraba
    catorce columnas a mano y el escritor pasó a emitir dieciocho: `region_id` viajaba en
    el fichero y **no aparecía en el sidecar**, así que un lector conforme no podía saber
    que existía. Es el mismo fallo que ya costó tres veces —`exportar()`, `store.put()`,
    `_descriptor_gs`— y la cura es la misma que en `export_agents.field.esquema_del_campo`:
    describir lo que hay delante en vez de una lista que envejece aparte del código que
    escribe los bytes.

    El orden se respeta: quien reconstruya el registro desde `columns` lo necesita.
    """
    props = PROPIEDADES_INRIA if propiedades is None else propiedades
    cambios: list[dict[str, dict]] = [_EN_GLTF] if en_gltf else []
    if proyectada:
        cambios += [_PROYECTADA, *([_PROYECTADA_EN_GLTF] if en_gltf else [])]
    return [
        ColumnaCampo(nombre=p, **{
            **ESQUEMA_INRIA[p], **{k: v for c in cambios for k, v in c.get(p, {}).items()}})
        for p in props
        if p in ESQUEMA_INRIA
    ]
