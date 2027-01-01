"""Los identificadores que el formato define, y como se llamaban en la 0.3.

**Por que la 0.4 existe.** La 0.3 nombraba sus extensiones `histora_*`, sus perfiles
`histora-*/x.y` y su media type `application/vnd.histora.uos`. HISTORA es una marca
registrada de una empresa que no usa este codigo: quien leyera esos nombres pensaria que el
formato es suyo, y no lo es. La 0.4 los pasa al espacio del propio formato, `uos_` y
`uos-*/x.y`, que ya usaba `uos_fidelity_provenance`. Ningun identificador cambia de
significado: solo de nombre.

**Por que se siguen leyendo, y solo en una 0.3.** Antes de 1.0 una menor no promete
compatibilidad (§15), y leer una version anterior no es obligatorio. Se lee igual porque ya
hay contenedores 0.3 escritos y porque aqui el riesgo que justifica negarse no existe: §15
rechaza la lectura entre versiones para no dar «una respuesta plausible y equivocada» cuando
un campo cambia de significado, y estos no cambian. La tabla es CERRADA y va atada a
`uos_version == "0.3"`: en un contenedor 0.4 un `histora_*` no es un alias, es la extension
de un tercero, y se trata como cualquier otra. Nada de esto se escribe: el escritor solo
emite los nombres nuevos.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

# ── Los identificadores 0.4 que el codigo compara, no solo escribe ─────────────────────
EXT_CLINICAL = "uos_clinical"
EXT_CLINICAL_INFERENCE = "uos_clinical_inference"
EXT_GS_MEASURED = "uos_gs_measured"
EXT_REVERSIBLE = "uos_reversible"
EXT_VOLUME_CHECK = "uos_volume_check"
EXT_VOLUME_READING = "uos_volume_reading"
EXT_RECORD = "uos_record"

ESQUEMA_CLINICAL = "uos-clinical/2.0"
ESQUEMA_CLINICAL_INFERENCE = "uos-clinical-inference/1.0"
ESQUEMA_REVERSIBLE = "uos-reversible/1.0"
ESQUEMA_VOLUME_CHECK = "uos-volume-check/1.0"
ESQUEMA_VOLUME_READING = "uos-volume-reading/1.0"
ESQUEMA_RECORD = "uos-record/1.0"

PERFIL_TWIN = "uos-twin/1.0"
PERFIL_TWIN_FITTED = "uos-twin-fitted/1.0"
PERFIL_GS_APPEARANCE = "uos-gs-appearance/1.0"

#: Como se lee la densidad de cada perfil, que es lo que vale si su descriptor no lo dice.
LECTURA_DE_DENSIDAD: dict[str, Literal["sample", "sum"]] = {
    PERFIL_TWIN: "sample", PERFIL_TWIN_FITTED: "sum",
}

# ── La 0.3, nombre antiguo -> nombre 0.4 ───────────────────────────────────────────────
#
# ⚠️ El media type no esta: un lector identifica el contenedor por su primera entrada (§3), y
# dentro solo aparece en la nota de texto libre de `fhir_map.case`, que nadie interpreta, asi
# que no hay nada que traducir. Tampoco el nombre del
# modelo de segmentacion, `histora-seg-teeth` -> `ash-seg-teeth`: es un dato del emisor
# sobre su propio modelo, no un identificador que el formato defina ni que nadie compare.
VERSION_LEGADA = "0.3"
LEGADO_0_3: dict[str, str] = {
    "histora_clinical": EXT_CLINICAL,
    "histora_clinical_inference": EXT_CLINICAL_INFERENCE,
    "histora_gs_measured": EXT_GS_MEASURED,
    "histora_reversible": EXT_REVERSIBLE,
    "histora-clinical/2.0": ESQUEMA_CLINICAL,
    "histora-clinical-inference/1.0": ESQUEMA_CLINICAL_INFERENCE,
    "histora-reversible/1.0": ESQUEMA_REVERSIBLE,
    "histora-twin/1.0": PERFIL_TWIN,
    "histora-twin-fitted/1.0": PERFIL_TWIN_FITTED,
    "histora-gs-appearance/1.0": PERFIL_GS_APPEARANCE,
}


def es_legado(uos_version: str) -> bool:
    """Si un contenedor que declara `uos_version` puede usar los nombres de la 0.3."""
    return uos_version.strip() == VERSION_LEGADA


def canonico(ident: str | None, uos_version: str) -> str | None:
    """El nombre 0.4 de `ident`. Solo traduce cuando el contenedor declara la 0.3."""
    if ident is None or not es_legado(uos_version):
        return ident
    return LEGADO_0_3.get(ident, ident)


def nombres_legados(idents: Iterable[object], uos_version: str) -> list[str]:
    """Los identificadores de `idents` que son nombres 0.3, para avisar de que se tradujeron.

    Vacia si el contenedor no es 0.3: ahi un `histora_*` no es un alias de nada.
    """
    if not es_legado(uos_version):
        return []
    return sorted({i for i in idents if isinstance(i, str) and i in LEGADO_0_3})


def normaliza_perfil(perfil: str) -> str:
    """El perfil que un snapshot guardado antes de la 0.4 lleva, con su nombre 0.4.

    `TwinSnapshot.perfil_campo` se persiste: un snapshot escrito antes del cambio sigue
    diciendo `histora-twin/1.0`, y sin esto un contenedor 0.4 saldria con un nombre 0.3
    dentro. El perfil es el mismo; solo cambia como se llama.
    """
    return LEGADO_0_3.get(perfil, perfil)
