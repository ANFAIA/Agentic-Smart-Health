"""UOS — Unified Oral Scene. Contenedor + manifiesto de composicion de un caso dental.

**Que es y que no.** Un `.uos` no es un formato de pixeles: es un ZIP sin comprimir que
**referencia los formatos nativos intactos** y declara sus relaciones espaciales y
temporales. El DICOM y el escaneo se quedan fuera, nombrados por el hash de sus bytes
(§1.2), y el manifiesto dice como se alinean. Ningun formato existente hace eso — DICOM no
modela gaussianas ni se transmite bien en web, glTF no modela volumenes ni metadatos
clinicos, y OpenUSD es ajeno al ecosistema clinico.

**Por que STORE y no compresion** (§2.1). Con STORE y el directorio central al final, un
cliente HTTP con *range requests* lee el indice y se baja un asset suelto sin traerse el caso
entero. Ocupa mas: donde se comprime es dentro de cada asset.

**Los tres planos, separados a proposito.** `assets` es el dato, `views` la presentacion y
`derived/` la inferencia. El tercero es desmontable: borrar el directorio y sus entradas
del manifiesto deja un `.uos` valido, que es lo que permite distribuir el caso en
jurisdicciones donde el modulo de IA no esta habilitado.

**Append-only logico.** Modificar un caso no es editar su `.uos`: es escribir una version
nueva del manifiesto que apunta al hash de la anterior (§11.1). Los assets no se tocan nunca
in place. `provenance/chain.json` materializa esa cadena y el validador comprueba que
cuente la misma historia que los manifiestos.

Implementa los niveles **UOS-Core** y **UOS-Vol** de la norma 0.4 (§13.1): manifiesto, escena
glTF con las capas de gaussianas colgando (§5.2), el volumen DICOM (§6), `image2d` (§7) y los
derivados de inferencia (§9), con vistas (§10), cadena de procedencia (§11) y mapeo FHIR por
tipo de recurso (§4.24).

**Lo demas va en extensiones** (§12), declaradas para que un lector ajeno sepa que estan: la
capa clinica por pieza (`uos_clinical`), la ficha que rellena una persona (`uos_record`, en
`uos.ficha`), el descriptor que distingue gaussianas MEDIDAS de reconstruidas
(`uos_gs_measured`) y las que lista el §12.1. Ninguna es obligatoria: un visor conforme abre
el caso sin entender ninguna.

Lo que NO esta, y se dice para que nadie lo de por hecho: las senales (`UOS-Sig`), y las
firmas (§11.1) — a estas les falta la decision de que clave firma y donde vive, no el codigo.
"""

from uos.agente import UOSExportAgent
from uos.auditoria import read_fidelity, remove_inference
from uos.clinico import OBSERVATIONS, clinical_layer
from uos.contenedor import read_manifest, write_uos
from uos.contradicciones import compare_sources
from uos.escena import GSNode, build_glb
from uos.ficha import RECORD, Record, read_record
from uos.ficha.falta import missing
from uos.manifiesto import (
    UOS_VERSION,
    Asset,
    Extension,
    Frame,
    Manifest,
    Registration,
    Subject,
    Visit,
)
from uos.procedencia import CHAIN, Chain, Link
from uos.validador import Conformance, validate
from uos.vistas import VIEWS, Camera, View, anatomical_frame, build_views
from uos.volumen import describe_series

__all__ = [
    "CHAIN", "UOS_VERSION", "VIEWS", "Asset", "Chain", "Camera", "Conformance",
    "Link", "Frame", "Manifest", "Registration", "Subject", "UOSExportAgent", "View",
    "Visit", "build_views", "write_uos", "read_manifest", "anatomical_frame",
    "Extension", "GSNode", "OBSERVATIONS", "clinical_layer", "build_glb",
    "describe_series", "validate",
    "read_fidelity", "remove_inference",
    "RECORD", "Record", "read_record", "missing", "compare_sources",
]
