"""`derived/` — lo que sale de un modelo, con su etiqueta regulatoria (§9).

**La regla dura del spec:** vive SOLO bajo `derived/`, siempre con `regulatory.layer: 3` y
un sidecar `meta.json` que declara qué modelo lo produjo, con qué pesos y sobre qué assets.
Y un `.uos` sin `derived/` sigue siendo válido y completo: borrar el directorio y sus
entradas del manifiesto es una operación soportada, para distribuir el caso en
jurisdicciones donde el módulo de IA no está habilitado.

⚠️ **Por eso las etiquetas FDI NO se hornean dentro de `scene.glb`** (§5.3). Salen de un
segmentador: son Layer 3. Metidas en la escena, quitar `derived/` dejaría de quitar la
inferencia y la regla de arriba se rompería en silencio. Van aquí, indexadas por vértice, y
quien quiera pintarlas las cruza por índice — que es exacto porque la escena conserva el orden.

**Formato** (§9.1). DICOM SEG y el labelmap NRRD están pensados para segmentación sobre una
rejilla. La nuestra no es sobre rejilla: es una etiqueta **por primitiva**, que
es una tercera forma legítima y la única que no pierde nada de lo que tenemos. Se escribe
como `int16` little-endian y el `meta.json` declara qué indexa, cuántos hay y en qué orden.
Inventar una rejilla para caber en un formato conocido sería re-muestrear el dato para que
encaje en el envoltorio.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from uos.contenedor import json_de
from uos.manifiesto import Asset, Clearance, ClearanceStatus, Regulatory

# Lo que dicen los reguladores de nuestra segmentación. El asset y su sidecar llevan el mismo.
INVESTIGACIONAL = Regulatory(layer=3, clearances=[Clearance(
    jurisdiction="EU", regime="MDR", status=ClearanceStatus.INVESTIGACION)])

SEGMENTACION = "derived/seg_teeth.bin"
SEGMENTACION_META = "derived/seg_teeth.meta.json"

# El hermano del anterior para las capas de gaussianas. Van por asset porque cada capa
# tiene su propio recuento y su propio orden: `seg_teeth` indexa VERTICES de la malla y
# estos indexan GAUSSIANAS, que no son lo mismo ni son tantas.
SEG_GAUSSIANAS = "derived/seg_gaussians.{corto}.bin"
SEG_GAUSSIANAS_META = "derived/seg_gaussians.{corto}.meta.json"

#: Si unas etiquetas son las que escribió el modelo, comprobado con su huella. Sin declarar no es
#: ninguna de las tres.
ModelOutput = Literal["unchanged", "changed", "unverifiable"]


class LabelCorrection(BaseModel):
    """Que una persona corrigió el borde de un diente en las etiquetas que puso un modelo.

    Sigue siendo capa 3: lo que no tocó lo dijo el modelo, y el número del diente también.

    Las descripciones van en inglés porque de ellas sale la tabla de la especificación.
    """

    model_config = ConfigDict(extra="forbid")

    # De `core_schemas.AuthorRole`, los que son personas.
    by: Literal["dentist", "hygienist", "technician"] = Field(
        description="Who corrected it, by role. Never a name.")
    date: dt.date = Field(description="The day it was corrected.")
    source: str = Field(
        pattern=r"\S",
        description="Where the new border comes from, in one sentence. Free text: it MUST NOT name "
        "anyone.")
    vertices_changed: int = Field(
        ge=1,
        description="How many vertices of this tooth, gained or lost, carry the person's label and "
        "not the model's. One that goes from one tooth to another counts in both.")


_TIPOS_PLY = {"float": "<f4", "double": "<f8", "int": "<i4", "uint": "<u4",
              "short": "<i2", "ushort": "<u2", "char": "<i1", "uchar": "<u1"}


def separa_region_id(crudo: bytes) -> tuple[bytes, np.ndarray] | None:
    """Saca la columna `region_id` de un PLY binario. `None` si no la lleva.

    ⚠️ **Por que existe.** `region_id` es el codigo FDI por gaussiana y sale del
    segmentador: es Layer 3. En un PLY de `scene/` no puede viajar — quitar `derived/`
    dejaria la inferencia puesta, que es el mismo fallo que la escena partida por diente
    (B-1). Se extrae aqui, al meter el fichero en el contenedor, y se reescribe como
    `derived/seg_gaussians.<capa>.bin`.

    **No se toca el fichero de trabajo.** Lo que se devuelve son bytes nuevos; el PLY que
    el `field-export-agent` dejo en disco se queda como esta. Lo que esta regulado es el
    contenedor, no el directorio de trabajo.

    Devuelve `(payload sin la columna, etiquetas int16)`, o `None` si el PLY no la trae o
    si tiene mas de un `element` — en ese caso no se toca nada, porque reescribir a ciegas
    un fichero que no se entiende es peor que dejarlo.
    """
    fin = crudo.index(b"end_header\n") + len(b"end_header\n")
    cabecera = crudo[:fin].decode("ascii", "replace").splitlines()
    if sum(1 for lin in cabecera if lin.startswith("element ")) != 1:
        return None
    n = 0
    campos: list[tuple[str, str]] = []
    for linea in cabecera:
        if linea.startswith("element vertex"):
            n = int(linea.split()[-1])
        elif linea.startswith("property "):
            _, tipo, nom = linea.split()
            campos.append((nom, _TIPOS_PLY[tipo]))
    if not any(nom == "region_id" for nom, _ in campos):
        return None

    tabla = np.frombuffer(crudo, np.dtype(campos), count=n, offset=fin)
    etiquetas = np.ascontiguousarray(tabla["region_id"], dtype=np.int16)
    quedan = [(nom, dt) for nom, dt in campos if nom != "region_id"]
    limpia = np.empty(n, dtype=np.dtype(quedan))
    for nom, _ in quedan:
        limpia[nom] = tabla[nom]
    # ⚠️ **Los `comment` que hablan de la columna se van con ella.** El campo escribe «region_id
    # is the per-Gaussian FDI code» en su cabecera: cierto en el fichero de trabajo y
    # mentira en el contenedor, donde la columna ya no esta. Una
    # cabecera que describe un dato ausente es peor que no describir nada — quien la lea
    # buscara unos bytes que no existen. Se sustituyen por donde SI esta.
    nueva = [
        lin for lin in cabecera
        if not (lin.startswith("property ") and lin.split()[-1] == "region_id")
        and not (lin.startswith("comment") and "region_id" in lin)
    ]
    nueva.insert(
        next(i for i, lin in enumerate(nueva) if lin.startswith("element ")),
        "comment region_id moved to derived/seg_gaussians (layer 3, removable)",
    )
    return ("\n".join(nueva) + "\n").encode("ascii") + limpia.tobytes(), etiquetas



def codifica_etiquetas(etiquetas: np.ndarray) -> bytes:
    """Los códigos FDI como `int16` little-endian, en el orden de la escena."""
    return np.ascontiguousarray(etiquetas, dtype="<i2").tobytes()


def meta_segmentacion(
    etiquetas: np.ndarray,
    *,
    asset_origen: str,
    modelo: str,
    version: str | None,
    pesos_sha256: str | None = None,
    regulatorio: Regulatory = INVESTIGACIONAL,
    calidad: dict[int, dict] | None = None,
    unidad: str = "vertex",
    posiciones_sha256: str | None = None,
    margen: dict[str, Any] | None = None,
    denticion: dict[str, Any] | None = None,
    estado: str | None = None,
    correcciones: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """El sidecar del §9.1. Todo lo que hace falta para saber **de dónde salió esto**.

    ⚠️ `weights_sha256` va a `null` cuando no se conoce, y NO se rellena con el hash de
    otra cosa. El campo existe para poder reproducir la inferencia; un hash que no es el de
    los pesos convierte «no lo sé» en «sí lo sé» y es indistinguible desde fuera.
    """
    etq = np.asarray(etiquetas)
    codigos = sorted(int(c) for c in np.unique(etq) if c > 0)
    return {
        "model": {
            "name": modelo,
            "version": version,
            "weights_sha256": pesos_sha256,
        },
        "source_assets": [asset_origen],
        "regulatory": regulatorio.model_dump(mode="json"),
        "generated": dt.datetime.now(dt.UTC).isoformat(),
        # Qué indexa esto. Sin esto, un `int16` suelto es un montón de números.
        "encoding": {
            "dtype": "int16-le",
            "count": int(etq.size),
            # ⚠️ **T-4: la union con la escena es posicional y hasta ahora era SILENCIOSA.**
            # El codigo `i` es del vertice `i`, asi que reordenar los vertices del asset
            # fuente rompe la union sin que nada proteste — las etiquetas se pintan sobre
            # las piezas equivocadas y el fichero sigue siendo valido. Este hash es del
            # array de posiciones EN EL ORDEN DECLARADO: un lector lo recalcula y sabe si
            # la union sigue en pie. Cuesta hashear ~1,3 MB.
            **({} if posiciones_sha256 is None
               else {"source_positions_sha256": posiciones_sha256}),
            "indexes": (
                f"one code per {unidad} of `{asset_origen}`, in the order the asset declares them. "
                "0 = unassigned"
            ),
            "vocabulary": "ISO-3950 (FDI)",
        },
        # ⚠️ **Qué pieza se puede seleccionar de verdad, y cuál no.** Sin esto, el visor
        # enciende una corona que arrastra medio diente vecino y no hay nada en el fichero
        # que lo diga: lo que se enseña al lado es correcto y lo que se ve, no. El umbral
        # no es una opinión — sale del `p95` de `|ancho medido - tabla|` sobre 188 coronas
        # etiquetadas por experto de Teeth3DS+. Ver `analysis_agents.frontera`.
        **({} if calidad is None else {"per_tooth_boundary": {
            "criterion": "|measured mesiodistal width - anatomical table| <= p95 of expert labels",
            "note": ("counting crowns that are too wide does NOT measure a defect: 77 % of expert "
                     "labels fail that. What tells them apart is by how much"),
            "teeth": {str(k): v for k, v in sorted(calidad.items())},
        }}),
        # Qué hizo el anclaje del margen gingival pieza a pieza, y con qué evidencia. Va
        # solo si se calculó: ausente significa «no se ejecutó», no «no movió nada».
        **({} if margen is None else {"gingival_margin": margen}),
        # Con qué lista de piezas se numeró y dónde no cuadró con lo que el modelo ve solo.
        # Igual que el margen: ausente significa que se numeró sin lista, no que cuadrara.
        **({} if denticion is None else {"dentition": denticion}),
        # Si son las que escribió el modelo, y quién corrigió las que no. Ausente, nadie lo declara.
        **({} if estado is None else {"model_output": estado}),
        **({"corrections": correcciones} if correcciones else {}),
        "labels": {
            "present": codigos,
            "n_labelled": int((etq > 0).sum()),
            "n_total": int(etq.size),
        },
    }


def completa_sidecars(assets: list[Asset], extras: dict[str, str | bytes]) -> None:
    """Que el sidecar de cada asset de capa 3 lleve todo lo que pide el §9, aunque sea para decir
    que no se sabe: la versión y los pesos del modelo, su capa y cuándo se escribió."""
    ahora = dt.datetime.now(dt.UTC).isoformat()
    for a in assets:
        if a.regulatory.layer == 3 and a.sidecar_uri in extras:
            meta = json.loads(extras[a.sidecar_uri])
            modelo = {"name": None, "version": None, "weights_sha256": None}
            extras[a.sidecar_uri] = json_de({
                "regulatory": a.regulatory.model_dump(mode="json"), "generated": ahora,
                **meta, "model": {**modelo, **(meta.get("model") or {})}})


def sha256_de_fichero(ruta) -> str | None:
    """Hash de los pesos, si el fichero está. `None` si no, sin inventar nada."""
    try:
        h = hashlib.sha256()
        with open(ruta, "rb") as f:
            for bloque in iter(lambda: f.read(1 << 20), b""):
                h.update(bloque)
        return h.hexdigest()
    except OSError:
        return None
