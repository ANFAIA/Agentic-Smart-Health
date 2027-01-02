"""`clinical/observations.json` — lo que el informe dice de cada pieza (§8).

**Por qué viaja dentro.** FHIR tiene un recurso para esto, `Observation`, pero vive en un
servidor: sin esta capa, un `.uos` suelto no podría responder «qué dice el informe del 24»,
que es justo la pregunta que un clínico hace delante del modelo. Es la extensión
`uos_clinical` (§12.1): se declara con `kind: document` y se mapea a `Observation` en el
`fhir_map`.

**La transcripción determinista usa Layer 1.** Lo que viaja es la TRANSCRIPCIÓN de un informe que
firmó una persona: el pH que alguien midió, las raíces que alguien contó. Eso es registro
clínico. Meterlo en `derived/` lo haría desmontable, y borrar `derived/` dejaría un caso
sin lo que el informe dice — que no es lo que esa operación significa.

⚠️ **Pero la EXTRACCIÓN sí puede ser inferencia, y cada valor lo declara.** El contrato del
twin distingue `deterministic` de `inferred` por observación (`Provenance.derivation`), con
el modelo que la produjo cuando lo hubo. No es lo mismo un pH que un patrón encontró
escrito que uno que un modelo dedujo de la frase: los dos pueden ser correctos, pero sólo
el primero se puede volver a obtener exactamente y defender diciendo «lo pone aquí».

**Y `derivation: null` significa NO DECLARADO, no determinista.** Se propaga tal cual. Un
consumidor que reciba un valor sin declarar no debe darlo por reproducible — el silencio no
puede pasar por una afirmación, que es la misma regla que separa `MISSING` de `FAILED`.

`inferred=True` selecciona solo los valores inferidos (capa 3) para el exportador,
que los escribe individualmente en `derived/`.

⚠️ **El color de cada diente también es capa 3**, y lo escribe `colour_layer`. El número es una
mediana de píxeles y no lo da ningún modelo, pero qué píxeles son de qué diente sale de los códigos
que puso uno, así que se va con ellos.
"""

from __future__ import annotations

import json
import re
import zipfile
from typing import Any

from core_schemas import Derivation, TwinSnapshot

OBSERVATIONS = "clinical/observations.json"

# ── D-5 · el vocabulario propio deja de ser el CODIGO ──────────────────────────────
#
# ⚠️ **`findings: ["aparato_ortodoncico"]` no interopera con nada.** Ni con el `Observation`
# de FHIR al que se mapea —que espera un `code` codificado— ni con un sistema de gestion de
# practica extranjero, ni con un segundo implementador. El vocabulario cerrado de
# `core_schemas.Hallazgo` es correcto como control interno y **no puede viajar como codigo**.
#
# Asi que cada hallazgo sale como `{system, code, display}`: el termino propio sobrevive en
# `display`, que es lo que Matias propone, y `code` queda para SNOMED CT.
#
# ⚠️ **Y `code` va a `null` a proposito.** Asignar un identificador SNOMED es un acto de
# terminologia clinica, no de programacion: hace falta un navegador con licencia —SNOMED CT
# se licencia por pais— y alguien que responda por la equivalencia. Rellenarlos "a ojo"
# meteria en el contrato exactamente lo que el ADR 003 llama el peor fallo: un valor
# plausible, silencioso y ya dentro del dato clinico, que un conector resolveria contra un
# servidor de terminologia y daria por bueno. `null` dice «no mapeado»; un codigo inventado
# dice «mapeado» y miente. Es la misma regla que deja `weights_sha256` en nulo.
SNOMED = "http://snomed.info/sct"

#: ISO 3950 (FDI). El URN del propio estandar: no hay que poseer dominio
#: ninguno para nombrarlo, y es lo que distingue un «27» FDI de un «27»
#: del Universal Numbering System, que es un diente distinto.
ISO_3950 = "urn:iso:std:iso:3950"

#: Estado del mapeo, declarado en el fichero para que nadie lo confunda con un hueco.
MAPEO_PENDIENTE = (
    "the SNOMED CT `code` is not assigned: mapping a clinical vocabulary takes a licensed browser "
    "and a terminologist who answers for the equivalence, and an invented code would look just "
    "like a right one to the connector that resolves it. `display` carries the term of this "
    "writer's closed vocabulary"
)

NOTA_TRANSCRITA = (
    "This is the default of the file, not a claim about everything in it: each value in `teeth[]` "
    "declares its own layer, and that is the one that counts. The file is layer 1 because it "
    "transcribes a report that a person signed"
)
NOTA_INFERIDA = (
    "A model proposed these values. Each one keeps its model and where it comes from")
NOTA_DEL_COLOR = (
    "A program measured these values on the photographs. They are layer 3 because the tooth codes "
    "that say which pixels belong to which tooth come from a model: without them no value here "
    "belongs to any tooth"
)


#: El lado de una medida (§8), de las palabras con que lo marca un informe a las del formato.
LADOS = {
    **dict.fromkeys(("i", "izq", "izquierdo", "izquierda", "l", "left"), "left"),
    **dict.fromkeys(("d", "dcho", "dcha", "derecho", "derecha", "r", "right"), "right"),
    **dict.fromkeys(("ambos", "ambas", "bilateral", "both"), "both"),
}


def _lado(del_informe: str | None) -> str | None:
    """`left`, `right` o `both`. `None` si el informe no lo dice, o de una forma que no se reconoce.

    ⚠️ La `A` de las tablas de oclusión se queda sin traducir: puede ser «ambos» y puede ser
    «anterior». La línea del informe viaja entera en `text`.
    """
    return LADOS.get((del_informe or "").strip(" .").lower())


def huellas(source_file: str) -> list[str]:
    """De qué ficheros salió un valor, por su hash. La mordida se mide sobre dos escaneos."""
    return re.findall(r"sha256:[0-9a-f]{64}", source_file)


def _origen(source_file: str) -> dict[str, Any]:
    suyas = huellas(source_file)
    return {"source_ref": source_file if source_file.startswith("sha256:") else None,
            **({"source_refs": suyas} if len(suyas) > 1 else {})}


def _nota_color(color) -> str:
    """La nota del color, DERIVADA de la medida y no escrita a mano.

    ⚠️ **Una nota fija se queda mintiendo en cuanto cambia el metodo.** La que habia aqui
    advertia de que «el flash cayendo hacia el fondo de la boca entra en el numero» — y
    seguia diciendolo despues de que el emisor empezara a descontar esa caida con la encia
    del propio paciente como referencia. Quien leyera el contenedor descartaria por
    artefacto una diferencia entre piezas que ya era real. La nota se compone de
    `correccion_iluminacion`, que es lo unico que sabe si se corrigio o no.
    """
    base = ("colour measured on the photograph; which tooth it belongs to comes from a model. NOT "
            "a certified shade-guide reading")
    if color.correccion_iluminacion is None:
        return (base + "; the falloff of the flash is NOT corrected: this value carries how far "
                "the light reached this tooth and cannot be compared with the others")
    b = color.correccion_iluminacion
    return (base + "; the falloff of the flash is removed with the patient's own gingiva as "
            f"reference (slope {b[0]:.2f}/{b[1]:.2f}/{b[2]:.2f} per channel), so the teeth CAN be "
            "compared with one another. The absolute level cannot, because the photograph carries "
            "no grey reference")


def clinical_layer(
    snapshot: TwinSnapshot, motivos: list[str], *, inferred: bool = False,
) -> dict[str, Any]:
    """Las observaciones por pieza, las medidas no regionales y el gate.

    Los tres van juntos porque los tres son lo mismo: **lo que un clínico no puede deducir
    mirando la geometría**. Un modelo enseña dónde está el 24; que su confianza sea 0,58 y
    que el informe no diga nada de él son datos, y esconderlos detrás del modelo entrega un
    twin que parece más firme de lo que es.
    """
    piezas: dict[str, dict[str, Any]] = {}
    for obs in snapshot.regional:
        a = obs.attributes
        if (obs.provenance.derivation is Derivation.INFERRED) != inferred or not (
                a.hallazgos or any(v is not None for v in (a.ph, a.n_raices, a.n_conductos))):
            continue
        d = piezas.setdefault(obs.region_id, _diente(obs.region_id))
        # ⚠️ **La procedencia va POR VALOR, y antes colgaba de la pieza.** `confidence`,
        # `agent` y `derivation` se escribian una vez por diente sobre un `setdefault`: con
        # dos observaciones de la misma pieza, `findings` se acumulaba y estos tres los
        # pisaba la ultima, de modo que un valor quedaba anunciado con la procedencia de
        # otro.
        marca = {
            "regulatory": {"layer": 3 if inferred else 1},
            # `deterministic` si lo saco un patron, `inferred` si lo propuso un modelo,
            # `null` si nadie lo declaro — que NO es lo mismo que determinista.
            "derivation": (obs.provenance.derivation.value
                           if obs.provenance.derivation else None),
            # ⚠️ **Que mide esto, dicho aqui porque el numero solo se malinterpreta.**
            # NO es «cuanto se fia el extractor»: es el eslabon mas debil de la cadena que
            # colgo este valor de ESTA pieza, y en la practica lo domina la confianza del
            # segmentador en el codigo FDI. Por eso un valor sacado por un patron
            # —`derivation: deterministic`— llega con 0,745: el patron es exacto, la pieza
            # a la que se le atribuye no lo es del todo.
            "confidence": round(obs.provenance.confidence, 3),
            "agent": obs.provenance.agent,
            "source_ref": (obs.provenance.source_file
                           if obs.provenance.source_file.startswith("sha256:") else None),
            # `null` si el informe no dice de qué día es. No se pone otra en su lugar.
            "observed": obs.timestamp and obs.timestamp.isoformat(),
            **({"model": obs.provenance.model} if obs.provenance.model else {}),
        }
        for key, value in (("ph", a.ph), ("n_roots", a.n_raices), ("n_canals", a.n_conductos)):
            if value is None:
                continue
            entry: dict[str, Any] = {"value": value, **marca}
            if key in d:
                previous = dict(d[key])
                alternatives = previous.pop("alternatives", [])
                previous.pop("selection", None)
                entry["alternatives"] = [*alternatives, previous]
                entry["selection"] = "last-observation-unreviewed"
            d[key] = entry
        if a.hallazgos:
            previos = d.get("findings", {}).get("value", [])
            nuevos = [
                {"system": SNOMED, "code": None, "display": h.value, "provenance": marca}
                for h in a.hallazgos
            ]
            d["findings"] = {
                "value": previos + nuevos, "coding": MAPEO_PENDIENTE, **marca,
                "provenance_scope": "group metadata describes last observation; "
                                    "each item preserves its original provenance",
            }

    # ⚠️ Las medidas NO regionales existen porque no caben en una pieza: indices de
    # oclusion, cargas por lado. `RegionalObservation` exige un codigo FDI, y tres de
    # estas no lo tienen — antes DESAPARECIAN.
    medidas = [
        {"name": m.nombre, "value": m.valor, "unit": m.unidad, "side": _lado(m.lado),
         "normal_min": m.normal_min, "normal_max": m.normal_max,
         "out_of_range": m.fuera_de_rango, "text": m.texto,
         # Sin `error`, nadie lo declaró. Con `value` vacío, se intentó y no se conoce.
         **({"error": m.error.model_dump(mode="json")} if m.error else {}),
         "provenance": {
             "agent": m.provenance.agent,
             "derivation": (m.provenance.derivation.value
                            if m.provenance.derivation else None),
             "model": m.provenance.model,
             "confidence": round(m.provenance.confidence, 3),
             **_origen(m.provenance.source_file),
             "regulatory": {"layer": 3 if inferred else 1},
         }}
        for m in snapshot.medidas
        if (m.provenance.derivation is Derivation.INFERRED) == inferred
    ]
    return _documento(piezas, 3 if inferred else 1, NOTA_INFERIDA if inferred else NOTA_TRANSCRITA,
                      medidas, motivos)


def colour_layer(snapshot: TwinSnapshot, numeradas_por: str | None = None) -> dict[str, Any]:
    """El color medido de cada diente, en un documento para `derived/`.

    `numeradas_por` es el asset con los códigos que dijeron de qué diente es cada píxel, si viaja.
    """
    piezas = {}
    for obs in snapshot.regional:
        if (c := obs.attributes.color) is None:
            continue
        valor = {
            "space": "CIELAB",
            "cervical": list(c.cervical),
            "middle": list(c.medio),
            "incisal": list(c.incisal),
            # Por su contenido, porque el nombre del fichero lleva datos del paciente.
            "from_photo": f"sha256:{c.foto_sha256}",
            "n_pixels": c.n_pixeles,
            "measured": True,
            "note": _nota_color(c),
        }
        # ⚠️ **Ausente NO es cero.** Una pieza sin corregir lleva dentro lo lejos que
        # le llego el flash y no es comparable con una corregida; un `0.0` por defecto
        # diria «se corrigio y no hizo falta», que es otra cosa.
        if c.correccion_iluminacion is not None:
            valor["illumination_slope"] = list(c.correccion_iluminacion)
        piezas[obs.region_id] = {**_diente(obs.region_id), "color": {
            "value": valor,
            "regulatory": {"layer": 3},
            # El cálculo lo es. Lo que no es una medida es de qué diente son los píxeles.
            "derivation": "deterministic",
            "derived_from": [valor["from_photo"], *([numeradas_por] if numeradas_por else [])],
            # Las fotos no dicen de qué día son. La de la visita puede ser la del CBCT, y la de
            # `obs` es la del informe que habla de esta pieza.
            "observed": None,
            # ⚠️ **Sin `confidence`, y es deliberado.** El del informe mide otra cosa
            # —el eslabon mas debil hasta la pieza— y ponerlo aqui diria que el color
            # vale 0,745. Lo que califica a esta medida es su propio soporte:
            # `n_pixels`, `illumination_slope` y `measured`.
        }}
    return _documento(piezas, 3, NOTA_DEL_COLOR)


def tooth_colours(z: zipfile.ZipFile) -> dict[str, dict[str, Any]]:
    """El color medido de cada diente de un contenedor, del código de la pieza a su valor.

    Mira en los dos sitios: los contenedores de antes del 2027-01-01 lo llevan en
    `clinical/observations.json`, y los de antes del 2026-09-02, sin separar el valor.
    """
    colores = {}
    for nombre in z.namelist():
        if nombre == OBSERVATIONS or re.fullmatch(r"derived/clinical_\d+\.json", nombre):
            for diente in json.loads(z.read(nombre)).get("teeth", []):
                if color := diente.get("color"):
                    colores[diente["fdi"]] = color.get("value", color)
    return colores


def _diente(fdi: str) -> dict[str, Any]:
    """Cómo se nombra una pieza.

    ⚠️ **`body_site` codificado, no solo el numero (D-5).** `fdi: "27"` es un entero con contexto
    implicito: un lector estadounidense lo lee en el Universal Numbering System y es OTRO diente. El
    `Observation` de FHIR al que esto se mapea espera un `bodySite` codificado, con su sistema
    declarado. `fdi` se queda porque es lo que el resto del contenedor usa como clave, y `body_site`
    es lo que un conector puede resolver sin suponer de que pais somos.
    """
    return {"fdi": fdi, "body_site": {
        "system": ISO_3950, "code": fdi, "display": f"FDI tooth {fdi}"}}


def _documento(
    piezas: dict[str, dict[str, Any]], capa: int, nota: str,
    medidas: list[dict[str, Any]] | None = None, motivos: list[str] | None = None,
) -> dict[str, Any]:
    """Un documento `uos-clinical/2.0`, para `clinical/` o para `derived/`."""
    return {
        "schema": "uos-clinical/2.0",
        "extension_of": "UOS v0.4: the base format defines no clinical attributes per tooth",
        "vocabulary": {
            "body_site": (
                "ISO 3950 (FDI) for `fdi`. A reader in the United States reads \"27\" in the "
                "Universal Numbering System, where it is ANOTHER tooth: FDI has to be converted, "
                "not assumed"
            ),
            "findings": (
                "`display` is a term of this writer's closed vocabulary, an internal control that "
                "does NOT interoperate. `code` is SNOMED CT and is not assigned"
            ),
        },
        "regulatory": {
            "layer": capa,
            "default": True,
            "note": nota,
            "confidence": (
                "the `confidence` of a value is NOT how sure the extractor was: it is the weakest "
                "link of the chain that put the value on THIS tooth, and the segmenter's "
                "confidence in the FDI code dominates it. That is why a `deterministic` value can "
                "come with 0.745 without contradicting itself"
            ),
            "layers": (
                "1 = acquired, or transcribed from a signed report; 2 = computed from declared "
                "sources without a trained model; 3 = the output of a model, or something that "
                "depends on one, written only under `derived/`"
            ),
        },
        "teeth": [piezas[k] for k in sorted(piezas)],
        "measurements": medidas or [],
        "review": {
            "note": "why a person has to review this case before it is handed over, in the "
                    "language of the clinic",
            "reasons": list(motivos or []),
        },
    }
