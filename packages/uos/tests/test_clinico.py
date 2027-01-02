"""La capa clínica: lo que el contenedor dice de cada pieza.

Ver `uos.clinico`. Es EXTENSION nuestra: el spec v0.3 no da sitio a atributos clínicos
por diente y los manda a un servidor FHIR externo, que es justo lo que impide que un
`.uos` suelto responda «qué dice el informe del 24».
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from core_schemas import (
    ClinicalAttributes,
    ColorCorona,
    Derivation,
    Hallazgo,
    Medida,
    Modality,
    Provenance,
    RegionalObservation,
    TwinSnapshot,
)
from uos.clinico import SNOMED, clinical_layer, colour_layer


def _snapshot(*observaciones: RegionalObservation) -> TwinSnapshot:
    return TwinSnapshot(
        acquisition_id="acq-1",
        timestamp=datetime.now(UTC),
        gaussian_field_ref="sha256:0",
        provenance=Provenance(source_file="x", modality=Modality.MESH, agent="a@0"),
        regional=list(observaciones),
    )


def _obs(fdi: str, **attrs) -> RegionalObservation:
    return RegionalObservation(
        region_id=fdi,
        attributes=ClinicalAttributes(**attrs),
        timestamp=datetime.now(UTC),
        provenance=Provenance(
            source_file="informe.pdf", modality=Modality.REPORT,
            agent="report-agent@0.1.0", confidence=0.9,
            derivation=Derivation.DETERMINISTIC,
        ),
    )


_COLOR = ColorCorona(
    cervical=(55.4, 9.6, 22.0), medio=(58.1, 8.9, 21.0), incisal=(57.2, 9.0, 26.1),
    foto_sha256="a" * 64, n_pixeles=10205,
    correccion_iluminacion=(0.65, 0.58, 0.68),
)


def test_el_color_medido_sale_en_la_ficha_de_la_pieza() -> None:
    """⚠️ **El color tiene que ser consultable, no solo pintable.**

    El campo gaussiano lo lleva como píxeles y eso basta para que el visor lo enseñe, pero
    no para responder «de qué color es el 26» sin abrir un PLY de 8 MB y buscar sus
    gaussianas. Aquí es un dato con su soporte y su origen.
    """
    ficha = colour_layer(_snapshot(_obs("26", color=_COLOR)))
    pieza = ficha["teeth"][0]
    assert pieza["fdi"] == "26"
    color = pieza["color"]["value"]
    assert color["space"] == "CIELAB"
    assert color["cervical"] == [55.4, 9.6, 22.0]
    assert color["n_pixels"] == 10205
    # ⚠️ El nombre del fichero NO viaja: los de una clínica llevan datos del paciente.
    assert color["from_photo"] == "sha256:" + "a" * 64
    # ⚠️ Y se dice lo que NO es: es color medido, no un tono de guía certificado.
    assert "NOT a certified" in color["note"]


def test_la_nota_del_color_dice_si_se_corrigio_la_iluminacion() -> None:
    """⚠️ **La nota se DERIVA de la medida; escrita a mano se queda mintiendo.**

    La que había aquí advertía de que «el flash cayendo hacia el fondo de la boca entra en
    el número», y siguió diciéndolo después de que el emisor empezara a descontar esa caída
    con la encía del propio paciente como referencia. Quien leyera el contenedor
    descartaría por artefacto una diferencia entre piezas que ya era real — y el caso donde
    se vio: `L*` recorría 22,7 puntos entre el 21 y el 27, y tras corregir recorre 5,6.

    Es la tercera vez en este proyecto que un descriptor escrito a mano se desincroniza de
    lo que describe. Por eso el test mira que la nota CAMBIE con el dato, no que contenga
    una frase concreta.
    """
    corregido = colour_layer(_snapshot(_obs("26", color=_COLOR)))
    color_ok = corregido["teeth"][0]["color"]["value"]
    nota_ok = color_ok["note"]
    assert "0.65/0.58/0.68" in nota_ok
    # Y el número también viaja: leer una frase no debería ser la única forma de saber si
    # dos tonos se pueden poner uno al lado del otro.
    assert color_ok["illumination_slope"] == [0.65, 0.58, 0.68]
    assert "CAN be compared" in nota_ok

    crudo = _COLOR.model_copy(update={"correccion_iluminacion": None})
    sin = colour_layer(_snapshot(_obs("26", color=crudo)))
    color_no = sin["teeth"][0]["color"]["value"]
    nota_no = color_no["note"]
    assert nota_no != nota_ok
    assert "illumination_slope" not in color_no
    # ⚠️ Ausente no es cero: una pieza sin corregir NO es comparable con una corregida, y
    # la nota tiene que decirlo, no callarse.
    assert "cannot be compared" in nota_no


def test_cada_dato_lleva_su_fecha_o_dice_que_no_la_tiene() -> None:
    """`null` es «no declarado». Y el color es de las fotos, que no traen la suya."""
    con = _obs("16", ph=5.2, color=_COLOR).model_copy(
        update={"timestamp": datetime(2024, 3, 11, tzinfo=UTC)})
    sin = _obs("26", ph=6.1, color=_COLOR).model_copy(update={"timestamp": None})
    [a, b] = clinical_layer(_snapshot(con, sin), [])["teeth"]
    assert a["ph"]["observed"] == "2024-03-11T00:00:00+00:00" and b["ph"]["observed"] is None
    assert [d["color"]["observed"] for d in colour_layer(_snapshot(con, sin))["teeth"]] == [
        None, None]


@pytest.mark.parametrize(("del_informe", "lado"), [
    ("I", "left"), ("D", "right"), ("izquierdo", "left"), ("Derecha", "right"), ("left", "left"),
    ("bilateral", "both"), (None, None), ("", None), ("anterior", None),
    ("A", None),  # «ambos» o «anterior»: no se sabe
])
def test_el_lado_de_una_medida_va_con_las_palabras_del_formato(del_informe, lado) -> None:
    """Copiaba la letra del informe, y quien no sabe español no sabe qué es una `D`."""
    medida = Medida(
        nombre="POC TA", valor=88.09, lado=del_informe, texto=f"POC TA 88.09% {del_informe}",
        provenance=Provenance(source_file="x", modality=Modality.REPORT, agent="a@0"))
    [sale] = clinical_layer(_snapshot().model_copy(update={"medidas": [medida]}), [])[
        "measurements"]
    assert sale["side"] == lado and sale["text"] == medida.texto


def test_una_pieza_sin_color_no_sale_entre_los_colores() -> None:
    """Ausente no es lo mismo que nulo: si no se midió, no aparece."""
    snapshot = _snapshot(_obs("24", ph=6.2), _obs("26", color=_COLOR))
    assert [d["fdi"] for d in colour_layer(snapshot)["teeth"]] == ["26"]


def test_el_color_no_va_con_lo_que_dice_el_informe() -> None:
    """Son dos afirmaciones sobre el mismo diente y van en documentos distintos: lo del informe se
    queda al quitar la inferencia, y el color se va con ella."""
    snapshot = _snapshot(_obs("26", hallazgos=[Hallazgo.RESTAURACION], color=_COLOR),
                         _obs("17", color=_COLOR))
    [pieza] = clinical_layer(snapshot, [])["teeth"]
    assert pieza["fdi"] == "26" and "color" not in pieza
    hallazgo = pieza["findings"]["value"][0]
    assert hallazgo["system"] == SNOMED
    assert hallazgo["code"] is None
    assert hallazgo["display"] == "restauracion"
    assert hallazgo["provenance"]["derivation"] == "deterministic"
    colores = colour_layer(snapshot)
    assert [set(d) for d in colores["teeth"]] == [{"fdi", "body_site", "color"}] * 2
    assert colores["measurements"] == [] and colores["review"]["reasons"] == []


def test_la_capa_declara_su_estatuto_regulatorio() -> None:
    """Layer 1 como DEFECTO del fichero: la transcripción de un informe firmado.

    NO es `derived/`: borrar lo inferido no puede llevarse por delante lo que dice el
    informe. Y no es una afirmación sobre todo el contenido — lo que se midió sobre una
    fotografía es capa 2 y lo declara en su sitio (ver el test siguiente).
    """
    ficha = clinical_layer(_snapshot(_obs("11", ph=6.8)), ["revisar"])
    assert ficha["regulatory"]["layer"] == 1
    assert ficha["review"]["reasons"] == ["revisar"]


def test_la_capa_va_POR_VALOR() -> None:
    """B-2: `derivation` dice cómo se obtuvo el dato, y la capa, qué es. Hacen falta las dos."""
    ficha = clinical_layer(_snapshot(_obs("26", hallazgos=[Hallazgo.RESTAURACION])), [])
    assert ficha["teeth"][0]["findings"]["regulatory"]["layer"] == 1
    # El defecto del fichero se declara COMO defecto, no como afirmacion sobre el todo.
    assert ficha["regulatory"]["default"] is True


def test_el_color_es_capa_3_y_dice_de_que_depende() -> None:
    """La cuenta es una mediana de píxeles y se repite igual. Pero de qué diente es cada píxel lo
    dicen los códigos que puso un modelo, y sin ellos el color no es de ninguno."""
    ficha = colour_layer(_snapshot(_obs("26", color=_COLOR)), "asset.seg_teeth")
    color = ficha["teeth"][0]["color"]
    assert ficha["regulatory"]["layer"] == color["regulatory"]["layer"] == 3
    assert color["derivation"] == "deterministic"
    assert color["derived_from"] == ["sha256:" + "a" * 64, "asset.seg_teeth"]
    # Si las etiquetas no viajan, no se cita un asset que no está.
    sin = colour_layer(_snapshot(_obs("26", color=_COLOR)))
    assert sin["teeth"][0]["color"]["derived_from"] == ["sha256:" + "a" * 64]
    # ⚠️ El `confidence` del informe NO se copia al color. Mide el eslabon mas debil de la
    # cadena que colgo un valor de esta pieza —lo domina el segmentador— y sobre el color
    # diria algo que nadie ha medido. Al color lo califican `n_pixels` y `measured`.
    assert "confidence" not in color and color["value"]["measured"] is True


def test_el_hallazgo_sale_CODIFICADO_y_su_codigo_va_a_null_a_proposito() -> None:
    """D-5: `findings: ["aparato_ortodoncico"]` no interopera con nada.

    Ni con el `Observation` de FHIR al que se mapea —que espera un `code` codificado— ni
    con un sistema de gestion de practica extranjero, ni con un segundo implementador. El
    vocabulario cerrado de `core_schemas.Hallazgo` es buen control interno y no puede
    viajar como codigo, asi que sobrevive en `display`.

    ⚠️ **Y `code` va a `null`, que es la mitad importante de este test.** Asignar un
    identificador SNOMED es terminologia clinica: exige un navegador con licencia y alguien
    que responda por la equivalencia. Un codigo inventado seria indistinguible de uno
    correcto para el conector que lo resuelva contra un servidor — el fallo plausible,
    silencioso y ya dentro del dato clinico que el ADR 003 llama el peor. `null` dice «no
    mapeado»; un numero a ojo dice «mapeado» y miente.
    """
    ficha = clinical_layer(
        _snapshot(_obs("26", hallazgos=[Hallazgo.CARIES])), []
    )
    hallazgo = ficha["teeth"][0]["findings"]["value"][0]

    assert hallazgo["system"] == SNOMED
    assert hallazgo["display"] == "caries"
    assert hallazgo["code"] is None
    # Y el fichero DECLARA por que va nulo, para que nadie lo lea como un hueco.
    assert "terminologist" in ficha["teeth"][0]["findings"]["coding"]


def test_lo_inferido_se_separa_de_lo_transcrito():
    obs = _obs("26", ph=6.2, color=_COLOR)
    obs.provenance = obs.provenance.model_copy(update={
        "derivation": Derivation.INFERRED, "model": "test:model",
    })
    snapshot = _snapshot(obs)
    clinico = clinical_layer(snapshot, [])
    inferido = clinical_layer(snapshot, [], inferred=True)
    assert clinico["teeth"] == []
    assert "color" not in inferido["teeth"][0]
    assert inferido["teeth"][0]["ph"]["regulatory"]["layer"] == 3
    assert inferido["teeth"][0]["ph"]["model"] == "test:model"
    assert obs.attributes.ph == 6.2  # La exportacion no muta el twin.


def test_hallazgos_acumulados_conservan_procedencias_distintas():
    primero = _obs("26", hallazgos=[Hallazgo.CARIES])
    segundo = _obs("26", hallazgos=[Hallazgo.RESTAURACION])
    segundo.provenance = segundo.provenance.model_copy(update={"agent": "otro@1"})
    hallazgos = clinical_layer(_snapshot(primero, segundo), [])["teeth"][0]["findings"]["value"]
    assert [h["provenance"]["agent"] for h in hallazgos] == ["report-agent@0.1.0", "otro@1"]


def test_valores_contradictorios_no_se_pierden_al_agrupar_por_diente():
    primero = _obs("26", ph=6.2)
    segundo = _obs("26", ph=7.1)
    segundo.provenance = segundo.provenance.model_copy(update={"agent": "otro@1"})
    value = clinical_layer(_snapshot(primero, segundo), [])["teeth"][0]["ph"]
    assert value["value"] == 7.1
    assert value["alternatives"][0]["value"] == 6.2
    assert value["alternatives"][0]["agent"] == "report-agent@0.1.0"
    assert value["selection"] == "last-observation-unreviewed"
