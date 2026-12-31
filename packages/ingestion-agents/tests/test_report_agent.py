"""`report-agent`: extracción regional (pH por FDI) con el backend determinista."""

from __future__ import annotations

import hashlib
import random
from datetime import UTC, datetime
from pathlib import Path

import pytest
from core_schemas import (
    ClinicalAttributes,
    Derivation,
    Hallazgo,
    Modality,
    ModalityStatus,
    Support,
)
from ingestion_agents import ArtifactStore, ReportAgent, report_agent
from ingestion_agents.report_agent import (
    _EXTRACTION_TOOL,
    _OTRA_FORMA,
    _lectura_simple,
    _limite,
    extract_ph_by_rules,
    extract_text,
    lee_tabla,
    report_date,
    valida_propuestas,
)


# --- extracción por reglas ------------------------------------------------- #
def _lee(frase: str) -> dict[str, dict[str, object]]:
    """Los números que las reglas dan por transcritos de una frase, por pieza."""
    fuera: dict[str, dict[str, object]] = {
        c: {"ph": v} for c, v in extract_ph_by_rules(frase).findings.items()}
    for pieza, campos in lee_tabla(frase).piezas.items():
        numeros = {k: v for k, v in campos.items() if k != "hallazgos" and v is not None}
        if numeros:
            fuera.setdefault(pieza, {}).update(numeros)
    return fuera


def test_formato_tabulado() -> None:
    assert extract_ph_by_rules("Diente 16: pH 5.4").findings == {"16": 5.4}


def test_coma_decimal() -> None:
    """Los informes en español escriben `5,4`."""
    assert extract_ph_by_rules("Diente 26 — pH 5,9").findings == {"26": 5.9}


def test_notacion_con_punto() -> None:
    """FDI también se escribe `1.6`; no debe confundirse con un decimal."""
    assert extract_ph_by_rules("Diente 1.6 presenta pH 6.2").findings == {"16": 6.2}


def test_orden_invertido() -> None:
    assert extract_ph_by_rules("pH 6.1 en el diente 36").findings == {"36": 6.1}


@pytest.mark.parametrize("sep", [":", "=", ""])
def test_separadores(sep: str) -> None:
    assert extract_ph_by_rules(f"Diente 21 pH{sep} 6.8").findings == {"21": 6.8}


def test_varias_lineas() -> None:
    texto = "Diente 16: pH 5.2\nDiente 21: pH 6.8\nDiente 26: pH 5.9\n"
    assert extract_ph_by_rules(texto).findings == {"16": 5.2, "21": 6.8, "26": 5.9}


def test_cada_ph_se_empareja_con_el_diente_de_su_linea() -> None:
    """El fallo silencioso a evitar: colgar un pH del diente equivocado."""
    texto = "Diente 16: pH 5.2\nDiente 47: pH 7.0\n"
    assert extract_ph_by_rules(texto).findings == {"16": 5.2, "47": 7.0}


def test_linea_sin_diente_se_descarta() -> None:
    """Mejor no ingerir que ingerir mal."""
    assert extract_ph_by_rules("pH medio de la arcada: 6.4").findings == {}


def test_linea_sin_ph_se_descarta() -> None:
    assert extract_ph_by_rules("Diente 16 con restauración de composite.").findings == {}


def test_valor_fuera_de_rango_se_descarta() -> None:
    """`7.4` mal leído como `74`: lo caza la ontología antes del contrato."""
    assert extract_ph_by_rules("Diente 16: pH 74").findings == {}
    assert extract_ph_by_rules("Diente 16: pH 1.2").findings == {}


def test_codigo_fdi_inexistente_se_descarta() -> None:
    assert extract_ph_by_rules("Diente 19: pH 6.0").findings == {}


# --- un número suelto se transcribe; dentro de una frase, lo decide una persona ------------- #
@pytest.mark.parametrize("frase", [
    "Diente 16 con caries oclusal. La pieza 26 presenta tres raíces y cuatro conductos.",
    "Diente 26 con lesión periapical en dos raíces.",
    "Diente 36 endodonciado, con dos conductos obturados y uno sin tratar.",
    "Diente 46 con posiblemente tres raíces.",
    "Diente 46 Diente, 3 raíces, no se aprecia bien.",
    "Diente 46 con posible cuarto conducto; se ven 3 conductos, quizá 4 conductos.",
    "Diente 14 no tiene dos raíces.",
    "Diente 14 con dos raíces. Corrección: tiene una sola raíz.",
    "Diente 47 pendiente de localizar tres conductos en la próxima cita.",
    "Diente 46 ausente, quedan dos raíces retenidas.",
    "Diente 46 con 3 o 4 conductos.",
    "Diente 46 con 12 conductos.",
    "Diente 36 endodonciado en 2021 conductos bien obturados.",
    "Diente 46 sano.\n\nResumen: 3 conductos.",
    "En la pieza 16 no se midió; se considera normal un pH de 7.",
    "En la pieza 16 no se midió, pH de 7.",
    "Caries en el 26 y mancha en el 16, este con un pH de 5,4.",
    "Paciente de 45 años con un pH de 6,8 en saliva.",
    "Revisión del 12/11/24: pH de 6,8 en la 36.",
    "En la 16 ya no hay un pH de 5,2 como en la visita anterior.",
    "En la 16 podría haber un pH cercano a 5, sin confirmar.",
    "Pieza 16: pH de 5 a 6.",
    "Pieza 16: pH 5-6.",
    "Pieza 16: pH 5 – 6.",
    "Pieza 16 por debajo de un pH de 5,5.",
    "Tooth #14: pH 6.1",
    # Lo que cambia el dato está al otro lado de una coma, un punto, un paréntesis o una «y».
    "Se aplica en la 16 flúor acidulado (pH 3,5).",
    "Mancha blanca en la 36. Saliva: pH 6,8.",
    "Todas las piezas salvo la 16: pH 6,8.",
    "Todas las piezas salvo\nla 16: pH 6,8.",
    "Diente 46: no medido; valor normal, pH 7.",
    "Diente 26 Diente, lesión periapical (dos raíces).",
    "Diente 26 Diente, lesión en la furca y dos raíces.",
    "Diente 26 Diente, caries en dos raíces.",
    "Diente 26 Diente, caries, en dos raíces.",
    "Diente 26 Diente, reabsorción, de 2 raíces.",
    "Diente 46 Diente, faltan por obturar el distal y 2 conductos.",
    "Diente 36 Diente, dos conductos y uno sin tratar.",
    "Diente 36 Diente, dos conductos\nobturados y uno sin tratar.",
    "Diente 17 Diente, sano.\nCordal: 2 raíces.",
    "Bolsa de 14 mm y pH de 5,1 en la pieza 36.",
    # Detrás, hasta la coma, tampoco.
    "Diente 16: pH 5,4 (medición anulada).",
    "Diente 16: pH 5,2 → 6,8",
    "Diente 16 | pH 5,2 | 6,8",
    "Diente 16: pH 5,2, 5,6 y 5,4 en tres medidas.",
    "Diente 16: pH 5'4",
    "Diente 16 Diente, >3 conductos.",
    # Un número que no es una pieza.
    "Revisión del 12/03/24: pH de 6,8.",
    "Control 21.09.25, pH 6,4",
    "Muestra 12: pH 6,8",
    "Conserva 28 dientes, pH 6,8.",
    "Edad: 45. pH 6,8",
    "Toma a las 11:30, pH 5,2",
    # El pH de otra cosa, dicho después. Y lo que lo anula, en la casilla de al lado.
    "Diente 16 sano, pH 6,8, en saliva.",
    "Diente 16: pH 5,4, descartado.",
    "Diente 16 | pH 5,4 | objetivo",
    "Diente 16 Diente, 3 raíces, 2 visibles.",
])
def test_un_numero_dentro_de_una_frase_no_se_transcribe_y_lo_ve_alguien(
    frase: str, tmp_path: Path
) -> None:
    """Escrito igual que un dato, dice otra cosa: otra pieza, una duda, un plan, un cálculo."""
    assert _lee(frase) == {}
    ruta = tmp_path / "informe.txt"
    ruta.write_text(frase, encoding="utf-8")
    salida = ReportAgent().ingest(ruta)
    assert salida.ok and salida.provenance.confidence < 0.7
    assert any(frase.split()[0] in x for x in salida.para_revisar), "con su frase delante"


@pytest.mark.parametrize(("frase", "numeros"), [
    ("Diente 16 Diente, 3 raíces, 4 canales, Signos de caries (Dentina).",
     {"16": {"n_raices": 3, "n_conductos": 4}}),
    ("Diente 16 Diente. 3 raíces. 4 conductos.", {"16": {"n_raices": 3, "n_conductos": 4}}),
    ("Diente 16 Diente, 2 raíces, contacto con el 17.", {"16": {"n_raices": 2}}),
    ("Diente 16: sin caries, pH 6,8.", {"16": {"ph": 6.8}}),
    ("El diente 16 muestra pH 5,2, compatible con desmineralización.", {"16": {"ph": 5.2}}),
    ("pH 5.8 en el diente 3.6", {"36": {"ph": 5.8}}),
    ("Diente 16 (primer molar superior derecho): pH 5,4", {"16": {"ph": 5.4}}),
    # Las tablas, con lo que cada una pone entre columna y columna.
    *((f"Diente 16{s}pH 5,4{s}3 raíces{s}4 conductos{s}lesión periapical",
       {"16": {"ph": 5.4, "n_raices": 3, "n_conductos": 4}})
      for s in ("\t", "   ", " | ", " / ", " - ", " · ")),
])
def test_un_numero_dado_como_un_dato_se_transcribe(
    frase: str, numeros: dict[str, dict[str, object]]
) -> None:
    assert _lee(frase) == numeros


@pytest.mark.parametrize(("frase", "valores"), [
    ("Diente 16, 3 raíces, 4 conductos, caries, pH 5,4", 4),
    ("Diente 16: 3 raíces, caries", 2), ("DIENTE 16 DIENTE, 3 RAÍCES, CARIES.", 2),
    ("Diente 16 Diente, con tres raíces y cuatro conductos, sin hallazgos.", 2),
    # «3⏎Conductos» se leía como tres conductos.
    ("Diente 16\nRaíces: 3\nConductos: 4\nDiente 14\nConductos: 2\nRaíces: 1", 4),
    ("Diente 16: pH 5,4. Diente 26: pH 6,1", 1), ("Diente 16\npH: 5,2 / 5,4", 1),
    ("El diente 16 muestra un pH de 5,2.", 1), ("pH 5,8 en el diente 3.6.", 1),
])
def test_lo_que_va_de_otra_forma_no_entra_y_lo_ve_alguien(
    frase: str, valores: int, tmp_path: Path
) -> None:
    """Se entiende, pero cada forma nueva que se dejaba entrar metía datos falsos."""
    ruta = tmp_path / "informe.txt"
    ruta.write_text(frase, encoding="utf-8")
    salida = ReportAgent().ingest(ruta)
    assert sum(_OTRA_FORMA in x for x in salida.para_revisar) == valores
    assert salida.provenance.confidence < 0.7


def test_la_lectura_estricta_solo_quita() -> None:
    """Nada entra que no viera ya el patrón de siempre, venga como venga."""
    azar = random.Random(0)
    filas = ("Diente {} Diente, {}, {}.", "Diente {}  {}  {}", "Diente {} | {} | {}", "{}: {}, {}",
             "Diente {}, {}, {}", "Diente {}: {}. {}", "Diente {}\n{}\n{}", "DIENTE {} {} {}")
    datos = ("3 raíces", "2 raíces", "Raíces: 2", "tres raíces", "4 conductos", "caries", "ausente",
             "restauración", "sano", "pH 5,4", "pH: 6,1", "pH de 5,2", "pH 5,2 / 5,4")
    entran = fuera = 0
    for _ in range(2000):
        texto = "\n".join(
            azar.choice(filas).format(azar.choice((16, 26)), *azar.choices(datos, k=2))
            for _ in range(azar.randint(1, 3)))
        simple, numeros, tabla = _lectura_simple(texto), _lee(texto), lee_tabla(texto)
        for pieza, campos in numeros.items():
            assert campos.items() <= simple[pieza].items(), texto
        for pieza, campos in tabla.piezas.items():
            assert {*campos["hallazgos"]} <= {*simple.get(pieza, {}).get("hallazgos", ())}, texto
        entran += bool(numeros or tabla.piezas)
        fuera += _OTRA_FORMA in str(tabla) + str(extract_ph_by_rules(texto))
    assert entran > 300 and fuera > 300, "y tiene que haber de las dos cosas"


@pytest.mark.parametrize(("frase", "campo"), [
    ("El diente 16 presenta pH 5,4", "ph"),
    ("Se midió pH 5,4 en la pieza 16", "ph"),
    ("Diente 16 Diente, sano, con 3 raíces", "n_raices"),
    ("Diente 16 Diente, 4 conductos, signos de caries (dentina), 3 raíces", "n_raices"),
])
def test_una_palabra_que_no_se_reconoce_lo_manda_a_revision(frase: str, campo: str) -> None:
    """La lista de lo que cambia un dato no se acaba nunca: vale con que haya algo sin entender."""
    assert campo in _lee(frase)["16"]
    palabras = frase.split()
    desde = 2 if frase.startswith("Diente") else 0  # en una tabla, lo de antes es de otra pieza
    for i in range(desde, len(palabras) + 1):
        rara = " ".join([*palabras[:i], "zanahoria", *palabras[i:]])
        assert campo not in _lee(rara).get("16", {}), rara


@pytest.mark.parametrize("titulo", [
    # Está por hacer.
    "PLAN DE TRATAMIENTO", "Plan de tratamiento.", "Plan de tratamiento: fase restauradora",
    "Tratamiento propuesto:", "Fase 1: urgencias", "Presupuesto nº 1234", "Se recomienda:",
    "Se recomienda realizar los siguientes tratamientos:", "Trabajos a realizar", "A realizar:",
    "Plan de tratamiento\nPágina 2", "Plan de tratamiento\nCentro de Diagnóstico Dental",
    "Plan de tratamiento\nInforme odontológico - Página 2", "Plan\n⚫ ⚫\n12/03/2024",
    "Plan de tratamiento\nPaciente: Ana Ejemplo", "Plan de tratamiento\nFecha: 12/03/2024",
    # Es de antes, es una duda o es de otra cosa.
    "Antecedentes", "Visita anterior (2023):", "Visita anterior: 12/03/2019",
    "Historia dental", "Estado inicial",
    "CBCT previo (2021)", "Resultados de 2019", "Fecha de la visita anterior\n12/03/2019",
    "Sospecha diagnóstica", "Hallazgos dudosos", "Diagnóstico diferencial",
    "Valores de referencia", "pH de la saliva:",
    # No se entiende entero.
    "Evaluación del riesgo de caries", "Resultado esperado", "Diagnóstico provisional",
    "Exploración de la madre", "Medidas preventivas", "Resultados del grupo de control",
    "Observaciones: pendiente de cirugía",
    "Alternativa terapéutica\n=====", "Conducta a seguir", "Leyenda de colores", "Trabajos",
    # Un título que solo dice dónde, o de qué es cada columna, no quita el que lleva encima.
    *(f"Plan de tratamiento\n{x}" for x in (
        "Cuadrante 1", "1er cuadrante", "Maxilar superior", "Pieza | Descripción", "Dr. Pérez",
        "Nº  Descripción", "Detalle por diente", "Informe dental 2/3", "2 de 3", "(continuación)")),
    "Antecedentes\nDiente | Hallazgos", "Plan de tratamiento: 12/03/2024\nPaciente: Ana López",
    "Presupuesto nº 1234\nEdad: 45", "Se recomienda realizar los siguientes tratamientos.",
    # Y lo que va entre el título y la tabla, tampoco.
    *(f"Estimación de trabajos\n{x}" for x in (
        "Paciente: Ana López\nEdad: 45", "Se adjunta el detalle que pidió el paciente.",
        "Pieza | Descripción")),
    # El número del apartado, o la pieza que nombra el título.
    "3.2 Plan de tratamiento", "12. Plan de tratamiento", "2.2 Antecedentes odontológicos",
    "Plan de tratamiento de la 16", "Estado previo de la pieza 16",
    # De otro día, sin decir el día exacto.
    "Radiografías anteriores", "Hallazgos anteriores", "CBCT previo (12/2021)", "Control 1",
    "Visita anterior: mayo de 2019", "CBCT previo: Clínica Robles", "2º control",
    "Estado inicial: enero de 2023", "Estado hace 5 años", "Última revisión: marzo de 2021",
    "En observación", "Caries en estudio",
])
def test_lo_que_va_bajo_un_titulo_de_otra_cosa_no_entra(titulo: str, tmp_path: Path) -> None:
    """En un plan, «Diente 16 Restauración» todavía no ha pasado."""
    texto = (f"{titulo}\n\nDiente 16 Restauración, 3 raíces.\nDiente 26: pH 5,4\n\n"
             "Exploración actual\nDiente 36 Restauración.\nDiente 46: pH 6,8")
    ruta = tmp_path / "informe.txt"
    ruta.write_text(texto, encoding="utf-8")
    salida = ReportAgent().ingest(ruta)
    assert {o.region_id for o in salida.regional} == {"36", "46"}
    assert salida.provenance.confidence < 0.7 and "mira el título" in salida.detail


@pytest.mark.parametrize(("titulo", "otro", "entra"), [
    # Un plan o unos antecedentes acaban en el apartado que sigue. Una visita anterior, no: ese día
    # también se exploró.
    ("Plan de tratamiento", "Exploración", True), ("Antecedentes", "Hallazgos", True),
    ("Última visita: 12/05/2023", "Hallazgos", True), ("Trabajos", "CBCT", True),
    ("Visita anterior", "Exploración", False), ("CBCT previo (12/2021)", "Hallazgos", False),
    ("Control 1", "Exploración", False), ("Antecedentes", "Estado dental", False),
    ("Plan de tratamiento", "CBCT", False), ("Trabajos", "Cuadrante 1", False),
])
def test_que_titulo_cierra_el_apartado_de_encima(titulo: str, otro: str, entra: bool) -> None:
    assert bool(_lee(f"{titulo}\n{otro}\nDiente 16: pH 5,4")) is entra


def test_una_frase_de_otro_dia_solo_pone_en_duda_su_pieza() -> None:
    tabla = lee_tabla("En la visita anterior, Diente 16 caries\nDiente 26 Diente, 3 raíces.")
    assert list(tabla.piezas) == ["26"] and list(tabla.dudosos) == [("16", Hallazgo.CARIES)]


def test_un_plan_en_la_misma_linea_que_su_primera_pieza_tambien_es_un_titulo() -> None:
    texto = "Plan de tratamiento: Diente 16 Restauración.\nDiente 26 Restauración."
    assert lee_tabla(texto).piezas == {} and len(lee_tabla(texto).dudosos) == 2


@pytest.mark.parametrize("linea", [
    "Paciente sin antecedentes de interés.", "Antecedentes: ninguno",
    "Diente 26\nHallazgos: ninguno\nPlan de tratamiento: corona",
    "CLÍNICA DENTAL LOS ROBLES\nPaciente: Ana Ejemplo\nFecha: 2024-05-10",
    "Hallazgos radiológicos", "Cuadrante 1", "Sector anterior", "Odontograma actual",
    "Medición de pH", "Exploración clínica\nSe observa buena higiene general.",
    "Diente | pH | Raíces", "Fecha del estudio\n12 may 2024, 11\x0026", "12/03/2024",
    "Fecha de la visita: 12/03/2024",
    "Colores del dibujo\nA B C D", "Plan de tratamiento: ninguno",
    "Por ahora no precisa ningún tratamiento.",
    # El membrete, con el nombre del paciente suelto si detrás viene el título del informe.
    "CLÍNICA ROBLES\nC/ Mayor 3, 28001 Madrid\nTel. 910 000 000\nDra. Ana Ejemplo",
    "Ana López\nInforme dental", "Ana López, 45 años", "Referencia: 12/2024", "Voxel 0,2 mm",
    "Informe de CBCT AI\nAna López, 12 may 1990, 34 y.o.\nFecha del estudio\n12 may 2024, 11\x0026",
    "Dientes anteriores", "1er cuadrante", "Nº | pH | Raíces", "Hallazgos patológicos",
    "Análisis diente a diente", "Grupo anterior", "Informe nº 1234\nFecha: 12/05/2024",
    "*** HALLAZGOS ***", "A) Hallazgos", "Antecedentes\nNo refiere.\nExploración",
    "Actuaciones\nExploración",
])
def test_lo_que_no_cambia_lo_de_debajo_no_estorba(linea: str) -> None:
    assert _lee(f"{linea}\nDiente 16  pH 5,4  3 raíces") == {"16": {"ph": 5.4, "n_raices": 3}}


_AUSENTE, _CARIES, _RESTAURACION = Hallazgo.AUSENTE, Hallazgo.CARIES, Hallazgo.RESTAURACION


@pytest.mark.parametrize(("pieza", "que", "texto"), [
    # Lo que falta es otra cosa: el empaste, el bracket, la caries.
    *(("36", _AUSENTE, f"Diente 36{x}") for x in (
        " bracket ausente.", " restauración oclusal ausente.", " esmalte oclusal ausente.",
        "\nCaries: ausente\nRestauración: presente", " | Caries | Ausente", " caries ausente.",
        " Signos de caries: ausente.", " Diente, sano.\nTercer molar ausente.")),
    # Es de otra pieza, que el informe no llama por su número.
    *(("46", _CARIES, f"Diente 46 {x}") for x in (
        "Diente, 2 raíces.\nTercer molar inferior derecho: caries.",
        "Diente, sano. Segundo molar, caries oclusal.", "sano. La pieza distal presenta caries.")),
    ("36", "ph", "Diente 36 sano. Segundo molar: pH 5,1."),
    ("14", "n_raices", "Diente 14 Diente, sano. Segundo premolar, 1 raíz."),
    # Una casilla sin marcar.
    *(("16", _CARIES, f"Diente 16{x}") for x in (
        "\n[ ] Caries\n[x] Restauración", "\n- [ ] Caries\n- [x] Restauración",
        "\n( ) Caries\n(x) Restauración", "  □ Caries  ■ Restauración")),
    ("16", _CARIES, "Diente 16  Caries  Restauración\nDiente 17  Caries  Restauración"),
    ("16", _AUSENTE, "Diente 16 Caries Ausente\nDiente 17 Caries Ausente"),
    # Un renglón que es el título de lo que sigue, no la última celda de lo de antes.
    ("26", _CARIES, "Hallazgos\nDiente 16\nDiente 26\nCaries\nDiente 36\nDiente 46"),
    ("48", _CARIES, "Diente 48 Diente, 2 raíces.\nCaries\nRestauración\nLeyenda de colores"),
    # Tablas que dicen en la cabecera de qué es cada columna.
    ("17", _CARIES, "Diente 16 | Diente 17\nCaries | Restauración"),
    ("17", _CARIES, "Diente 16 y Diente 17 caries."),
    ("16", _AUSENTE, "Diente 16 | Ausente | Presente"),
    ("16", _RESTAURACION, "Diente | Hallazgo | Tratamiento\nDiente 16 | Caries | Restauración"),
    ("16", _CARIES, "Diente | Estado inicial | Actual\nDiente 16 | Caries | Restauración"),
    # Dos fechas: lo de la primera ya no es así.
    ("16", _CARIES, "Historial\n2019-03-12 Diente 16 caries.\n2019-04-20 Diente 26 sano."),
    ("16", _CARIES, "12/03/2019 Diente 16 caries.\n20/04/2024 Diente 26 restauración."),
    ("16", _CARIES, "Fecha: 2019-05-10\nDiente 16 caries.\n"
                    "Fecha: 2024-05-10\nDiente 26 restauración."),
    ("16", "ph", "Visita 1\nDiente 16: pH 5,2\nVisita 2\nDiente 26: pH 6,8"),
    *(("16", _CARIES, f"{a}\nDiente 16 caries.\n\n{b}\nDiente 26 sano.") for a, b in (
        ("Dr. Pérez, 12/03/2019", "Dr. Gil, 20/04/2024"), ("2019", "2024"), ("11/2019", "05/2024"),
        ("Dr. Pérez, 2019", "Dra. Gil, 2024"),
        ("Fecha: 20/04/2024\nControl del 12/03/2019", "Control del 20/04/2024"),
        ("Fecha: 20/04/2024\nCBCT: 12/03/2019", "CBCT: 20/04/2024"),
        # Dos días, dichos de otra manera.
        ("Consulta de marzo", "Consulta de mayo"), ("Hace más de 5 años", "Exploración"),
        ("Primer CBCT", "Segundo CBCT"), ("Exploración 1", "Exploración 2"),
        ("Visita anterior: mayo de 2019\nHallazgos", "Visita actual: mayo de 2024\nHallazgos"))),
    # Lo que parece un dato del membrete y es quién paga, quién no quiere o un número de pedido.
    *(("26", _RESTAURACION, f"Hallazgos\nDiente 16 caries.\n\n{x}\nDiente 26 restauración.")
      for x in ("Autorizado por la mutua", "Rechazado por Ana López", "Solicitado por el paciente",
                "Paciente rechaza:", "Orden de trabajo 12345", "3.1 Plan de restauración")),
    # Un campo no quita el plan que lleva encima, ni un punto final el título de su fila.
    ("16", _RESTAURACION, "Presupuesto: 118\nEdad: 45\nDiente 16 restauración."),
    ("16", _RESTAURACION, "Alternativa: Diente 16 restauración."),
    # Dos pacientes en el mismo informe.
    *(("26", _CARIES, f"{a}\nDiente 16 caries.\n{b}\nDiente 26 caries.") for a, b in (
        ("Paciente Ana López", "Paciente Luis Gil"), ("Nombre: Ana López", "Nombre: Luis Gil"))),
    ("26", _CARIES, "Paciente: Ana López\nDiente 16 caries.\n"
                    "Paciente: Luis Gil\nDiente 26 caries."),
    ("16", "ph", "Paciente 1\nDiente 16: pH 5,4\nPaciente 2\nDiente 26: pH 6,8"),
    # Lo que lo cambia va en la casilla de al lado.
    *(("16", _CARIES, f"Diente 16{x}") for x in (
        " | Caries | Posible", " | Caries | 2019", " Diente, caries, descartada.",
        " Diente, caries. Resuelta.", "\nCaries\nResuelta")),
    ("16", _RESTAURACION, "Diente 16 | Restauración | 60 €"),
    # Lo dice y luego lo niega.
    ("16", _CARIES, "Diente 16 Diente, caries.\n\nConclusión\nDiente 16 sin caries."),
    ("16", _CARIES, "Diente 16 Diente, caries.\n\nConclusión\nDiente 16 sano."),
    ("16", _CARIES, "Diente 16 Diente, caries.\n\nConclusión\nDiente 16. Sano."),
    ("16", _CARIES, "Diente 16 Diente, caries.\nDiente 16 Diente, caries dudosa."),
    ("16", _CARIES, "Diente 16 Diente, caries.\nDiente 16 no se confirma la caries."),
    # Un título que no se conoce, aunque se repita.
    ("26", _RESTAURACION, "Actuaciones\nDiente 16 sano.\nActuaciones\nDiente 26 restauración."),
    # Otra frase lo niega, aunque no llame a la pieza por su nombre.
    *(("36", _CARIES, f"Diente 36 Diente, caries.\n\nConclusión\n{x}") for x in (
        "En la 36 no se confirma la caries.", "36: sin caries.", "Caries en 36: descartada.",
        "La 36 está sana.", "Falso positivo en la 36.", "No hay caries.",
        "Ninguna pieza con caries.")),
    # O la nota que va debajo.
    ("16", _CARIES, "Diente 16 Caries.\nNota: descartada en la exploración clínica"),
    ("36", _CARIES, "Diente 36 Diente, caries.\nExploración: no hay caries."),
    ("16", _AUSENTE, "Diente 16 Ausente\nComentario: pieza incluida, no ausente\nDiente 26 Sano"),
    # Lo dice la columna del estado, o la caries es la razón de la restauración.
    *(("16", _CARIES, f"Diente 16 | Caries | Oclusal | {x}") for x in (
        "Resuelta", "No confirmada", "En duda", "Por comprobar", "No")),
    ("16", _RESTAURACION, "Diente 16  Restauración  Oclusal  Pendiente"),
    *(("16", h, "Diente 16 restauración por caries.") for h in (_CARIES, _RESTAURACION)),
    # Un formulario con cada cosa en su renglón y las raíces de cada pieza.
    ("16", _CARIES, "\n".join(f"Diente {x}\nCaries\nRestauración" for x in (
        "16\n3 raíces", "14\n2 raíces", "11\n1 raíz"))),
    # Un plan en una sola línea.
    ("26", _RESTAURACION, "Diente 16 sano. Se recomienda Diente 26 restauración."),
    ("27", _RESTAURACION, "Diente 16 sano. Plan: Diente 26 corona.\nDiente 27 restauración."),
    ("27", _RESTAURACION, "Se recomienda Diente 26 restauración.\nDiente 27 restauración."),
    ("26", _RESTAURACION, "Diente 16 caries, plan Diente 26 restauración."),
    ("26", _RESTAURACION, "hallazgos:\nDiente 16 caries\nplan:\nDiente 26 restauración"),
    # El título de la hoja, que vuelve a salir debajo del plan.
    ("36", _RESTAURACION, "Hallazgos\nDiente 16 caries.\nPlan de tratamiento\n"
                          "Diente 26 corona.\nHallazgos\nDiente 36 restauración."),
    ("36", _RESTAURACION, "Trabajos\nDiente 16 corona.\nHallazgos\nDiente 26 caries.\n"
                          "Trabajos\nDiente 36 restauración."),
    ("16", _CARIES, "Contiguo al Diente 16 caries."),
    ("16", _RESTAURACION, "Recomiendo: Diente 16 restauración, Diente 26 restauración."),
    ("26", _RESTAURACION, "Se recomienda: Diente 16 restauración; Diente 26 restauración."),
    ("16", _RESTAURACION, "Se recomienda en el Diente 16 restauración."),
    # El pH es de la boca, y el 12, el número del punto.
    ("26", "ph", "Diente 16 sano\nDiente 26 con caries\npH 6,8"),
    ("36", "ph", "Exploración\nDiente 36: caries oclusal\npH: 6,8\nPlaca: moderada"),
    ("16", "ph", "pH 6,8 en boca, diente 16 con caries."),
    ("16", "ph", "Diente 16 con caries, pH 6,8 en boca."),
    ("16", "ph", "Diente 16 sano, pH 6,8. En boca."),
    ("16", "ph", "Diente 16: caries. pH: 6,8. Placa: moderada."),
    ("12", "ph", "11. Placa: moderada\n12. pH: 6,8\n13. Sangrado: no"),
])
def test_lo_que_no_es_de_esa_pieza_o_no_es_de_hoy_lo_mira_alguien(
    pieza: str, que: Hallazgo | str, texto: str, tmp_path: Path
) -> None:
    """Informes creíbles de los que entraba un dato falso sin que nadie lo viera."""
    ruta = tmp_path / "informe.txt"
    ruta.write_text(texto, encoding="utf-8")
    salida = ReportAgent().ingest(ruta)
    for a in (o.attributes for o in salida.regional if o.region_id == pieza):
        assert que not in a.hallazgos if isinstance(que, Hallazgo) else getattr(a, que) is None
    assert salida.provenance.confidence < 0.7 and salida.para_revisar


@pytest.mark.parametrize(("texto", "piezas"), [
    ("Dientes 14 y 15 ausentes.\nDiente 16 Diente, 3 raíces.", ["14", "15"]),
    ("Diente 16 Diente, 3 raíces.\n\nFaltan:\n24 y 25", ["24", "25"]),
    ("Piezas ausentes\n18 y 28", ["18", "28"]),
    ("Pieza 14: ausente\nPieza 16: sana", ["14"]),
    ("Diente 14: no presente\nDiente 16 Diente, 3 raíces.", ["14"]),
    ("Extracciones: 14, 24", ["14", "24"]), ("Se extrajo la 14 en 2019.", ["14"]),
    ("Faltan del 14 al 16.", ["16", "15", "14"]),
    # La que ya se ha leído o descartado no se repite, y perder hueso no es faltar.
    ("Diente 38 Ausente.\n\nConclusión: ausencia de la 38.", []),
    ("Diente 46 Ausente.\nDiente 46 Diente, 2 raíces.", []),
    ("Diente 16 Diente, 3 raíces.\n\nLa 26 ha perdido hueso por mesial.", []),
    ("La 26 no está cariada.", []),
])
def test_si_el_informe_dice_que_falta_una_pieza_y_no_se_lee_se_avisa(
    texto: str, piezas: list[str]
) -> None:
    """En la lista con la que se numera el escaneo, callarlo la daría por presente."""
    assert [d.que for d in lee_tabla(texto).faltan] == [f"{p}: ausente" for p in piezas]


@pytest.mark.parametrize("texto", [
    "1) Diente 16: pH 5,4\n2) Diente 26: pH 6,1", "**Diente 16**: pH 5,4\n**Diente 26**: pH 6,1",
    "10/03/2024  Diente 16: pH 5,4\n10/03/2024  Diente 26: pH 6,1",
    "Página 1\nDiente 16: pH 5,4\nPágina 2\nDiente 26: pH 6,1",
    "Paciente: Ana López\nDiente 16: pH 5,4\nPaciente: Ana López  Hoja 2\nDiente 26: pH 6,1",
    # La cabecera de cada hoja.
    "Clínica Robles\nHallazgos\nDiente 16: pH 5,4\nClínica Robles\nDiente 26: pH 6,1",
    "Ana López\nHallazgos\nDiente 16: pH 5,4\nAna López\nDiente 26: pH 6,1",
    "Hallazgos\nDiente 16: pH 5,4\nHallazgos (cont.)\nDiente 26: pH 6,1",
    "Hallazgos\nDiente 16: pH 5,4\nImpreso el 14/05/2024\n9 de 10\nDiente 26: pH 6,1",
    "Cuadrante 1\nDiente 16: pH 5,4\nCuadrante 2\nDiente 26: pH 6,1",
    "16 Restauración, pH 5,4\n26 Caries, pH 6,1", "Diente 16: pH 5,4,\nDiente 26: pH 6,1",
    "Diente 16  pH 5,4  bajo\nDiente 26  pH 6,1  normal",
    "Fecha: 12/03/2024\nDiente 16: pH 5,4\nInforme del 12/03/2024\nDiente 26: pH 6,1",
    "Clínica Robles, 12/03/2024\nDiente 16: pH 5,4\nFecha: 12/03/2024\nDiente 26: pH 6,1",
    "Fecha: 12/03/2024\nFecha de nacimiento: 01/02/1980\nDiente 16: pH 5,4\n"
    "Informe del 12/03/2024\nDiente 26: pH 6,1",
    "Informe del 14/03/2024\nCBCT del 12/03/2024\nDiente 16: pH 5,4\nInforme del 14/03/2024\n"
    "Diente 26: pH 6,1",
])
def test_la_forma_de_la_tabla_no_estorba(texto: str) -> None:
    assert _lee(texto) == {"16": {"ph": 5.4}, "26": {"ph": 6.1}}


@pytest.mark.parametrize("texto", [
    # Sola en su renglón parecía el título de la fila siguiente.
    "Diente 16 Diente, 3 raíces,\nCaries\nDiente 26 Diente, 3 raíces.",
    "Diente 16 Diente, 3 raíces, caries (dentina,\nEsmalte)\nDiente 26 Diente, 3 raíces.",
    "Diente 16 Diente, 3 raíces, caries.\nwww.robles.example\nDiente 26 Diente, 3 raíces.",
    "Diente 16\n3 raíces\nCaries\nEndodoncia\nDiente 26\n3 raíces",
    "Diente 16 Diente, 3 raíces, caries.\nObservaciones: ninguna\nDiente 26 Diente, 3 raíces.",
    "Diente 16 Diente, 3 raíces, caries\nNota: ver la imagen 4\nDiente 26 Diente, 3 raíces.",
    # Lo que se aconseja para una pieza acaba en la frase siguiente.
    "Diente 16 Diente, 3 raíces, caries.\nSe recomienda extraer la 18.\n"
    "Se observan artefactos en la zona.\nDiente 26 Diente, 3 raíces.",
    # Los iconos de un odontograma, entre fila y fila.
    "Diente 16 Diente, 3 raíces, caries\nE A D\nDiente 26 Diente, 3 raíces.",
    # Cada cosa en su renglón, y una que no se conoce en dos dientes.
    "Diente 16\n3 raíces\nCaries\nDiente 17\nTubo\nDiente 18\nTubo\nDiente 26\n3 raíces",
])
def test_lo_que_hay_entre_dos_filas_no_estorba(texto: str) -> None:
    piezas = lee_tabla(texto).piezas
    assert piezas["16"]["hallazgos"] == [Hallazgo.CARIES] and piezas["26"]["n_raices"] == 3


@pytest.mark.parametrize("texto", [
    # Dos piezas con los mismos hallazgos no son un formulario sin rellenar. Tres distintas, menos.
    "Diente 16 3 raíces, caries, restauración\nDiente 36 2 raíces, caries, restauración",
    "Diente 16 caries, restauración\nDiente 17 caries, cálculo pulpar\n"
    "Diente 18 restauración, cálculo pulpar",
    # Una endodoncia no es un plan para la pieza que sigue.
    "Diente 15 tratamiento endodóntico, Diente 16 caries",
])
def test_lo_que_se_parece_a_un_formulario_o_a_un_plan_se_lee(texto: str) -> None:
    tabla = lee_tabla(texto)
    assert _CARIES in tabla.piezas["16"]["hallazgos"] and not tabla.dudosos and not tabla.discards


@pytest.mark.parametrize("frase", [
    "Diente 36 Diente, antecedentes: caries. Hoy sano.",
    "Diente 36 Diente, caries, tratada en 2020.",
    "Diente 36 Diente, no caries.",
    "Diente 36 Diente, sin lesiones, caries ni fracturas.",
    "Diente 36 Diente, sin cálculo pulpar, caries.",
    "Diente 36 Diente, caries distal del 35.",
    "Diente 36 Diente, sano.\n\nConclusión: caries.",
    # Un formulario nombra lo que pregunta, lo haya o no.
    "Diente 36\nCaries:\nRaíces: 2", "Diente 36\nCaries: -", "Diente 36\nCaries\nNo",
    "Diente 36 | Caries | No", "Diente 36 | Caries | | Movilidad | X", "Diente 36\tCaries\tNo",
    "Diente 36 - Caries - No", "Diente 36 caries [ ]", "Diente 36 caries ( ), movilidad (x)",
])
def test_nombrar_un_hallazgo_no_es_decir_que_lo_haya(frase: str) -> None:
    tabla = lee_tabla(frase)
    assert Hallazgo.CARIES not in tabla.piezas.get("36", {}).get("hallazgos", [])
    assert ("36", Hallazgo.CARIES) in tabla.dudosos


@pytest.mark.parametrize("frase", [
    "Diente 36 Diente, sin caries.", "Diente 36 Diente, 2 raíces, sin signos de\ncaries.",
])
def test_lo_que_el_informe_niega_no_entra_ni_hay_que_revisarlo(frase: str) -> None:
    tabla = lee_tabla(frase)
    assert not tabla.dudosos and not tabla.discards
    assert not tabla.piezas.get("36", {}).get("hallazgos")


@pytest.mark.parametrize("frase", [
    "Diente 37 Diente, sin caries.", "Diente 37\nSin caries", "\nNo se observan otras caries.",
    "\nDiente 35 sano, Diente 36 caries, Diente 37 sano.",
    "\nNo se observan caries en la arcada superior.", "\nLa 35, sin caries.",
    "\nNo valorado Sano Caries",  # la leyenda del dibujo
])
def test_lo_que_se_niega_de_otra_pieza_no_quita_el_hallazgo(frase: str) -> None:
    assert lee_tabla(f"Diente 36 Diente, caries.\n{frase}").piezas["36"]["hallazgos"] == [_CARIES]


def test_lo_que_ya_ha_entrado_no_se_revisa_porque_el_informe_lo_repita() -> None:
    tabla = lee_tabla("Diente 36 Diente, caries.\n\nConclusión: caries.")
    assert tabla.piezas["36"]["hallazgos"] == [Hallazgo.CARIES] and not tabla.dudosos


@pytest.mark.parametrize(("texto", "entra", "motivo"), [
    ("Diente 16 Diente, 3 raíces.\nDiente 17 Diente, 3 raíces.\nDiente 16 Diente, 2 raíces.",
     {"17": {"n_raices": 3}}, "16: 2 y 3 raíces → el informe da dos números distintos"),
    ("Diente 46 Ausente.\nDiente 46 Diente, 2 raíces.", {}, "46: ausente → el informe la da por"),
    ("Diente 46 Ausente, caries.\nDiente 46 Diente, caries.", {}, "46: ausente → el informe la da"),
])
def test_si_el_informe_se_contradice_no_se_elige(
    texto: str, entra: dict[str, dict[str, object]], motivo: str
) -> None:
    """El segundo bloque de una pieza borraba el primero, y nadie lo sabía."""
    tabla = lee_tabla(texto)
    assert _lee(texto) == entra and not any(f["hallazgos"] for f in tabla.piezas.values())
    assert any(str(d).startswith(motivo) for d in tabla.discards)


def test_lo_que_dicen_dos_sitios_de_una_pieza_se_junta() -> None:
    texto = "Diente 16: pH 5,4, 3 raíces.\n\nAnálisis\nDiente 16 Diente, 3 raíces, 4 canales."
    assert _lee(texto) == {"16": {"ph": 5.4, "n_raices": 3, "n_conductos": 4}}
    dos_filas = "Diente 16 Diente, 3 raíces.\nDiente 16  pH 5,4"
    assert _lee(dos_filas) == {"16": {"ph": 5.4, "n_raices": 3}}


def test_un_informe_que_corrige_algo_lo_mira_alguien(tmp_path: Path) -> None:
    ruta = tmp_path / "informe.txt"
    ruta.write_text("Diente 14: pH 5,4\n\nFe de erratas: la pieza 14 es la 15.", encoding="utf-8")
    salida = ReportAgent().ingest(ruta)
    assert salida.provenance.confidence < 0.7 and "corrige algo" in salida.detail


def test_un_informe_larguisimo_no_se_atasca() -> None:
    """Un patrón que pueda leer lo mismo de dos maneras tardaría años en decir que no."""
    conocido = "sin hallazgos en la furca, " * 400
    assert _lee(f"Diente 16 Diente, {conocido} zanahoria, 3 raíces") == {}


def test_un_informe_que_dice_numerar_a_la_americana_no_se_lee(tmp_path: Path) -> None:
    """Allí la 14 es la 26 de FDI, y la 14 de FDI también existe: el error no se vería."""
    ruta = tmp_path / "informe.txt"
    ruta.write_text("Numeración universal.\nDiente 14 Diente, 2 raíces, caries.\nDiente 14: pH 6.1",
                    encoding="utf-8")
    salida = ReportAgent().ingest(ruta)
    assert salida.regional == [] and salida.provenance.confidence < 0.7
    assert "americana" in salida.detail


def test_un_numero_imposible_cuesta_ese_numero_y_no_el_informe(tmp_path: Path) -> None:
    ruta = tmp_path / "informe.txt"
    ruta.write_text("Diente 46 Diente, 2 raíces, 12 conductos.", encoding="utf-8")
    salida = ReportAgent().ingest(ruta)
    assert salida.regional[0].attributes.n_raices == 2
    assert "46: 12 conductos → fuera del rango del contrato (1–8)" in salida.detail


@pytest.mark.parametrize("texto", [
    "Ana Ejemplo Prueba, saliva con un pH de 6,8.",
    "Ana Ejemplo Prueba: pieza 16 con pH 74.",
    "Ana Ejemplo Prueba. Diente 16 con dos conductos obturados.",
])
def test_la_frase_de_un_descarte_se_ensena_y_no_se_guarda(texto: str, tmp_path: Path) -> None:
    """La línea entera acababa en el `TwinSnapshot`, y en un informe puede llevar el nombre."""
    ruta = tmp_path / "informe.txt"
    ruta.write_text(texto, encoding="utf-8")
    salida = ReportAgent().ingest(ruta)
    assert salida.para_revisar and "Ana" not in salida.model_dump_json() + repr(salida)


def test_los_digitos_del_ph_no_se_leen_como_diente() -> None:
    """`pH 5.4` no debe interpretarse como el diente 54."""
    assert extract_ph_by_rules("pH 5.4").findings == {}


# --- descartes: lo que se cae NO puede caerse en silencio ------------------- #
def test_un_ph_fuera_de_rango_se_registra_como_descarte() -> None:
    """El caso real: «pH 74» es un 7.4 mal tecleado. Rechazarlo está bien;
    perderlo sin dejar rastro, no."""
    discards = extract_ph_by_rules("Diente 47: pH 74").discards
    assert len(discards) == 1
    assert "fuera del rango plausible" in discards[0].reason
    assert discards[0].que == "47: pH 74" and "Diente 47" in discards[0].line


def test_un_fdi_inexistente_se_registra_como_descarte() -> None:
    discards = extract_ph_by_rules("Diente 19: pH 6.0").discards
    assert len(discards) == 1
    assert "FDI inexistente" in discards[0].reason


def test_un_ph_sin_diente_se_registra_como_descarte() -> None:
    """Distinto motivo que el FDI inválido: aquí no había ningún diente."""
    discards = extract_ph_by_rules("pH 6.4 de media en la arcada superior").discards
    assert len(discards) == 1
    assert "sin diente asociado" in discards[0].reason


def test_un_ph_separado_de_su_etiqueta_no_se_detecta_siquiera() -> None:
    """Límite conocido del backend `rules`: el patrón exige el valor pegado a
    «pH». En «pH medio de la arcada: 6.4» el número queda demasiado lejos, así
    que la línea no llega ni a considerarse candidata — no hay hallazgo, pero
    tampoco descarte que declarar. Es justo el tipo de prosa que motiva el
    backend LLM."""
    extraction = extract_ph_by_rules("pH medio de la arcada: 6.4")
    assert extraction.findings == {}
    assert extraction.discards == []


def test_un_diente_repetido_se_registra_como_descarte() -> None:
    """Dos pH para el mismo diente: se conserva el primero y se declara el otro."""
    extraction = extract_ph_by_rules("Diente 16: pH 5.4\nDiente 16: pH 6.9")
    assert extraction.findings == {"16": 5.4}
    assert len(extraction.discards) == 1
    assert "ya tenía un pH" in extraction.discards[0].reason
    # Si es el mismo, no hay nada que mirar.
    assert extract_ph_by_rules("Diente 16: pH 5.4\n\nResumen\nDiente 16: pH 5,4").discards == []


def test_una_linea_sin_ph_no_es_un_descarte() -> None:
    """Solo es descarte lo que *parecía* un hallazgo; el texto normal, no."""
    texto = "Revisión rutinaria. Diente 16 con restauración de composite."
    assert extract_ph_by_rules(texto).discards == []


def test_un_informe_limpio_no_descarta_nada() -> None:
    extraction = extract_ph_by_rules("Diente 16: pH 5.2\nDiente 21: pH 6.8")
    assert len(extraction.findings) == 2
    assert extraction.discards == []


# --- metadatos ------------------------------------------------------------- #
def test_fecha_del_informe() -> None:
    assert report_date("Fecha: 2026-03-14") == datetime(2026, 3, 14, tzinfo=UTC)


def test_sin_fecha() -> None:
    assert report_date("Report sin fecha") is None


def test_fecha_imposible_se_ignora() -> None:
    assert report_date("Fecha: 2026-13-45") is None


def test_extract_text_rechaza_formatos_desconocidos(tmp_path: Path) -> None:
    path = tmp_path / "informe.docx"
    path.write_bytes(b"PK")
    with pytest.raises(ValueError, match="no sabe leer"):
        extract_text(path)


# --- PDF (el informe clínico llega como PDF: entregable Semana 3-4) ---------- #
def _make_pdf(text: str) -> bytes:
    """PDF de una página con una línea de texto, sin dependencias de generación.

    Construye los objetos mínimos (catálogo, páginas, página, contenido, fuente)
    con la tabla xref de offsets correcta, para tener un PDF real y extraíble en
    los tests sin arrastrar reportlab/fpdf.
    """
    objs = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 200]"
        b"/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
        None,  # contenido (stream), se rellena abajo
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    stream = b"BT /F1 12 Tf 20 150 Td (" + text.encode("latin-1") + b") Tj ET"
    objs[3] = b"<</Length " + str(len(stream)).encode() + b">>stream\n" + stream + b"\nendstream"
    out = b"%PDF-1.4\n"
    offsets: list[int] = []
    for i, obj in enumerate(objs, start=1):
        offsets.append(len(out))
        out += str(i).encode() + b" 0 obj" + obj + b"endobj\n"  # type: ignore[operator]
    xref_pos = len(out)
    out += b"xref\n0 " + str(len(objs) + 1).encode() + b"\n0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (
        b"trailer<</Size " + str(len(objs) + 1).encode() + b"/Root 1 0 R>>\n"
        b"startxref\n" + str(xref_pos).encode() + b"\n%%EOF"
    )
    return out


def test_extract_text_lee_pdf(tmp_path: Path) -> None:
    path = tmp_path / "informe.pdf"
    path.write_bytes(_make_pdf("Diente 16: pH 5.4 - riesgo"))
    assert "pH 5.4" in extract_text(path)


def test_ingesta_de_informe_pdf_extrae_ph(tmp_path: Path) -> None:
    """El camino completo del entregable: informe clínico en PDF → RegionalObservation."""
    path = tmp_path / "informe.pdf"
    path.write_bytes(_make_pdf("Fecha: 2026-05-09 Diente 16: pH 5.4"))
    outcome = ReportAgent().ingest(path)
    assert outcome.status is ModalityStatus.OK
    assert {o.region_id: o.attributes.ph for o in outcome.regional} == {"16": 5.4}
    assert outcome.regional[0].timestamp == datetime(2026, 5, 9, tzinfo=UTC)


def test_pdf_ilegible_falla_sin_lanzar(tmp_path: Path) -> None:
    """Un PDF corrupto es fail-loud como cualquier otro fallo de ingesta."""
    path = tmp_path / "roto.pdf"
    path.write_bytes(b"%PDF-1.4 basura no es un pdf valido")
    outcome = ReportAgent().ingest(path)
    assert outcome.status is ModalityStatus.FAILED


# --- agente ---------------------------------------------------------------- #
def test_ingesta_del_informe_sintetico(report_path: Path) -> None:
    outcome = ReportAgent().ingest(report_path)

    assert outcome.status is ModalityStatus.OK
    assert outcome.modality is Modality.REPORT
    assert outcome.support is Support.REGIONAL
    assert {o.region_id for o in outcome.regional} == {"11", "16", "21", "26"}
    assert outcome.artifact_ref is None  # el soporte regional no tiene blob pesado


def test_cada_observacion_lleva_su_provenance(report_path: Path) -> None:
    """Trazabilidad por valor: cada pH sabe de qué fichero y qué agente vino."""
    for obs in ReportAgent().ingest(report_path).regional:
        assert obs.provenance.agent == f"report-agent@{ReportAgent.version}"
        assert obs.provenance.modality is Modality.REPORT
        digest = hashlib.sha256(report_path.read_bytes()).hexdigest()
        assert obs.provenance.source_file == f"sha256:{digest}"


def test_la_fecha_del_informe_data_las_observaciones(tmp_path: Path) -> None:
    """Fechar mal una observación desordena la serie temporal del paciente."""
    path = tmp_path / "informe.txt"
    path.write_text("Fecha: 2026-03-14\nDiente 16: pH 5.4\n", encoding="utf-8")
    obs = ReportAgent().ingest(path).regional[0]
    assert obs.timestamp == datetime(2026, 3, 14, tzinfo=UTC)


def test_sin_fecha_usa_la_de_respaldo(tmp_path: Path) -> None:
    path = tmp_path / "informe.txt"
    path.write_text("Diente 16: pH 5.4\n", encoding="utf-8")
    fallback = datetime(2020, 1, 1, tzinfo=UTC)
    obs = ReportAgent(default_timestamp=fallback).ingest(path).regional[0]
    assert obs.timestamp == fallback


def test_un_descarte_parcial_baja_la_confianza_y_lo_declara(tmp_path: Path) -> None:
    """El fallo que esto corrige: antes el informe se ingería `ok` con confianza
    0.9 y los hallazgos descartados desaparecían sin dejar rastro."""
    path = tmp_path / "informe.txt"
    path.write_text(
        "Diente 16: pH 5.1\nDiente 19: pH 6.0\nDiente 47: pH 74\n", encoding="utf-8"
    )

    outcome = ReportAgent().ingest(path)

    assert outcome.ok
    assert {o.region_id for o in outcome.regional} == {"16"}
    assert outcome.provenance is not None
    # Por debajo del umbral del gate humano del orquestador (0.7).
    assert outcome.provenance.confidence == 0.6
    assert "2 hallazgos descartados" in (outcome.detail or "")
    assert "pH 6 → código FDI inexistente (19)" in (outcome.detail or "")
    assert "47: pH 74 → fuera del rango" in (outcome.detail or "")


def test_un_informe_limpio_conserva_la_confianza_alta(tmp_path: Path) -> None:
    path = tmp_path / "informe.txt"
    path.write_text("Diente 16: pH 5.1\nDiente 21: pH 6.8\n", encoding="utf-8")
    outcome = ReportAgent().ingest(path)
    assert outcome.provenance is not None and outcome.provenance.confidence == 0.9
    assert outcome.detail is None


def test_informe_sin_hallazgos_baja_la_confianza_a_cero(tmp_path: Path) -> None:
    """Un PDF escaneado sin OCR no es un éxito vacío: debe parar en el gate humano."""
    path = tmp_path / "informe.txt"
    path.write_text("Revisión rutinaria sin incidencias.", encoding="utf-8")
    outcome = ReportAgent().ingest(path)
    assert outcome.ok
    assert outcome.provenance is not None and outcome.provenance.confidence == 0.0
    assert "No se extrajo" in (outcome.detail or "")


def test_informe_vacio_falla(tmp_path: Path) -> None:
    path = tmp_path / "informe.txt"
    path.write_text("   \n", encoding="utf-8")
    outcome = ReportAgent().ingest(path)
    assert outcome.status is ModalityStatus.FAILED
    assert "texto extraíble" in (outcome.detail or "")


def test_backend_desconocido_se_rechaza_al_construir() -> None:
    with pytest.raises(ValueError, match="Backend desconocido"):
        ReportAgent(backend="magia")


def test_el_backend_llm_sin_clave_falla_declarando(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Aun con LLM, un fallo es un dato: no escapa como excepción."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    path = tmp_path / "informe.txt"
    path.write_text("Diente 16: pH 5.4\n", encoding="utf-8")
    outcome = ReportAgent(backend="llm").ingest(path)
    assert outcome.status is ModalityStatus.FAILED


# --- backend LLM: la política, sin red ------------------------------------- #
# `valida_propuestas` es pura a propósito, así que todo lo que decide qué entra al
# contrato se prueba sin `anthropic` instalado y sin clave. Lo único que queda sin
# cubrir es la llamada HTTP, que no toma ninguna decisión.
def test_un_diente_completo_pasa_entero() -> None:
    extraccion = valida_propuestas([
        {"fdi": "16", "ph": 5.2, "n_raices": 3, "n_conductos": 4,
         "hallazgos": ["caries"], "confianza": 0.8},
    ])
    assert extraccion.findings == {"16": (5.2, 0.8)}
    assert extraccion.clinicos == {
        "16": {"n_raices": 3, "n_conductos": 4, "hallazgos": [Hallazgo.CARIES]}
    }
    assert extraccion.discards == []


def test_un_campo_malo_no_se_lleva_los_buenos_del_mismo_diente() -> None:
    """El motivo de validar campo a campo: «3 raíces, pH 74» son dos datos buenos."""
    extraccion = valida_propuestas([
        {"fdi": "16", "ph": 74, "n_raices": 3, "n_conductos": 4, "confianza": 0.9},
    ])
    assert extraccion.findings == {}
    assert extraccion.clinicos == {"16": {"n_raices": 3, "n_conductos": 4}}
    assert len(extraccion.discards) == 1
    assert "fuera del rango plausible" in extraccion.discards[0].reason


def test_un_fdi_inexistente_tumba_el_diente_y_lo_registra() -> None:
    extraccion = valida_propuestas([{"fdi": "19", "ph": 6.0, "confianza": 0.9}])
    assert extraccion.findings == {} and extraccion.clinicos == {}
    assert "FDI inexistente" in extraccion.discards[0].reason


@pytest.mark.parametrize(
    ("campo", "valor"), [("n_raices", 9), ("n_conductos", 0), ("n_raices", -1)]
)
def test_un_entero_fuera_del_rango_del_contrato_se_descarta(campo: str, valor: int) -> None:
    """Y se descarta AQUÍ: dejarlo pasar lo convertiría en un `ValidationError` que
    tumbaría el informe entero a `FAILED` por un solo valor."""
    extraccion = valida_propuestas([{"fdi": "16", campo: valor, "confianza": 0.9}])
    assert extraccion.clinicos == {}
    assert "fuera del rango del contrato" in extraccion.discards[0].reason


def test_un_valor_implausible_no_impide_construir_el_contrato() -> None:
    """La consecuencia de lo anterior, comprobada de verdad."""
    extraccion = valida_propuestas([
        {"fdi": "16", "n_raices": 9, "n_conductos": 4, "confianza": 0.9},
    ])
    assert ClinicalAttributes(**extraccion.clinicos["16"]).n_conductos == 4


def test_un_hallazgo_fuera_del_vocabulario_cae_y_los_validos_siguen() -> None:
    extraccion = valida_propuestas([
        {"fdi": "21", "hallazgos": ["caries", "fractura_radicular"], "confianza": 0.7},
    ])
    assert extraccion.clinicos == {"21": {"hallazgos": [Hallazgo.CARIES]}}
    assert "fuera del vocabulario controlado" in extraccion.discards[0].reason


def test_un_diente_sin_nada_declarado_no_crea_entrada() -> None:
    """Devolver el campo vacío es correcto; inventarlo no. Tampoco lo es apuntarlo."""
    extraccion = valida_propuestas([{"fdi": "16", "hallazgos": [], "confianza": 0.9}])
    assert extraccion.findings == {} and extraccion.clinicos == {}
    assert extraccion.discards == []


def test_un_ph_repetido_se_registra_como_descarte() -> None:
    extraccion = valida_propuestas([
        {"fdi": "16", "ph": 5.2, "confianza": 0.9},
        {"fdi": "16", "ph": 6.4, "confianza": 0.9},
    ])
    assert extraccion.findings == {"16": (5.2, 0.9)}
    assert "ya tenía un pH" in extraccion.discards[0].reason


@pytest.mark.parametrize(("declarada", "esperada"), [(None, 0.5), (1.4, 1.0), (-2, 0.0)])
def test_la_confianza_se_acota_y_tiene_respaldo(declarada: float | None, esperada: float) -> None:
    """Sin confianza declarada no hay extracción segura: el respaldo es bajo aposta."""
    propuesta = {"fdi": "16", "ph": 5.2}
    if declarada is not None:
        propuesta["confianza"] = declarada
    assert valida_propuestas([propuesta]).findings["16"][1] == esperada


def test_un_hallazgo_sin_ph_lleva_la_confianza_del_modelo_y_no_la_de_las_reglas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Salía con 0,9 y pasaba la revisión humana por mucho que el modelo dudara."""
    monkeypatch.setattr(
        report_agent, "extract_by_llm",
        lambda *_, **__: valida_propuestas([
            {"fdi": "16", "hallazgos": ["caries"], "confianza": 0.4}]))
    path = tmp_path / "informe.txt"
    path.write_text("Caries en el 16.", encoding="utf-8")
    outcome = ReportAgent(backend="llm").ingest(path)
    assert outcome.regional[0].provenance.confidence == 0.4
    assert outcome.provenance.confidence == 0.4


def test_los_limites_los_pone_el_contrato_y_no_una_copia() -> None:
    """Si alguien cambia el rango en `core-schemas`, la barrera del agente le sigue."""
    assert _limite("n_raices") == (1, 5)
    assert _limite("n_conductos") == (1, 8)


def test_el_esquema_de_la_tool_declara_el_vocabulario_completo() -> None:
    """El `enum` se genera desde `Hallazgo`: no puede quedarse atrás del contrato."""
    diente = _EXTRACTION_TOOL["input_schema"]["properties"]["dientes"]["items"]  # type: ignore[index]
    assert set(diente["properties"]["hallazgos"]["items"]["enum"]) == {
        h.value for h in Hallazgo
    }
    # El pH dejó de ser obligatorio: un informe de CBCT con IA no lo mide.
    assert diente["required"] == ["fdi", "confianza"]


# --- procedencia: qué cerebro produjo cada valor --------------------------- #
def test_el_backend_de_reglas_declara_determinismo(tmp_path: Path) -> None:
    path = tmp_path / "informe.txt"
    path.write_text("Fecha: 2026-03-14\nDiente 16: pH 5.4\n", encoding="utf-8")
    prov = ReportAgent().ingest(path).regional[0].provenance
    assert prov.derivation is Derivation.DETERMINISTIC
    assert prov.model is None


def test_el_backend_de_modelo_declara_cuál() -> None:
    """No basta con «inferido»: dentro de un año importará saber con qué modelo.

    El twin persistido es lo único que quedará para distinguir un `claude-sonnet-5`
    de cualquier otro cerebro que se enchufe aquí más adelante.
    """
    assert ReportAgent(backend="llm")._derivation() == (
        Derivation.INFERRED,
        "llm:claude-sonnet-5",
    )


def test_los_indices_no_son_inferidos_ni_con_backend_de_modelo(tmp_path: Path) -> None:
    """El caso que obliga a que `derivation` sea por valor y no por agente.

    `extract_medidas_by_rules` corre con los dos backends. Si la procedencia se
    tomase del agente, un informe ingerido con modelo llevaría sus índices de
    oclusión marcados como inferidos — mintiendo en el sentido contrario al hueco
    que este campo vino a tapar.
    """
    agente = ReportAgent(backend="llm")
    (tmp_path / "informe.txt").write_text("Informe sintetico")
    prov = agente._provenance(
        tmp_path / "informe.txt",
        confidence=0.9,
        derivation=Derivation.DETERMINISTIC,
    )
    assert prov.derivation is Derivation.DETERMINISTIC
    assert prov.model is None
    # …mientras que lo que sí produce el modelo se declara inferido.
    assert agente._provenance(tmp_path / "informe.txt").model == "llm:claude-sonnet-5"


def test_los_agentes_deterministas_lo_declaran(mesh_path: Path, store: ArtifactStore) -> None:
    """El defecto afirma determinismo porque para estos agentes es verdad."""
    from ingestion_agents import MeshAgent

    prov = MeshAgent(store).ingest(mesh_path).provenance
    assert prov is not None
    assert prov.derivation is Derivation.DETERMINISTIC


@pytest.mark.parametrize(("titulo", "entra"), [("Hallazgos", True), ("Antecedentes", False)])
def test_un_titulo_pegado_a_la_fila_no_se_la_lleva(titulo: str, entra: bool) -> None:
    """pypdf lo pega cuando el PDF los pone en el mismo renglón: `\\paragraph{Hallazgos}`."""
    tabla = lee_tabla(f"{titulo}Diente 16 Diente, 3 raíces.\nDiente 17 Diente, 3 raíces.")
    assert sorted(tabla.piezas) == (["16", "17"] if entra else [])
    assert entra or {d.que[:2] for d in tabla.discards} == {"16", "17"}


def test_un_numero_pegado_a_una_letra_se_avisa() -> None:
    tabla = lee_tabla("Diente 16 x3 raíces.")
    assert not tabla.piezas and [d.que for d in tabla.discards] == ["16: 3 raíces"]
