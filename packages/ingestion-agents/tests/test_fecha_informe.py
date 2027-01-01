"""¿De qué día es un informe? Cada formato, cada sitio en que va y cada fecha que no es la suya."""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from ingestion_agents.fecha_informe import report_date

SUYA = "2024-03-11"
DATO = "\nDiente 16: pH 5,2"
RAICES = "\nDiente 16: 3 raíces"  # lo que se ve en un CBCT


def dia(texto: str) -> str | None:
    fecha = report_date(texto)
    return fecha.date().isoformat() if fecha else None


@pytest.mark.parametrize("fecha", [
    "2024-03-11", "2024/03/11", "11/03/2024", "11-03-2024", "11.03.2024", "11/3/2024", "11/03/24",
    "11 de marzo de 2024", "11 DE MARZO DEL 2024", "11 mar 2024", "lunes, 11 de marzo de 2024",
    "2024-03-11T10:35:00", "11/03/2024, 10:35 h", "11 mar 2024, 10 35",  # un PDF pierde los «:»
    "2024.03.11 10:35:00 +01'00'",  # la de una firma digital
    "11-mar-2024", "11/MAR/2024", "11-mar-24", "11 / 03 / 2024", "11 - 03 - 24",
])
def test_cada_formato(fecha: str) -> None:
    assert dia(f"Fecha: {fecha}{DATO}") == SUYA


def test_cada_mes_entero_o_abreviado() -> None:
    meses = ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
             "septiembre", "octubre", "noviembre", "diciembre")
    for n, mes in enumerate(meses, 1):
        for escrito in (mes, mes[:3], mes[:4], mes[:3] + "."):  # «15 sept 2024»
            assert dia(f"Fecha: 15 {escrito} 2024{DATO}") == f"2024-{n:02}-15"


@pytest.mark.parametrize("meses", [
    "enero febrero marzo abril mayo junio julio agosto setiembre octubre noviembre diciembre",
    "xaneiro febreiro marzo abril maio xuño xullo agosto setembro outubro novembro decembro",
    "gener febrer març abril maig juny juliol agost setembre octubre novembre desembre",
    "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro",
], ids=["castellano", "gallego", "catalán", "portugués"])
def test_los_meses_en_las_otras_lenguas(meses: str) -> None:
    for n, mes in enumerate(meses.split(), 1):
        assert dia(f"INFORME{DATO}\nEn Vigo, a 15 de {mes} de 2024") == f"2024-{n:02}-15"


def test_en_catalan_el_mes_puede_llevar_apostrofo() -> None:
    assert dia("Fecha: 3 d'octubre de 2024" + DATO) == "2024-10-03"


@pytest.mark.parametrize("etiqueta", [
    "FECHA:", "Fecha", "Fecha y hora:", "Fecha (DD/MM/AAAA):", "Fecha del informe:", "F. informe:",
    "Fecha de emisión:", "Fecha de la exploración:", "Fecha del estudio:", "Fecha de adquisición:",
    "Fecha de la visita:",
    "Fecha de la prueba:", "**Fecha:**", "| Fecha |", "1. Fecha:", "2.1 Fecha:",
    "DATOS DEL ESTUDIO\nFecha:", "Paciente: Ana López   Fecha:", "Dra. Gil. Fecha:",
    "Motivo: implante 36. Fecha:", "Nombre: Ana López. F. Nac.: 12/05/1980. Fecha:",
    "INFORME DE CBCT  Fecha:", "Report date:", "Date of exam:",
])
def test_cada_etiqueta(etiqueta: str) -> None:
    assert dia(f"INFORME\n{etiqueta} 2024-03-11{DATO}") == SUYA


@pytest.mark.parametrize("texto", [
    "INFORME\nFecha del CBCT: 11/03/2024", "INFORME\nFecha del CBCT:\n11/03/2024",
    "INFORME\nFecha de la tomografía computarizada: 11/03/2024", "CBCT 11/03/2024",
    "INFORME\nRadiografía panorámica\nFecha: 11/03/2024", "CBCT\nFecha: 11/03/2024",
    "CBCT\n11/03/2024",
])
def test_la_de_una_imagen_vale_para_lo_que_se_ve_en_ella(texto: str) -> None:
    assert dia(texto + RAICES) == SUYA
    assert dia(texto + DATO) is None  # un pH se mide en la boca


@pytest.mark.parametrize("texto", [
    "Fecha del estudio11.03.2024Paciente: Ana López" + DATO,  # así lo pega un PDF
    "INFORME\nPaciente: Ana LópezFecha: 11/03/2024" + DATO,
    "INFORME\nFecha del estudio\n11 mar 2024" + DATO,
    "INFORME\nFecha:\n11/03/2024\nAna López García" + DATO,
    "INFORME\nFecha\n11.03.24" + DATO,  # no es el apartado 11.03
    "Nombre\nAna López\nFecha de nacimiento\n12/05/1980\nFecha del informe\n11/03/2024" + DATO,
    # Las etiquetas por un lado y los valores por otro: nadie nace después de su informe.
    "Nombre\nFecha de nacimiento\nFecha del informe\nAna López\n12/05/2015\nMujer\n11/03/2024",
    "Fecha de nacimiento\nFecha del informe\n12/05/2015\nAna López\n11/03/2024",
    "Fecha: 11/03/2024 Fecha de nacimiento: 12/05/1980" + DATO,
    "Fecha: 11/03/2024   Próxima cita: 11/09/2024\nFecha del CBCT: 05/06/2021" + DATO,
    "Fecha: 11/03/2024\nFecha de nacimiento:\nSexo: mujer" + DATO,
    "Fecha de nacimiento:\nSexo: mujer\nFecha: 11/03/2024" + DATO,
    "INFORME\nFecha: 11/03/2024\nBuena higiene general." + DATO,
    "INFORME\nAntecedentes\nFumadora.\nFecha del informe: 11/03/2024" + DATO,
    "INFORME" + DATO + "\nFecha de la exploración: 11/03/2024",
    "Robles Dental SL\nTu boca, primero\nFecha: 11/03/2024" + DATO,  # el membrete, por encima
    "INFORME DE IMPLANTES\nAna López García\nFecha: 11/03/2024" + DATO,
    "INFORME\nMotivo: revisión del implante previo\nFecha: 11/03/2024" + DATO,
    "INFORME\nMotivo: dolor en la pieza 16\nFecha: 11/03/2024\nBuena higiene general." + DATO,
    "INFORME" + DATO + "\nSin otros hallazgos.\nFecha de la exploración: 11/03/2024",
    "INFORME\nImplante 36" + DATO + "\nFecha: 11/03/2024\nFirma: Dra. Gil",
    "INFORME\nImplante 36" + DATO + "\nFirmado digitalmente por ANA GIL\nFecha: 11/03/2024",
    "INFORME\nImplante 36" + DATO + "\nFdo.: Dra. Gil. Fecha: 11/03/2024",
    "INFORME\nImplante 36" + DATO + "\nFecha: 11/03/2024   Fdo.: Dra. Gil",
    "INFORME\nImplante 36\nInforme clínico. Fecha: 11/03/2024" + DATO,
    # Algunos PDF dan antes el valor que la etiqueta.
    "INFORME\n11/03/2024\nFecha del informe:\n12/05/2015\nNto.:\nAna López\nPaciente:" + DATO,
    "12/05/2015\nF. nac.:\n11/03/2024\nFecha:\nAna López\nPaciente:" + DATO,
    # Un hueco por rellenar no quita la que sí está.
    "INFORME\nFecha:\nPaciente: Ana López" + DATO + "\nEn Vigo, a 11 de marzo de 2024",
    "INFORME 11/03/2024" + DATO + "\nFecha: ____ Firma: ____",
    "INFORME\n11/03/2024" + DATO + "\nFecha:        Firma:",
    "INFORME" + DATO + "\nFecha   Observaciones\nEn Vigo, a 11 de marzo de 2024",
    "F. nac.:   Fecha: 11/03/2024" + DATO + "\nEn Vigo, a 11 de marzo de 2024",
    "INFORME\nFecha\n11/03/2024\nEdad: 44\nFecha de nacimiento:\nSexo: mujer" + DATO,
    "Fecha de nacimiento\nFecha del informe\nAna López\n12/05/2015\nMujer\n11/03/2024" + DATO +
        "\nPlan de tratamiento\nImplante 36",
    "Tu boca, primero\nFecha de nacimiento\nFecha del informe\n12/05/2015\n11/03/2024" + DATO +
        "\nSe le puso una corona el 05/06/2021.",
    # Un odontograma no es una imagen: se rellena mirando la boca.
    "INFORME\nFecha del odontograma: 11/03/2024" + DATO,
    "INFORME\nFecha del periodontograma: 11/03/2024" + DATO,
])
def test_cada_sitio_de_la_etiqueta(texto: str) -> None:
    assert dia(texto) == SUYA


def test_las_etiquetas_aparte_pueden_repetirse_en_cada_pagina() -> None:
    cabecera = "Nombre\nFecha de nacimiento\nFecha del informe\nAna López\n12/05/2015\n11/03/2024"
    informe = f"{cabecera}\nSe observa una lesión en la 36.\n{cabecera}\nCaries en la 26."
    assert dia(informe) == dia(f"11/03/2024\n{informe}") == SUYA


@pytest.mark.parametrize("campo", [
    "Edad\n44 años", "Mujer, 44 años", "Nacionalidad: española", "Domicilio: Rúa do Sol 3",
    "Mutua: Sanitas", "Ref.: 1234", "N.º historia: 1234", "Médico solicitante: Dra. Gil",
    "Solicitado por: Dra. Gil", "Remitido por: Dra. Gil", "Tipo de estudio: CBCT",
    "Asunto: implante 36", "E-mail: ana@b.es", "Servicio de Radiología", "Equipo: Planmeca",
    "Datos del paciente",
])
def test_los_campos_de_una_cabecera_no_estorban(campo: str) -> None:
    assert dia(f"INFORME\nPaciente: Ana López\n{campo}\nFecha: 11/03/2024{DATO}") == SUYA


@pytest.mark.parametrize("renglon", [
    "Caso clínico nº 12", "Caso inventado.", "Datos simulados", "Hoja 1 de 2", "Borrador",
    "Copia para el paciente", "Este informe es confidencial.", "Solo para uso clínico",
    "Para la Dra. Vidal", "A la atención del Dr. Gil", "Enviado por: Dr. Gil", "Petición: 123",
    "Alergias: no conocidas", "Peso: 70 kg", "Campo: 10x10 cm", "Campo de visión: 8x8 cm",
    "Tamaño de vóxel: 0,2 mm", "Técnica: CBCT con vóxel de 0,2 mm", "kV: 90   mA: 8",
    "Parámetros de adquisición: 90 kV, 10 mA", "Dosis: 200 mGy", "Exposición: 12 s",
    "Calidad de la imagen: buena", "Sin contraste", "Boca cerrada", "Arcada superior",
    "Maxilar y mandíbula", "Hemimandíbula derecha", "Sospecha: quiste", "Objetivo: valorar el 36",
    "Información clínica: dolor", "Departamento de radiología", "Diagnóstico por la imagen",
])
def test_lo_que_suele_ir_tras_el_titulo_no_estorba(renglon: str) -> None:
    assert dia(f"Informe de CBCT\n{renglon}\nFecha: 11/03/2024" + DATO) == SUYA


@pytest.mark.parametrize("renglon", [
    "Técnica: colgajo de Widman", "Exposición quirúrgica del canino", "Protocolo quirúrgico",
    "Reconstrucción 36", "Provisional 36", "Hemisección", "Modelo: BLX", "Marca: Straumann",
    "Dosis: 500 mg cada 8 h", "Medicación: amoxicilina", "Enviada a laboratorio", "Caso previo",
    "Campo: implante 36", "Arcada superior: blanqueamiento", "Para el paciente, un retenedor",
])
def test_lo_que_puede_ser_de_otro_dia_si_estorba(renglon: str) -> None:
    assert dia(f"Informe de CBCT\n{renglon}\nFecha: 12/05/2019" + DATO) is None


@pytest.mark.parametrize("texto", [
    "INFORME\n11/03/2024" + DATO, "Clínica Robles\n11/03/2024" + DATO, "11/03/2024\nINFORME" + DATO,
    "Informe de CBCT 11/03/2024" + DATO, "Exploración del 11/03/2024" + DATO,
    "Medición de pH del 11/03/2024" + DATO,
    "Informe de CBCT\nEstudio realizado el 11/03/2024" + DATO,
    "Ana López García\nINFORME\n11/03/2024" + DATO,
    "Ana López García\nInforme de CBCT 11/03/2024" + DATO,
    "INFORME PERIODONTAL\n11/03/2024" + DATO, "INFORME\nClínica Dental Robles\n11/03/2024" + DATO,
    "Clínica Robles Norte\n11/03/2024" + DATO,
    "INFORME\n11/03/2024\nPaciente: Ana López\nVálido durante 30 días" + DATO,
    "Clínica Robles\n36201 Vigo\nTel. 986 000 000\n11/03/2024" + DATO,
    "11/03/2024 Diente 16: pH 5,2\n11/03/2024 Diente 26: pH 6,1",
    "INFORME\nImplante 36" + DATO + "\nEn A Coruña, a 11 de marzo de 2024.",
    "INFORME" + DATO + "\nEN VIGO A 11 DE MARZO DE 2024",
    "INFORME" + DATO + "\nVigo, 11 de marzo de 2024\nFdo.: Dra. Gil",
    "Clínica Robles\nVigo, 11 de marzo de 2024\nEstimado compañero:" + DATO,
    "INFORME" + DATO + "\nFdo.: Dra. Gil\n11/03/2024",
    "INFORME" + DATO + "\nFdo.: Dra. Gil\nVigo, 11/03/2024",
    "INFORME" + DATO + "\nEn Vigo, a 11 de marzo de 2024   Fdo.: Dra. Gil",
    "INFORME" + DATO + "\nVigo, 11 de marzo de 2024   Fdo.: Dra. Gil",
    "INFORME" + DATO + "\nVigo, 11 de marzo de 2024\nAsdo.: Dra. Gil",
    "INFORME 11/03/2024   Paciente: Ana López" + DATO, "INFORME 11/03/2024   Clínica Robles" + DATO,
    "EXPLORACIÓN\n11/03/2024" + DATO,
])
def test_sin_etiqueta_tambien_se_sabe(texto: str) -> None:
    assert dia(texto) == SUYA


@pytest.mark.parametrize("texto", [
    "Fecha: 11/03/2024\nÚltima visita: 12/05/2019\nEndodoncia del 36 el 03/02/2018" + DATO,
    "Fecha del informe: 13/03/2024\nFecha de la exploración: 11/03/2024" + DATO,
    "Fecha de adquisición: 8/3/2024\nFecha del estudio: 9/3/2024\nFecha del informe: 11/3/2024",
    "Exam date: 2024-03-11\nReport date: 2024-03-13" + DATO,
    "Visit date: 2024-03-11\nReport date: 2024-03-13" + DATO,
    "Fecha: 11/03/2024\nEdad: 44\nESTUDIO PREVIO\nClínica Robles\nFecha del estudio: 05/06/2021" +
        DATO,
    "Fecha de nacimiento: 31/02/1980\nFecha: 11/03/2024" + DATO,
    "Fecha del CBCT: 05 06 2021" + DATO + "\nEn Vigo, a 11 de marzo de 2024",
    "Fecha del estudio: 11/03/2024" + DATO + "\nAnalítica\nFecha del estudio: 05/06/2021",
    "Le duele desde el 12/05/2019.\nFecha del CBCT: 11/03/2024" + RAICES,
    "CBCT 05/06/2021\nFecha: 11/03/2024" + DATO,
    "Fecha del CBCT: 05/06/2021\nFecha: 11/03/2024" + DATO,
    "Fecha: 11/03/2024" + DATO + "\nImplante 36\nFecha: 12/05/2019",
    "Fecha del CBCT: 05/06/2021" + DATO + "\nEn Vigo, a 11 de marzo de 2024",
    "INFORME\nCBCT previo (05/06/2021)\nFecha del estudio: 11/03/2024" + DATO,
    "INFORME\n11/03/2024\nNacido el 12/05/2015\nVálido hasta el 11/03/2025" + DATO,
    "INFORME\n11/03/2024\nAna López, 12/05/1980" + DATO,
    "INFORME\nSe parece al CBCT del 05/06/2021." + DATO + "\nEn Vigo, a 11 de marzo de 2024",
    "CBCT 05/06/2021" + DATO + "\nEn Vigo, a 11 de marzo de 2024",
    "Fecha: 11/04/2024\nFecha del estudio: 11/03/2024" + DATO,  # un mes después aún es el mismo
    "Fecha: 05/06/2021\nFecha del estudio: 11/03/2024" + DATO,  # nadie cita uno que está por hacer
    # Más datos bajo una fecha que no es otra visita.
    "Fecha: 11/03/2024" + DATO + "\nFecha de nacimiento: 12/05/1980\nPágina 2\nDiente 26: pH 6,1",
    "Fecha: 11/03/2024" + DATO + "\nFecha: 11/03/2024\nDiente 26: pH 6,1",
    "Fecha: 11/03/2024" + DATO + "\nImplante 36, puesto el 12/05/2019\nDiente 26: pH 6,1",
    "Fecha: 11/03/2024\nCBCT del 05/06/2021" + DATO,
    "INFORME DE PH\nFecha: 11/03/2024\nCBCT: 05/06/2021" + DATO,
    "Fecha: 11/03/2024" + DATO + "\nAusentes\n14/15/16\nDiente 26: pH 6,1",
    "Fecha: 11/03/2024" + DATO + "\nControl 11/09/2024",
    "Fecha: 11/03/2024" + DATO + "\nControl del diente 16 el 11/09/2024",
    "INFORME\nÚltima visita: 12/05/19\nFecha: 11/03/2024" + DATO,
    "INFORME\nCBCT 12/11/21\nFecha: 11/03/2024" + DATO,
    # Las de después no le estorban si se sabe de qué son, o si son de los mismos días.
    "INFORME\nPróxima cita: 11/09/2024\nFecha: 11/03/2024" + DATO,
    "INFORME\nFecha: 11/03/2024\nF. nac.: 12/05/1980   Próx. cita: 11/09/2024" + DATO,
    "INFORME\nPróxima cita\nFecha: 11/09/2024\nFecha del informe: 11/03/2024" + DATO,
    "Fecha: 11/03/2024" + DATO + "\nCirugía\n11/09/2024",
    "Fecha: 11/03/2024" + DATO + "\nPróxima cita\nFecha: 11/09/2024   Hora: 10:30",
    "INFORME\nEmbarazada, fecha prevista: 11/09/2024\nFecha: 11/03/2024" + DATO,
    "INFORME\nEmbarazada, fecha de parto: 11/09/2024\nFecha: 11/03/2024" + DATO,
    "Fecha: 11/03/2024" + DATO + "\n11/09/2024, próxima cita",
    "Fecha: 11/03/2024" + DATO + "\nSe le llamó el 11/04/2024",
    "Fecha: 11/03/2024" + DATO + "\nFecha límite: 31/02/2025\nAusentes\n16/12/24",
    "Fecha: 11/03/2024\nCBCT\nFecha del estudio: 08/03/2024" + DATO,  # el estudio es la imagen
    "Fecha: 11/03/2024\nCBCT de la semana pasada. Fecha del estudio: 08/03/2024" + DATO,
    "Fecha: 13/03/2024\nCBCT\nFecha del estudio: 11/03/2024" + RAICES,
    "20/5/2024, 10:35   Informe de exploración\nFecha: 11/03/2024" + DATO,  # la de imprimirlo
    "Código: FR-12   Versión: 3   Fecha: 15/01/2022\nINFORME\nFecha: 11/03/2024" + DATO,
    "Fecha de impresión: 03/09/2024\nINFORME\nFecha: 11/03/2024" + DATO,
    "Fecha de impresión\n03/09/2024\nINFORME\nFecha: 11/03/2024" + DATO,
    # Entre los dientes, lo que se repite en cada página y la fecha de uno de ellos.
    "Fecha: 11/03/2024" + DATO + "\nFecha de nacimiento\n12/05/1980\nDiente 26: pH 6,1",
    "Fecha: 11/03/2024" + DATO + "\nFecha: 12/05/1980 (nacimiento)\nDiente 26: pH 6,1",
    "Fecha: 11/03/2024" + DATO + "\nRev. 4 - 15/01/2022   Pág. 1\nDiente 26: pH 6,1",
    "Fecha: 11/03/2024" + DATO + "\nDiente 36, fracturado el 12/05/2019\nDiente 26: pH 6,1",
    "INFORME\nFecha de nacimiento: 12/05/1980\nPieza: 16\nFecha: 11/03/2024\npH: 5,2",
])
def test_entre_varias_se_queda_con_la_suya(texto: str) -> None:
    """La del día en que se miró al paciente va antes que la del día en que se escribió."""
    assert dia(texto) == SUYA


#: Informes de los que no se sabe el día, por la fecha que podría colarse.
TRAMPAS = {
    "nacimiento": "INFORME\nFecha de nacimiento: 12/05/2015",
    "nacimiento abreviado": "INFORME\nF. Nac. 12/05/2015",
    "nacimiento, en el de encima": "INFORME\nFecha de nacimiento\n12/05/2015",
    "nacimiento como apartado": "INFORME\nNacimiento\nFecha: 12/05/2015",
    "nacimiento, detrás": "INFORME\nFecha: 12/05/2015 (nacimiento)",
    "nacimiento con el nombre": "Informe de CBCT\nAna López, 12 de mayo de 2015, 9 años",
    "nacimiento debajo del nombre": "INFORME\nAna López García\n12/05/2015",
    "nacimiento, con el nombre y el teléfono":
        "INFORME\nAna López García\nTel. 600 000 000\n12/05/2015",
    "nacimiento, sin decirlo": "INFORME\n12/05/1980",
    "nacimiento, con el nombre en mayúsculas":
        "Clínica Robles\nLÓPEZ GARCÍA, ANA\nC/ Real 5\n12/05/2015",
    "nacimiento, con el nombre en el título": "Informe de Ana López García\n12/05/2015",
    "nacimiento, con el nombre en el título y en mayúsculas":
        "INFORME DE CBCT DE ANA LÓPEZ\nTel. 600 000 000\n12/05/2015",
    "nacimiento, y su etiqueta debajo": "INFORME\nFecha:\n12/05/2015\nF. nac.:\nAna López",
    "nacimiento, y las dos etiquetas debajo": "INFORME\n12/05/2015\nAna López\nF. nac.:\nFecha:",
    "nacimiento, y la suya debajo": "INFORME\n12/05/2015\nAna López\nNacimiento:\nPaciente:",
    "nacimiento, y la suya en blanco debajo": "INFORME\n12/05/2015\nPaciente: Ana López\nFecha:",
    "cada valor antes que su etiqueta":
        "INFORME\n11/03/2024\nFecha del informe:\n01/02/2020\nCliente desde:\nAna López",
    "nacimiento en otras lenguas, y la suya en blanco":
        "INFORME\nFecha del informe:\n12/05/2015\nData de naixement:\nNúria Puig",
    "nacimiento en euskera":
        "INFORME\nFecha del informe:\n12/05/2015\nJaiotze data:\nIñaki Etxeberria",
    "nacimiento en portugués":
        "INFORME\nFecha del informe:\n12/05/2015\nData de nascimento:\nJoão Silva",
    "nacimiento abreviado de otra manera":
        "INFORME\nFecha del informe:\n12/05/2015\nF. Nto.:\nAna López",
    "la etiqueta a la que le falta de qué": "INFORME\nFecha de : 12/05/2015",  # se la come el OCR
    "etiquetas cruzadas": "INFORME\nFecha\n12/05/2015\nF. nac.\n11/03/2024",
    "nace el día del informe": "INFORME\nFecha: 12/05/2015\nFecha de nacimiento: 12/05/2015",
    "dos etiquetas y dos fechas": "F. nac. / F. informe: 12/05/2015 / 11/03/2024",
    "nacimiento, y la suya en blanco": "Fecha de nacimiento\nFecha\nAna López\n12/05/2015",
    "nacimiento, y la suya en blanco, y un tratamiento al final":
        "Fecha de nacimiento\nFecha\nAna López\n12/05/2015" + DATO + "\nImplante 36\n12/05/2019",
    "nacimiento, y la suya en blanco, y otra visita al final":
        "Fecha de nacimiento\nFecha\nAna López\n12/05/2015" + DATO + "\n12/05/2019\nÚltima visita",
    "nacimiento en blanco, y una fecha bajo la suya":
        "Fecha de nacimiento\nAna López\nFecha\n12/05/2015",
    "nacimiento, y la suya en blanco, y un tratamiento":
        "Fecha de nacimiento\nFecha\nAna López\n12/05/2015\nImplante 36\n12/05/2019",
    "etiquetas aparte, con otra en medio":
        "Fecha de nacimiento\nPaciente\nFecha del informe\n12/05/2015\nAna López\n11/03/2024",
    "etiquetas aparte, sin la de nacer":
        "Paciente\nFecha\nAna López\n05/06/2021\nMujer\n11/03/2024",
    "etiquetas aparte y tres días":
        "Fecha de nacimiento\nFecha\nAna López\n12/05/2015\n05/06/2021\nMujer\n11/03/2024",
    "etiquetas aparte, y una es de otra cosa":
        "Fecha de nacimiento\nFecha de alta\nFecha\nAna López\n12/05/2015\nMujer\n11/03/2024",
    "etiquetas aparte, con la del alta":
        "Fecha de nacimiento:\nAlta:\nFecha:\nAna López\n12/05/2015\nMujer\n11/03/2024",
    "etiquetas aparte, con una que no se conoce":
        "Fecha de nacimiento:\nFecha:\nCliente desde:\nAna López\n12/05/2015\nMujer\n11/03/2024",
    "etiquetas aparte, con otra fecha":
        "Fecha de nacimiento\nFecha de registro\nFecha\n12/05/2015\nMujer\n11/03/2024",
    "etiquetas aparte, con la de caducar":
        "Fecha de nacimiento\nCaducidad\nFecha\nAna López\n12/05/2015\nMujer\n11/03/2024",
    "etiquetas aparte, con la próxima visita":
        "Fecha de nacimiento\nPróxima visita\nFecha\nAna López\n12/05/2015\nMujer\n11/03/2024",
    "etiquetas aparte, con una que no se conoce en medio":
        "Fecha de nacimiento\nPóliza desde\nFecha\nAna López\n12/05/2015\nMujer\n11/03/2024",
    "caducidad": "INFORME\nFecha de caducidad: 11/03/2026",
    "caducidad como apartado": "INFORME\nCaducidad\nFecha: 11/03/2026",
    "tratamiento": "INFORME\nEndodoncia del 36 el 12/05/2019",
    "la prueba de una corona": "INFORME\nFecha de prueba: 11/03/2024",
    "tratamiento con su etiqueta": "INFORME\nFecha de la cirugía: 12/05/2019",
    "tratamiento delante": "INFORME\nImplante 36. Fecha: 12/05/2019",
    "tratamiento en tres piezas": "INFORME\nImplantes en 11/12/21\nFecha: 12/05/2019",
    "tratamiento en tres piezas, con guiones": "INFORME\nPuente 14-15-16\nFecha: 12/05/2019",
    "tratamiento detrás": "INFORME\nFecha: 12/05/2019   Implante 36",
    "tratamiento de título": "Implante 36\nFecha: 12/05/2019",
    "tratamiento encima": "INFORME\nImplante 36\nDr. Gil\nFecha: 12/05/2019",
    "tratamiento debajo": "INFORME\nFecha\n12/05/2019\nImplante 36",
    "tratamiento que no se conoce": "INFORME\nMicroabrasión\nFecha: 12/05/2019",
    "tratamiento que no se conoce, debajo": "INFORME\nFecha\n12/05/2019\nMicroabrasión",
    "tratamiento que no se conoce, tras los datos":
        "INFORME" + DATO + "\nFecha: 12/05/2019\nMicroabrasión",
    "tratamiento en una frase partida": "INFORME\nSe le curó una muela en\nfecha 12/05/2019",
    "tratamiento, y la fecha sin etiqueta": "INFORME\n12/05/2019\nImplante 36",
    "tratamiento que no se conoce, y la fecha sin etiqueta": "INFORME\n12/05/2019\nMicroabrasión",
    "tratamiento en un sitio": "INFORME\nEn Vigo, a 12 de mayo de 2019 se le puso un aparato",
    "dos imágenes": "INFORME\nFecha del CBCT: 05/06/2021\nFecha del escaneado: 11/03/2024",
    "columna de fechas": "INFORME\nFecha\n03/02/2020\n12/05/2019",
    "lista de tratamientos": "Fecha | Tratamiento\n12/05/2019 | Endodoncia",
    "otra visita": "INFORME\nÚltima visita: 12/05/2023",
    "otra visita como apartado": "INFORME\nVisita anterior\nFecha: 12/05/2023",
    "otra visita, y se dice debajo": "INFORME\nFecha: 12/05/2023\nÚltima visita",
    "otra visita, lejos": "INFORME\nANTECEDENTES\nFumadora.\nDolor al masticar.\nFecha: 12/05/2019",
    "otro estudio": "INFORME\nESTUDIO PREVIO\nClínica Robles\nFecha del estudio: 05/06/2021",
    "otro estudio, sin etiqueta": "INFORME\nEstudio previo\nClínica Robles\n05/06/2021",
    "otro informe": "INFORME\nInforme anterior\nFecha del informe: 05/06/2021",
    "otro informe, de otra clínica": "INFORME\nDe otra clínica\nFecha del informe: 05/06/2021",
    "otro informe, y se dice detrás": "Informe del 05/06/2021 de otra clínica",
    "otro informe, en una frase partida": "Pide copia de su\ninforme del 05/06/2021",
    "otra imagen, en el cuerpo": "INFORME\nPaciente: Ana López" + DATO + "\nCBCT\n05/06/2021",
    "otra imagen, bajo la firma":
        "INFORME" + DATO + "\nFdo.: Dra. Gil\nIncluye el CBCT del 05/06/2021",
    "otra imagen, en una frase partida": "Acude por dolor. Se parece al\nCBCT del 05/06/2021",
    "en una frase": "INFORME\nCon fecha 05/06/2021",
    "en una frase que habla de un diente": "INFORME\nEl 12/05/2019, diente 36 roto",
    "debajo de algo que no se conoce": "Microabrasión\n12/05/2019",
    "en una frase, encima de la firma": "INFORME\nLe duele desde el 12/05/2019\nFdo.: Dra. Gil",
    "en una frase que viene de arriba": "Informe hecho a partir del CBCT del\n05/06/2021",
    "nacimiento en un sitio, en una frase partida": "INFORME\nNació en\nVigo, a 12 de mayo de 2015",
    "próxima cita": "INFORME\nPróxima cita: 11/09/2024",
    "próxima cita en un sitio": "INFORME\nCita en Vigo, a 11 de septiembre de 2024",
    "cita y nombre": "INFORME\nCita Ana López, a 11 de septiembre de 2024",
    "impresión": "INFORME\nImpreso el 11/03/2024",
    "plantilla": "Código: FR-12   Versión: 3   Fecha: 15/01/2022\nINFORME",
    "una que se calcula": "INFORME\nFecha estimada: 11/03/2024",
    "un tratamiento sin etiqueta": "INFORME\nMicroabrasión, 3 de mayo de 2019",
    "no es una fecha": "INFORME\nNº de informe: 2024-03-11\nObturaciones en 14/15/16",
    "31 de febrero": "Fecha: 31/02/2024",
    "mes 25": "Fecha: 03/25/2024",
    "mes 13, en ISO": "Fecha: 2026-13-45",
    "imposible, y otra más floja": "Fecha: 31/02/2024" + DATO + "\nEn Vigo, a 11 de marzo de 2024",
    "no se entiende, y otra más floja":
        "Fecha: 11 03 2024" + DATO + "\nEn Vigo, a 5 de junio de 2021",
    "no se entiende, con letras": "Fecha: once de marzo de dos mil veinticuatro" + DATO +
        "\nEn Vigo, a 5 de junio de 2021",
    "no se entiende, sin los dos puntos": "F. nac.: 12/05/1980   Fecha 11 03 2024" + DATO +
        "\nEn Vigo, a 5 de junio de 2021",
    "no se entiende, y la hora detrás":
        "Fecha: once de marzo   Hora: 10:30\nFecha del estudio: 05/06/2021",
    "no se entiende la del estudio": "Fecha de exploración: 11 03 2024\nFecha: 20/03/2024",
    "no se entiende la del informe": "Fecha del informe 11 03 2024\nFecha del estudio: 05/06/2021",
    "no se entiende, y la de otro estudio": "Fecha: 11 03 2024\nFecha del estudio: 05/06/2021",
    "otro estudio, y la suya": "Fecha: 11/03/2024\nAnalítica\nFecha del estudio: 05/06/2021",
    "otro estudio, y la suya con su etiqueta":
        "Fecha del informe: 11/03/2024\nEstudio de referencia\nFecha del estudio: 05/06/2021",
    "otro estudio, y la suya en el título": "INFORME 11/03/2024\nFecha del estudio: 05/06/2021",
    "otro estudio detrás, y la suya en el título":
        "INFORME 11/03/2024" + DATO + "\nFecha del estudio: 05/06/2021",
    "otro estudio detrás, y la suya con su etiqueta":
        "Fecha: 11/03/2024" + DATO + "\nFecha del estudio: 05/06/2021",
    "otro estudio, y la suya con una palabra que no se conoce":
        "Emitido el 11/03/2024\nFecha del estudio: 05/06/2021",
    "otro estudio, y la suya con una etiqueta que no se conoce":
        "Fecha de atención: 11/12/23\nFecha del estudio: 05/06/2021",
    "otro estudio, y la suya con otra fecha detrás":
        "INFORME\nEmitido: 11/03/2024   F. nac.: 12/05/1980\nFecha del estudio: 05/06/2021",
    "otro estudio, y la suya con otra fecha delante":
        "INFORME\nF. nac.: 12/05/1980   Emitido: 11/03/2024\nFecha del estudio: 05/06/2021",
    "otro estudio, y la suya bajo otra fecha":
        "Próxima cita: 11/09/2024\nEmitido: 11/03/2024\nFecha del estudio: 05/06/2021",
    "otro estudio, y la suya con su hora":
        "Fecha de atención: 11/03/2024 10:30\nFecha del estudio: 05/06/2021",
    "otro estudio, y la suya con la próxima cita detrás":
        "INFORME\nAtención: 11/03/2024   Próxima cita: 11/09/2024\nFecha del estudio: 05/06/2021",
    "otro estudio, y la de la revisión":
        "INFORME\nFecha de la revisión: 11/03/2024\nFecha del estudio: 05/06/2021",
    "otro estudio, y la de la cita": "INFORME\nCita: 11/03/2024\nFecha del estudio: 05/06/2021",
    "otro estudio, y la suya tras el motivo":
        "INFORME\nMotivo: implante 36   Emitido: 11/03/2024\nFecha del estudio: 05/06/2021",
    "otro estudio, y la suya bajo una frase":
        "INFORME\nGenerado por un programa.\nFecha: 11/03/2024\nFecha del estudio: 05/06/2021",
    "otro estudio, y la de la última visita":
        "INFORME\nÚltima visita: 11/03/2024\nFecha del estudio: 05/06/2021",
    "otro estudio, y la suya en el título, que es otro":
        "Clínica Robles\nREVISIÓN 11/03/24\nFecha del estudio: 05/06/2021",
    "otro estudio, y la suya bajo un título de otra cosa":
        "Informe previo a la cirugía\nFecha: 11/03/2024\nFecha del informe: 05/06/2021",
    "otro estudio, y la suya bajo un tratamiento":
        "INFORME\nTratamiento: implantes\nFecha: 11/03/2024\nFecha del estudio: 05/06/2021",
    "otro estudio, y la suya al final":
        "Fecha del estudio: 05/06/2021\nImplante 36" + DATO + "\nFecha: 11/03/2024",
    "otro estudio, y la suya al final, con una palabra que no se conoce":
        "Fecha del estudio: 05/06/2021" + DATO + "\nEmitido: 11/03/2024",
    "otro estudio, y la suya al final, bajo un tratamiento":
        "Fecha del estudio: 05/06/2021" + DATO + "\nImplante 36\nFecha: 11/03/2024",
    "otro estudio, y la suya en la firma":
        "Fecha del estudio: 05/06/2021" + DATO + "\nImplante 36\nEn Vigo, a 11 de marzo de 2024",
    "otro informe, y la suya": "Fecha: 11/03/2024\nFecha del informe radiológico: 05/06/2021",
    "otro estudio, y «Rev.»": "Rev. 11/03/2024\nFecha del estudio: 05/06/2021",
    "otro estudio, y «Rev. 3»": "Rev. 3: 11/03/2024\nFecha del estudio: 05/06/2021",
    "otro estudio, y la de validarlo": "Validado: 11/03/2024\nFecha del estudio: 05/06/2021",
    "otro estudio, y la de una versión": "Versión 11/03/2024\nFecha del estudio: 05/06/2021",
    # Lo que cuesta no dejar pasar ninguna que sea de meses después.
    "una cita, sin decirlo": "Fecha: 11/03/2024" + DATO + "\nVolver el 11/09/2024",
    "una reimpresión, sin decirlo": "Fecha: 11/03/2024" + DATO + "\nClínica Robles - 03/09/2024",
    "datos de otra visita": "Fecha: 12/05/2019" + DATO + "\n11/03/2024",
    "otro estudio, de un mes y un día antes": "Fecha: 12/04/2024\nFecha del estudio: 11/03/2024",
    "año de dos cifras sin etiqueta": "INFORME\n11/03/24",
    "dos con la misma etiqueta": "Fecha: 11/03/2024" + DATO + "\nFecha: 12/05/2019",
    "dos con la misma etiqueta, y una suelta por el texto":
        "Fecha: 11/03/2024\nEdad: 44\nImplante 36\nPaciente: Ana López\nFecha: 12/05/2019",
    "dos estudios, con sus datos":
        "Fecha del estudio: 12/05/2019" + DATO + "\nFecha del estudio: 11/03/2024",
    "otra visita, con los suyos":
        "Fecha: 11/03/2024" + DATO + "\nFecha de la visita: 12/05/2019\nDiente 36, caries",
    "otra visita, con los suyos, y la del informe":
        "Fecha del informe: 11/03/2024" + DATO + "\nFecha de la visita: 12/11/21\nPieza 36, caries",
    "otra visita, y la fecha sin etiqueta":
        "INFORME\n11/03/2024" + DATO + "\nFecha de la visita: 12/05/2019\nDiente 36, caries",
    "otra visita, y la suya tras el paciente": "INFORME\nPaciente: Ana López\n11/03/2024" + DATO +
        "\nFecha de la visita: 12/05/2019\nDiente 36, caries",
    "dos seguidas": "Fecha: 11/03/2024 - 15/03/2024",
    "dos sin etiqueta": "INFORME\n11/03/2024" + DATO + "\nEn Vigo, a 13 de mayo de 2024",
    "dos sin etiqueta, en el texto": "INFORME\n11/03/2024\nSe parece al CBCT del 05/06/2021",
    "dos filas de otro día": "12/05/2019 Diente 36: caries\n11/03/2024 Diente 26: caries",
    "la firma dice otra": "Fecha: 11/03/2024" + DATO + "\nEn Vigo, a 13 de marzo de 2024",
    "la etiqueta dice que el mes va delante": "Fecha (MM/DD/AAAA): 03/11/2024",
    "el informe pone el mes delante": "Fecha de nacimiento: 05/25/1980\nFecha: 03/11/2024",
    "inglés, sin saber el mes": "Report date: 03/11/2024\nTooth 16 shows caries",
    "inglés, solo la etiqueta": "Date: 03/11/2024\nCaries en la pieza 16 de la paciente",
    "inglés, sin etiqueta": "CBCT report\n12/11/2023\nTooth 16 shows caries",
    "inglés, con «Fecha»": "Fecha: 03/11/2024\nThe patient shows caries of the tooth 16",
}


@pytest.mark.parametrize("texto", TRAMPAS.values(), ids=TRAMPAS)
def test_si_no_se_sabe_no_se_adivina(texto: str) -> None:
    assert dia(texto) is dia(texto + DATO) is dia(texto + RAICES) is None


@pytest.mark.parametrize("primero", [
    "EXPLORACIÓN", "INFORME", "CBCT", "Paciente: Ana López", "Motivo: dolor", "Diente 36",
    "Fecha", "Nacimiento", "Válido 30 días", "05/06/2018",
])
def test_lo_que_no_se_entiende_cuenta_desde_el_primer_renglon_del_informe(primero: str) -> None:
    assert dia(f"{primero}\nMicroabrasión\nFecha: 12/05/2019{RAICES}") is None
    assert dia(f"Robles Dental SL\nMicroabrasión\nFecha: 11/03/2024{RAICES}") == SUYA


@pytest.mark.parametrize("encima", [
    "Paciente: 0043", "Motivo: dolor", "Diente 36", "Fecha:", "Nacimiento:", "Válido 30 días",
    "Implante el 05/06/2021",
])
def test_sin_etiqueta_solo_vale_en_el_titulo_o_debajo(encima: str) -> None:
    for suya in ("11/03/2024", "Exploración del 11/03/2024"):
        assert dia(f"INFORME\n{encima}\nClínica Robles\n{suya}{RAICES}") is None


def test_tres_piezas_seguidas_solo_son_una_fecha_si_lo_dice_su_etiqueta() -> None:
    assert dia("Fecha: 11/12/21" + DATO) == dia("Fecha\n11/12/21" + DATO) == "2021-12-11"
    assert dia("INFORME\nNacimiento: 11/12/14\nFecha:\n11/03/2024" + DATO) == SUYA


@pytest.mark.parametrize("suya", [
    "Fecha: 11 03 2024", "Fecha 11 03 2024", "Fecha: once de marzo", "Fecha: 1 1/03/2024",
    "Fecha: Vigo, 11/03/2024", "Paciente: Ana López   Fecha: 11 03 2024",
    "F. nac.: 12/05/1980   Fecha: 11 03 2024", "F. nac.:   Fecha: 11 03 2024",
    "Implante 36: 12/05/2019   Fecha: 11 03 2024",
    "Fecha:", "Fecha: ____", "Fecha:   Hora: 10:35", "Fecha:\nPaciente: Ana López",
    "Fecha   Observaciones", "Fecha de atención: 11/03/2024",
    "Revisión semestral\nFecha: 11/03/2024", "Emitido: 11/03/2024", "Atendido el 11/03/2024",
    "Revisión: 11/03/2024",
])
def test_si_la_suya_no_se_ha_leido_no_vale_la_de_una_imagen(suya: str) -> None:
    for imagen in ("05/06/2021", "20/02/2024"):
        assert dia(f"INFORME DE CBCT\n{suya}\nFecha del CBCT: {imagen}{RAICES}") is None


@pytest.mark.parametrize("otra", [
    "Fecha límite: 11 09 2024", "Fecha entrega 11 09 2024", "Fecha de caducidad: 11 09 2024",
    "Fecha de la cirugía: 12/05/2019", "Implante 36. Fecha: 11 09 2024", "Hasta la fecha, bien.",
])
def test_una_que_no_es_la_suya_no_estorba(otra: str) -> None:
    assert dia(f"INFORME DE CBCT\n{otra}\nFecha del CBCT: 11/03/2024{RAICES}") == SUYA


@pytest.mark.parametrize("otra", [
    "25/03/2024", "25/03/24", "Fecha de la visita: 25/03/2024", "Visita del 25/03/2024",
    "Hoy, 25/03/2024", "Consulta: 25/03/2024", "Revisión 25/03/2024", "Control: 25/03/2024",
    "Sesión 2, 25/03/2024", "Exploración del 25/03/2024", "Medición del 25/03/2024",
    "Segunda medida (25/03/2024)", "Tercera visita: 25/03/2024", "Añadido el 25/03/2024",
    "Nueva visita, 25/03/2024", "CBCT del 25/03/2024", "TAC del 25/03/2024",
    "Radiografía del 25/03/2024", "Evolución: 25/03/2024", "Acude el 25/03/2024",
    "Revisión 25/03/2024\nAusentes\n14/15/16", "Próxima revisión en 6 meses.\n25/03/2024",
])
def test_con_datos_de_dos_dias_no_se_pone_la_de_uno(otra: str) -> None:
    informe = f"INFORME\nFecha: 11/03/2024{DATO}\n{otra}"
    assert dia(informe) in (SUYA, None)
    assert dia(f"{informe}\nDiente 26: pH 6,1") is None


@pytest.mark.parametrize("otra", [
    "Revisión del implante, {}", "Control de la endodoncia: {}", "Sesión 2 de tratamiento - {}",
    "Fecha de la revisión del implante: {}", "Visita 2, tras la extracción: {}",
    "Consulta de implantes {}", "Cita de implantes: {}", "Seguimiento del implante: {}",
    "Evolución del tratamiento: {}", "Medición tras el tratamiento, {}", "Segunda medida, {}",
    "Exploración {}, previa a la extracción", "Examen del implante, {}",
    "Evaluación del implante {}", "Valoración para implante, {}", "Hoy, {}, se mira el implante",
    "Acude el {} tras la cirugía", "Fecha: {}   Tratamiento: revisión", "Rev. {}", "Rev. 2: {}",
])
def test_una_visita_puede_nombrar_un_tratamiento(otra: str) -> None:
    for segunda in ("25/03/2024", "26/02/2024"):  # el fichero también puede ir hacia atrás
        texto = f"Fecha: 11/03/2024{DATO}\n{otra.format(segunda)}\nDiente 26: pH 6,1"
        assert dia(texto) is None


@pytest.mark.parametrize("otra", [
    "Implante 36: {}", "Implante 36 puesto el {}. Revisión en 6 meses", "Fecha de la cirugía: {}",
    "Curas de la extracción, {}", "Diente 36, visto el {}",
])
def test_un_tratamiento_solo_es_de_otro_dia_si_es_de_despues(otra: str) -> None:
    informe = f"Fecha: 11/03/2024{DATO}\n{otra}\nDiente 26: pH 6,1"
    assert dia(informe.format("12/05/2019")) == dia(informe.format("31/02/2019")) == SUYA
    assert dia(informe.format("25/03/2024")) is None


@pytest.mark.parametrize("suya", ["INFORME 11/03/2024", "INFORME\n11/03/2024"])
def test_la_segunda_visita_no_le_quita_el_sitio_a_la_primera(suya: str) -> None:
    """La primera lleva su día en el título, y la segunda con «Fecha»."""
    assert dia(f"{suya}{DATO}\nFecha: 25/03/2024\nDiente 26: pH 6,1") is None


def test_aqui_el_dia_va_delante() -> None:
    assert dia("Fecha: 03/04/2025" + DATO) == dia("Fecha: 03/04/2025\nReport 7") == "2025-04-03"
    assert dia("Report date: 25/03/2024\nTooth 16 shows caries") == "2024-03-25"
    assert dia("Report date: 11 Mar 2024\nTooth 16 shows caries") == SUYA


def test_sin_etiqueta_una_de_antes_del_2000_es_la_de_nacer() -> None:
    assert dia("INFORME\n31/12/1999" + DATO) is None
    assert dia("INFORME\n01/01/2000" + DATO) == "2000-01-01"


def test_un_informe_no_es_de_mañana() -> None:
    hoy = date.today()
    assert dia(f"Fecha: {hoy:%d/%m/%Y}{DATO}") == dia(f"Fecha: {hoy:%d/%m/%y}{DATO}") == str(hoy)
    assert dia(f"Fecha: {hoy + timedelta(1):%d/%m/%Y}{DATO}") is None
    # Y por eso un año de dos cifras que aún no ha llegado es del siglo pasado.
    assert dia("Fecha: 11/03/98" + DATO) == "1998-03-11"
