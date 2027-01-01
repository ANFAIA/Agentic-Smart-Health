"""§5.2 — el sidecar `<id>.volume.json` de una serie DICOM.

**Para que existe.** El DICOM va intacto dentro del `.uos`, que es el punto del formato:
la fuente de verdad no se transcodifica. Pero un visor web no deberia necesitar un parser
DICOM completo —397 ficheros, sintaxis de transferencia, rescale por corte— solo para
saber que dimensiones tiene el volumen y en que rango estan sus valores. El sidecar es esa
descripcion, y **se lee de los mismos bytes que viajan**, no de una copia derivada que
alguien calculo antes en otro sitio.

⚠️ **El sidecar declara el frame, y NADA MAS sobre la alineacion.** La transformada del
CBCT al canonico vive en `registrations` (§6) y no se duplica aqui. Un sistema con dos
sitios donde vive la misma transformada acaba teniendo dos transformadas distintas, y la
que se aplique dependera de a quien le toque leer.

⚠️ **La orientacion se LEE del `ImageOrientationPatient`, no se supone.** Es la misma regla
que en el resto del proyecto: el eje anatomico sale de la cabecera del DICOM o no sale. Un
volumen al que se le supone la orientacion se renderiza igual de bien y espejado.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np

SIDECAR = "volume/{id}.volume.json"

# Tags DICOM que identifican a una persona o al sitio donde se le atendio. No es la lista
# completa del perfil de confidencialidad de DICOM (PS3.15 E.1) —esa tiene mas de cien
# entradas y muchas son de equipamiento—, es el nucleo que un export clinico trae poblado
# cuando NO se ha anonimizado. Si alguno de estos tiene valor, la serie no esta
# seudonimizada y el `.uos` no puede decir que si.
#
# ⚠️ `PatientID` NO esta aqui a proposito. Un export anonimizado lo rellena con un
# identificador opaco —el de esta serie es un UUID— y exigir que este vacio rechazaria
# series perfectamente anonimas. Lo que delata es el NOMBRE, la fecha de nacimiento y la
# institucion; el identificador es justo lo que sobrevive a una seudonimizacion correcta.
TAGS_IDENTIFICABLES = (
    "PatientName",
    "PatientBirthDate",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "OtherPatientNames",
    "OtherPatientIDs",
    "InstitutionName",
    "InstitutionAddress",
    "ReferringPhysicianName",
    "PerformingPhysicianName",
    "OperatorsName",
    "AccessionNumber",
)

# Valores que un anonimizador deja como marcador y que NO son un nombre. Se comparan en
# minusculas y sin espacios: `Anonymized3`, `ANONYMOUS`, `Patient^^^^`.
_MARCADORES = ("anonymous", "anonymized", "anonimo", "removed", "none", "unknown", "test")

# Lo que un equipo o un programa pone en el nombre de un corte (`3DSlice100.dcm`). La palabra
# ENTERA: quitarla de dentro de otra se come apellidos (`CORTES` se quedaba en «S»).
_DE_LA_MAQUINA = re.compile(
    "(?:ct|d)?(?:anon|anonymized|anonymous|axial|cbct|dicom|export(?:ed)?|frame|imagen?|image|scan"
    "|series?|slice|study|volume)+|ct|dcm|dicomdir|im|img|mr|pa|se|ser|st", re.IGNORECASE)

# Un DNI o un NIE. `20240510T101010` es una hora.
_DNI = re.compile(r"(?<![^\W_])(?:\d{8}|[XYZ]\d{7})-?[A-Z](?![^\W_])", re.IGNORECASE)

# Presets de funcion de transferencia que el spec nombra (§5.2). Se declaran porque el
# visor los ofrece, no porque este fichero los traiga: son nombres, no datos.
PRESETS = ("cbct_bone", "cbct_soft", "cbct_metal_suppress")


def describe_series(
    carpeta: Path, *, frame: str, rango_pixeles: list | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """`(sidecar, avisos)` de la serie en `carpeta`, leyendo sus cabeceras.

    No carga los pixeles de los 397 cortes: para las dimensiones y la geometria basta la
    cabecera de cada uno, y el rango de valores sale del que el propio DICOM declara
    cuando lo declara. Cuando no, se dice que no se sabe en vez de barrer 259 MB o —peor—
    inventar un rango plausible.
    """
    import pydicom

    ficheros = sorted(p for p in carpeta.rglob("*") if p.is_file())
    cabeceras = []
    for f in ficheros:
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True)
        except Exception:  # noqa: BLE001 — un fichero que no es DICOM no es un corte
            continue
        if "Rows" in ds:  # un `DICOMDIR` es DICOM y no es un corte
            cabeceras.append(ds)
    if not cabeceras:
        raise ValueError(f"{carpeta} no contiene ninguna cabecera DICOM legible.")

    avisos: list[str] = []
    primera = cabeceras[0]

    def _z(ds: object) -> float:
        ipp = getattr(ds, "ImagePositionPatient", None)
        return float(ipp[2]) if ipp is not None else float(getattr(ds, "InstanceNumber", 0))

    cabeceras.sort(key=_z)
    primera = cabeceras[0]

    px = [float(v) for v in getattr(primera, "PixelSpacing", [1.0, 1.0])]
    dz = float(getattr(primera, "SliceThickness", 1.0) or 1.0)
    if len(cabeceras) > 1:
        medido = float(np.median(np.diff([_z(ds) for ds in cabeceras])))
        if medido > 0:
            # El espaciado REAL manda sobre el declarado, igual que en el `cbct-agent`.
            dz = medido
    posiciones = [_z(ds) for ds in cabeceras]
    uniforme = len(posiciones) < 2 or bool(
        np.allclose(np.diff(posiciones), dz, rtol=1e-4, atol=1e-5)
    )
    if not uniforme:
        avisos.append(
            "muestreo CBCT no uniforme: se conservan posiciones de corte; no se "
            "interpolan los intervalos sin datos ni se acredita una rejilla MPR regular"
        )

    iop = getattr(primera, "ImageOrientationPatient", None)
    if iop is None:
        avisos.append(
            f"la serie de {frame} no trae `ImageOrientationPatient`: el sidecar declara la "
            "orientacion identidad, que es una SUPOSICION y no una medida"
        )
        orientacion = np.eye(3)
    else:
        fila = np.asarray([float(v) for v in iop[:3]], dtype=np.float64)
        columna = np.asarray([float(v) for v in iop[3:]], dtype=np.float64)
        orientacion = np.stack([fila, columna, np.cross(fila, columna)])

    ipp = getattr(primera, "ImagePositionPatient", None)
    if ipp is None:
        avisos.append(
            f"la serie de {frame} no trae `ImagePositionPatient`: sin el, el origen del "
            "volumen en milimetros no se puede declarar y el sidecar lo deja nulo"
        )
    origen = None if ipp is None else [float(v) for v in ipp]

    bajo = getattr(primera, "SmallestImagePixelValue", None)
    alto = getattr(primera, "LargestImagePixelValue", None)
    pendiente = float(getattr(primera, "RescaleSlope", 1.0))
    corte = float(getattr(primera, "RescaleIntercept", 0.0))
    if bajo is None or alto is None:
        # ⚠️ **Se MIDE, y antes se dejaba nulo «porque barrer la serie es caro» (T-2).**
        # El argumento no se sostenia: el escritor ya lee cada byte de cada corte para
        # calcular su `sha256`, asi que sacar el minimo y el maximo en la misma pasada es
        # gratis. Y la consecuencia de dejarlo nulo era real —un visor sin ventana de
        # visualizacion—, o sea que se pagaba un coste que no existia con un defecto que si.
        #
        # `null` queda reservado para el caso legitimo: un contenedor de otro emisor que no
        # tuvo acceso a los pixeles. Nosotros los tenemos, siempre.
        # ⚠️ **Del pase del hash, si el llamante lo trae (T-2).** El escritor ya leyo cada
        # byte de cada corte para `sha256` y para el hash de `PixelData`, asi que el minimo
        # y el maximo ya estan calculados: pedirselos evita una tercera lectura del volumen
        # entero. `_rango_medido` se queda como camino para quien llame a esta funcion sola
        # —describir una serie que no se va a empaquetar es un uso legitimo—, y entonces
        # si paga la pasada.
        rango = ([rango_pixeles[0] * pendiente + corte, rango_pixeles[1] * pendiente + corte]
                 if rango_pixeles else _rango_medido(ficheros, pendiente, corte))
        if rango is None:
            avisos.append(
                f"la serie de {frame} no declara `Smallest/LargestImagePixelValue` y sus "
                "pixeles no se han podido leer: `value_range` se queda nulo y un visor "
                "tendra que calcular su ventana"
            )
    else:
        rango = [float(bajo) * pendiente + corte, float(alto) * pendiente + corte]

    # D-1 · el identificador que DICOM ya define para este sistema de coordenadas. Se LEE,
    # nunca se inventa: es lo unico que permite a un lector que reciba la serie por otro
    # canal saber que es ESA serie, en vez de fiarse de que `frame.ct_001` signifique algo.
    for_uid = next((u for ds in cabeceras if (u := getattr(ds, "FrameOfReferenceUID", None))), None)
    if for_uid is None:
        avisos.append(
            f"la serie de {frame} no trae `FrameOfReferenceUID` (0020,0052): el sidecar lo "
            "deja nulo y el frame queda identificado solo por un nombre que se invento el "
            "escritor"
        )
    from uos.auditoria import dicom_losses

    losses, history_unknown, encoding = dicom_losses(cabeceras, "asset.ct_001")
    history_unknown |= len(cabeceras) != len(ficheros)
    return {
        "compression_history": {
            "prior_history_unknown": history_unknown,
            "current_encoding": encoding.model_dump(mode="json"),
            "losses": [loss.model_dump(mode="json") for loss in losses],
            "scope": "DICOM header declarations across all readable instances; "
                     "not clinical evidence",
        },
        "frame": frame,
        "dicom_frame_of_reference_uid": None if for_uid is None else str(for_uid),
        "series_instance_uid": str(getattr(primera, "SeriesInstanceUID", "") or "") or None,
        "study_instance_uid": str(getattr(primera, "StudyInstanceUID", "") or "") or None,
        # D-2 · DICOM impone LPS. No es una eleccion nuestra y por eso va fijo: declarar
        # otra cosa aqui seria describir mal el dato que se esta empaquetando.
        "anatomical": "LPS",
        "dimensions": [int(primera.Columns), int(primera.Rows), len(cabeceras)],
        "spacing_mm": [px[1], px[0], dz],
        "sampling_uniform": uniforme,
        "slice_positions_mm": posiciones,
        "orientation": [[round(float(x), 9) for x in fila] for fila in orientacion],
        "origin_mm": origen,
        "rescale": {"slope": pendiente, "intercept": corte},
        # ⚠️ **Que `rescale` exista NO significa que el resultado sean HU (D-7).** Un CBCT
        # trae las etiquetas y sus grises **no estan calibrados**: dependen del equipo, del
        # campo de vision y de la posicion dentro del volumen, y no son comparables entre
        # escaneres ni convertibles a Hounsfield sin un fantoma. Una TC convencional si.
        # Sin este campo, un lector aplica `slope`/`intercept` y cree tener HU.
        # La modalidad CT y rescale no acreditan una calibracion. Este lector no
        # verifica procedimientos de calibracion; conserva explicitamente esa ausencia.
        "calibrated_hu": False,
        "calibration_status": "unknown",
        "value_range": rango,
        "pixel_encoding": _codificacion(primera),
        "modality": str(getattr(primera, "Modality", "") or ""),
        "transfer_function_presets": list(PRESETS),
        "note": (
            "read from the headers of the series this container declares. The transform to the "
            "canonical frame is NOT here: it lives in `registrations`. `calibrated_hu: false` "
            "means that this writer has NOT established the calibration; `calibration_status: "
            "unknown` does not say that the scanner lacks one. Neither Modality=CT nor rescale is "
            "enough to establish it"
        ),
    }, avisos



def _rango_medido(ficheros: list, pendiente: float, corte: float) -> list[float] | None:
    """El minimo y el maximo REALES de la serie, midiendo los pixeles (T-2).

    ⚠️ **La justificacion para dejarlo nulo era el coste, y el coste no es el que decia.**
    El escritor ya lee cada byte de cada corte —para el `sha256` del fichero y, desde D-3,
    para el hash de `PixelData`—, asi que los pixeles ya pasan por memoria. Y la
    consecuencia de dejarlo nulo es concreta: un visor sin ventana de visualizacion, que
    tiene que barrer la serie el mismo o inventarse un rango.

    Devuelve `None` solo cuando los pixeles no se pueden leer, que es el unico caso en el
    que `value_range: null` es una afirmacion honesta y no una excusa.
    """
    import numpy as np
    import pydicom

    bajo = alto = None
    for f in ficheros:
        try:
            px = pydicom.dcmread(str(f)).pixel_array
        except Exception:  # noqa: BLE001 - un fichero ilegible no es un corte
            continue
        b, a = float(np.min(px)), float(np.max(px))
        bajo = b if bajo is None else min(bajo, b)
        alto = a if alto is None else max(alto, a)
    if bajo is None or alto is None:
        return None
    return [bajo * pendiente + corte, alto * pendiente + corte]


def _codificacion(cabecera: object) -> str:
    """`int16-le` y demas: cuantos bits y en que orden vienen los pixeles.

    El orden de bytes lo fija la sintaxis de transferencia del fichero, no una convencion:
    casi todo el DICOM moderno es little-endian, pero «casi todo» no es «todo», y un visor
    que lo suponga lee basura con muy buen aspecto en el que no lo sea.
    """
    bits = int(getattr(cabecera, "BitsAllocated", 16))
    signo = "int" if int(getattr(cabecera, "PixelRepresentation", 1)) == 1 else "uint"
    meta = getattr(cabecera, "file_meta", None)
    sintaxis = str(getattr(meta, "TransferSyntaxUID", "") or "")
    orden = "be" if "Big Endian" in sintaxis else "le"
    return f"{signo}{bits}-{orden}"


def identificables_en(carpeta: Path, *, muestra: int = 8) -> list[str]:
    """Los tags identificables poblados en la serie, o vacio si esta seudonimizada.

    **Por que hace falta.** El DICOM viaja INTACTO, que es el punto del formato, y sus
    cabeceras llevan el nombre del paciente, su fecha de nacimiento y la institucion. El
    manifiesto afirma `phi_state: pseudonymized`; sin mirar los tags, esa afirmacion es una
    suposicion sobre el trabajo de otro. Un contenedor que dice estar seudonimizado y lleva
    el nombre dentro es peor que uno que declara `identified`, porque quien lo reciba
    confiara en el campo y no abrira 397 cabeceras a comprobarlo.

    ⚠️ **No se miran todos los cortes.** Un export clinico es homogeneo: los tags de
    paciente vienen del mismo estudio y se repiten corte a corte. Se toma una muestra
    repartida —principio, medio y final— porque leer 397 cabeceras para encontrar el mismo
    nombre 397 veces no anade nada, y porque un tag que solo aparece en un corte suelto es
    un fichero intruso, que es otro problema y lo caza el validador por su cuenta.
    """
    import pydicom

    ficheros = sorted(p for p in carpeta.rglob("*") if p.is_file())
    if not ficheros:
        return []
    paso = max(1, len(ficheros) // muestra)
    poblados: set[str] = set()
    for f in ficheros[::paso][:muestra]:
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True)
        except Exception:  # noqa: BLE001
            continue
        poblados.update(tags_identificables_de(ds))
    return sorted(poblados)


def marco_de_referencia(carpeta: Path) -> str | None:
    """El `FrameOfReferenceUID` de la serie, que es como DICOM llama a su sistema de coordenadas."""
    import pydicom

    for f in sorted(p for p in carpeta.rglob("*") if p.is_file()):
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True)
        except Exception:  # noqa: BLE001
            continue
        if uid := str(getattr(ds, "FrameOfReferenceUID", "") or "").strip():
            return uid
    return None


def fecha_del_estudio(carpeta: Path) -> date | None:
    """El día en que se hizo el estudio, si alguna cabecera lo dice (`StudyDate`).

    Los que borran datos suelen dejar una fecha imposible: antes de que hubiera CBCT, o futura.
    Otros ponen una creíble. No cuenta si la cabecera dice que las fechas están cambiadas, ni la del
    1 de enero: es la que queda al guardar solo el año, y la que DicomCleaner trae puesta.
    """
    import pydicom

    for f in sorted(p for p in carpeta.rglob("*") if p.is_file()):
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True)
            dia = datetime.strptime(str(ds.get("StudyDate") or ""), "%Y%m%d").date()
        except Exception:  # noqa: BLE001 — no es DICOM, o no trae una fecha
            continue
        cambiada = ds.get("LongitudinalTemporalInformationModified") in ("MODIFIED", "REMOVED")
        if (not cambiada and date(1995, 1, 1) <= dia <= date.today()
                and (dia.month, dia.day) != (1, 1)):
            return dia
    return None


def nombres_con_palabras(carpeta: Path) -> int:
    """Cuantos ficheros de la serie se llaman con una palabra que puede ser de una persona.

    Viajan todos los de la carpeta, no solo los cortes, y su nombre va en `parts[]`. No es una
    etiqueta DICOM: borrar el nombre del paciente de las cabeceras no lo quita de ahi.
    """
    def raro(f: Path) -> bool:
        nombre = re.sub(r"\.(?:dcm|dicom|ima)$", "", f.relative_to(carpeta).as_posix(),
                        flags=re.IGNORECASE)
        nombre = unicodedata.normalize("NFC", nombre)  # un Mac guarda la tilde aparte: «O¨z»
        return bool(_DNI.search(nombre)) or any(
            not _DE_LA_MAQUINA.fullmatch(p) for p in re.findall(r"[^\W\d_]{2,}", nombre))

    return sum(raro(f) for f in carpeta.rglob("*") if f.is_file())


def es_identificable(valor: object) -> bool:
    """Un valor de tag identifica si tiene contenido y no es un marcador de anonimizador."""
    limpio = str(valor or "").strip().replace("^", "").replace(" ", "").lower()
    return bool(limpio) and not any(m in limpio for m in _MARCADORES)


def tags_identificables_de(cabecera: Any) -> set[str]:
    """Los NOMBRES de los tags identificables poblados en una cabecera; nunca sus valores."""
    return {t for t in TAGS_IDENTIFICABLES if es_identificable(getattr(cabecera, t, ""))}
