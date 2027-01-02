"""`cbct-agent` — serie DICOM (CBCT) → soporte **volumétrico** (densidad σ).

Modalidad `cbct`, soporte `VOLUMETRIC`. Worker **determinista**: DICOM es un
estándar con esquema: parsearlo es código tipado, no razonamiento.

**Alcance honesto.** Este agente es *ingesta*: envuelve la reconstrucción,
**no** reimplementa el algoritmo residual de RGS (Lin et al., arXiv:2604.27552).
Lo que produce es un **campo gaussiano semilla**: cada vóxel con atenuación
relevante se convierte en una gaussiana isótropa cuyo σ sale de la atenuación
normalizada. Es exactamente la inicialización que un optimizador RGS refinaría
después — y ya es un `gaussian_field_ref` válido del contrato, así que el twin
sintético de la Semana 4 se puede montar sin esperar al motor.

**Anonimización.** El DICOM viene cargado de identificadores directos (nombre,
fecha de nacimiento, ID de paciente). El agente **nunca** los propaga al
contrato: extrae solo geometría e intensidades, y del identificador de paciente
deriva un **seudónimo** (HMAC truncado). Ver `pseudonymize`.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from core_schemas import Modality, Support

from ingestion_agents.base import BaseIngestionAgent, IngestionOutput
from ingestion_agents.store import ArtifactStore

# Aire ≈ -1000 HU, esmalte ≳ 2000 HU. Por debajo del umbral no hay tejido que
# modelar: sembrar gaussianas ahí solo añade millones de primitivas invisibles.
DEFAULT_HU_THRESHOLD = 300.0

# --- recorte a la region dental --------------------------------------------- #
#
# **Por que existe.** El campo se siembra muestreando UNIFORMEMENTE todo lo que pasa de
# 300 HU, y un CBCT dental de FOV completo es una CABEZA: craneo, mandibula y cervicales.
# Los 500.000 puntos se reparten por todo ese hueso y a los dientes les tocan las migajas.
# Medido sobre un caso real: de 493.932 gaussianas solo 28.652 caian en zona dental, y el
# compuesto acababa con **el 7 % del volumen de cada diente** — filamentos, no dientes.
#
# El recorte no adivina donde esta la dentadura: la LOCALIZA por el esmalte, que es lo mas
# denso de la cabeza, y se queda con la masa contigua mayor. Menos si es un metal de fuera de
# la boca: el protector de plomo del cuello puede ocupar mas que los dientes, y el recorte se
# iba a el.
#
# ⚠️ El umbral se eligio midiendo, y los dos extremos fallan de formas distintas:
#
#     HU >= 1500 -> la masa mayor mide 112 x 97 x 86 mm: es el craneo, no la dentadura
#     HU >= 1800 -> 61 x 60 x 42 mm  ← las dos arcadas en oclusion
#     HU >= 2600 -> 10 x 20 x 13 mm: un EMPASTE. El volumen llega a 13.626 HU y por
#                   encima de 2600 el metal domina al esmalte
HU_ESMALTE = 1800.0

# Rejilla con la que se agrupa. A 5 mm la dentadura es una sola masa contigua y el ruido
# disperso no llega a formar grupo.
PASO_AGRUPACION_MM = 5.0

# Margen alrededor del esmalte. La raíz NO es esmalte y queda fuera de la masa localizada. Hacia
# arriba y hacia abajo tiene que caber la del canino, que mide unos 17 mm: con los 12 de antes se
# le cortaba la punta.
MARGEN_RAIZ_MM = 20.0
# A los lados las raíces apenas se salen de las coronas. Hacia atrás sí, si hay una muela del juicio
# tumbada.
MARGEN_LATERAL_MM = 8.0
MARGEN_ATRAS_MM = 12.0
MARGEN_CAJA_MM = (MARGEN_LATERAL_MM, MARGEN_ATRAS_MM, MARGEN_RAIZ_MM)

# Un metal de fuera de la boca se reconoce por dos cosas a la vez. El brillo: al menos
# `PARTE_DE_METAL` de lo que pasa de esmalte pasa también de `GRIS_METAL`, al que no llega ningún
# esmalte. Y el sitio: entra por el borde de abajo o de arriba del volumen, como un collar de plomo.
# El brillo solo no vale: en una boca con muchas coronas de metal es casi la mitad. Medido en 112
# personas: en los once protectores que hay, del 15 al 38 %, y en las cabezas, el 2,6 % como mucho.
GRIS_METAL = 4000.0
PARTE_DE_METAL = 0.10
# Entre las demás, una de este tamaño comparada con la mayor también podría ser la dentadura. Y una
# que no llega a `DENTADURA_MINIMA_MM` ni de ancho ni de fondo puede ser un audífono.
PARTE_COMPARABLE = 1 / 3
DENTADURA_MINIMA_MM = 30.0
VOXELES_MINIMOS = 1000

# HU a partir del cual σ satura a 1.0 (esmalte/metal). Normaliza el rango útil.
HU_SATURATION = 2000.0

# Modalidades admitidas. CT/CBCT y rescale no acreditan calibración de intensidades:
# los umbrales históricos denominados HU se aplican a grises reescalados de entrada.
ACCEPTED_MODALITIES = frozenset({"CT", "CBCT"})

_PSEUDONYM_SALT_ENV = "ASH_PSEUDONYM_SALT"
_SAL_DE_DESARROLLO = "dev-salt-no-usar-en-produccion"

# Lo que los anonimizadores escriben en `PatientID` para borrarlo. No nombra a nadie: con
# uno de éstos, dos pacientes distintos saldrían con el mismo seudónimo.
_SIN_PACIENTE = frozenset(
    {"", "0", "anon", "anonymous", "anonymized", "anonymised", "anonimo", "anónimo",
     "none", "null", "unknown", "patient", "patientid"}
)

# Lo que una exportación clínica deja junto a los cortes y no pretende ser uno:
# informes, miniaturas, visores. Todo lo demás se trata como candidato a corte.
_EXTENSIONES_ACCESORIAS = frozenset(
    {".txt", ".xml", ".json", ".html", ".htm", ".csv", ".log", ".ini", ".md",
     ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".pdf", ".exe", ".bat", ".dll"}
)


def pseudonymize(patient_id: str, *, salt: str | None = None) -> str:
    """Seudónimo estable y no reversible de un identificador de paciente.

    HMAC-SHA256 con sal secreta, truncado a 16 hex. Estable (el mismo paciente da
    el mismo seudónimo entre adquisiciones, que es lo que permite la serie
    temporal del `PatientDigitalTwin`) y no reversible sin la sal (RGPD: es
    seudonimización, no anonimización — la sal es el dato a proteger).

    La sal se lee de ``ASH_PSEUDONYM_SALT``. Si no está definida, o está vacía, se usa
    una de desarrollo: sirve para datos sintéticos, **nunca** para datos de paciente
    (ver `sal_publica`).
    """
    key = (salt or os.environ.get(_PSEUDONYM_SALT_ENV) or _SAL_DE_DESARROLLO).encode()
    return hmac.new(key, patient_id.encode("utf-8"), hashlib.sha256).hexdigest()[:16]


def sal_publica() -> bool:
    """Si los seudónimos se están calculando con la sal de desarrollo.

    ⚠️ Esa sal está escrita en este fichero, que es público. Con ella un seudónimo se puede
    comprobar: quien tenga una lista de pacientes los prueba uno a uno. Hay que decirlo.
    """
    return not os.environ.get(_PSEUDONYM_SALT_ENV)


def _es_dicom(path: Path) -> bool:
    """¿Es este fichero un DICOM? Se mira la **firma**, no el nombre.

    El estándar reserva un preámbulo de 128 bytes seguido de la marca `DICM`, y esa
    es la única forma fiable de reconocerlo. Filtrar por la extensión `.dcm` deja
    fuera series enteras: los exportadores clínicos escriben a menudo los cortes sin
    extensión (`i0000567`, `IM_0001`), y con 578 ficheros así el agente veía un
    directorio vacío y declaraba un fallo que no era del dato sino nuestro.

    Encontrado sobre CBCT real (Carestream CS 9600) — ver `edge_cases.py`.
    """
    try:
        with path.open("rb") as fh:
            return fh.read(132)[128:] == b"DICM"
    except OSError:
        return False


def cortes_de(directory: Path) -> tuple[list[Path], list[Path]]:
    """Los cortes de la carpeta, y los ficheros que parecen un corte y no son DICOM.

    Todo lo que no sea claramente accesorio se considera candidato a corte, y un candidato
    que no supere la firma es un fallo, no algo que saltarse. El defecto por omisión es
    **sospechar**: si se ignorase en silencio, un corte truncado desaparecería de la serie y
    el volumen saldría con medio maxilar de menos.
    """
    dicom: list[Path] = []
    otros: list[Path] = []
    for p in sorted(directory.iterdir()):
        accesorio = p.suffix.lower() in _EXTENSIONES_ACCESORIAS or p.name.upper() == "DICOMDIR"
        if p.is_file() and not accesorio:
            (dicom if _es_dicom(p) else otros).append(p)
    return dicom, otros


def vector(ds: Any, etiqueta: str, n: int) -> tuple[float, ...] | None:
    """Los `n` números de un campo de la cabecera, o `None` si falta o no son `n` números."""
    try:
        v = np.atleast_1d(np.asarray(getattr(ds, etiqueta, None), dtype=np.float64))
    except (TypeError, ValueError):
        return None
    return tuple(v.tolist()) if len(v) == n and np.isfinite(v).all() else None


def tamano_del_pixel(cabeceras: Sequence[Any]) -> tuple[float, float] | None:
    """Alto y ancho de un píxel en mm, los del primer corte que los diga. `None` si no los dice
    ninguno: cero o negativo es no decirlo."""
    return next(((p[0], p[1]) for ds in cabeceras
                 if (p := vector(ds, "PixelSpacing", 2)) and min(p) > 0), None)


def que_falta(cabeceras: Sequence[Any]) -> tuple[str, str] | None:
    """La etiqueta sin la que no se sabe dónde está cada vóxel, y por qué. `None` si están las dos.

    ⚠️ **No se supone ninguna.** Sin la posición, los cortes se colocaban por su número, a 1 mm unos
    de otros, y sin el tamaño del píxel también se ponía 1 mm. La serie entraba deformada y con buen
    aspecto.
    """
    if sin := sum(vector(ds, "ImagePositionPatient", 3) is None for ds in cabeceras):
        return "ImagePositionPatient", (
            f"falta la posición de {sin} de sus {len(cabeceras)} cortes "
            "(`ImagePositionPatient`, 0020,0032), así que no se sabe a qué altura está cada uno")
    if cabeceras and tamano_del_pixel(cabeceras) is None:
        return "PixelSpacing", ("no dice cuánto mide un píxel (`PixelSpacing`, 0028,0030), así que "
                                "no se puede medir nada")
    return None


@dataclass(frozen=True)
class Serie:
    """Una serie DICOM ya leída y ordenada."""

    volume: np.ndarray
    """`(n_cortes, filas, columnas)` en grises reescalados; HU no acreditados."""
    spacing: tuple[float, float, float]
    """Tamaño de vóxel `(x, y, z)` en mm. El de z es el **nominal**."""
    patient_id: str
    z: np.ndarray
    """Posición real de cada corte en mm. **No** se asume `índice × espaciado`: un
    corte ausente desplazaría todo lo que hay por encima."""
    huecos: int
    """Cortes que faltan en la serie, deducidos del espaciado."""
    z_es_superior: bool
    """Si `z` sale de `ImagePositionPatient[2]`, y por tanto **crece hacia craneal**.

    `IPP` viene ya en el sistema del paciente (LPS: +x izquierda, +y posterior, +z
    craneal), así que el equipo resuelve la orientación al escribirlo y `PatientPosition`
    no la cambia. Con esto `z` alta es **maxilar** y `z` baja **mandíbula**, sin adivinar.

    Desde la 0.4.0 es siempre `True`: una serie sin `IPP` no se carga (`que_falta`).
    """
    origin_xy: tuple[float, float] = (0.0, 0.0)
    """Origen LPS del plano axial; no se omite al convertir índices a milímetros."""


# Un paso mayor que este múltiplo del mediano cuenta como corte ausente.
SALTO_HUECO = 1.5


def cuenta_huecos(z: np.ndarray) -> int:
    """Cortes que faltan entre posiciones `z` ordenadas, deducidos del paso mediano."""
    if len(z) <= 2:
        return 0
    pasos = np.diff(np.asarray(z, dtype=np.float64))
    paso = float(np.median(pasos))
    if paso <= 0:
        return 0
    anchos = pasos[pasos > paso * SALTO_HUECO]
    return int(round(float((anchos / paso).sum()) - len(anchos)))


def tramo_regular(z: np.ndarray) -> tuple[int, int]:
    """`[inicio, fin)` del tramo más largo de cortes seguidos, sin ningún hueco dentro.

    Sirve para lo que exige una rejilla regular —el segmentador del CBCT— sin interpolar:
    en vez de inventar los cortes que faltan, se usan solo los que están seguidos. Un
    corte ausente en la bóveda craneal deja así utilizable toda la zona dental. Si el
    tramo cubre o no la región que interesa lo decide quien llama, que sabe cuál es.
    """
    z = np.asarray(z, dtype=np.float64)
    if len(z) <= 2:
        return 0, len(z)
    pasos = np.diff(z)
    paso = float(np.median(pasos))
    saltos = np.flatnonzero(pasos > paso * SALTO_HUECO)
    bordes = np.concatenate([[0], saltos + 1, [len(z)]])
    k = int(np.argmax(np.diff(bordes)))
    return int(bordes[k]), int(bordes[k + 1])


def recorta_serie(serie: Serie, inicio: int, fin: int) -> Serie:
    """La serie con solo los cortes `[inicio, fin)`. No toca píxeles ni posiciones.

    `huecos` se recalcula sobre lo que queda, no se pone a cero por decreto: si el tramo
    pedido tuviera un hueco dentro, seguiría constando.
    """
    from dataclasses import replace

    if not 0 <= inicio < fin <= len(serie.z):
        raise ValueError(f"tramo [{inicio}, {fin}) fuera de la serie de {len(serie.z)} cortes")
    z = serie.z[inicio:fin]
    return replace(serie, volume=serie.volume[inicio:fin], z=z, huecos=cuenta_huecos(z))


def _caja_dental(
    volumen: np.ndarray, spacing, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """`(min, max)` en mm de la caja que contiene la dentadura.

    Se localiza por el **esmalte**, que es lo mas denso de una cabeza, y quedandose con la
    masa contigua mayor. Es lo que distingue la dentadura de un empaste suelto: los dos
    superan el umbral, pero solo una forma un bloque de 60 mm. Un metal de fuera de la boca,
    como un protector de plomo, no cuenta.

    Si no está claro cuál es la dentadura lanza `ValueError` con el motivo, en vez de elegir una
    caja: quien llama sigue con el volumen entero, y lo dice.
    """
    from scipy import ndimage

    o = np.argwhere(volumen >= HU_ESMALTE)
    if len(o) < VOXELES_MINIMOS:
        raise ValueError("no se ve nada tan denso como el esmalte")
    p = np.column_stack([o[:, 2] * spacing[0], o[:, 1] * spacing[1], z[o[:, 0]]])

    g = np.floor((p - p.min(axis=0)) / PASO_AGRUPACION_MM).astype(int)
    masa = np.zeros(g.max(axis=0) + 1, dtype=np.int32)
    np.add.at(masa, (g[:, 0], g[:, 1], g[:, 2]), 1)
    # `>= 3` para que una celda con dos voxeles sueltos no encadene dos masas distintas.
    etiquetas, n = ndimage.label(masa >= 3)
    de_cual = etiquetas[g[:, 0], g[:, 1], g[:, 2]]
    tam = np.bincount(de_cual, minlength=n + 1)
    grandes = [np.flatnonzero(de_cual == k) for k in range(1, n + 1) if tam[k] >= VOXELES_MINIMOS]
    if not grandes:
        raise ValueError("no se ve nada tan denso como el esmalte")
    podrian = [p[i] for i in grandes if not _metal_del_borde(p[i], volumen[tuple(o[i].T)], z)]
    if not podrian:
        raise ValueError("lo único tan denso es un metal que entra por el borde del volumen, como "
                         "un protector de plomo")
    mayor = max(map(len, podrian))
    podrian = [q for q in podrian if len(q) >= PARTE_COMPARABLE * mayor]
    if len(podrian) > 1:
        raise ValueError(f"hay {len(podrian)} zonas densas de un tamaño parecido")
    [q] = podrian
    if np.ptp(q, axis=0)[:2].max() < DENTADURA_MINIMA_MM:
        raise ValueError("lo más denso es más pequeño que una dentadura")
    # La ingesta solo admite series axiales: `x` va de lado a lado e `y`, de delante a atrás.
    return q.min(axis=0) - MARGEN_CAJA_MM, q.max(axis=0) + MARGEN_CAJA_MM


def _metal_del_borde(p: np.ndarray, gris: np.ndarray, z: np.ndarray) -> bool:
    """Si los puntos `p`, que pasan de esmalte, son un metal que entra por arriba o por abajo."""
    al_borde = min(p[:, 2].min() - z.min(), z.max() - p[:, 2].max()) < PASO_AGRUPACION_MM
    return bool(al_borde and (gris >= GRIS_METAL).mean() >= PARTE_DE_METAL)


def _read_series(directory: Path) -> Serie:
    """Lee una serie DICOM, la ordena y comprueba que no tenga agujeros."""
    try:
        import pydicom
    except ImportError as exc:  # pragma: no cover - entorno sin la dependencia
        raise RuntimeError(
            "El `cbct-agent` necesita `pydicom` (dependencia de `ingestion-agents`)."
        ) from exc

    files, sueltos = cortes_de(directory)
    ilegibles = [p.name for p in sueltos]
    if ilegibles:
        raise ValueError(
            f"{len(ilegibles)} fichero(s) del directorio no son DICOM legible: "
            f"{', '.join(ilegibles[:5])}{'…' if len(ilegibles) > 5 else ''}. "
            "Un corte que no se puede leer no se ignora: dejaría un agujero en el volumen."
        )
    if not files:
        raise ValueError(
            f"No hay ficheros DICOM en {directory}: ninguno lleva la firma `DICM` "
            "en el byte 128 (se comprueba el contenido, no la extensión)."
        )

    # Verificar identidad antes de decodificar o mezclar píxeles. No se escoge la
    # serie mayor: esa decisión necesita conocer qué adquisición se quiere ingerir.
    slices = [pydicom.dcmread(str(p), stop_before_pixels=True) for p in files]
    for keyword in ("StudyInstanceUID", "SeriesInstanceUID", "FrameOfReferenceUID"):
        values = {str(getattr(ds, keyword, "") or "") for ds in slices}
        values.discard("")
        if len(values) > 1:
            raise ValueError(
                f"CBCT heterogéneo: {len(values)} valores de {keyword}. "
                "Separar las series de origen; no se mezclan marcos ni adquisiciones."
            )
    if falta := que_falta(slices):
        raise ValueError(f"La serie no se puede cargar: {falta[1]}. Volver a exportarla en DICOM "
                         "puede arreglarlo.")
    # Por su posición, y nunca por el nombre del fichero ni por su número: un orden equivocado
    # deforma el volumen en silencio.
    slices.sort(key=lambda ds: float(ds.ImagePositionPatient[2]))

    # Cuántos cortes faltan, deducido del espaciado. No es fatal —una exportación
    # clínica real puede perder alguno— pero sí tiene que constar: baja la confianza
    # y el orquestador decide. Lo que no se hace es fingir que la serie está
    # completa, que es lo que pasaría si nadie mirase.
    posiciones = np.asarray([ds.ImagePositionPatient[2] for ds in slices], dtype=np.float64)
    huecos = cuenta_huecos(posiciones)

    first = slices[0]
    orientations = [getattr(ds, "ImageOrientationPatient", [1, 0, 0, 0, 1, 0])
                    for ds in slices]
    if any(not np.allclose(v, [1, 0, 0, 0, 1, 0], atol=1e-6) for v in orientations):
        raise ValueError("Orientación CBCT no axial: este lector no la puede transformar")
    origins = [ds.ImagePositionPatient[:2] for ds in slices]
    if not np.allclose(origins, origins[0], atol=1e-5):
        raise ValueError("Origen XY variable entre cortes: rejilla axial no soportada")
    origin_xy = tuple(float(v) for v in origins[0])
    rows, cols = int(first.Rows), int(first.Columns)
    volume = np.empty((len(slices), rows, cols), dtype=np.float32)
    for i, ds in enumerate(slices):
        if int(ds.Rows) != rows or int(ds.Columns) != cols:
            raise ValueError("Cortes de tamaño heterogéneo: la serie no es un volumen único.")
        try:
            assert ds.filename is not None
            ds = pydicom.dcmread(ds.filename)
            arr = ds.pixel_array.astype(np.float32)
        except RuntimeError as exc:
            # `pydicom` no descomprime solo: necesita un plugin por sintaxis de
            # transferencia. El mensaje suyo habla de plugins genéricos; aquí se
            # nombra la sintaxis concreta, que es lo que dice qué instalar.
            sintaxis = getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", None)
            raise ValueError(
                f"Píxeles comprimidos que no se pueden descomprimir "
                f"({getattr(sintaxis, 'name', sintaxis)}): falta el decodificador. "
                f"JPEG → `pylibjpeg-libjpeg`; JPEG 2000 → `pylibjpeg-openjpeg`."
            ) from exc
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        volume[i] = arr * slope + intercept  # grises reescalados; no prueba HU calibrados

    # La modalidad no es un adorno: este agente interpreta los valores como
    # unidades Hounsfield. Una resonancia con extensión `.dcm` se leería igual de
    # bien y produciría densidades plausibles y falsas — el fallo caro, el que
    # nadie mira dos veces porque el resultado *parece* un CBCT.
    modality = str(getattr(first, "Modality", "") or "").upper()
    if modality and modality not in ACCEPTED_MODALITIES:
        raise ValueError(
            f"Modalidad DICOM '{modality}': este agente solo ingiere "
            f"{'/'.join(sorted(ACCEPTED_MODALITIES))}. Sus valores no son unidades Hounsfield."
        )

    px = tamano_del_pixel(slices)
    assert px is not None  # lo ha mirado `que_falta`
    dz = float(getattr(first, "SliceThickness", 1.0) or 1.0)
    if len(slices) > 1:
        measured = float(np.median(np.diff(posiciones)))
        if measured > 0:
            dz = measured  # el espaciado real manda sobre el declarado
    spacing = (px[1], px[0], dz)  # (x, y, z) en mm

    # Un vóxel de tamaño cero no tiene coordenadas en mm (el campo saldría
    # colapsado en un punto) y uno negativo **espeja el volumen**: intercambia
    # izquierda y derecha del paciente sin avisar. Ninguno de los dos puede pasar
    # por bueno en algo que va a acabar guiando una decisión clínica.
    if not all(np.isfinite(s) and s > 0 for s in spacing):
        raise ValueError(
            f"Espaciado inválido {spacing} mm: cada eje tiene que ser finito y positivo."
        )

    return Serie(
        volume=volume,
        spacing=spacing,
        patient_id=str(getattr(first, "PatientID", "") or ""),
        z=posiciones,
        huecos=huecos,
        z_es_superior=True,
        origin_xy=(origin_xy[0], origin_xy[1]),
    )


class CBCTAgent(BaseIngestionAgent):
    """Ingiere una serie DICOM y siembra el campo gaussiano de densidad."""

    name = "cbct-agent"
    version = "0.4.0"
    modality = Modality.CBCT
    support = Support.VOLUMETRIC

    def __init__(
        self,
        store: ArtifactStore,
        *,
        hu_threshold: float = DEFAULT_HU_THRESHOLD,
        max_primitives: int = 500_000,
        recorte_dental: bool = False,
        quarantine_dir: str | Path | None = None,
    ) -> None:
        super().__init__(quarantine_dir=quarantine_dir)
        self.store = store
        self.hu_threshold = hu_threshold
        self.max_primitives = max_primitives
        # Opt-in, y a proposito: no todo CBCT que entre aqui es de FOV completo, y recortar
        # uno que ya venga acotado a la dentadura solo quitaria margen sin ganar nada.
        # Quien sabe que su serie es de cabeza entera lo pide.
        self.recorte_dental = recorte_dental

    def _ingest(self, source: Path) -> IngestionOutput:
        if not source.is_dir():
            raise ValueError(
                "`cbct-agent` ingiere el **directorio** de una serie DICOM, no un corte suelto."
            )

        serie = _read_series(source)
        volume, spacing = serie.volume, serie.spacing

        occupied = np.argwhere(volume >= self.hu_threshold)  # (M, 3) índices (z, y, x)
        if occupied.size == 0:
            raise ValueError(
                f"Ningún vóxel supera el umbral de {self.hu_threshold} HU: "
                "serie vacía, mal reescalada o umbral inadecuado."
            )

        recorte, sin_recorte = None, None
        if self.recorte_dental:
            try:
                lo, hi = _caja_dental(volume, spacing, serie.z)
            except ValueError as exc:
                sin_recorte = f"no está claro cuál es la dentadura: {exc}"
            else:
                mundo_todo = np.column_stack([
                    occupied[:, 2] * spacing[0],
                    occupied[:, 1] * spacing[1],
                    serie.z[occupied[:, 0]],
                ])
                dentro = np.all((mundo_todo >= lo) & (mundo_todo <= hi), axis=1)
                recorte = (int(occupied.shape[0]), int(dentro.sum()), hi - lo)
                occupied = occupied[dentro]

        # Submuestreo determinista si el volumen da más primitivas de las pedidas.
        #
        # ⚠️ **Se diezma en la REJILLA, no en el array.** Antes era `occupied[::step]`, y
        # `occupied` viene de `argwhere` en orden C: z lento, x rápido. Un paso uniforme
        # sobre ese array se come `step-1` de cada `step` vóxeles **a lo largo de una sola
        # fila**, así que la nube resultante son planos densos separados `step * sx`.
        # Medido sobre un caso real con `step = 9`: **1,35 mm entre gaussianas consecutivas
        # de una fila en el 73 % de los casos**, con σ de 0,075 mm en ese eje — dieciocho
        # veces más pequeñas que su separación, o sea puntos aislados que no se tocan
        # nunca. El campo dejaba de reconstruir nada entre primitiva y primitiva (rizado
        # pico-valle del 99 % sondeado dentro del hueso más denso).
        #
        # El paso por eje se elige engordando siempre el eje cuyo espaciado resultante en
        # MILÍMETROS es menor, así que la submuestra sale lo más isótropa que el vóxel
        # permite. Con un vóxel de 0,15 × 0,15 × 0,45 y factor 9 sale (3, 3, 1): 0,45 mm en
        # los tres ejes, en vez de 1,35 en uno y 0,15 en los otros dos.
        confidence = 1.0
        n_origen = occupied.shape[0]
        paso = np.ones(3, dtype=np.int64)          # en el orden de `occupied`: (z, y, x)
        if occupied.shape[0] > self.max_primitives:
            # `spacing` va en orden mundo (x, y, z); `occupied` en (z, y, x).
            mm = np.asarray(spacing, dtype=np.float64)[::-1]
            # ⚠️ El paso se busca contando los supervivientes DE VERDAD, no estimando
            # `M / prod(paso)`: esa cuenta solo vale para una rejilla llena y el conjunto
            # que llega aquí está umbralizado, así que la estimación se queda corta y el
            # tope se pasa por poco — pasó, y por 16 primitivas.
            while True:
                se_queda = ((occupied % paso) == 0).all(axis=1)
                if int(se_queda.sum()) <= self.max_primitives:
                    break
                paso[int(np.argmin(mm * paso))] += 1
            occupied = occupied[se_queda]
            confidence = 0.9  # el campo es una submuestra, no el volumen completo

        # Una serie con cortes ausentes se ingiere, pero no se da por completa: la
        # confianza cae y el gate de human-in-the-loop del orquestador la ve.
        if serie.huecos:
            confidence = min(confidence, 0.8)

        sx, sy, _ = spacing
        # La z sale de la **posición real** de cada corte, no de `índice × espaciado`:
        # con un corte ausente, multiplicar por el índice desplazaría todo lo que hay
        # por encima del hueco. Es un error silencioso de 0,3 mm por corte perdido.
        mundo = np.column_stack(
            [
                occupied[:, 2] * sx,
                occupied[:, 1] * sy,
                serie.z[occupied[:, 0]],
            ]
        ).astype(np.float64)
        mundo[:, :2] += serie.origin_xy
        # Centrado en el origen, como el 3DGS estándar. El desplazamiento se GUARDA:
        # restarlo y olvidarlo hace el campo irreversible, porque depende del dato y no
        # se puede recomputar desde el fichero exportado. Con `origin` a mano,
        # `mundo = centers + origin` devuelve las coordenadas reales del CBCT.
        origin = mundo.mean(axis=0)
        centers = (mundo - origin).astype(np.float32)

        hu = volume[occupied[:, 0], occupied[:, 1], occupied[:, 2]]
        density = np.clip(
            (hu - self.hu_threshold) / (HU_SATURATION - self.hu_threshold), 0.0, 1.0
        ).astype(np.float32)

        # Gaussianas del tamaño del vóxel (½ arista) **por eje**: la semilla no inventa
        # anisotropía que el CBCT no midió, pero tampoco la ignora — un vóxel de
        # 0,15 × 0,15 × 0,45 no es una esfera. La forma la afina después el optimizador.
        #
        # ⚠️ **Y escala con el diezmado.** Media arista del vóxel ORIGINAL sobre una
        # rejilla diezmada deja σ muy por debajo de la separación real y el campo se ve
        # como puntos sueltos: es el otro medio fallo del submuestreo de arriba. Lo que
        # tiene que ser medio es la arista de la celda que de verdad hay entre gaussianas.
        paso_mundo = paso[::-1].astype(np.float64)          # (z, y, x) → (x, y, z)
        scales = np.tile(
            (np.asarray(spacing, dtype=np.float64) * paso_mundo * 0.5).astype(np.float32),
            (centers.shape[0], 1),
        )
        # Cuaternión identidad (w, x, y, z) — sin rotación en la semilla.
        rotations = np.tile(
            np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (centers.shape[0], 1)
        )

        return self._success(
            source,
            confidence=confidence,
            artifact_ref=self.store.put(
                centers=centers,
                scales=scales,
                rotations=rotations,
                density=density,
                # Lo que hace falta para deshacer las dos normalizaciones. Va en el
                # artefacto y no en `Provenance` por dos razones: `Provenance.transform`
                # ya significa otra cosa (el alineamiento de la fusión geométrica, ADR
                # 004) y reutilizarlo colisionaría; y el esquema declara el snapshot
                # **autocontenido**, así que lo que hace reversible un blob viaja con él.
                origin=origin,
                hu_range=np.asarray([self.hu_threshold, HU_SATURATION], dtype=np.float64),
                # ⚠️ El paso de submuestreo, en el orden de `occupied` (z, y, x).
                # Se guarda para que el `.uos` pueda declarar qué le falta al campo:
                # un PLY con 500K gaussianas y paso (3,3,1) indica que el volumen
                # original tenía ~4,5M vóxeles. Sin esto, el consumidor no sabe si
                # el campo es completo o una submuestra.
                paso=paso.astype(np.int64),
                n_origen=np.asarray(int(n_origen), dtype=np.int64),
            ),
            n_primitives=int(centers.shape[0]),
            # Si cabe entero, no recortarlo no quita nada.
            hitl_reasons=[] if sin_recorte is None or (paso == 1).all() else [
                f"el CBCT no se ha recortado a los dientes, porque {sin_recorte}. Va entero, y "
                "los dientes quedan con menos detalle"
            ],
            patient_pseudonym=(
                None if serie.patient_id.strip().lower() in _SIN_PACIENTE
                else pseudonymize(serie.patient_id)
            ),
            detail=(
                (sin_recorte and f"sin recorte dental: {sin_recorte}") if recorte is None else
                f"recorte dental: {recorte[1]:,} de {recorte[0]:,} vóxeles de tejido duro "
                f"({recorte[1] / recorte[0]:.1%}) en una caja de "
                f"{recorte[2][0]:.0f}×{recorte[2][1]:.0f}×{recorte[2][2]:.0f} mm. El resto "
                "es cráneo y cervicales: sin recortar, el muestreo uniforme deja los "
                "dientes con el 7% de su volumen."
            ),
        )
