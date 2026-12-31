"""¿Sirve esta serie CBCT? Lo que conviene saber antes de trabajar con ella.

**Por qué existe.** En un caso real faltaban cortes y no se supo hasta que falló la
segmentación. El cálculo estaba casi todo hecho y repartido: el `cbct-agent` cuenta huecos y
rechaza mezclas, y `uos.inventario` describe posiciones. Aquí se junta, se miran además los
píxeles, y cada problema sale con la altura a la que está, con lo que supone para quien va a leer
la imagen y con las partes del proyecto que dejan de funcionar.

Describe el **fichero**, no la boca: no busca lesiones, no dice si la imagen basta para
diagnosticar y no llama Hounsfield a unos grises que nadie ha calibrado. Lee los cortes de uno en
uno y no escribe nada en la carpeta.
"""

from __future__ import annotations

import hashlib
import warnings
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from ingestion_agents.cbct_agent import (
    ACCEPTED_MODALITIES,
    DEFAULT_HU_THRESHOLD,
    SALTO_HUECO,
    cortes_de,
    tramo_regular,
)

from uos.contenedor import _identidad_dicom
from uos.inventario import clave
from uos.volumen import tags_identificables_de

# Las partes del proyecto que un fallo de la serie estropea, como las lee un dentista.
PARTES = {
    "load": "cargar el CBCT en el proyecto",
    "measures": "medir sobre el CBCT",
    "registration": "encajar el escaneo de la boca con el CBCT",
    "segmentation": "separar los dientes en el CBCT",
    "case_volume": "dejar constancia del CBCT en el fichero del caso (.uos)",
    "case": "escribir el fichero del caso (.uos)",
}

# ── Umbrales ──────────────────────────────────────────────────────────────────────────────
# Un paso entre cortes se da por irregular si se aparta del normal más de esto. Los equipos
# redondean la altura a dos o tres decimales, y ese redondeo no puede parecer un fallo.
IRREGULAR_MM = 0.02
IRREGULAR_REL = 0.1
# Desde aquí un paso largo es un corte que falta. Entre 1 y esto el corte está, pero mal puesto.
FALTA_REL = 1.75
# Hasta esta parte de los cortes puede estar vacía en los extremos sin que sea raro: hay equipos que
# escriben así los tres últimos de 448.
BORDE_VACIO_REL = 0.05
# Volumen en el blanco máximo a partir del cual se avisa. Un poco es normal: el metal se sale de
# escala en muchos equipos.
QUEMADO_CM3 = 2.0
# Un CBCT con los tejidos blandos en negro. Lo normal es que estén unos 800 grises por encima del
# aire: de lo que no es negro ni hueso, a menos de 300 grises del negro solo hay del 11 al 33 %. Si
# los han recortado, pasa del 75 %.
PEGADO = 300.0
PEGADO_REL = 0.5
# Los tonos que caben en una foto. Un CBCT usa miles.
TONOS_DE_FOTO = 256

# Lo que la ingesta lee en cada corte. Si el campo no está, supone algo; si está en blanco o a
# medias, no puede cargar la serie.
_IMPRESCINDIBLES = {
    "ImagePositionPatient": (3, "su altura"),
    "ImageOrientationPatient": (6, "hacia dónde miran"),
    "RescaleSlope": (1, "la escala de grises"),
    "RescaleIntercept": (1, "la escala de grises"),
}


@dataclass(frozen=True)
class Problema:
    """Algo que le pasa a la serie: qué, a qué altura, qué supone y qué deja de funcionar."""

    code: str
    message: str
    advice: str
    stops: tuple[str, ...] = ()
    weakens: tuple[str, ...] = ()
    count: int = 1
    ranges_mm: tuple[tuple[float, float], ...] = ()
    dudoso: bool = False
    """No estropea ninguna parte del proyecto, pero hay que mirarlo antes de fiarse de la serie."""

    @property
    def level(self) -> str:
        if {"load", "measures", "case"} & set(self.stops):
            return "unusable"
        estropea = {*self.stops, *self.weakens} - {"case_volume"}
        return "limits" if estropea or self.dudoso else "note"


@dataclass(frozen=True)
class Campo:
    """La parte del espacio que tiene imagen, en milímetros y en el marco del CBCT."""

    forma: str
    """`cylinder` si las esquinas de la matriz son relleno; si no, `box`."""
    x_mm: tuple[float, float]
    y_mm: tuple[float, float]
    z_mm: tuple[float, float]

    @property
    def ancho_mm(self) -> float:
        return self.x_mm[1] - self.x_mm[0]

    @property
    def fondo_mm(self) -> float:
        return self.y_mm[1] - self.y_mm[0]

    @property
    def alto_mm(self) -> float:
        return self.z_mm[1] - self.z_mm[0]

    def borde_mm(self, puntos: np.ndarray) -> np.ndarray:
        """Distancia de cada punto al borde más cercano; negativa si queda fuera."""
        p = np.atleast_2d(np.asarray(puntos, dtype=np.float64))
        z = np.minimum(p[:, 2] - self.z_mm[0], self.z_mm[1] - p[:, 2])
        if self.forma == "cylinder":
            centro = np.array([sum(self.x_mm) / 2, sum(self.y_mm) / 2])
            lado = self.ancho_mm / 2 - np.linalg.norm(p[:, :2] - centro, axis=1)
        else:
            lado = np.min([p[:, 0] - self.x_mm[0], self.x_mm[1] - p[:, 0],
                           p[:, 1] - self.y_mm[0], self.y_mm[1] - p[:, 1]], axis=0)
        return np.minimum(z, lado)


@dataclass(frozen=True)
class Revision:
    """Lo que se ha visto en una serie."""

    problemas: tuple[Problema, ...]
    cortes: int = 0
    clave: str | None = None
    """Referencia corta a la serie. No sirve para buscarla en un PACS."""
    identificables: tuple[str, ...] = ()
    """Nombres de los campos de la cabecera que identifican a alguien. Nunca sus valores."""
    matriz: tuple[int, int] | None = None
    voxel_mm: tuple[float, float, float] | None = None
    campo: Campo | None = None
    alturas: np.ndarray = field(default_factory=lambda: np.empty(0))
    """Altura de cada corte con imagen, de abajo arriba, en el marco del CBCT."""
    huella: str | None = None
    """Qué imágenes son. Si sobra, falta o cambia una, es otra."""
    sueltos: tuple[str, ...] = ()
    """Cómo se llaman los ficheros que no se pueden leer. Solo para la pantalla: no se guardan."""

    @property
    def sirve(self) -> str:
        niveles = {p.level for p in self.problemas}
        return "no" if "unusable" in niveles else "with_limits" if "limits" in niveles else "yes"

    @property
    def huecos(self) -> tuple[tuple[float, float], ...]:
        """Las zonas sin imagen, por la causa que sea, en el marco del CBCT.

        Cada corte vale medio paso a cada lado. Un corte que falta se anota por los dos que lo
        rodean, que sí tienen imagen, y uno en blanco por sí mismo.
        """
        if self.voxel_mm is None:
            return ()
        medio, base = self.voxel_mm[2] / 2, float(self.alturas[0])
        signo = {"missing_slices": 1, "blank_slices": -1}
        return tuple((base + a + signo[p.code] * medio, base + b - signo[p.code] * medio)
                     for p in self.problemas if p.code in signo for a, b in p.ranges_mm)


def coma(x: float, decimales: int = 1) -> str:
    """Un número como se escribe en español."""
    return f"{x:.{decimales}f}".replace(".", ",")


def _plural(n: int, uno: str, varios: str) -> str:
    return f"{n} {uno if n == 1 else varios}"


def _y(cosas: Sequence[str]) -> str:
    """Una enumeración. Con punto y coma, porque las alturas ya llevan coma."""
    return "; ".join(cosas[:-1]) + " y " + cosas[-1] if len(cosas) > 1 else "".join(cosas)


def _vector(ds: Any, tag: str, n: int) -> tuple[float, ...] | None:
    """Los `n` números de un campo, o `None` si falta o no son `n` números."""
    try:
        v = np.atleast_1d(np.asarray(getattr(ds, tag, None), dtype=np.float64))
    except (TypeError, ValueError):
        return None
    return tuple(v.tolist()) if len(v) == n and np.isfinite(v).all() else None


def _numero(ds: Any, tag: str) -> float | None:
    return v[0] if (v := _vector(ds, tag, 1)) else None


def _altura(ds: Any) -> float:
    """A qué altura pone la ingesta un corte: donde él dice o, si no lo dice, en su número."""
    p = _vector(ds, "ImagePositionPatient", 3)
    return p[2] if p else _numero(ds, "InstanceNumber") or 0.0


def huella(imagenes: Iterable[str | None]) -> str | None:
    """Las imágenes de una serie en una sola cifra. `None` si no consta el hash de ninguna.

    Son los mismos hash que un `.uos` guarda de cada corte, así que una carpeta y el CBCT de un
    caso se pueden comparar sin volver a leer nada.
    """
    constan = sorted(filter(None, imagenes))
    return hashlib.sha256("".join(constan).encode()).hexdigest() if constan else None


def _imagenes(carpeta: Path, rotos: list[Path]) -> dict[Path, str]:
    """El hash de cada imagen de la carpeta, también de las que están más adentro.

    Son las que apunta el caso, que lleva el hash de todos los ficheros. Por eso uno que no se deja
    abrir va a `rotos` aunque no sea un corte: con él dentro, el caso no se puede escribir.
    """
    hashes: dict[Path, str | None] = {}
    for ruta in sorted(carpeta.rglob("*")):
        try:
            if ruta.is_file():
                with ruta.open("rb") as fichero:
                    hashes[ruta] = _identidad_dicom(fichero)[1]
        except OSError:
            if ruta not in rotos:
                rotos.append(ruta)
    return {ruta: imagen for ruta, imagen in hashes.items() if imagen}


# ── Lo que dicen las cabeceras ────────────────────────────────────────────────────────────

def _mezcla(cabeceras: Sequence[Any]) -> Problema | None:
    """Cortes de más de una serie en la misma carpeta."""
    for tag, que in (("SeriesInstanceUID", "series distintas"),
                     ("StudyInstanceUID", "exploraciones distintas"),
                     ("FrameOfReferenceUID", "sistemas de coordenadas distintos")):
        grupos = Counter(str(getattr(ds, tag, "") or "") for ds in cabeceras)
        grupos.pop("", None)
        if len(grupos) > 1:
            cuantos = _y([str(n) for _, n in grupos.most_common()])
            return Problema(
                "mixed_series", f"En la carpeta hay cortes de {len(grupos)} {que} (de {cuantos} "
                "cortes).", "Juntos no forman un volumen. Pon cada serie en su carpeta y repite "
                "el control con la que vayas a usar.", stops=("load",), count=len(grupos))
    return None


def _formato(cabeceras: Sequence[Any]) -> Iterable[Problema]:
    """Lo que impide leer la serie como un volumen de cortes, antes de mirar alturas.

    `cabeceras` va del corte más bajo al más alto. La ingesta mira la modalidad y el tamaño del
    píxel solo en el más bajo: lo mismo en otro corte no la para, y aquí tampoco.
    """
    n = len(cabeceras)
    modos = [str(getattr(ds, "Modality", "") or "").upper() for ds in cabeceras]
    ajenas = {*modos} - ACCEPTED_MODALITIES - {""}
    cuales = ", ".join(sorted(ajenas))
    if modos[0] in ajenas:
        yield Problema("not_ct", f"No es un CBCT: el fichero dice que es «{cuales}».",
                       "Comprueba que has elegido la exploración correcta.", stops=("load",))
    elif ajenas:
        k = sum(m in ajenas for m in modos)
        yield Problema(
            "not_ct", f"{_plural(k, 'corte dice', 'cortes dicen')} que no es de un CBCT, sino "
            f"«{cuales}».", "Puede ser una imagen de otra cosa. Mira qué es antes de seguir.",
            count=k, dudoso=True)
    imagenes = max(int(_numero(ds, "NumberOfFrames") or 1) for ds in cabeceras)
    if imagenes > 1:
        yield Problema(
            "single_file", f"Hay {imagenes} imágenes en un solo fichero.",
            "El proyecto necesita un fichero por corte. Vuelve a exportarlo así desde el programa "
            "del CBCT.", stops=("load",), count=imagenes)
    if color := sum(int(_numero(ds, "SamplesPerPixel") or 1) != 1 for ds in cabeceras):
        yield Problema(
            "not_grey", f"{_plural(color, 'imagen es una captura', 'imágenes son capturas')} de "
            "pantalla en color, no un CBCT.", "Exporta los cortes originales en DICOM.",
            stops=("load",), count=color)
    matrices = Counter((ds.get("Rows"), ds.get("Columns")) for ds in cabeceras)
    if len(matrices) > 1:
        raros = n - matrices.most_common(1)[0][1]
        yield Problema(
            "mixed_geometry", f"No todos los cortes tienen el mismo tamaño: {raros} de {n} son "
            "distintos.", "Suele haber imágenes de otra serie, o una de localización. Quítalas o "
            "vuelve a exportar.", stops=("load",), count=raros)
    vacios = [[que for tag, (cuantos, que) in _IMPRESCINDIBLES.items()
               if tag in ds and _vector(ds, tag, cuantos) is None] for ds in cabeceras]
    if k := sum(map(bool, vacios)):
        yield Problema(
            "blank_header", f"En {_plural(k, 'corte', 'cortes')} viene en blanco o a medias algo "
            f"que hace falta para leerlos: {', '.join(sorted({q for v in vacios for q in v}))}.",
            "Vuelve a exportar en DICOM.", stops=("load",), count=k)
    yield from _pixel(cabeceras)
    if faltan := sum("ImageOrientationPatient" not in ds for ds in cabeceras):
        yield Problema(
            "no_orientation", _plural(faltan, "corte no dice hacia dónde mira.",
                                      "cortes no dicen hacia dónde miran."),
            "Se da por supuesta la orientación habitual: antes de fiarte, comprueba que la derecha "
            "del paciente es la derecha.", weakens=("registration",), count=faltan)
    ejes = [_vector(ds, "ImageOrientationPatient", 6) for ds in cabeceras]
    axial = [1, 0, 0, 0, 1, 0]
    if raros := sum(e is not None and not np.allclose(e, axial, atol=1e-6) for e in ejes):
        yield Problema(
            "unsupported_orientation", f"{raros} de {n} cortes no son axiales, o están girados.",
            "El proyecto solo lee cortes axiales sin girar. Exporta la serie en axial.",
            stops=("load",), count=raros)
    if not any(str(getattr(ds, "FrameOfReferenceUID", "") or "") for ds in cabeceras):
        yield Problema(
            "no_frame", "La serie no identifica su sistema de coordenadas.",
            "Sin él, otro programa no podría comprobar que las posiciones son de esta serie. "
            "Vuelve a exportar, o pide al fabricante que lo incluya.", stops=("case_volume",))


def _pixel(cabeceras: Sequence[Any]) -> Iterable[Problema]:
    """Cuánto mide un píxel. El proyecto usa para toda la serie lo que diga el corte más bajo."""
    medidas = [p if (p := _vector(ds, "PixelSpacing", 2)) and min(p) > 0 else None
               for ds in cabeceras]
    constan = [p for p in medidas if p]
    if faltan := len(medidas) - len(constan):
        dice = f"{_plural(faltan, 'corte no dice', 'cortes no dicen')} cuánto mide un píxel."
        if medidas[0]:
            yield Problema("no_pixel_size", dice, "Se da por bueno lo que dicen los demás.",
                           weakens=("measures",), count=faltan)
        else:
            yield Problema(
                "no_pixel_size", dice, "Sin eso no se puede medir: el proyecto supondría 1 mm o no "
                "podría cargar la serie. Vuelve a exportar en DICOM.", count=faltan,
                stops=("load" if "PixelSpacing" in cabeceras[0] else "measures",))
    if constan and not np.allclose(constan, constan[0], rtol=1e-4):
        yield Problema(
            "mixed_geometry", "El tamaño del píxel cambia de unos cortes a otros.",
            "El proyecto usaría uno solo para todos y las medidas saldrían falsas. Vuelve a "
            "exportar.", stops=("measures",), count=len(cabeceras))


# ── Lo que dicen las alturas ──────────────────────────────────────────────────────────────

def _paso(alturas: np.ndarray, grosor: float | None) -> float:
    """La distancia normal entre cortes seguidos.

    Es la mediana, como en el `cbct-agent`, salvo que la serie se haya exportado saltando
    cortes. Entonces todos los pasos son iguales de largos y la mediana no ve nada raro; lo
    delata el grosor declarado, si cabe un número entero de veces en el paso.
    """
    mediana = float(np.median(np.diff(alturas)))
    veces = mediana / grosor if grosor and grosor > 0 else 1.0
    return grosor if (grosor and veces > SALTO_HUECO and abs(veces - round(veces)) < 0.1
                      ) else mediana


def _separacion(alturas: np.ndarray, paso: float) -> tuple[np.ndarray, np.ndarray]:
    """Qué intervalos son un hueco y cuáles, sin serlo, no miden lo normal."""
    d = np.diff(alturas)
    corto = d < (1 - IRREGULAR_REL) * paso
    hueco = d > FALTA_REL * paso
    for i in np.flatnonzero(hueco):
        # Un corte movido de sitio deja un paso largo y uno corto al lado: no falta ninguno.
        if any(0 <= j < len(d) and corto[j] and round((d[i] + d[j]) / paso) <= 2
               for j in (i - 1, i + 1)):
            hueco[i] = False
    margen = max(IRREGULAR_REL * paso, IRREGULAR_MM)
    return hueco, ~hueco & (np.abs(d - paso) > margen)


def _cuantos_faltan(alturas: np.ndarray, hueco: np.ndarray, paso: float) -> int:
    return int((np.rint(np.diff(alturas)[hueco] / paso) - 1).sum())


def _faltan(alturas: np.ndarray, hueco: np.ndarray, paso: float) -> Problema:
    d = np.diff(alturas)
    total = _cuantos_faltan(alturas, hueco, paso)
    sitios = tuple((float(alturas[i] - alturas[0]), float(alturas[i + 1] - alturas[0]))
                   for i in np.flatnonzero(hueco))
    a, b = max(sitios, key=lambda s: s[1] - s[0])
    ini, fin = tramo_regular(alturas)
    entero = (f"El tramo más largo sin huecos va de {coma(alturas[ini] - alturas[0])} a "
              f"{coma(alturas[fin - 1] - alturas[0])} mm.")
    if hueco.mean() > 0.9 and np.ptp(d[hueco]) < paso:
        cada = float(np.median(d))
        texto = (f"La serie trae solo uno de cada {round(cada / paso)} cortes: miden "
                 f"{coma(paso, 2)} mm de grosor y están a {coma(cada, 2)} mm unos de otros.")
        donde = "entre corte y corte"
        entero = ""
    elif len(sitios) == 1:
        texto = (f"{'Falta' if total == 1 else 'Faltan'} {_plural(total, 'corte', 'cortes')} "
                 f"entre {coma(a)} y {coma(b)} mm de altura.")
        donde = "ahí"
    else:
        texto = (f"Faltan {total} de {total + len(alturas)} cortes, en {len(sitios)} sitios. El "
                 f"hueco mayor va de {coma(a)} a {coma(b)} mm de altura.")
        donde = "en esos huecos"
    return Problema(
        "missing_slices", texto, f"Lo que haya {donde} no sale en ninguna imagen. {entero}".rstrip()
        + " Pide la exportación completa.", weakens=("registration", "segmentation"), count=total,
        ranges_mm=sitios)


def _repetidos(z: np.ndarray, huellas: Sequence[str], blanco: np.ndarray) -> Iterable[Problema]:
    """Dos cortes a la misma altura, o la misma imagen a dos alturas. `z` va de menor a mayor."""
    por_altura, por_imagen = defaultdict(set), defaultdict(set)
    for altura, huella, vacio in zip(z.tolist(), huellas, blanco, strict=True):
        por_altura[altura].add(huella)
        if not vacio:
            por_imagen[huella].add(altura)
    veces = Counter(z.tolist())
    copias = [h - z[0] for h, n in sorted(veces.items()) if n > 1 and len(por_altura[h]) == 1]
    dobles = [h - z[0] for h, n in sorted(veces.items()) if len(por_altura[h]) > 1]
    movidas = sorted({h - z[0] for alturas in por_imagen.values() if len(alturas) > 1
                      for h in alturas})
    if copias:
        yield Problema(
            "repeated_slices", f"{_plural(len(copias), 'corte está', 'cortes están')} dos veces, "
            f"con la misma imagen ({_lista(copias)}).",
            "No falta nada, pero algo falló al exportar o al copiar.", weakens=("segmentation",),
            count=len(copias), ranges_mm=tuple((h, h) for h in copias))
    if dobles:
        yield Problema(
            "repeated_slices",
            f"Hay dos imágenes distintas para la misma altura ({_lista(dobles)}).",
            "No se sabe cuál es la buena. Vuelve a exportar.",
            weakens=("registration", "segmentation"), count=len(dobles),
            ranges_mm=tuple((h, h) for h in dobles))
    if movidas:
        yield Problema(
            "copied_slices", f"La misma imagen está a alturas distintas ({_lista(movidas)}).",
            "Solo una puede ser la buena: en las otras no se ve lo que hay ahí. Vuelve a "
            "exportar.", weakens=("registration", "segmentation"), count=len(movidas),
            ranges_mm=tuple((h, h) for h in movidas))


def _alturas(z: np.ndarray, paso: float) -> Iterable[Problema]:
    """Cortes que faltan o que no están donde toca. `z` va de menor a mayor, sin repetir."""
    hueco, irregular = _separacion(z, paso)
    if hueco.any():
        yield _faltan(z, hueco, paso)
    if irregular.any():
        d, k = np.diff(z), np.flatnonzero(irregular)
        yield Problema(
            "irregular_spacing", f"Los cortes no están a distancias iguales: lo normal son "
            f"{coma(paso, 2)} mm y en {_plural(len(k), 'sitio', 'sitios')} no se cumple (de "
            f"{coma(float(d[k].min()), 2)} a {coma(float(d[k].max()), 2)} mm).",
            "Lo que haya ahí puede salir estirado o aplastado.",
            weakens=("measures", "segmentation"), count=len(k),
            ranges_mm=((float(z[k[0]] - z[0]), float(z[k[-1] + 1] - z[0])),))


def _numeracion(z: np.ndarray, paso: float, cabeceras: Sequence[Any]) -> Iterable[Problema]:
    """Los cortes que faltan en un extremo, si los delatan los números de las imágenes.

    Solo se mira si los números van con las alturas. Que falte el final se sabe cuando la serie
    dice cuántas imágenes tenía, y no todos los equipos lo escriben.
    """
    pares = [(h, k) for h, ds in zip(z.tolist(), cabeceras, strict=True)
             if (k := _numero(ds, "InstanceNumber")) is not None]
    numeros = [k for _, k in pares]
    primero, ultimo = (min(numeros), max(numeros)) if pares else (0.0, 0.0)
    if ultimo == primero or abs(
            (pares[-1][0] - pares[0][0]) / (ultimo - primero) - paso) > 0.05 * paso:
        return
    # Cuántas tenía la serie, y cuántas de ellas no caben entre el corte más bajo y el más alto.
    alturas = np.unique(z)
    caben = len(alturas) + _cuantos_faltan(alturas, _separacion(alturas, paso)[0], paso)
    total = _numero(cabeceras[0], "ImagesInAcquisition") or 0.0
    fuera = total - caben if total >= caben else np.inf
    # Unos equipos empiezan en 0 y otros en 1. Si no está ni el 0 ni el 1, no se sabe.
    al_final = total - ultimo - (primero != 1)
    abajo, arriba = "por debajo del corte más bajo", "por encima del corte más alto"
    if numeros[0] > numeros[-1]:
        abajo, arriba = arriba, abajo
    for code, faltan, dice, donde in (
        ("numbering_starts_late", min(primero - 1, fuera),
         f"La primera imagen es la número {primero:.0f}", abajo),
        ("numbering_ends_early", min(al_final, fuera), f"La última imagen es la número "
         f"{ultimo:.0f} y la serie dice que son {total:.0f}", arriba),
    ):
        if faltan > 0:
            yield Problema(
                code, f"{dice}: {donde} {'puede que falte' if faltan == 1 else 'puede que falten'} "
                f"{faltan:.0f}.", "También pasa si se recortó a propósito. Compruébalo en el "
                "programa del CBCT y, si faltan, pide la exportación completa.", count=int(faltan),
                dudoso=True)


def _lista(alturas: Sequence[float]) -> str:
    """Unas alturas para leer: las tres primeras y cuántas más hay."""
    mas = [f"{len(alturas) - 3} más"] if len(alturas) > 3 else []
    return f"a {_y([coma(h) for h in alturas[:3]] + mas)} mm"


# ── Lo que dicen los píxeles ──────────────────────────────────────────────────────────────

# Los valores que caben en un píxel de 16 bits, con signo o sin él.
_MENOR, _VALORES = -32768, 32768 + 65536


class _Pixeles:
    """Lo que hace falta de la imagen, acumulado corte a corte para no cargar el volumen."""

    def __init__(self) -> None:
        self.huellas: list[str] = []
        self.blanco: list[bool] = []
        self.cuentas: dict[tuple[float, float], np.ndarray] = {}
        self.bajo: np.ndarray | None = None
        self.alto: np.ndarray | None = None

    def suma(self, ds: Any) -> None:
        a = np.clip(ds.pixel_array, _MENOR, _MENOR + _VALORES - 1)
        cuenta = np.bincount(a.ravel().astype(np.int64) - _MENOR, minlength=_VALORES)
        pendiente = _numero(ds, "RescaleSlope")
        escala = (1.0 if pendiente is None else pendiente, _numero(ds, "RescaleIntercept") or 0.0)
        self.huellas.append(hashlib.sha256(a.tobytes()).hexdigest())
        self.blanco.append(bool(np.count_nonzero(cuenta) < 3) or not escala[0])
        if self.blanco[-1]:
            return
        self.cuentas[escala] = self.cuentas.get(escala, 0) + cuenta
        self.bajo = a if self.bajo is None else np.minimum(self.bajo, a)
        self.alto = a if self.alto is None else np.maximum(self.alto, a)

    def tonos(self) -> tuple[np.ndarray, np.ndarray]:
        """Los grises que usa la imagen, de menor a mayor, y cuántos vóxeles tiene cada uno."""
        valores, cuantos = [], []
        for (pendiente, corte), cuenta in self.cuentas.items():
            k = np.flatnonzero(cuenta)
            valores.append((k + _MENOR) * pendiente + corte)
            cuantos.append(cuenta[k])
        v, donde = np.unique(np.concatenate(valores), return_inverse=True)
        return v, np.bincount(donde, weights=np.concatenate(cuantos)).astype(np.int64)


def _imagen(px: _Pixeles, h: np.ndarray, voxel_mm3: float) -> Iterable[Problema]:
    """Cortes en blanco y grises recortados. `h` son las alturas desde el corte más bajo."""
    blanco = np.asarray(px.blanco)
    v, n = px.tonos() if px.cuentas else (np.zeros(1), np.zeros(1))
    if v[-1] < DEFAULT_HU_THRESHOLD:
        yield Problema("empty_image", "La imagen está vacía: no hay nada tan denso como el hueso.",
                       "Vuelve a exportar la serie.", stops=("load",), count=len(blanco))
        return
    llenos = np.flatnonzero(~blanco)
    orden = np.arange(len(blanco))
    dentro = blanco & (orden > llenos[0]) & (orden < llenos[-1])
    if dentro.any():
        tramos = _tramos(dentro, h)
        yield Problema(
            "blank_slices", f"Hay {_plural(int(dentro.sum()), 'corte', 'cortes')} en blanco dentro "
            f"del volumen, entre {coma(tramos[0][0])} y {coma(tramos[-1][1])} mm de altura.",
            "Ahí no se ve nada, y el proyecto no se da cuenta: lo toma por aire. Vuelve a "
            "exportar.", weakens=("registration", "segmentation"), count=int(dentro.sum()),
            ranges_mm=tramos)
    if bordes := int((blanco & ~dentro).sum()):
        muchos = bordes > BORDE_VACIO_REL * len(blanco)
        yield Problema(
            "blank_ends", f"{_plural(bordes, 'corte del borde está', 'cortes del borde están')} "
            "en blanco.", "El campo de verdad es más corto de lo que parece."
            + " Comprueba en el programa del CBCT que ahí no hay imagen." * muchos, count=bordes,
            ranges_mm=_tramos(blanco & ~dentro, h), dudoso=muchos)
    if len(v) <= TONOS_DE_FOTO:
        yield Problema(
            "few_grey_levels", f"La imagen solo tiene {len(v)} tonos de gris; un CBCT usa miles.",
            "Parece guardada como una foto: se han perdido las diferencias finas de densidad. "
            "Pide el DICOM original.", weakens=("segmentation",), count=len(v))
        return
    if (cm3 := float(n[-1]) * voxel_mm3 / 1000) >= QUEMADO_CM3:
        yield Problema(
            "clipped_high", f"Lo más denso está quemado: {coma(cm3)} cm³ salen en el mismo blanco "
            "máximo.", "Dentro de esa zona no se distingue el esmalte del metal ni se ve detalle. "
            "Suele ser metal, o una exportación que recortó los grises.",
            weakens=("segmentation",), count=int(n[-1]))
    pegado, blando = v - v[0] <= PEGADO, v < DEFAULT_HU_THRESHOLD
    if n[1:][pegado[1:]].sum() >= PEGADO_REL * n[1:][blando[1:]].sum():
        yield Problema(
            "clipped_low", "Los tejidos blandos y el aire salen en el mismo negro.",
            "No se pueden leer la vía aérea ni los tejidos blandos. Exporta sin recortar los "
            "grises.", weakens=("segmentation",))


def _tramos(cuales: np.ndarray, h: np.ndarray) -> tuple[tuple[float, float], ...]:
    """Las alturas de cada grupo de cortes seguidos."""
    i = np.flatnonzero(cuales)
    return tuple((float(h[c[0]]), float(h[c[-1]]))
                 for c in np.split(i, np.flatnonzero(np.diff(i) > 1) + 1))


def _campo(px: _Pixeles, alturas: np.ndarray, origen: tuple[float, float],
           voxel: tuple[float, float, float]) -> Campo:
    """Dónde hay imagen. Un CBCT suele ser un cilindro metido en una matriz cuadrada."""
    assert px.bajo is not None and px.alto is not None
    sx, sy, sz = voxel
    filas, columnas = px.bajo.shape
    centro = np.array([origen[0] + (columnas - 1) / 2 * sx, origen[1] + (filas - 1) / 2 * sy])
    fila, columna = np.nonzero(px.bajo != px.alto)
    radio = np.hypot(origen[0] + columna * sx - centro[0], origen[1] + fila * sy - centro[1]).max()
    medio = np.array([columnas * sx, filas * sy]) / 2
    # Las esquinas de la matriz quedan a 1,41 veces el círculo inscrito. Si la imagen no pasa de
    # ese círculo (hay equipos que se salen un 4 %), es un cilindro; si no, la matriz entera.
    redondo = radio <= 1.1 * medio.min()
    lado = np.full(2, min(radio + max(sx, sy) / 2, medio.min())) if redondo else medio
    return Campo("cylinder" if redondo else "box",
                 (float(centro[0] - lado[0]), float(centro[0] + lado[0])),
                 (float(centro[1] - lado[1]), float(centro[1] + lado[1])),
                 (float(alturas[0] - sz / 2), float(alturas[-1] + sz / 2)))


# ── Todo junto ────────────────────────────────────────────────────────────────────────────

def revisa(carpeta: Path) -> Revision:
    """Revisa una serie, corte a corte. No lanza por lo que traiga dentro: lo cuenta."""
    with warnings.catch_warnings():   # pydicom avisa con el nombre del fichero
        warnings.simplefilter("ignore")
        rotos: list[Path] = []
        r = _revisa(carpeta, rotos)
        # Con uno de estos, la ingesta no carga la serie. Los que añade `_imagenes` (una nota, algo
        # en una carpeta de dentro) ella no los abre: solo impiden escribir el caso.
        impide = "load" if rotos else "case"
        # Sin cortes no hay nada que firmar, y la carpeta equivocada puede ser enorme.
        imagenes = _imagenes(carpeta, rotos) if r.cortes else {}
        dentro = sum(ruta.parent != carpeta for ruta in imagenes)
        orden = {"unusable": 0, "limits": 1, "note": 2}
        problemas = sorted((*_ilegibles(rotos, impide), *_mas_adentro(dentro), *r.problemas),
                           key=lambda p: orden[p.level])
        return replace(r, problemas=tuple(problemas), huella=huella(imagenes.values()),
                       sueltos=tuple(p.relative_to(carpeta).as_posix() for p in rotos))


def _revisa(carpeta: Path, rotos: list[Path]) -> Revision:
    """Lo mismo, sin los ficheros que no se pueden leer: esos los va dejando en `rotos`."""
    import pydicom

    try:
        ficheros, sin_firma = cortes_de(carpeta)
    except OSError:   # la carpeta entera no se deja abrir
        ficheros, sin_firma = [], []
    rotos += sin_firma
    leidos = []
    for ruta in ficheros:
        try:
            ds = pydicom.dcmread(ruta, stop_before_pixels=True)
        except Exception:  # noqa: BLE001 — un fichero ajeno puede fallar de cualquier manera
            ds = None
        # Sin filas no hay imagen: es un informe u otra cosa, o una cabecera cortada.
        if ds is None or "Rows" not in ds:
            rotos.append(ruta)
        else:
            leidos.append((ruta, ds))
    if not leidos:
        rotos.clear()
        return Revision((Problema(
            "no_dicom", "En la carpeta no hay ningún corte de CBCT en DICOM.",
            "Elige la carpeta que contiene los cortes, uno por fichero. Si ya es esta, puede que "
            "no tengas permiso para abrirlos.", stops=("load",)),))

    leidos.sort(key=lambda t: _altura(t[1]))
    cabeceras = [ds for _, ds in leidos]
    datos = sorted(set().union(*(tags_identificables_de(ds) for ds in cabeceras)))
    r = Revision(tuple(_datos(datos)), len(leidos), identificables=tuple(datos))
    if mezcla := _mezcla(cabeceras):
        return replace(r, problemas=(mezcla, *r.problemas))
    r = replace(r, clave=clave(getattr(cabeceras[0], "SeriesInstanceUID", "")),
                problemas=(*_formato(cabeceras), *_colocacion(cabeceras), *r.problemas))
    if r.sirve == "no":
        return r

    # La geometría es de fiar: ahora sí, los píxeles, de abajo arriba y de uno en uno.
    px, vistos = _Pixeles(), []
    for ruta, ds in leidos:
        try:
            px.suma(pydicom.dcmread(ruta))
            vistos.append(ds)
        except Exception:  # noqa: BLE001
            rotos.append(ruta)
    z = np.array([_altura(ds) for ds in vistos])
    alturas = np.unique(z)
    if len(alturas) < 2:
        return r
    paso = _paso(alturas, _numero(vistos[0], "SliceThickness"))
    fila, columna = _vector(cabeceras[0], "PixelSpacing", 2) or (1.0, 1.0)
    voxel, blanco = (columna, fila, paso), np.asarray(px.blanco)
    origen = tuple(float(x) for x in vistos[0].ImagePositionPatient[:2])
    return replace(
        r, matriz=(int(vistos[0].Columns), int(vistos[0].Rows)), voxel_mm=voxel, alturas=z,
        campo=_campo(px, z[~blanco], origen, voxel) if px.cuentas else None,  # type: ignore[arg-type]
        problemas=(*_alturas(alturas, paso), *_numeracion(z, paso, vistos),
                   *_repetidos(z, px.huellas, blanco),
                   *_imagen(px, z - z[0], float(np.prod(voxel))), *r.problemas))


def _colocacion(cabeceras: Sequence[Any]) -> Iterable[Problema]:
    """Si cada corte dice dónde está y todos están uno encima de otro."""
    if faltan := sum("ImagePositionPatient" not in ds for ds in cabeceras):
        yield Problema(
            "no_position", f"{_plural(faltan, 'corte no dice', 'cortes no dicen')} su altura.",
            "El proyecto los colocaría por su número, a 1 mm unos de otros, y todo saldría "
            "deformado. Vuelve a exportar en DICOM.", stops=("measures",), count=faltan)
    posiciones = [_vector(ds, "ImagePositionPatient", 3) for ds in cabeceras]
    if None in posiciones:
        return
    p = np.asarray(posiciones)
    if len(p) == 1 and int(_numero(cabeceras[0], "NumberOfFrames") or 1) == 1:
        yield Problema("single_slice", "Solo hay un corte.", "Hace falta la serie entera.",
                       stops=("measures",))
    elif len(p) > 1 and np.ptp(p[:, 2]) == 0:
        yield Problema(
            "same_height", f"Los {len(p)} cortes dicen estar a la misma altura.",
            "Así no forman un volumen y no se puede medir nada. Vuelve a exportar en DICOM.",
            stops=("measures",), count=len(p))
    if not np.allclose(p[:, :2], p[0, :2], atol=1e-5):
        yield Problema(
            "shifted_slices", "Los cortes están desplazados de lado unos respecto a otros, hasta "
            f"{coma(float(np.ptp(p[:, :2], axis=0).max()), 2)} mm.",
            "Apilados, el volumen saldría inclinado. Vuelve a exportar en axial recto.",
            stops=("load",), count=len(p))


def _ilegibles(rotos: Sequence[Path], impide: str) -> list[Problema]:
    if not rotos:
        return []
    uno = len(rotos) == 1
    return [Problema(
        "unreadable_files", _plural(len(rotos), "fichero no se puede leer como corte.",
                                    "ficheros no se pueden leer como cortes."),
        "Si era un corte, falta esa imagen: copia la carpeta otra vez. Si es otra cosa, sácalo de "
        "ella." if uno else "Si eran cortes, faltan esas imágenes: copia la carpeta otra vez. Si "
        "son otra cosa, sácalos de ella.", stops=(impide,), count=len(rotos))]


def _mas_adentro(n: int) -> list[Problema]:
    """Cortes en carpetas de dentro, que ni el control ni la ingesta miran."""
    return [Problema(
        "slices_in_subfolder", f"En las carpetas de dentro hay {_plural(n, 'corte', 'cortes')} "
        f"más, y no se {'ha' if n == 1 else 'han'} mirado.",
        "El proyecto no carga lo que hay en ellas. Lo que sea de esta serie, ponlo con los demás "
        "cortes y repite. Lo que no, sácalo de ahí.", count=n, dudoso=True)] if n else []


def _datos(identificables: Sequence[str]) -> list[Problema]:
    return [Problema(
        "patient_data", "Los ficheros llevan escritos datos del paciente o de la clínica.",
        "Para trabajar con ella no pasa nada. Si va a salir de la clínica, anonimízala antes.",
        stops=("case_volume",), count=len(identificables))] if identificables else []
