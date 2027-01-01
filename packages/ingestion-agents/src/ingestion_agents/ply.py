"""Leer la malla de un PLY, de texto o binario.

Un PLY dice en su cabecera qué trae: cuántos vértices y caras, y de qué tipo es cada número. El
fichero es de un tercero, así que nada de eso se cree sin mirar que quepa en los bytes que hay:
una cabecera puede pedir cuatro mil millones de vértices en doscientos bytes. Lo que no cuadra es
un `ValueError` que dice qué es, sin repetir nada de lo que lleve escrito el fichero.
"""

from __future__ import annotations

import re
import struct
import warnings
from dataclasses import dataclass, field

import numpy as np

# Cada tipo, con sus dos nombres, como lo llaman `struct` y NumPy.
_TIPOS = {
    "char": "b", "uchar": "B", "short": "h", "ushort": "H", "int": "i", "uint": "I",
    "float": "f", "double": "d",
    "int8": "b", "uint8": "B", "int16": "h", "uint16": "H", "int32": "i", "uint32": "I",
    "float32": "f", "float64": "d",
}
_ORDENES = {"binary_little_endian": "<", "binary_big_endian": ">", "ascii": "ascii"}
_CABECERA_MAXIMA = 1 << 16
_CARAS = ("vertex_indices", "vertex_index")
_COLORES = (("red", "green", "blue"), ("diffuse_red", "diffuse_green", "diffuse_blue"))


@dataclass(frozen=True)
class _Propiedad:
    nombre: str
    tipo: str
    cuenta: str | None = None  # el tipo de su recuento, si es una lista


@dataclass(frozen=True)
class _Elemento:
    nombre: str
    cuantos: int
    propiedades: list[_Propiedad] = field(default_factory=list)


def _cabecera(data: bytes) -> tuple[str, list[_Elemento], int]:
    """`(orden de los bytes, elementos, dónde empiezan los datos)`."""
    primera = re.match(rb"ply[ \t]*(\r\n|\n|\r)", data)
    if primera is None:
        raise ValueError("no es un PLY: no empieza por «ply»")
    salto = primera[1]
    fin = re.compile(salto + rb"end_header[ \t]*" + salto).search(data, 0, _CABECERA_MAXIMA)
    if fin is None:
        raise ValueError("la cabecera del PLY no acaba: falta «end_header»")
    orden, elementos = "", []
    lineas = data[primera.end():fin.start()].decode("latin-1").split(salto.decode())
    for n, linea in enumerate(lineas, start=2):
        match linea.split():
            case [] | ["comment" | "obj_info", *_]:
                pass
            case ["format", formato, "1.0"] if formato in _ORDENES and not orden:
                orden = _ORDENES[formato]
            case ["element", nombre, cuantos] if re.fullmatch("[0-9]{1,18}", cuantos):
                elementos.append(_Elemento(nombre, int(cuantos)))
            case ["property", tipo, nombre] if elementos and tipo in _TIPOS:
                elementos[-1].propiedades.append(_Propiedad(nombre, _TIPOS[tipo]))
            case ["property", "list", cuenta, tipo, nombre] if (
                    elementos and tipo in _TIPOS and _TIPOS.get(cuenta, "f") not in "fd"):
                elementos[-1].propiedades.append(
                    _Propiedad(nombre, _TIPOS[tipo], _TIPOS[cuenta]))
            case _:
                raise ValueError(f"no se entiende la línea {n} de la cabecera del PLY")
    if not orden:
        raise ValueError("la cabecera del PLY no dice si es de texto o binario")
    return orden, elementos, fin.end()


def _numeros(texto: bytes) -> bytes:
    """Los de un PLY de texto, en binario: cada uno, un `double`. Así se leen igual los dos."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # NumPy solo avisa si hay algo que no es un número
        try:
            return np.fromstring(texto, dtype=np.float64, sep=" ").tobytes()
        except (DeprecationWarning, ValueError):
            raise ValueError("en los datos del PLY hay algo que no es un número") from None


def _fila(data: bytes, sitio: int, e: _Elemento, orden: str) -> tuple[list[tuple], int]:
    """Los valores de cada propiedad en la fila que empieza en `sitio`, y dónde acaba."""
    valores: list[tuple] = []
    for p in e.propiedades:
        n = 1
        if p.cuenta:
            cuantos, = struct.unpack_from(orden + p.cuenta, data, sitio)
            sitio += struct.calcsize(orden + p.cuenta)
            if not 0 <= cuantos <= len(data) or cuantos != int(cuantos):
                raise ValueError("una lista del PLY dice que tiene un número imposible de valores")
            n = int(cuantos)
        formato = f"{orden}{n}{p.tipo}"
        valores.append(struct.unpack_from(formato, data, sitio))
        sitio += struct.calcsize(formato)
    return valores, sitio


def _lee(data: bytes, sitio: int, e: _Elemento, orden: str) -> tuple[dict[str, np.ndarray],
                                                                    dict[str, np.ndarray], int]:
    """`(valores de cada propiedad, cuántos tiene cada lista, dónde acaba el elemento)`. Los
    valores de una lista van seguidos, los de una fila detrás de los de la anterior."""
    cortado = ValueError(f"el PLY dice que trae {e.cuantos} «{_papel(e)}» y no caben en el "
                         "fichero: está cortado, o la cuenta es imposible")
    quedan = len(data) - sitio
    minimo = sum(struct.calcsize(orden + (p.cuenta or p.tipo)) for p in e.propiedades)
    if e.cuantos * minimo > quedan:
        raise cortado
    if e.cuantos == 0 or not e.propiedades:
        return {}, {}, sitio
    try:
        primera, _ = _fila(data, sitio, e, orden)
        # Casi siempre todas las filas miden lo mismo, y entonces se leen de una vez.
        campos: list[tuple] = []
        for k, (p, valores) in enumerate(zip(e.propiedades, primera, strict=True)):
            if p.cuenta:
                campos.append((f"n{k}", orden + p.cuenta))
            campos.append((f"v{k}", orden + p.tipo, (len(valores),)))
        fila = np.dtype(campos)
        if e.cuantos * fila.itemsize <= quedan:
            filas = np.frombuffer(data, fila, e.cuantos, sitio)
            if all((filas[f"n{k}"] == len(primera[k])).all()
                   for k, p in enumerate(e.propiedades) if p.cuenta):
                return ({p.nombre: filas[f"v{k}"].ravel() for k, p in enumerate(e.propiedades)},
                        {p.nombre: filas[f"n{k}"] for k, p in enumerate(e.propiedades)
                         if p.cuenta}, sitio + e.cuantos * fila.itemsize)
        juntos: list[list] = [[] for _ in e.propiedades]
        largos: list[list[int]] = [[] for _ in e.propiedades]
        for _ in range(e.cuantos):
            suyos, sitio = _fila(data, sitio, e, orden)
            for k, valores in enumerate(suyos):
                juntos[k].extend(valores)
                largos[k].append(len(valores))
    except struct.error:
        raise cortado from None
    return ({p.nombre: np.array(juntos[k]) for k, p in enumerate(e.propiedades)},
            {p.nombre: np.array(largos[k]) for k, p in enumerate(e.propiedades) if p.cuenta}, sitio)


def _papel(e: _Elemento) -> str:
    """Cómo se llama un elemento en un mensaje. El nombre que le puso el fichero no se repite."""
    return {"vertex": "vértices", "face": "caras"}.get(e.nombre, "elementos")


def _triangulos(indices: np.ndarray, cuantos: np.ndarray) -> np.ndarray:
    """Las caras en abanico desde su primer vértice. Las de tres se quedan como están."""
    if indices.dtype.kind == "f" and not ((np.abs(indices) < 2**53)
                                          & (indices == np.floor(indices))).all():
        raise ValueError("una cara del PLY nombra un vértice con un número que no es entero")
    indices, cuantos = indices.astype(np.int64), cuantos.astype(np.int64)
    if cuantos.min() < 3:
        raise ValueError("el PLY trae una cara con menos de 3 vértices")
    de_cada = cuantos - 2
    empieza = np.repeat(np.cumsum(cuantos) - cuantos, de_cada)
    k = np.arange(de_cada.sum()) - np.repeat(np.cumsum(de_cada) - de_cada, de_cada)
    return np.stack([indices[empieza], indices[empieza + k + 1], indices[empieza + k + 2]], axis=1)


def lee_malla(data: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """`(posiciones en float64, triángulos, color de 0 a 1 por vértice o None)`, tal como vienen."""
    orden, elementos, sitio = _cabecera(data)
    if len({e.nombre for e in elementos}) < len(elementos):
        raise ValueError("la cabecera del PLY declara dos veces el mismo elemento")
    tipos = {p.nombre: p.tipo for e in elementos if e.nombre == "vertex" for p in e.propiedades}
    if orden == "ascii":
        data, sitio, orden = _numeros(data[sitio:]), 0, "="
        elementos = [_Elemento(e.nombre, e.cuantos, [
            _Propiedad(p.nombre, "d", p.cuenta and "d") for p in e.propiedades])
            for e in elementos]
    valores: dict[str, dict[str, np.ndarray]] = {}
    largos: dict[str, dict[str, np.ndarray]] = {}
    for e in elementos:
        valores[e.nombre], largos[e.nombre], sitio = _lee(data, sitio, e, orden)
    if data[sitio:].strip(b" \t\r\n\0"):
        raise ValueError("al PLY le sobran datos: trae más de lo que dice su cabecera")

    vertice = {k: v for k, v in valores.get("vertex", {}).items() if k not in largos["vertex"]}
    if not {"x", "y", "z"} <= vertice.keys():
        raise ValueError("el PLY no trae vértices con x, y, z")
    P = np.column_stack([vertice[c] for c in "xyz"]).astype(np.float64)
    if malos := int((~np.isfinite(P).all(axis=1)).sum()):
        raise ValueError(f"el PLY trae {malos} vértice(s) con coordenadas no finitas (NaN/inf)")

    lista = next((c for c in _CARAS if c in largos.get("face", {})), None)
    if lista is None:
        raise ValueError("el PLY no trae caras: es una nube de puntos, no la malla de un escaneo")
    F = _triangulos(valores["face"][lista], largos["face"][lista])
    if fuera := int(((F < 0) | (F >= len(P))).any(axis=1).sum()):
        raise ValueError(f"{fuera} triángulo(s) del PLY usan vértices que no existen")

    color = None
    if trio := next((t for t in _COLORES if set(t) <= vertice.keys()), None):
        color = np.column_stack([vertice[c] for c in trio]).astype(np.float64)
        if not np.isfinite(color).all():
            raise ValueError("el PLY trae colores que no son números")
        # Con decimales va de 0 a 1, aunque hay quien escribe de 0 a 255.
        con_decimales = tipos[trio[0]] in "fd" and color.max() <= 1
        color /= 1.0 if con_decimales else 65535.0 if tipos[trio[0]] == "H" else 255.0
    return P, F, color
