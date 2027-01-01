"""Numerar un escaneo sabiendo qué piezas le faltan al paciente.

**Por qué existe.** El modelo FDI cuenta posiciones: donde falta un diente corre el número de
los de detrás, o inventa el que falta. Medido con etiqueta de experto en las 240 arcadas de
`reserva-4` y `reserva-5`, C3 acierta entero el 96 % de los cuadrantes completos y el 46 % de
los que tienen un hueco (`docs/research/numeracion-con-huecos.md`). El acierto por pieza, 96 %,
no lo dejaba ver. Y es el error que más importa: un hallazgo del informe acaba colgado del
diente de al lado sin que nada avise.

El dentista ya sabe qué piezas faltan. Esa lista (`core_schemas.Denticion`) sirve para dos
cosas, y ⚠️ **hacen falta las dos**:

- **Numerar.** `colocacion.coloca` pone los dientes de la lista en orden y con su anchura. Lo
  primero que se probó fue `anula_codigos`, que solo prohíbe al modelo los números que faltan:
  arregla el corrimiento a medias y se queda como referencia en `benchmark_huecos.py`.
- **Avisar.** `compara` dice dónde lo que el modelo ve por su cuenta no cuadra con la lista.
  ⚠️ Mira la salida SIN la lista: con ella puesta no se puede contradecir, y si la que está mal
  es la lista no se enteraría nadie.

La lista es la fuente clínica y es la que se sigue, salvo donde el escaneo la contradice: si
siguiéndola sobra un diente entero, el cuadrante se deja como lo ve el modelo. En los dos casos
lo mira una persona: el aviso va a revisión y no a un registro que nadie lee.

Todo es numpy: la inferencia la hace quien llama, con torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from core_schemas import Denticion, EstadoPieza

from analysis_agents.identidad import AREA_MINIMA_TERCER_MOLAR_MM2

# Cuadrantes de cada arcada, permanentes y de leche, en el orden en que se recorre el arco.
CUADRANTES = {"upper": (1, 2), "lower": (4, 3)}


@dataclass(frozen=True)
class Tallas:
    """Cuánto miden los dientes, para saber si lo que pinta un modelo es un diente entero.

    Va con el modelo: las de C3 salen de los datos con los que se hizo, y las del modelo abierto,
    de los suyos, para que no dependa de un conjunto que no se puede usar libremente.
    """

    fuente: str
    #: La corona de cada pieza, de la 1 a la 7, en mm²: mediana de experto, los dos lados juntos.
    corona_mm2: dict[str, tuple[float, ...]]
    #: Un tercer molar más pequeño no es un diente: percentil 5 del que marca un experto.
    tercer_molar_mm2: float


@dataclass(frozen=True)
class Limites:
    """Cuándo no hay que fiarse de lo que ve un modelo. Van con él, como sus `Tallas`: dependen de
    cómo se entrenó. C3 no los trae, y con él nada de esto se mira."""

    #: Lo que pinta con más probabilidad de encía que esta, de media, no es un diente.
    encia: float
    #: Con menos que esta de ser el número que le pone, el modelo duda de cuál es.
    numero: float
    #: Cuántas veces lo normal en esa boca puede medir un diente. Si mide más, serán dos.
    tamano: float


@dataclass(frozen=True)
class Seguridad:
    """Lo que un modelo cree de cada vértice: `prob[i, j]`, que sea `codigos[j]`. El 0 es encía."""

    prob: np.ndarray
    codigos: tuple[int, ...]
    limites: Limites

    def de(self, codigo: int) -> np.ndarray:
        return np.asarray(self.prob[:, self.codigos.index(codigo)], dtype=np.float64)


# Las 480 arcadas de ENTRENAMIENTO de Teeth3DS+ (`benchmark_identidad.py areas`). De entrenamiento
# a propósito: así el umbral no sale de lo que luego se mide.
TALLAS_TEETH3DS = Tallas("Teeth3DS+", {
    "upper": (150.0, 95.0, 104.0, 118.0, 116.0, 197.0, 147.0),
    "lower": (78.0, 83.0, 98.0, 100.0, 106.0, 183.0, 134.0),
}, AREA_MINIMA_TERCER_MOLAR_MM2)
# A partir de qué fracción de ese tamaño un código cuenta como un diente puesto ahí. Medio
# diente: por debajo son trozos del vecino o de encía, que la prohibición ya quita sola. Con
# 0,1 el aviso saltaba además en 20 de 54 cuadrantes bien numerados. Fijado sobre reservas
# gastadas, antes de medir en Poseidon3D.
MEDIO_DIENTE = 0.5

AUSENTE_ENCONTRADA = "absent_but_found"
PRESENTE_NO_ENCONTRADA = "present_but_not_found"
NUMERO_DUDOSO = "uncertain_number"
COMO_DOS = "as_large_as_two"

# Los valores del contrato están en castellano y este registro viaja dentro del `.uos`, donde
# un lector bifurca sobre ellos: van en inglés, como el resto del formato (D-5).
_ESTADO_EN = {
    EstadoPieza.PRESENTE: "present",
    EstadoPieza.AUSENTE: "absent",
    EstadoPieza.IMPLANTE: "implant",
    EstadoPieza.NO_EXAMINADA: "not_examined",
}


@dataclass(frozen=True)
class Conflicto:
    """Una pieza en la que la lista y el modelo no dicen lo mismo."""

    fdi: int
    tipo: str
    area_mm2: float
    fraccion: float

    def como_dict(self) -> dict[str, Any]:
        return {"fdi": self.fdi, "kind": self.tipo, "area_mm2": round(self.area_mm2, 1),
                "fraction_of_normal": round(self.fraccion, 2)}


def codigos_de_arcada(arcada: str) -> list[int]:
    """Los 16 códigos permanentes de una arcada, de la 8 a la 1 y de la 1 a la 8."""
    derecha, izquierda = CUADRANTES[arcada]
    return [10 * derecha + p for p in range(8, 0, -1)] + [
        10 * izquierda + p for p in range(1, 9)]


def area_normal(codigo: int, tallas: Tallas = TALLAS_TEETH3DS) -> float:
    """El tamaño normal de la corona de una pieza permanente, de la 1 a la 7."""
    cuadrante, pieza = divmod(int(codigo), 10)
    arcada = "upper" if cuadrante in CUADRANTES["upper"] else "lower"
    return tallas.corona_mm2[arcada][pieza - 1]


def area_minima(codigo: int, tallas: Tallas = TALLAS_TEETH3DS) -> float:
    """A partir de qué área un código cuenta como un diente puesto ahí."""
    return (tallas.tercer_molar_mm2 if int(codigo) % 10 == 8
            else MEDIO_DIENTE * area_normal(codigo, tallas))


def de_leche_en(denticion: Denticion, codigo: int) -> int | None:
    """El diente de leche que la lista da por presente en el sitio de `codigo`, o `None`.

    El modelo no conoce dientes de leche: a un 55 le pone 15, que es el que le sucede.
    """
    cuadrante, pieza = divmod(int(codigo), 10)
    if pieza > 5:
        return None
    leche = 10 * (cuadrante + 4) + pieza
    return leche if denticion.estado(leche) is EstadoPieza.PRESENTE else None


def codigos_prohibidos(denticion: Denticion, arcada: str) -> list[int]:
    """Los números que el modelo no puede poner: piezas ausentes sin diente de leche en su sitio.

    Un implante no se prohíbe, porque puede llevar corona. Lo no examinado, tampoco.
    """
    return [c for c in codigos_de_arcada(arcada)
            if denticion.estado(c) is EstadoPieza.AUSENTE and de_leche_en(denticion, c) is None]


def anula_codigos(logp: np.ndarray, codigos: list[int], prohibidos: list[int]) -> np.ndarray:
    """`logp` sin las clases `prohibidos`, renormalizada a log-probabilidad.

    Cada vértice que iba a uno de esos números pasa a su siguiente opción, sea otra pieza o
    encía. Sin nada que prohibir devuelve `logp` tal cual, no una copia renormalizada: numerar
    con una lista que no quita nada tiene que dar exactamente lo mismo que numerar sin ella.
    """
    if not prohibidos:
        return logp
    m = np.array(logp, copy=True)
    m[:, np.isin(np.asarray(codigos), prohibidos)] = -1e9
    return np.asarray(m - np.logaddexp.reduce(m, axis=1, keepdims=True), dtype=logp.dtype)


def compara(areas: dict[int, float], denticion: Denticion, arcada: str,
            tallas: Tallas = TALLAS_TEETH3DS) -> list[Conflicto]:
    """Dónde la lista y el modelo no cuadran. `areas` es de la salida SIN prohibir nada.

    - Una pieza ausente con al menos medio diente puesto encima.
    - Una pieza presente (o de leche) de la que el modelo no pone ni medio diente.

    ⚠️ Los terceros molares no se comparan. El modelo pone a menudo un 8 sobre la encía de
    detrás del último molar, y avisar de cada uno enseñaría a no leer los avisos. Si la lista
    los da por ausentes se prohíben igual.
    """
    fuera = []
    for c in codigos_de_arcada(arcada):
        if c % 10 == 8:
            continue
        area = float(areas.get(c, 0.0))
        fraccion = area / area_normal(c, tallas)
        estado, leche = denticion.estado(c), de_leche_en(denticion, c)
        if estado is EstadoPieza.AUSENTE and leche is None:
            if fraccion >= MEDIO_DIENTE:
                fuera.append(Conflicto(c, AUSENTE_ENCONTRADA, area, fraccion))
        elif (estado is EstadoPieza.PRESENTE or leche is not None) and fraccion < MEDIO_DIENTE:
            fuera.append(Conflicto(leche if estado is not EstadoPieza.PRESENTE and leche else c,
                                   PRESENTE_NO_ENCONTRADA, area, fraccion))
    return fuera


@dataclass(frozen=True)
class Duda:
    """Un diente del que el modelo no está seguro, diga lo que diga la lista."""

    fdi: int
    tipo: str
    valor: float

    def como_dict(self) -> dict[str, Any]:
        return {"fdi": self.fdi, "kind": self.tipo, "value": round(self.valor, 2)}


def dudas(etiquetas: np.ndarray, area: np.ndarray, seguridad: Seguridad,
          tallas: Tallas = TALLAS_TEETH3DS) -> list[Duda]:
    """Los dientes de los que el modelo no está seguro, en lo que pone sin la lista.

    Es lo único que avisa cuando los números están mal y aun así cuadran con la lista, o cuando no
    hay lista. `etiquetas` son las del modelo, ya limpias, y `area` la de cada vértice.

    - Duda de qué número lleva: de media, le da menos probabilidad que `limites.numero`.
    - Mide como dos dientes: más de `limites.tamano` veces lo suyo, a la talla de esa boca.
    """
    areas = {int(c): float(area[etiquetas == c].sum()) for c in np.unique(etiquetas) if c > 0}
    enteros = {c: a for c, a in areas.items() if a >= area_minima(c, tallas)}
    razones = {c: a / area_normal(c, tallas) for c, a in enteros.items() if c % 10 < 8}
    talla = float(np.median(list(razones.values()))) if razones else 1.0
    fuera = []
    for c in sorted(enteros):
        v = etiquetas == c
        seguro = float(np.average(seguridad.de(c)[v], weights=area[v]))
        if seguro < seguridad.limites.numero:
            fuera.append(Duda(c, NUMERO_DUDOSO, seguro))
        if razones.get(c, 0.0) > seguridad.limites.tamano * talla:
            fuera.append(Duda(c, COMO_DOS, razones[c] / talla))
    return fuera


def avisos_de_duda(bloque: list[dict[str, Any]], salvo: set[int] | None = None) -> dict[int, str]:
    """`cuadrante → lo que hay que mirar en él`. `salvo`: los que ya lleva otro aviso."""
    fuera = {}
    for q in sorted({int(x["fdi"]) // 10 for x in bloque} - (salvo or set())):
        suyos = [x for x in bloque if int(x["fdi"]) // 10 == q]
        dudosos = [int(x["fdi"]) for x in suyos if x["kind"] == NUMERO_DUDOSO]
        dobles = [int(x["fdi"]) for x in suyos if x["kind"] == COMO_DOS]
        partes = []
        if dudosos:
            partes.append("el modelo duda de qué número "
                          f"{'lleva' if len(dudosos) == 1 else 'llevan'} {_lista(dudosos)}")
        if dobles:
            partes.append(f"{_lista(dobles)} {'mide' if len(dobles) == 1 else 'miden'} como dos "
                          "dientes")
        fuera[q] = (f"numeración del escáner, cuadrante {q}: {'; '.join(partes)}. Comprobar qué "
                    f"diente lleva cada número del {q}1 al {q}8")
    return fuera


def registro(denticion: Denticion, arcada: str, areas: dict[int, float],
             conflictos: list[Conflicto], *, aplicada: bool,
             colocacion: dict[str, Any] | None = None) -> dict[str, Any]:
    """Con qué lista se numeró y dónde no cuadró: viaja junto a las etiquetas, en capa 3.

    `aplicada` dice si las etiquetas siguen la lista o si solo se comparó con ella. `colocacion`
    es lo que hizo `colocacion.coloca`: qué cuadrantes recolocó, qué número llevaba antes cada
    diente que ha cambiado y dónde no siguió la lista.
    """
    propios = [c for c in codigos_de_arcada(arcada)]
    leche = {de_leche_en(denticion, c): c for c in propios if de_leche_en(denticion, c)}
    return {
        "source": denticion.origen,
        "source_refs": list(denticion.fuentes),
        "reviewed": denticion.revisada,
        "applied": aplicada,
        "states": {str(c): _ESTADO_EN[denticion.estado(c)] for c in propios
                   if str(c) in denticion.piezas},
        # Qué código permanente lleva en las etiquetas cada diente de leche de la lista.
        "primary_teeth": {str(k): v for k, v in leche.items()},
        "absent_codes": codigos_prohibidos(denticion, arcada),
        "whole_tooth_fraction": MEDIO_DIENTE,
        # Lo que el modelo pone sin la lista. Es la mitad que permite auditar el aviso.
        "model_areas_mm2": {str(c): round(float(a), 1) for c, a in sorted(areas.items())},
        "conflicts": [x.como_dict() for x in conflictos],
        "placement": colocacion,
    }


def _lista(codigos: list[int]) -> str:
    textos = [str(c) for c in codigos]
    return textos[0] if len(textos) == 1 else ", ".join(textos[:-1]) + " y " + textos[-1]


def _de(q: int, codigos: list[int]) -> list[int]:
    """Los de ese cuadrante. Un diente de leche cuenta en el del que le sucede: 55 en el 1."""
    return [c for c in codigos if (c // 10 - 1) % 4 + 1 == q]


def avisos(bloque: dict[str, Any]) -> dict[int, str]:
    """`cuadrante → lo que una persona tiene que mirar en él`, a partir del `registro`."""
    puesta = bloque.get("placement") or {}
    casos = [(int(x["fdi"]), x["kind"]) for x in bloque.get("conflicts", [])]
    sin_sitio = [int(c) for c in puesta.get("not_found", [])]
    fuera = {}
    for q in (1, 2, 3, 4):
        sobran = _de(q, [c for c, tipo in casos if tipo == AUSENTE_ENCONTRADA])
        faltan = _de(q, [c for c, tipo in casos if tipo == PRESENTE_NO_ENCONTRADA])
        contradicha, a_medias = (q in puesta.get(k, []) for k in ("contradicted", "not_countable"))
        if not (sobran or faltan or contradicha or a_medias or _de(q, sin_sitio)):
            continue
        partes = []
        if sobran:
            partes.append(f"da por ausente {_lista(sobran)} y el modelo pone ahí un diente")
        if faltan:
            partes.append(f"da por presente {_lista(faltan)} y el modelo no lo encuentra")
        if contradicha:
            hecho = "Siguiéndola sobra un diente entero, así que se ha dejado lo que ve el modelo"
        elif a_medias:
            hecho = ("No dice qué pasa con todas las piezas de la 1 a la 7, o hay dientes de "
                     "leche, así que se ha dejado lo que ve el modelo")
        elif not bloque.get("applied"):
            hecho = "O la lista está mal o los números están corridos"
        elif _de(q, sin_sitio):
            hecho = f"Se ha seguido la lista, sin encontrar sitio para {_lista(_de(q, sin_sitio))}"
        else:
            hecho = "Se ha seguido la lista"
        fuera[q] = (f"numeración del escáner, cuadrante {q}: la lista de piezas "
                    f"{'; '.join(partes) or 'no cuadra con lo que ve el modelo'}. {hecho}: "
                    f"comprobar qué diente lleva cada número del {q}1 al {q}8")
    return fuera


def motivos(bloque: dict[str, Any]) -> list[str]:
    """Lo que va a revisión: un aviso por cuadrante y lo que hay que saber de la lista.

    Sale del registro y no de los objetos: `caso_completo.py` lee el fichero que dejó
    `segmentar_fdi.py` en otra ejecución y otro entorno.
    """
    fuera = list(avisos(bloque).values())
    if bloque.get("primary_teeth"):
        fuera.append("numeración del escáner: dientes de leche con el código del que les sucede "
                     "(el modelo no los conoce): " + ", ".join(
                         f"{k} lleva {v}" for k, v in sorted(bloque["primary_teeth"].items())))
    if not bloque.get("reviewed", False):
        fuera.append("numeración del escáner: la lista de piezas con la que se numeró no la ha "
                     "revisado nadie")
    return fuera
