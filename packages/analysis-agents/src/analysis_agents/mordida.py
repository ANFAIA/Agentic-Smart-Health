"""Resalte y solapamiento, en milímetros, sobre las dos arcadas escaneadas en mordida.

- **Resalte** (overjet): cuánto sobresale hacia delante el borde del incisivo central superior
  respecto a la cara vestibular del inferior que tiene detrás, en paralelo al plano oclusal.
- **Solapamiento** (overbite): cuánto tapa en vertical el superior al inferior.

Los dos son negativos cuando la relación se invierte: mordida cruzada anterior y mordida
abierta.

**Se miden los dos, pero solo se da el resalte** (`ACTIVAS`). El solapamiento no coincidió con dos
clínicos tanto como ellos entre sí, que era el criterio. Ya tiene otros límites, pero falta
comprobarlos en casos que no se hayan usado para elegirlos.

**Cómo.** Todo sale de los dientes ya numerados, no de los ejes del fichero, que cada escáner
escribe a su manera:

1. El plano oclusal es el que mejor pasa por las puntas de los dientes de las dos arcadas a la
   vez. Con una sola, un incisivo salido lo inclina.
2. La derecha sale de las parejas 16-26, 46-36, etc. Si el frente que resulta no es donde están
   los incisivos, o cada arcada pone la derecha en un lado, la numeración tiene los lados
   cambiados y no se mide.
3. El 11 y el 21 se cortan en rodajas de medio milímetro y en cada una se mide contra lo que
   haya enfrente en la arcada inferior, se llame como se llame. El valor de cada incisivo es la
   mediana de sus rodajas, y el del caso, la media de los dos.

Tampoco se mide si las arcadas no se tocan o si se meten una en otra: no están en mordida.

**El error que se declara** es lo más lejos que queda ese valor de lo que saldría mirando un solo
incisivo o tomando el plano de una sola arcada. Si solo se pudo medir un incisivo no se conoce, y se
dice. Es precisión, no exactitud: no hay milímetros de un clínico con los que comparar. Ver
`docs/research/mordida.md`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from core_schemas import Derivation, MeasurementError, Medida, Modality, Provenance
from scipy.spatial import cKDTree

from analysis_agents.base import DEFAULT_HITL_THRESHOLD

NIVELES = ("reducido", "normal", "aumentado")
# Lo que mide este programa donde dos clínicos escriben «normal», redondeado a medio milímetro, y de
# cuántos casos sale: ningún clínico midió nada.
NORMAL_MM = {"resalte": (1.0, 3.5), "solapamiento": (1.0, 3.5)}
CASOS_DE_NORMAL = {"resalte": 80, "solapamiento": 456}

SUPERIORES = (11, 21)
# Menos vértices que esto no es un diente: son restos de etiqueta.
MIN_VERTICES = 200
# Con menos dientes por arcada el plano oclusal no está determinado.
MIN_DIENTES = 6
# Del incisivo superior, solo los milímetros que muerden: más arriba el modelo a veces pinta
# encía con su número, por encima o hacia un lado.
CORONA_MM = 3.0
RODAJA_MM = 0.5
# Se mide sobre la superficie y no sobre los vértices: donde los triángulos son grandes, en una
# rodaja puede no caer ningún vértice de la cara de delante.
PASO_MM = 0.2
# Solo el centro del diente: en los cantos el borde sube y manda la etiqueta del vecino.
ANCHO_UTIL = 0.7
MIN_RODAJAS = 5
# El borde incisal es el medio milímetro final; su punto más vestibular es el que se mide.
BORDE_MM = 0.5
# Si ninguna corona de una arcada llega a esta distancia de la otra, no están en mordida.
HUECO_MAXIMO_MM = 1.5
# Y si las muelas de una se meten más que esto en las de la otra, tampoco. En las 78 bocas de diseño
# se meten 0,6 mm como mucho; con la de abajo subida 3 mm a propósito, 1,7 como poco.
ATRAVIESAN_MAXIMO_MM = 1.5
CUADRO_MM = 0.25
# Si el 11 y el 21 difieren en más que esto, la media no describe a ninguno. Pasa en 6 de las 78.
DISTINTOS_MM = 1.5
# Las que cumplieron el criterio fijado antes de medir (docs/research/mordida.md, §6). El
# solapamiento no: se calcula, porque el banco lo necesita, pero no se da.
ACTIVAS = ("resalte",)
# Cómo se calculó el error, o por qué no se conoce. Viaja con la medida.
COMO_EL_ERROR = ("The furthest the value is from what a single incisor, or the plane of a single "
                 "arch, gives")
SIN_ERROR = "Only one incisor could be measured, and there is nothing to compare it with"


class NoMedible(ValueError):
    """La mordida no se puede medir en este caso. El mensaje dice por qué."""


@dataclass(frozen=True)
class Arcada:
    """Una arcada escaneada: vértices en mm, caras y el código FDI de cada vértice (0, encía)."""

    V: np.ndarray
    F: np.ndarray
    etiquetas: np.ndarray


@dataclass(frozen=True)
class Mordida:
    """Las dos medidas del caso, en mm, con su error y lo que dio cada incisivo superior.

    El error es `None` si solo se pudo medir uno: sin el otro no se sabe cuánto se movería.
    """

    resalte_mm: float
    solapamiento_mm: float
    error_resalte_mm: float | None
    error_solapamiento_mm: float | None
    por_incisivo: dict[int, tuple[float, float]]


def _unitario(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def dientes(a: Arcada) -> dict[int, np.ndarray]:
    """`código FDI → sus vértices`, sin los restos de menos de `MIN_VERTICES`."""
    codigos, cuantos = np.unique(a.etiquetas, return_counts=True)
    return {int(c): np.asarray(a.V, dtype=np.float64)[a.etiquetas == c]
            for c, n in zip(codigos, cuantos, strict=True) if c > 0 and n >= MIN_VERTICES}


def superficie(a: Arcada, codigos: list[int]) -> np.ndarray:
    """Puntos cada `PASO_MM` sobre los triángulos que son enteros de uno de esos dientes."""
    E = a.etiquetas[a.F]
    T = np.asarray(a.V, dtype=np.float64)[a.F[(E == E[:, :1]).all(1) & np.isin(E[:, 0], codigos)]]
    lado = np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2).max(axis=1)
    partes = np.maximum(1, np.ceil(lado / PASO_MM)).astype(int)
    puntos = [np.zeros((0, 3))]
    for n in np.unique(partes):
        i, j = np.nonzero(np.add.outer(np.arange(n + 1), np.arange(n + 1)) <= n)
        pesos = np.stack([n - i - j, i, j], axis=1) / n
        puntos.append(np.einsum("pk,tkd->tpd", pesos, T[partes == n]).reshape(-1, 3))
    return np.concatenate(puntos)


def _puntas(piezas: dict[int, np.ndarray], hacia: np.ndarray) -> np.ndarray:
    """La punta de cada diente: la media de su 0,5 % de vértices más alto. Sin muelas del juicio,
    centradas en su arcada."""
    puntas = []
    for c, X in piezas.items():
        if c % 10 < 8:
            n = max(5, len(X) // 200)
            puntas.append(X[np.argpartition(X @ hacia, -n)[-n:]].mean(0))
    P = np.stack(puntas)
    return P - P.mean(0)


def _centros(*arcadas: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    return {c: X.mean(0) for piezas in arcadas for c, X in piezas.items()}


def _derecha(centros: dict[int, np.ndarray]) -> np.ndarray:
    """Hacia dónde pone la derecha la numeración: de cada diente a su pareja, del 26 al 16 y del 36
    al 46, todo sumado. Cero si no hay ninguna pareja."""
    return np.sum([centros[d + p] - centros[i + p] for d, i in ((10, 20), (40, 30))
                   for p in range(1, 8) if d + p in centros and i + p in centros]
                  or [np.zeros(3)], axis=0)


def ejes(sup: dict[int, np.ndarray], inf: dict[int, np.ndarray],
         arcadas: tuple[str, ...] = ("sup", "inf")) -> np.ndarray:
    """Filas `[derecha, anterior, craneal]` del paciente, a partir de los dientes numerados.

    `arcadas` dice de cuál o cuáles se toma el plano oclusal.
    """
    if min(len(sup), len(inf)) < MIN_DIENTES:
        raise NoMedible(f"hay {len(sup)} dientes arriba y {len(inf)} abajo: hacen falta "
                        f"{MIN_DIENTES} en cada arcada para saber cuál es el plano oclusal")
    centros = _centros(sup, inf)
    arriba = np.mean([centros[c] for c in sup], 0) - np.mean([centros[c] for c in inf], 0)
    z = _unitario(np.linalg.svd(np.stack([centros[c] - np.mean([centros[k] for k in lado], 0)
                                          for lado in (sup, inf) for c in lado]))[2][2])
    for _ in range(5):   # la punta depende del eje y el eje de las puntas: converge en 2 o 3
        z = z if z @ arriba > 0 else -z
        puntas = {"sup": _puntas(sup, -z), "inf": _puntas(inf, z)}
        z = np.linalg.svd(np.concatenate([puntas[a] for a in arcadas]))[2][2]
    z = z if z @ arriba > 0 else -z
    derecha = _derecha(centros)
    if not derecha.any():
        raise NoMedible("ningún diente tiene a su pareja del otro lado: no se sabe dónde está "
                        "la derecha")
    derecha = _unitario(derecha - (derecha @ z) * z)
    anterior = np.cross(z, derecha)
    delante = [x for c, x in centros.items() if c % 10 <= 2]
    detras = [x for c, x in centros.items() if c % 10 in (5, 6, 7)]
    if not delante or not detras or (np.mean(delante, 0) - np.mean(detras, 0)) @ anterior <= 0:
        raise NoMedible("los incisivos no quedan delante de las muelas: la numeración tiene los "
                        "lados cambiados o le faltan dientes")
    return np.stack([derecha, anterior, z])


def _cuanto_se_atraviesan(arriba: np.ndarray, abajo: np.ndarray) -> float:
    """Cuántos mm se mete la superficie de abajo en la de arriba, mirando en vertical por cuadros.

    Es el percentil 90 y no el máximo: en una mordida cruzada, dos paredes que van una junto a otra
    caen en el mismo cuadro y parecen atravesarse.
    """
    if not len(arriba) or not len(abajo):
        return 0.0
    origen = np.minimum(arriba.min(0), abajo.min(0))[:2]
    i, j = (((P[:, :2] - origen) / CUADRO_MM).astype(int) for P in (arriba, abajo))
    cuadros = np.maximum(i.max(0), j.max(0)) + 1
    techo, suelo = np.full(cuadros, np.inf), np.full(cuadros, -np.inf)
    np.minimum.at(techo, tuple(i.T), arriba[:, 2])
    np.maximum.at(suelo, tuple(j.T), abajo[:, 2])
    dentro = suelo - techo
    dentro = dentro[np.isfinite(dentro)]
    return float(np.percentile(dentro, 90)) if len(dentro) else 0.0


def _por_incisivo(arriba: dict[int, np.ndarray], abajo: np.ndarray,
                  M: np.ndarray) -> dict[int, tuple[float, float]]:
    """`(resalte, solapamiento)` de cada incisivo central superior que se pueda medir.

    `arriba` es la superficie de cada uno y `abajo`, la de los seis dientes de delante.
    """
    medidas = {}
    frente = abajo @ M.T
    for c, X in arriba.items():
        if not len(X):
            continue
        S = X @ M.T
        S = S[S[:, 2] <= S[:, 2].min() + CORONA_MM]
        izq, der = np.percentile(S[:, 0], [2, 98])
        margen = (der - izq) * (1 - ANCHO_UTIL) / 2
        rodajas = []
        for x in np.arange(izq + margen, der - margen, RODAJA_MM):
            s = S[(S[:, 0] >= x) & (S[:, 0] < x + RODAJA_MM)]
            i = frente[(frente[:, 0] >= x) & (frente[:, 0] < x + RODAJA_MM)]
            if not len(s) or not len(i):
                continue
            borde_s, borde_i = s[:, 2].min(), i[:, 2].max()
            # La cara vestibular del inferior se mira a la altura del borde superior. Si el diente
            # no llega ahí, donde más cerca quede: en su borde si la mordida está abierta, y en el
            # cuello si el de arriba lo tapa entero.
            cuello = i[i[:, 1] >= (i[:, 1].min() + i[:, 1].max()) / 2, 2].min()
            altura = np.clip(borde_s, cuello + BORDE_MM / 2, borde_i - BORDE_MM / 2)
            cara = i[np.abs(i[:, 2] - altura) <= BORDE_MM / 2]
            if len(cara):
                rodajas.append((s[s[:, 2] <= borde_s + BORDE_MM, 1].max() - cara[:, 1].max(),
                                borde_i - borde_s))
        if len(rodajas) >= MIN_RODAJAS:
            resalte, solapamiento = np.median(rodajas, axis=0)
            medidas[c] = (float(resalte), float(solapamiento))
    return medidas


def mide(superior: Arcada, inferior: Arcada) -> Mordida:
    """La mordida de un caso. Las dos arcadas, en el marco común en que las dejó el escáner.

    Lanza `NoMedible` con el motivo si faltan dientes, si los lados están cambiados o si las
    arcadas no están en mordida.
    """
    sup, inf = dientes(superior), dientes(inferior)
    M = ejes(sup, inf)
    hueco = cKDTree(np.concatenate(list(inf.values()))).query(
        np.concatenate(list(sup.values()))[::5])[0].min()
    if hueco > HUECO_MAXIMO_MM:
        raise NoMedible(f"las arcadas no se tocan: la distancia mínima es de {hueco:.1f} mm, "
                        "así que no están escaneadas en mordida")
    arriba = {c: superficie(superior, [c]) for c in SUPERIORES if c in sup}
    abajo = superficie(inferior, [c for c in inf if c % 10 <= 3])
    por_incisivo = _por_incisivo(arriba, abajo, M)
    if not por_incisivo:
        raise NoMedible("no hay ningún incisivo central superior (11 o 21) con un diente "
                        "inferior enfrente")
    # Dos fallos con los que saldría un número, y mal.
    if _derecha(_centros(sup)) @ _derecha(_centros(inf)) < 0:
        raise NoMedible("cada arcada pone la derecha en un lado: la numeración de una de las dos "
                        "tiene los lados cambiados")
    dentro = _cuanto_se_atraviesan(*(superficie(a, [c for c in piezas if c % 10 > 3]) @ M.T
                                     for a, piezas in ((superior, sup), (inferior, inf))))
    if dentro > ATRAVIESAN_MAXIMO_MM:
        raise NoMedible(f"las muelas de una arcada se meten {dentro:.1f} mm en las de la otra, así "
                        "que no están en la posición en que muerden")
    valor = np.mean(list(por_incisivo.values()), axis=0)
    # El error: lo más lejos que queda ese valor de lo que da un solo incisivo o el plano de una
    # sola arcada. Con uno solo no hay con qué comparar, y saldría más pequeño que con los dos.
    error: list[float | None] = [None, None]
    if len(por_incisivo) > 1:
        otras = [v for arcadas in (("sup", "inf"), ("sup",), ("inf",))
                 for v in _por_incisivo(arriba, abajo, ejes(sup, inf, arcadas)).values()]
        error = [float(e) for e in np.abs(np.array(otras) - valor).max(axis=0)]
    return Mordida(resalte_mm=float(valor[0]), solapamiento_mm=float(valor[1]),
                   error_resalte_mm=error[0], error_solapamiento_mm=error[1],
                   por_incisivo=por_incisivo)


def nivel(medida: str, mm: float) -> str:
    """`reducido`, `normal` o `aumentado`, como lo diría uno de esos clínicos."""
    minimo, maximo = NORMAL_MM[medida]
    return NIVELES[int(mm >= minimo) + int(mm > maximo)]


def _desiguales(m: Mordida) -> dict[str, str]:
    """Las medidas activas en que el 11 y el 21 difieren demasiado, con lo que da cada uno."""
    por_medida = zip(NORMAL_MM, zip(*(v for _, v in sorted(m.por_incisivo.items())), strict=True),
                     strict=True)
    return {medida: " y ".join(f"{x:.1f}" for x in v) for medida, v in por_medida
            if medida in ACTIVAS and max(v) - min(v) > DISTINTOS_MM}


def avisos(m: Mordida, confianza: float) -> list[str]:
    """Lo que tiene que mirar una persona antes de usar lo medido."""
    fuera = []
    if confianza < DEFAULT_HITL_THRESHOLD:
        fuera.append(f"mordida: la numeración de los incisivos centrales tiene una confianza de "
                     f"{confianza:.2f}. Comprueba que lo que se ha medido son ellos")
    if len(m.por_incisivo) < len(SUPERIORES):
        fuera.append(f"mordida: solo se ha podido medir el {min(m.por_incisivo)}. Sin el otro "
                     "incisivo no se sabe el error")
    return fuera + [f"mordida: el 11 y el 21 no dan el mismo {medida} ({mm} mm). Mira cada uno, no "
                    "la media" for medida, mm in _desiguales(m).items()]


def como_medidas(m: Mordida, *, escaneos: tuple[str, str], modelo: str,
                 confianza: float) -> list[Medida]:
    """Las medidas activas en el contrato. Van en `TwinSnapshot.medidas`: no son de un diente.

    Son **inferidas**: la geometría es una cuenta, pero cuelga de qué diente es cada uno, y eso
    lo dijo `modelo`. `escaneos` son los sha256 de la arcada superior y de la inferior.

    `normal_min` y `normal_max` van vacíos: en el contrato son el rango que imprime el informe, y
    aquí no hay informe. Los nuestros van en `texto`, con su origen.
    """
    fuera = []
    for j, (nombre, ingles, valor, error, si_negativo) in enumerate((
            ("resalte", "overjet", m.resalte_mm, m.error_resalte_mm,
             "los incisivos de abajo quedan por delante de los de arriba"),
            ("solapamiento", "overbite", m.solapamiento_mm, m.error_solapamiento_mm,
             "la mordida está abierta por delante, los incisivos no se tapan"))):
        if nombre not in ACTIVAS:
            continue
        cada_uno = "; ".join(f"{c}: {v[j]:.1f} mm" for c, v in sorted(m.por_incisivo.items()))
        cuanto = f"{valor:.1f} ± {error:.1f} mm ({cada_uno})" if error is not None else (
            f"{valor:.1f} mm, solo con un incisivo ({cada_uno}): sin el otro no se sabe el error")
        frases = [cuanto]
        if nombre in _desiguales(m):
            frases.append("El 11 y el 21 no están igual: mira cada uno, no la media")
        if valor < 0:
            frases.append(f"Es negativo: {si_negativo}")
        minimo, maximo = NORMAL_MM[nombre]
        frases += [f"Sería {nivel(nombre, valor)}",
                   f"Normal es aquí de {minimo:g} a {maximo:g} mm: lo que mide este programa donde "
                   f"dos clínicos escribieron «normal», en {CASOS_DE_NORMAL[nombre]} casos",
                   "El error es precisión, no exactitud: nadie lo ha comprobado con calibre",
                   "Si las arcadas no están como muerde el paciente, sale mal y no se nota",
                   "No vale con incisivos de leche: el programa no los distingue"]
        fuera.append(Medida(
            nombre=f"{nombre} ({ingles})", valor=round(valor, 2), unidad="mm",
            texto=". ".join(frases) + ".",
            error=MeasurementError(
                kind="precision", value=None if error is None else round(error, 2),
                method=SIN_ERROR if error is None else COMO_EL_ERROR),
            provenance=Provenance(
                source_file=f"escaneos superior sha256:{escaneos[0]} e inferior "
                            f"sha256:{escaneos[1]}",
                modality=Modality.MESH, agent="analysis_agents.mordida", confidence=confianza,
                derivation=Derivation.INFERRED, model=modelo)))
    return fuera
