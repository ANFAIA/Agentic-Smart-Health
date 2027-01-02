"""Pone los píxeles de las fotos del paciente sobre los dientes de su escaneo.

`dientes_foto` lee qué dientes salen en cada foto y `camara_foto` busca desde dónde se hizo. Aquí se
decide si esa foto vale y cada punto del escaneo coge el color del píxel que se ve desde él.

**Una foto vale** si los dientes caen en su sitio y si, puesta en espejo, caen claramente peor. Una
foto en espejo pondría los colores en el lado contrario, y una de otra persona, en cualquier parte:
ninguna de las dos encaja. Se comprueba con la forma de los dientes, no con sus números.

**Un diente se pinta** si su número en el escaneo y en la foto es el mismo y si su contorno cae en
su sitio también cuando la cámara se calcula sin él. De lo que no se ve en ninguna foto se dice qué
color lleva: el de lo más cercano del mismo diente, o la mediana de los demás.

⚠️ **No sirve para decidir un tono.** La luz de cada foto se iguala con las demás, no con una
referencia: una serie clínica no la lleva.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .camara_foto import (
    Arcada,
    Boca,
    Camara,
    Encaje,
    Postura,
    _densifica,
    _mira,
    _normales,
    _poligono,
    _rejilla,
    afina,
    separacion,
    situa,
)
from .dientes_foto import DienteFoto, en_espejo

#: Lado largo con el que se trabaja, en píxeles. Una arcada entera queda a unos 27 por mm.
LADO_MAXIMO = 2048

# ── Cuándo vale una foto ────────────────────────────────────────────────────────────────
#: Lo que se pueden apartar los contornos, en mm, con las dos arcadas a la vez.
JUNTAS_MAXIMO_MM = 0.22
#: Lo mismo en una foto de las caras de masticar, donde solo sale una arcada pero entera.
MASTICAR_MAXIMO_MM = 0.19
#: Y de frente o de lado con una sola, que se confunde más. También si salen las dos y no encajan
#: juntas: entonces, cada una por su lado.
CADA_UNA_MAXIMO_MM = 0.135
#: Cuántas veces peor tiene que encajar en espejo.
VENTAJA_ESPEJO = 1.2
#: Dientes que tienen que caer en su sitio y llevar el mismo número.
MINIMO_FIRMES = 5
#: Parte de los dientes emparejados que tiene que llevar el mismo número.
MISMO_NUMERO = 0.5
#: Lo más que puede estar girada la foto.
GIRO_MAXIMO = np.radians(45.0)

#: Por qué una foto no da color.
POCOS = "se leen pocos dientes en ella"
NO_ENCAJA = "los dientes que se ven en ella no encajan en el escaneo"
EN_ESPEJO = "está en espejo: encaja en el escaneo al darle la vuelta"
IGUAL_EN_ESPEJO = "encaja casi igual en espejo, y no se sabe de qué lado es cada diente"
OTROS_NUMEROS = "los números de los dientes no son los mismos en la foto y en el escaneo"
GIRADA = "está girada"

# ── Cuándo se pinta un diente ───────────────────────────────────────────────────────────
#: Lo que se puede apartar su contorno, también con la cámara calculada sin él.
DIENTE_MAXIMO_MM = 0.5
#: Qué parte de lo que se ve de él tiene que caer dentro de su contorno.
DENTRO_MINIMO = 0.75
#: Qué parte puede caer dentro del contorno de otro.
AJENO_MAXIMO = 0.10

# ── Cuándo se coge un píxel ─────────────────────────────────────────────────────────────
#: Lo más cerca que puede estar un píxel de otro diente.
MARGEN_MM = 0.25
#: Coseno mínimo entre la superficie y la cámara. Más de canto, un píxel cubre demasiado.
COSENO_MINIMO = 0.25
#: La encía que se pinta alrededor de un diente firme.
ENCIA_MM = 4.0
#: Cuánto más roja que los dientes es la encía, en `a*`.
ROJO = 6.0
#: Por debajo de esta parte de la luz de los dientes, lo que se ve es un hueco.
OSCURO = 0.10
#: Por encima de esta, con la luz ya igualada, no es encía: es el labio o la mejilla, que están más
#: cerca del flash y el escaneo no sabe que están delante.
ENCIA_CLARA = 0.85
#: De frente y de lado, al borde de la foto están las últimas muelas y la sombra de la mejilla.
#: Donde llega menos de esta luz (en logaritmo, frente a la de toda la foto), no se coge lo que
#: queda por debajo de esta parte de la claridad de los dientes: parecería una caries.
AL_BORDE, POCA_LUZ, SOMBRA = 0.75, -0.5, 0.7
#: En las de la cara de masticar, la mejilla hace sombra solo por un lado, y es roja porque la luz
#: pasa por ella: el rojo, frente al verde, es al menos estas veces el de los dientes.
ROJIZA = 1.2
#: Ahí, y en las fotos de la cara de masticar, tampoco se coge la encía que queda por debajo de esta
#: parte de la claridad de toda la encía: es el hueco de la mejilla.
ENCIA_OSCURA = 0.5

#: Separación de las gaussianas en los dientes, en la encía de alrededor y en lo demás.
PASO_DIENTE_MM = 0.17
PASO_ENCIA_MM = 0.30
PASO_LEJOS_MM = 0.60

#: De dónde sale el color de un punto.
DE_FOTO, DE_AL_LADO, PRESTADO = 1, 2, 3

LUMINANCIA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

# ── La luz de las fotos ─────────────────────────────────────────────────────────────────
#: Lo que se espera que cambie, en logaritmo, el tono de un trozo de diente a otro y la luz dentro
#: de una foto, en claridad y en color. Al fondo de la boca llega menos luz, y más roja.
TONO_CLARO, LUZ_CLARA = 0.20, 0.30
TONO_COLOR, LUZ_COLOR = 0.20, 0.15
RUIDO = 0.06
#: La claridad y los dos ejes de color, sobre el logaritmo de rojo, verde y azul.
EJES_DE_COLOR = np.array([[1, 1, 1], [1, 0, -1], [1, -2, 1]]) / np.sqrt([[3], [2], [6]])
#: Con qué fuerza manda la foto que mejor ve un punto.
MANDA = 4.0
#: De un diente del que se ve esta parte, lo que falta va a medias entre su tono y el de los demás.
POCO_VISTO = 0.2
#: Lo que se aparta en claridad, en logaritmo, del tono de su diente lo que ya es una mancha.
MANCHA = 0.4


@dataclass(frozen=True)
class Foto:
    """Una foto derecha, con los dientes que se han leído en ella."""

    rgb: np.ndarray
    """`(alto, ancho, 3)`, sRGB de 0 a 255."""
    dientes: Sequence[DienteFoto]

    @property
    def tam(self) -> tuple[int, int]:
        return self.rgb.shape[1], self.rgb.shape[0]


def abre_foto(ruta: Path, lado: int = LADO_MAXIMO) -> np.ndarray:
    """La foto derecha, como la enseña cualquier programa, y no más grande que `lado`."""
    from PIL import Image, ImageOps

    with Image.open(ruta) as abierta:
        abierta.draft("RGB", (lado, lado))
        im = ImageOps.exif_transpose(abierta).convert("RGB")
    k = lado / max(im.size)
    if k < 1:
        im = im.resize((round(im.width * k), round(im.height * k)), Image.Resampling.BOX)
    return np.asarray(im)


# ── Si la foto vale ─────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Situada:
    """Lo que se sabe de una foto después de buscarle la cámara en el escaneo."""

    motivo: str
    """Por qué no da color. Vacío si lo da."""
    arriba: Encaje | None = None
    abajo: Encaje | None = None
    firmes: dict[int, int] = field(default_factory=dict)
    """Los dientes que se pueden pintar: de su número a su posición en la lista de la foto."""

    @property
    def vale(self) -> bool:
        return not self.motivo


def situa_foto(boca: Boca, dientes: Sequence[DienteFoto], tam: tuple[int, int]) -> Situada:
    """Desde dónde se hizo la foto, o por qué no se sabe."""
    derecha = situa(boca, dientes, tam)
    espejo = situa(boca, en_espejo(dientes, tam[0]), tam)
    return decide(boca, dientes, tam, derecha, espejo)


def decide(boca: Boca, dientes: Sequence[DienteFoto], tam: tuple[int, int], derecha: Postura,
           espejo: Postura) -> Situada:
    """Si la foto vale, comparando cómo encaja tal cual y en espejo."""
    def prueba(cual: str, tope: float) -> Situada:
        return _prueba(boca, dientes, tam, cual, derecha, espejo, tope)

    de_arriba = sum(d.fdi < 30 for d in dientes)
    if len(dientes) < MINIMO_FIRMES:
        return Situada(POCOS)
    if boca.juntas is not None and min(de_arriba, len(dientes) - de_arriba) > MINIMO_FIRMES:
        juntas = prueba("juntas", JUNTAS_MAXIMO_MM)
        if juntas.vale:
            return juntas
        # Quizá la boca no está cerrada igual que al escanearla, o una de las dos está mal numerada.
        # Vale entonces la que encaja por su lado, y muy bien, si nada dice lo contrario.
        una, otra = prueba("arriba", CADA_UNA_MAXIMO_MM), prueba("abajo", CADA_UNA_MAXIMO_MM)
        contra = {s.motivo for s in (juntas, una, otra)} & {EN_ESPEJO, GIRADA}
        if (una.vale or otra.vale) and not contra:
            return Situada("", una.arriba, otra.abajo, una.firmes | otra.firmes)
        return juntas
    solas = []
    for cual in ("arriba", "abajo"):
        arcada, encajes = getattr(boca, cual), getattr(derecha, cual) or getattr(espejo, cual)
        if arcada is not None and encajes:
            entera = _es_de_masticar(encajes[0].camara, arcada)
            solas.append(prueba(cual, MASTICAR_MAXIMO_MM if entera else CADA_UNA_MAXIMO_MM))
    return max(solas, key=lambda s: (s.vale, len(s.firmes), s.motivo != NO_ENCAJA),
               default=Situada(NO_ENCAJA))


def _prueba(boca: Boca, dientes: Sequence[DienteFoto], tam: tuple[int, int], cual: str,
            derecha: Postura, espejo: Postura, tope: float) -> Situada:
    """Si la foto vale mirando una arcada, o las dos como un solo cuerpo."""
    bien, mal = getattr(derecha, cual), getattr(espejo, cual)
    error, al_reves = (e[0].error if e else np.inf for e in (bien, mal))
    if al_reves <= tope and error > VENTAJA_ESPEJO * al_reves:
        return Situada(EN_ESPEJO)
    if error > tope:
        return Situada(NO_ENCAJA)
    if al_reves < VENTAJA_ESPEJO * error:
        return Situada(IGUAL_EN_ESPEJO)
    suyas = {cual: bien[0]}
    if cual == "juntas":
        suyas = {nombre: _la_de_esta_arcada(
            getattr(boca, nombre), nombre, dientes, tam, getattr(derecha, nombre), bien[0],
            _prueba(boca, dientes, tam, nombre, derecha, espejo, CADA_UNA_MAXIMO_MM))
            for nombre in ("arriba", "abajo")}
    firmes = {p: i for e in suyas.values() for p, i in _firmes(e, dientes).items()}
    iguales = [c.pieza == dientes[i].fdi for e in suyas.values() for i, c in e.caidas.items()]
    if len(firmes) < MINIMO_FIRMES or np.mean(iguales) < MISMO_NUMERO:
        return Situada(OTROS_NUMEROS)
    if any(_girada(e.camara, getattr(boca, n), n == "arriba") for n, e in suyas.items()):
        return Situada(GIRADA)
    return Situada("", suyas.get("arriba"), suyas.get("abajo"), firmes)


def _la_de_esta_arcada(arcada: Arcada, nombre: str, dientes: Sequence[DienteFoto],
                       tam: tuple[int, int], propias: Sequence[Encaje], juntas: Encaje,
                       sola: Situada) -> Encaje:
    """La cámara con la que se pinta una arcada cuando las dos juntas encajan.

    La boca no está cerrada igual en la foto y al escanear, así que se ajusta a esa arcada. Si se va
    a otro sitio, solo vale cuando encaja por su lado (`sola`); si no, es que sus dientes no bastan
    para saberla, y vale la de las dos.
    """
    for e in propias:
        if separacion(juntas.camara, e.camara) < 1.5:
            return e
    suyos = [i for i, d in enumerate(dientes) if (d.fdi < 30) == (nombre == "arriba")]
    otros = [dientes[i] for i in range(len(dientes)) if i not in suyos]
    for e in afina(arcada, [dientes[i] for i in suyos], tam, otros, [juntas.camara]):
        if separacion(juntas.camara, e.camara) < 1.5:
            return Encaje(e.camara, e.error, {suyos[i]: c for i, c in e.caidas.items()})
    suya: Encaje | None = getattr(sola, nombre)
    return suya or replace(juntas, caidas={i: c for i, c in juntas.caidas.items() if i in suyos})


def _firmes(encaje: Encaje, dientes: Sequence[DienteFoto]) -> dict[int, int]:
    """Los dientes que caen en su sitio y llevan el mismo número en la foto y en el escaneo."""
    return {c.pieza: i for i, c in encaje.caidas.items()
            if c.pieza == dientes[i].fdi and c.mm <= DIENTE_MAXIMO_MM
            and not c.solo_mm > DIENTE_MAXIMO_MM
            and c.dentro >= DENTRO_MINIMO and c.ajeno <= AJENO_MAXIMO}


def _hacia_la_encia(arcada: Arcada) -> np.ndarray:
    """La dirección de los bordes de los dientes a sus cuellos: la perpendicular a la arcada."""
    diente = arcada.pieza > 0
    centros = np.stack([arcada.puntos[arcada.pieza == p].mean(0) for p in arcada.piezas])
    eje = np.linalg.svd(centros - centros.mean(0))[2][2]
    return eje * np.sign((arcada.puntos[~diente].mean(0) - arcada.puntos[diente].mean(0)) @ eje)


def _es_de_masticar(camara: Camara, arcada: Arcada) -> bool:
    """Si la foto enseña las caras con las que se mastica, y no los dientes de frente o de lado."""
    return bool(abs((camara.giro @ _hacia_la_encia(arcada))[2]) > 0.7)


def _girada(camara: Camara, arcada: Arcada, arriba: bool) -> bool:
    """Si la foto no está derecha.

    De frente y de lado, la encía de los dientes de arriba va arriba y la de los de abajo, abajo.
    En la que enseña las caras de masticar, los incisivos van arriba si es la arcada de arriba y
    abajo si es la otra.
    """
    eje = _hacia_la_encia(arcada)
    if _es_de_masticar(camara, arcada):
        diente = arcada.puntos[arcada.pieza > 0]
        cifra = arcada.pieza[arcada.pieza > 0] % 10
        delante, detras = cifra <= 3, cifra >= 5
        if not delante.any() or not detras.any():
            return False
        eje = diente[delante].mean(0) - diente[detras].mean(0)
    x, y, _ = camara.giro @ eje
    return bool(np.arctan2(abs(x), -y if arriba else y) > GIRO_MAXIMO)


# ── Los puntos del escaneo ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Muestras:
    """Los puntos de la superficie que llevan color: uno por gaussiana."""

    puntos: np.ndarray
    normales: np.ndarray
    pieza: np.ndarray
    """El número del diente, o 0 si es encía."""
    vecino: np.ndarray
    """El número del diente más cercano, a menos de `ENCIA_MM`; 0, ninguno."""
    al_cuello: np.ndarray
    """En un diente, los mm que hay hasta la encía."""

    def __len__(self) -> int:
        return len(self.puntos)


def muestrea(vertices: np.ndarray, caras: np.ndarray, codigos: np.ndarray) -> Muestras:
    """Reparte puntos por la superficie: más juntos en los dientes, menos en la encía."""
    from scipy.spatial import cKDTree

    codigos = np.asarray(codigos, dtype=np.int64)
    normales = _normales(vertices, caras)
    de_diente = (codigos[caras] > 0).any(1)
    p, n, q = (np.concatenate(x) for x in zip(*(
        _densifica(vertices, caras[zona], normales, codigos, 0.9 * paso)
        for zona, paso in ((de_diente, PASO_DIENTE_MM), (~de_diente, PASO_ENCIA_MM))), strict=True))
    diente, encia = q > 0, q == 0
    lejos, cual = cKDTree(vertices[codigos > 0]).query(p, distance_upper_bound=ENCIA_MM)
    codigo = np.append(codigos[codigos > 0], 0)[cual]
    elegidos = []
    for zona, paso in ((diente, PASO_DIENTE_MM), (encia & np.isfinite(lejos), PASO_ENCIA_MM),
                       (encia & ~np.isfinite(lejos), PASO_LEJOS_MM)):
        i = np.flatnonzero(zona)
        # Los vértices salen dos veces, una por zona.
        i = i[_rejilla(p[i], 0.4 * paso)] if len(i) else i
        # Con esa distancia mínima, la media sale a `paso`.
        elegidos.append(i[_reparte(p[i], 0.8 * paso)])
    e = np.concatenate(elegidos)
    cuello = np.zeros(len(e))
    if encia.any():
        cuello, _ = cKDTree(p[encia]).query(p[e])
    return Muestras(p[e], n[e], q[e], np.where(q[e] > 0, q[e], codigo[e]), cuello)


def _reparte(p: np.ndarray, radio: float) -> np.ndarray:
    """Los puntos que quedan al quitar los que tienen otro a menos de `radio`.

    Quedan igualados: ni dos pegados, ni un hueco en el que se vea lo de detrás.
    """
    from scipy.spatial import cKDTree

    n = len(p)
    if n < 2:
        return np.arange(n)
    a, b = cKDTree(p).query_pairs(radio, output_type="ndarray").T
    turno = np.random.default_rng(0).permutation(n)
    vivo, elegido = np.ones(n, dtype=bool), np.zeros(n, dtype=bool)
    while len(a):
        # Se queda el que va antes que todos los que tiene cerca, y los de cerca se van.
        primero = np.full(n, n)
        np.minimum.at(primero, a, turno[b])
        np.minimum.at(primero, b, turno[a])
        gana = vivo & (turno < primero)
        elegido |= gana
        vivo &= ~gana
        vivo[b[gana[a]]] = vivo[a[gana[b]]] = False
        queda = vivo[a] & vivo[b]
        a, b = a[queda], b[queda]
    return np.flatnonzero(elegido | vivo)


# ── El color de cada punto en una foto ──────────────────────────────────────────────────

@dataclass(frozen=True)
class _Mirada:
    """Lo que se ve de cada punto en una foto."""

    color: np.ndarray
    """`(n, 3)`, luz lineal; `nan` donde no se ha podido coger."""
    clase: np.ndarray
    """1, diente; 2, encía; 0, nada."""
    peso: np.ndarray
    """Lo bien que se ve: de frente, de cerca y lejos del borde."""
    sitio: np.ndarray
    """Dónde cae en la foto, de -1 a 1 en lo ancho y en lo alto a la misma escala."""
    coseno: np.ndarray
    de_masticar: bool = False
    """Si la foto enseña las caras con las que se mastica."""


def _lineal(srgb: np.ndarray) -> np.ndarray:
    v = np.asarray(srgb, dtype=np.float32) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _srgb(lineal: np.ndarray) -> np.ndarray:
    v = np.clip(lineal, 0.0, 1.0)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


def _lab(lineal: np.ndarray) -> np.ndarray:
    a_xyz = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722],
                      [0.0193, 0.1192, 0.9505]])
    xyz = np.maximum(lineal, 0.0) @ a_xyz.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], axis=-1)


def _brillos(rgb: np.ndarray, luz: np.ndarray, px_mm: float) -> np.ndarray:
    """Los reflejos del flash en lo mojado: píxeles quemados o mucho más claros que su entorno."""
    from scipy import ndimage

    salto = max(int(px_mm / 4), 1)
    chica = luz[::salto, ::salto]
    medio = ndimage.median_filter(chica, size=max(int(2.5 * px_mm / salto) | 1, 3))
    filas = np.minimum(np.arange(luz.shape[0]) // salto, chica.shape[0] - 1)
    columnas = np.minimum(np.arange(luz.shape[1]) // salto, chica.shape[1] - 1)
    brilla = (rgb.min(-1) > 240) | (luz > 1.45 * medio[filas][:, columnas] + 0.02)
    brilla = ndimage.binary_opening(brilla)
    return ndimage.binary_dilation(brilla, iterations=max(int(0.12 * px_mm), 1))


def _mira_foto(foto: Foto, encaje: Encaje, firmes: dict[int, int], arcada: Arcada,
               m: Muestras) -> _Mirada:
    """El color que tiene en la foto cada punto que se ve en ella."""
    from scipy import ndimage

    camara, (ancho, alto) = encaje.camara, foto.tam
    px, y, _ = camara.lleva(m.puntos)
    coseno = camara.de_frente(m.puntos, m.normales)
    ve = (coseno > COSENO_MINIMO) & np.isin(m.vecino, list(firmes)) & (
        (px > 2) & (px < np.array(foto.tam) - 3)).all(1)
    ve[ve] = _no_lo_tapa(arcada, camara, px[ve], y[ve, 2])
    suyo, otro = _lejos_del_borde(foto, firmes, px, ve, m.vecino, camara.escala)
    ve &= otro > MARGEN_MM
    # El centro de un píxel está en medio: el 0 de la foto es el borde del primero.
    i = np.flatnonzero(ve)
    u, v = px[i, 0] - 0.5, px[i, 1] - 0.5
    lineal = _lineal(foto.rgb)
    luz = lineal @ LUMINANCIA
    suave = max(0.3 * PASO_DIENTE_MM * camara.escala, 0.5)
    c = np.stack([ndimage.map_coordinates(ndimage.gaussian_filter(lineal[..., k], suave), [v, u],
                                          order=1) for k in range(3)], axis=1)
    lab = _lab(c)
    dentro = suyo[i] > 0.4
    color = np.full((len(m), 3), np.nan)
    clase = np.zeros(len(m), dtype=np.int8)
    if dentro.sum() >= 50:
        tono = np.median(lab[dentro], axis=0)
        brilla = _brillos(foto.rgb, luz, camara.escala)[
            np.clip(np.round(v).astype(int), 0, alto - 1),
            np.clip(np.round(u).astype(int), 0, ancho - 1)]
        claro = c[:, 1] > OSCURO * np.median(c[dentro, 1])
        rojo = lab[:, 1] > tono[1] + ROJO
        corona, cerca = m.pieza[i] > 0, m.al_cuello[i] < 1.0
        # Bien metido en el contorno es diente aunque el escaneo lo llame encía: el modelo que lo
        # numera deja agujeros en las coronas.
        es_diente = (suyo[i] > MARGEN_MM) | (corona & (suyo[i] > 0) & cerca)
        es_encia = (suyo[i] < -0.05) & rojo & (~corona | (m.al_cuello[i] < 2.5))
        vale = claro & ~brilla & (es_diente | es_encia)
        color[i[vale]] = c[vale]
        clase[i[vale]] = np.where(es_diente[vale], 1, 2)
    borde = np.clip(np.minimum(np.abs(suyo), otro) / 0.6, 0.15, 1.0)
    peso = np.where(clase > 0, np.maximum(coseno, 0.0) * borde
                    * min(camara.escala / 25.0, 1.0) ** 0.5, 0.0)
    return _Mirada(color, clase, peso, (2 * px - foto.tam) / ancho, coseno,
                   _es_de_masticar(camara, arcada))


def _no_lo_tapa(arcada: Arcada, camara: Camara, px: np.ndarray, fondo: np.ndarray) -> np.ndarray:
    """Cuáles de esos puntos no tienen delante otra parte de su arcada."""
    vista = _mira(arcada, camara, MARGEN_MM)
    alto, ancho = vista.punto.shape
    i = np.floor(((px - camara.sitio) / camara.escala - vista.origen) / vista.celda).astype(int)
    cae = ((i >= 0) & (i < [ancho, alto])).all(1)
    delante = np.full((alto, ancho), np.inf)
    hay = vista.punto >= 0
    delante[hay] = camara.lleva(arcada.puntos[vista.punto[hay]])[1][:, 2]
    libre = np.zeros(len(px), dtype=bool)
    libre[cae] = fondo[cae] < delante[i[cae, 1], i[cae, 0]] + 0.35
    return libre


def _lejos_del_borde(foto: Foto, firmes: dict[int, int], px: np.ndarray, ve: np.ndarray,
                     vecino: np.ndarray, escala: float) -> tuple[np.ndarray, np.ndarray]:
    """Lo metido que está cada punto en el contorno de su diente y lo lejos que está de otros."""
    suyo, otro = np.full(len(px), -np.inf), np.full(len(px), np.inf)
    de_quien = {i: pieza for pieza, i in firmes.items()}
    for i, diente in enumerate(foto.dientes):
        p = _poligono(diente, foto.tam)
        if p is None:
            continue
        mio = np.flatnonzero(ve & (vecino == de_quien.get(i, -1)))
        if len(mio):
            suyo[mio] = -p.distancia(px[mio])[0] / escala
        margen = 2.0 * escala
        cerca = ((px >= p.puntos.min(0) - margen) & (px <= p.puntos.max(0) + margen)).all(1)
        ajeno = np.flatnonzero(ve & (vecino != de_quien.get(i, -1)) & cerca)
        if len(ajeno):
            otro[ajeno] = np.minimum(otro[ajeno], p.distancia(px[ajeno])[0] / escala)
    return suyo, otro


# ── La luz de cada foto ─────────────────────────────────────────────────────────────────

def _iguala_luz(miradas: Sequence[_Mirada], m: Muestras) -> list[np.ndarray]:
    """Cuánta luz de más o de menos hay en cada punto de cada foto, en logaritmo y por canal.

    El flash llega peor al fondo de la boca, y cada foto tiene su exposición. Las dos cosas cambian
    poco a poco a lo ancho de la foto; el color de un diente, no. Se busca a la vez el tono de cada
    trocito de diente y una luz suave en cada foto que expliquen lo que se ve. Un diente más oscuro
    que los de al lado sigue saliendo más oscuro.
    """
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve

    # Trozos de 2 mm de cada diente: cada uno es un tono desconocido.
    celda = np.column_stack([np.floor(m.puntos / 2.0).astype(np.int64), m.pieza])
    trozo = np.unique(celda, axis=0, return_inverse=True)[1].reshape(-1)
    n = int(trozo.max()) + 1
    filas: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for k, mirada in enumerate(miradas):
        i = np.flatnonzero((mirada.clase == 1) & (mirada.coseno > 0.3))
        cuantos = np.bincount(trozo[i], minlength=n)
        t = np.flatnonzero(cuantos >= 8)
        if len(t):
            def media(x: np.ndarray, i: np.ndarray = i, t: np.ndarray = t,
                      cuantos: np.ndarray = cuantos) -> np.ndarray:
                return np.column_stack([np.bincount(trozo[i], c, n)[t] / cuantos[t] for c in x.T])

            filas.append((np.full(len(t), k), t, media(np.log(np.maximum(mirada.color[i], 1e-3))),
                          media(_forma(mirada.sitio[i]))))
    nada = [np.zeros((len(m), 3)) for _ in miradas]
    if not filas:
        return nada
    foto, cual, visto, forma = (np.concatenate(x) for x in zip(*filas, strict=True))
    usados, cual = np.unique(cual, return_inverse=True)
    nt, nf, r = len(usados), forma.shape[1], np.arange(len(foto))
    x = coo_matrix((np.concatenate([np.ones(len(r)), *forma.T]),
                    (np.tile(r, 1 + nf), np.concatenate([cual, *(nt + foto * nf + j
                                                                 for j in range(nf))]))),
                   shape=(len(r), nt + nf * len(miradas))).tocsr()
    medio = np.median(visto, axis=0)
    y = (visto - medio) @ EJES_DE_COLOR.T
    peso, sol = np.ones(len(r)), np.zeros((x.shape[1], 3))
    for _ in range(6):
        for ejes, tono, luz in (([0], TONO_CLARO, LUZ_CLARA), ([1, 2], TONO_COLOR, LUZ_COLOR)):
            freno = diags(np.concatenate([np.full(nt, (RUIDO / tono) ** 2), np.tile(
                [1e-6, *[(RUIDO / luz) ** 2] * 5], len(miradas))]))
            sol[:, ejes] = spsolve((x.T @ diags(peso) @ x + freno).tocsc(),
                                   x.T @ (peso[:, None] * y[:, ejes])).reshape(-1, len(ejes))
        peso = 1 / (1 + (np.linalg.norm(y - x @ sol, axis=1) / 0.17) ** 2)
    sol = sol @ EJES_DE_COLOR
    salida = []
    for k, mirada in enumerate(miradas):
        suya, i = sol[nt + nf * k:nt + nf * (k + 1)], foto == k
        if not i.any():
            salida.append(nada[k])
            continue
        # Fuera de donde había dientes no se sabe, y la curva se dispara: no pasa de lo que se vio.
        en_dientes = forma[i] @ suya
        salida.append(np.clip(_forma(mirada.sitio) @ suya, en_dientes.min(0), en_dientes.max(0)))
    return salida


def _forma(sitio: np.ndarray) -> np.ndarray:
    """Una luz que cambia despacio con el sitio de la foto."""
    x, y = sitio.T
    return np.column_stack([np.ones(len(x)), x, y, x**2, x * y, y**2])


# ── Juntar y rellenar ───────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Pintura:
    """El escaneo con el color de sus fotos."""

    muestras: Muestras
    rgb: np.ndarray
    """`(n, 3)`, sRGB de 0 a 1."""
    de: np.ndarray
    """De dónde sale cada color: `DE_FOTO`, `DE_AL_LADO` o `PRESTADO`."""
    foto: np.ndarray
    """Qué foto manda en cada punto; -1, ninguna."""
    miradas: dict[int, _Mirada]
    """De las fotos que dan color, por su posición."""
    encajes: dict[int, Encaje]
    """La cámara de cada una en esta arcada."""


def pinta(vertices: np.ndarray, caras: np.ndarray, codigos: np.ndarray, boca: Boca, nombre: str,
          fotos: Sequence[Foto], situadas: Sequence[Situada] | None = None) -> Pintura | None:
    """Pinta la arcada `nombre` («arriba» o «abajo») con las fotos que valgan.

    `None` si ninguna la ve.
    """
    situadas = list(situadas) if situadas is not None else [
        situa_foto(boca, f.dientes, f.tam) for f in fotos]
    m = muestrea(vertices, caras, codigos)
    return colorea(m, *mira_fotos(m, getattr(boca, nombre), nombre, fotos, situadas))


def mira_fotos(m: Muestras, arcada: Arcada, nombre: str, fotos: Sequence[Foto],
               situadas: Sequence[Situada]) -> tuple[dict[int, _Mirada], dict[int, Encaje]]:
    """Lo que se ve de cada punto en cada foto que vale, y su cámara. Por posición en `fotos`."""
    miradas: dict[int, _Mirada] = {}
    encajes: dict[int, Encaje] = {}
    for k, (foto, s) in enumerate(zip(fotos, situadas, strict=True)):
        encaje = getattr(s, nombre)
        suyos = {p: i for p, i in s.firmes.items() if p in arcada.piezas}
        if s.vale and encaje is not None and suyos:
            mirada = _mira_foto(foto, encaje, suyos, arcada, m)
            if (mirada.clase == 1).any():
                miradas[k], encajes[k] = mirada, encaje
    return miradas, encajes


def colorea(m: Muestras, miradas: dict[int, _Mirada],
            encajes: dict[int, Encaje]) -> Pintura | None:
    """Junta lo que se ve en las fotos en un solo color por punto. `None` si no hay ninguna."""
    if not miradas:
        return None
    cuales = list(miradas)
    luces = _iguala_luz(list(miradas.values()), m)
    plano = np.stack([np.nan_to_num(miradas[k].color) / np.exp(luz)
                      for k, luz in zip(cuales, luces, strict=True)])
    miradas = dict(zip(cuales, _sin_labios_ni_sombras(
        m, list(miradas.values()), luces, plano), strict=True))
    # Manda la foto que lo ve mejor; las demás solo ayudan donde casi empatan.
    peso = np.stack([miradas[k].peso for k in cuales])
    fuerte = peso ** MANDA
    suma = fuerte.sum(0)
    visto = suma > 0
    color = np.zeros((len(m), 3))
    color[visto] = ((fuerte[..., None] * plano).sum(0)[visto] / suma[visto, None])
    clase = np.stack([miradas[k].clase for k in cuales])[peso.argmax(0), np.arange(len(m))]
    if not (visto & (clase == 1) & (m.pieza > 0)).any():
        # Solo se veían dientes en la sombra.
        return None
    color *= _nivel(miradas, luces, color, visto & (m.pieza > 0))
    color, de = _rellena(m, color, np.where(visto, clase, 0), peso.max(0))
    foto = np.where(visto, np.array(cuales)[peso.argmax(0)], -1)
    return Pintura(m, _srgb(color), de, foto, miradas, encajes)


def _sin_labios_ni_sombras(m: Muestras, miradas: Sequence[_Mirada], luces: Sequence[np.ndarray],
                           plano: np.ndarray) -> list[_Mirada]:
    """Quita lo que parecía encía y es demasiado claro, y las sombras que hace la mejilla."""
    from scipy.spatial import cKDTree

    claro = plano @ LUMINANCIA

    def normal(clase: int) -> float:
        suyos = np.concatenate([y[x.clase == clase] for y, x in zip(claro, miradas, strict=True)])
        return float(np.median(suyos)) if len(suyos) else 0.0

    diente, encia = normal(1), normal(2)
    salida = []
    for color, y, luz, mirada in zip(plano, claro, luces, miradas, strict=True):
        corona, rosa = mirada.clase == 1, mirada.clase == 2
        al_borde = np.abs(mirada.sitio[:, 0]) > AL_BORDE
        fuera = rosa & (y > ENCIA_CLARA * diente)
        sombra = rosa & (al_borde | mirada.de_masticar) & (y < ENCIA_OSCURA * encia)
        en_sombra = corona & al_borde & (y < SOMBRA * diente)
        if mirada.de_masticar:
            sombra |= _entra_por_fuera(m, mirada, en_sombra, color)
        else:
            llega = luz.mean(1) - np.median(luz[corona].mean(1))
            sombra |= en_sombra & (llega < POCA_LUZ)
        for suyos in (corona, rosa):
            if (sombra & suyos).any():
                # Con lo que la rodea, que está a media sombra.
                cerca, _ = cKDTree(m.puntos[sombra & suyos]).query(m.puntos,
                                                                   distance_upper_bound=0.7)
                fuera |= suyos & np.isfinite(cerca)
        salida.append(replace(mirada, clase=np.where(fuera, 0, mirada.clase),
                              peso=np.where(fuera, 0.0, mirada.peso)))
    return salida


def _entra_por_fuera(m: Muestras, mirada: _Mirada, oscuro: np.ndarray,
                     color: np.ndarray) -> np.ndarray:
    """De lo oscuro, lo que es la sombra de la mejilla: llega al lado de fuera del diente y es rojo.

    Una caries o un surco pueden ser del mismo color, pero están en medio. El metal es gris.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    corona, fuera = mirada.clase == 1, np.abs(mirada.sitio[:, 0])
    rojo = color[:, 0] / np.maximum(color[:, 1], 1e-6)
    salida = np.zeros(len(m), dtype=bool)
    for pieza in np.unique(m.vecino[oscuro]):
        suyo = np.flatnonzero(oscuro & (m.vecino == pieza))
        a, b = cKDTree(m.puntos[suyo]).query_pairs(3 * PASO_DIENTE_MM, output_type="ndarray").T
        n, trozo = connected_components(coo_matrix(
            (np.ones(len(a)), (a, b)), (len(suyo), len(suyo))), directed=False)
        orilla = fuera[suyo] >= np.percentile(fuera[corona & (m.vecino == pieza)], 75)
        rojizo = rojo[suyo] > ROJIZA * np.median(rojo[corona])
        llega, tira = (np.bincount(trozo, x, n) for x in (orilla, rojizo))
        salida[suyo[((llega > 0) & (tira > np.bincount(trozo) / 3))[trozo]]] = True
    return salida


def _nivel(miradas: dict[int, _Mirada], luces: Sequence[np.ndarray], color: np.ndarray,
           diente: np.ndarray) -> np.ndarray:
    """Por cuánto multiplicar: la claridad de la foto mejor iluminada, sin quemar nada.

    El matiz es el de la mediana de las fotos, porque cada una tiene su balance de blancos.
    """
    suyas = np.stack([np.median(luz[mirada.clase == 1], axis=0)
                      for mirada, luz in zip(miradas.values(), luces, strict=True)
                      if (mirada.clase == 1).any()])
    claras = suyas.mean(1, keepdims=True)
    nivel = np.exp(claras.max() + np.median(suyas - claras, axis=0))
    techo = np.percentile(color[diente] * nivel, 99, axis=0).max()
    return nivel * min(0.85 / max(float(techo), 1e-6), 1.0)


def _rellena(m: Muestras, color: np.ndarray, clase: np.ndarray,
             peso: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Da color a lo que no se ve en ninguna foto.

    En un diente con fotos, el de lo que se ve más cerca y, al alejarse, el que tiene ese diente a
    esa altura: cuanto menos se ve de él, más cerca del de los demás. En uno sin fotos, el que
    tienen los demás a esa altura. En la encía, lo mismo sin alturas.
    """
    de = np.where(clase > 0, DE_FOTO, PRESTADO).astype(np.int8)
    salida = color.copy()
    piezas = [int(x) for x in np.unique(m.pieza)]
    altura = np.zeros(len(m))
    tonos: dict[int, np.ndarray] = {}
    visto: dict[int, float] = {}
    for pieza in piezas:
        suyo = np.flatnonzero(m.pieza == pieza)
        if pieza:
            altura[suyo] = m.al_cuello[suyo] / max(np.percentile(m.al_cuello[suyo], 98), 1e-6)
        hay = suyo[clase[suyo] == (1 if pieza else 2)]
        if len(hay) >= 60:
            tonos[pieza] = _por_tercios(altura[hay], color[hay])
            visto[pieza] = len(hay) / len(suyo)
    de_todos = np.median([t for p, t in tonos.items() if p], axis=0) if any(tonos) else None
    propios = dict(tonos)
    for pieza in tonos:
        if pieza and de_todos is not None:
            # De una esquina de un diente no se saca el tono del diente entero.
            suya = visto[pieza] ** 2 / (visto[pieza] ** 2 + POCO_VISTO ** 2)
            tonos[pieza] = suya * tonos[pieza] + (1 - suya) * de_todos
    for pieza in piezas:
        suyo = np.flatnonzero(m.pieza == pieza)
        falta = suyo[clase[suyo] == 0]
        if not len(falta):
            continue
        tono = tonos.get(pieza, de_todos if pieza else None)
        if tono is None:
            tono = np.tile([0.42, 0.14, 0.12] if not pieza else [0.62, 0.52, 0.38], (3, 1))
        lejos = _a_la_altura(tono, altura[falta])
        salida[falta] = lejos
        if pieza not in tonos:
            continue
        hay = suyo[clase[suyo] == (1 if pieza else 2)]
        # Una mancha se queda donde se ve: no se alarga a lo que no se ve.
        aparta = np.log(np.maximum(color[hay] @ LUMINANCIA, 1e-6) / np.maximum(
            _a_la_altura(propios[pieza], altura[hay]) @ LUMINANCIA, 1e-6))
        manda = peso[hay] ** 2 * np.where(np.abs(aparta) > MANCHA, 0.01, 1.0)
        cerca, d = _lo_de_al_lado(m.puntos[hay], color[hay], manda, m.puntos[falta])
        mezcla = np.clip((d[:, None] - 0.8) / 2.5, 0.0, 1.0)
        salida[falta] = cerca * (1 - mezcla) + lejos * mezcla
        # La encía de lejos ya no es «lo de al lado».
        de[falta] = np.where((mezcla[:, 0] < 1) | (pieza > 0), DE_AL_LADO, PRESTADO)
    return salida, de


def _lo_de_al_lado(puntos: np.ndarray, color: np.ndarray, peso: np.ndarray,
                   faltan: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """El color de lo que se ve cerca de cada punto que falta, y a qué distancia está.

    Cuanto más lejos, más trozo se promedia: si no, el último píxel del borde, que es el peor, se
    alarga en una raya.
    """
    from scipy.spatial import cKDTree

    lejos, _ = cKDTree(puntos).query(faltan)
    salida, desde = np.zeros((len(faltan), 3)), 0.0
    for celda in (0.25, 0.5, 1.0, 2.0):
        hasta = celda if celda < 2 else np.inf
        i = np.flatnonzero((lejos >= desde) & (lejos < hasta))
        desde = hasta
        if not len(i):
            continue
        cual = np.unique(np.floor(puntos / celda), axis=0, return_inverse=True)[1].reshape(-1)
        suma = np.bincount(cual, peso)
        medio, centro = (np.column_stack([np.bincount(cual, peso * c) for c in x.T])
                         / suma[:, None] for x in (color, puntos))
        d, j = cKDTree(centro).query(faltan[i], k=np.arange(1, min(12, len(centro)) + 1))
        w = np.exp(-(d / np.maximum(d[:, :1], celda)) ** 2) * suma[j]
        salida[i] = (w[..., None] * medio[j]).sum(1) / w.sum(1)[:, None]
    return salida, lejos


def _por_tercios(altura: np.ndarray, color: np.ndarray) -> np.ndarray:
    """La mediana del color junto al cuello, en medio y en el borde: `(3, 3)`."""
    medio = np.median(color, axis=0)
    partes = [color[(altura >= a) & (altura < b)] for a, b in ((0, 1 / 3), (1 / 3, 2 / 3),
                                                              (2 / 3, np.inf))]
    return np.stack([np.median(p, axis=0) if len(p) >= 30 else medio for p in partes])


def _a_la_altura(tono: np.ndarray, altura: np.ndarray) -> np.ndarray:
    return np.column_stack([np.interp(altura, [1 / 6, 1 / 2, 5 / 6], tono[:, k])
                            for k in range(3)])
