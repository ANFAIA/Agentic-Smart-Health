"""Color por PIEZA desde una foto clinica: que region de la foto es que diente.

El color tiene soporte REGIONAL —un valor por pieza y por tercio, como una guia VITA— y no
por punto. Tres consecuencias:

* **Es robusto.** La mediana de miles de pixeles de una corona aguanta un brillo especular
  y algun pixel de encia colado en el borde; un vertice suelto, no.
* **No hace falta saber desde donde se tomo la foto al milimetro**, solo reconocer cada
  corona. De eso se encarga `tira_foto`, contra el escaneo.
* **Una pieza que no se reconoce se queda sin color**, y se dice. Es una respuesta valida;
  el color del diente de al lado, no.

⚠️ **Esto es color medido, NO un tono certificado.** Medido sobre una lateral real, el `L*`
baja de 76,6 en el 11 a 61,2 en el 27 y eso no es que los molares sean mas oscuros: es el
flash cayendo hacia el fondo de la boca. Para un tono VITA haria falta una referencia gris
o una pestana de guia dentro del encuadre, y una serie clinica no la lleva. Para pintar el
gemelo vale —el fondo de la boca se ve mas oscuro de verdad—; para afirmar un tono, no.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from gaussian_engine.mascara_foto import _arco, es_radiografia, mascara_diente
from gaussian_engine.tira_foto import Tira, Vistas, lee_tira

# Cuantos pixeles se retiran desde la costura oclusal antes de partir la banda superior.
#
# La costura sale exacta, pero el pixel justo por encima de ella todavia lleva sombra de la
# linea de mordida. Se mide en pixeles de la imagen reducida porque es donde se hace todo
# el trabajo de mascara.
MARGEN_COSTURA_PX = 6

# Percentil de `L*` por encima del cual un pixel se descarta por brillo especular. El
# esmalte mojado devuelve el flash directo: eso es la camara, no el diente.
BRILLO_PCT = 90.0

# Minimo de pixeles para que una pieza o un tercio den un color. Por debajo, la mediana la
# decide el ruido y es mejor no declarar nada.
MINIMO_PIXELES = 60
MINIMO_POR_TERCIO = 30

# Alto, en pixeles de la imagen reducida, de la banda de mucosa que se muestrea justo por
# encima del cuello de cada corona. Ver `encia_contigua`.
BANDA_ENCIA_PX = 40
MINIMO_PIXELES_ENCIA = 200

# Cuantas coronas con sonda de encia hacen falta para estimar la caida del flash. Por
# debajo, la pendiente la decide el ruido y NO se corrige nada: se declara y se sigue.
MINIMO_CORONAS_SONDA = 4

# Valor de `lado_conocido` con el que una persona declara que una foto NO es una tira
# vestibular de la arcada que se esta procesando. Es 0 porque no hay FDI 0.
NO_ES_TIRA = 0

# Fraccion de pixeles de la corona que el rechazo de mucosa puede llegar a tirar. Si tira
# mas, lo que sobra no es contaminacion en el borde: es que la mascara no es esa corona, y
# entonces el rechazo no arregla nada y se deja el dato crudo.
RECHAZO_MAXIMO = 0.45



def _lab(rgb: np.ndarray) -> np.ndarray:
    """CIELAB completo. `mascara_foto._lab_a` solo devuelve `a*`, que aqui no basta."""
    s = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805],
                  [0.2126, 0.7152, 0.0722],
                  [0.0193, 0.1192, 0.9505]])
    xyz = lin @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16,
                     500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], axis=-1)


def rgb_de_lab(lab: np.ndarray) -> np.ndarray:
    """CIELAB -> sRGB de 0 a 255. Para pintar; el valor que se declara es el Lab."""
    L, a, b = np.asarray(lab, dtype=np.float64)
    fy = (L + 16) / 116
    f = np.array([fy + a / 500, fy, fy - b / 200])
    xyz = np.where(f > 0.206897, f ** 3, (f - 16 / 116) / 7.787)
    xyz = xyz * np.array([0.95047, 1.0, 1.08883])
    M = np.array([[3.2406, -1.5372, -0.4986],
                  [-0.9689, 1.8758, 0.0415],
                  [0.0557, -0.2040, 1.0570]])
    lin = np.clip(xyz @ M.T, 0.0, None)
    s = np.where(lin > 0.0031308, 1.055 * lin ** (1 / 2.4) - 0.055, 12.92 * lin)
    return np.clip(s * 255.0, 0, 255).astype(np.uint8)


def costura_oclusal(mascara: np.ndarray, luminancia: np.ndarray) -> np.ndarray:
    """Fila de la linea de mordida para cada columna. `(ancho,)`.

    En una lateral las dos arcadas salen pegadas y la mascara de diente las da como **una
    sola componente**, asi que hay que partirlas antes de poder hablar de piezas del
    maxilar. Donde los dientes de arriba muerden a los de abajo queda una linea oscura
    continua de lado a lado de la foto.

    Se busca como camino de coste minimo —una fila por columna, moviendose como mucho una
    fila por paso— con el coste igual a la luminancia dentro de la mascara y prohibitivo
    fuera del alcance vertical de esta. Asi el camino se queda pegado a la costura en vez
    de escaparse por la encia, que es mas clara.

    Medido sobre las cuatro laterales de un caso real: sale exacta en las cuatro, con el
    festoneado de la mordida y el escalon posterior incluidos.
    """
    alto, ancho = mascara.shape
    lum = np.asarray(luminancia, dtype=np.float64)
    # ⚠️ **El castigo por salir de la mascara tiene que ser MODESTO, y esto costo un bug.**
    # La linea de mordida es oscura, asi que el suelo de luminancia de `mascara_diente` la
    # deja FUERA de la mascara de diente. Con un castigo grande —se probo `max + 60`— el
    # camino prefiere cruzar por diente iluminado antes que por la costura, o sea que la
    # penalizacion prohibia exactamente lo que se estaba buscando. En fotos reales colaba
    # porque el surco cae en parte dentro de la mascara; en cuanto la mordida es nitida,
    # falla.
    #
    # Escapar por la encia ya lo impide el alcance vertical de la mascara columna a
    # columna. El castigo solo tiene que desempatar, y se escala a la propia imagen para
    # que no dependa de la exposicion.
    dentro = lum[mascara] if mascara.any() else lum.ravel()
    castigo = 0.25 * float(np.percentile(dentro, 95) - np.percentile(dentro, 5))
    coste = np.where(mascara, lum, lum + castigo)
    filas = np.arange(alto)[:, None]
    hay = mascara.any(axis=0)
    arriba = np.where(hay, mascara.argmax(axis=0), 0)
    abajo = np.where(hay, alto - 1 - mascara[::-1].argmax(axis=0), alto - 1)
    # ⚠️ **En las puntas de la fila la corona de arriba no suele tener otra debajo**, asi que
    # el limite de abajo es su propio borde. El camino entraba por donde empieza el diente y
    # bajaba en diagonal, partiendolo. Con sitio para pasar por debajo, no lo corta.
    con_diente = np.flatnonzero(hay)
    if len(con_diente):
        punta, fin = ancho // 14, int(con_diente[-1]) + 1
        for trozo in (slice(int(con_diente[0]), int(con_diente[0]) + punta),
                      slice(max(fin - punta, 0), fin)):
            abajo[trozo] = abajo[trozo].max(initial=0)
    coste = np.where((filas < arriba[None, :]) | (filas > abajo[None, :]), 1e6, coste)

    acumulado = coste.copy()
    de_donde = np.zeros((alto, ancho), dtype=np.int32)
    indices = np.arange(alto)
    for x in range(1, ancho):
        izquierda = np.roll(acumulado[:, x - 1], 1)
        izquierda[0] = 1e9
        derecha = np.roll(acumulado[:, x - 1], -1)
        derecha[-1] = 1e9
        tres = np.stack([izquierda, acumulado[:, x - 1], derecha])
        k = tres.argmin(axis=0)
        acumulado[:, x] = coste[:, x] + tres[k, indices]
        de_donde[:, x] = indices + (k - 1)
    y = np.zeros(ancho, dtype=np.int32)
    y[-1] = int(acumulado[:, -1].argmin())
    for x in range(ancho - 1, 0, -1):
        y[x - 1] = de_donde[y[x], x]
    return y


# Por encima de esta razon entre la luminancia de la costura y la del diente se considera
# que **no hay costura**: el camino de coste minimo existe siempre, pero si no hay una linea
# de mordida que seguir se ve obligado a pasar por diente iluminado.
#
# ⚠️ Es lo que separa una vista lateral de una OCLUSAL, y sin ello el color sale sin
# sentido: en una oclusal se ve la cara de mordida de frente, asi que **no existe un eje
# cervical-incisal** y partir la corona en tercios reparte bandas que no son nada. Medido
# sobre un caso real: la oclusal da 1,01 —su costura es tan clara como los dientes— y las
# cuatro vistas con eje dan 0,76 a 0,87.
COSTURA_MAXIMA = 0.95

# ⚠️ **Cuanto se le concede a la tabla de alturas antes de dejar de pintar corona.**
# Es un juicio DECLARADO, no una medida — el mismo criterio que la `TOLERANCIA` de
# `scripts/mide_segmentacion.py`, y por el mismo motivo: los valores de Wheeler son medias
# de poblacion, y el escaner entra un poco en el surco. A 1,3 una corona tendria que asomar
# un 30 % mas que la mayor de su tipo para que se le recorte el color.
MARGEN_ALTURA = 1.3


def costura_es_real(mascara: np.ndarray, luminancia: np.ndarray,
                    costura: np.ndarray) -> bool:
    """¿La costura encontrada es una linea de mordida, o el camino menos malo?

    ⚠️ **Necesario y NO suficiente.** Descarta la oclusal del maxilar —su costura sale tan
    clara como los dientes— pero **no** una oclusal de la arcada CONTRARIA: ahi el camino
    cruza por lengua y suelo de boca, que si son oscuros, y la herradura partida da una
    tira de coronas perfectamente creible. En un caso real la oclusal mandibular paso este
    filtro con 0,82 y daba trece coronas seguidas que se habrian emparejado con codigos del
    maxilar.

    Lo que lo cierra es lo de despues: una foto sin `lado_conocido` no aporta color, y una
    fila de coronas de la otra arcada no cuadra con las del escaneo (`tira_foto.lee_tira`).
    """
    lum = np.asarray(luminancia, dtype=np.float64)
    if not mascara.any():
        return False
    en_costura = float(np.median(lum[costura, np.arange(len(costura))]))
    en_diente = float(np.median(lum[mascara]))
    return en_diente > 0 and en_costura / en_diente < COSTURA_MAXIMA


def banda_superior(mascara: np.ndarray, costura: np.ndarray,
                   margen: int = MARGEN_COSTURA_PX) -> np.ndarray:
    """La arcada de arriba, retirada `margen` pixeles de la costura. Ver `MARGEN_COSTURA_PX`."""
    filas = np.arange(mascara.shape[0])[:, None]
    return mascara & (filas < (costura[None, :] - margen))


@dataclass(frozen=True)
class TonoPieza:
    """El color medido de una pieza, por tercios, y de que foto salio."""

    fdi: int
    lab: np.ndarray
    """(3, 3): cervical, medio e incisal, cada uno `L*a*b*`."""
    n_pixeles: int
    foto_sha256: str
    correccion: tuple[float, float, float] | None = None
    """La pendiente por canal con la que se descontó la iluminación, o `None` si no se
    pudo corregir. Ver `ajuste_de_iluminacion`. Viaja con la medida porque un tono
    corregido y uno crudo NO son comparables entre sí, y quien lee tiene que poder
    distinguirlos sin reconstruir cómo se calcularon."""

    @property
    def rgb(self) -> np.ndarray:
        """(3, 3) uint8, para pintar."""
        return np.stack([rgb_de_lab(v) for v in self.lab])


def _sha256(ruta: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for trozo in iter(lambda: f.read(1 << 20), b""):
            h.update(trozo)
    return h.hexdigest()


def _lineal(srgb: np.ndarray) -> np.ndarray:
    """sRGB 0-255 a luz lineal 0-1. La luz se multiplica; `L*` y sRGB, no."""
    v = np.asarray(srgb, dtype=np.float64) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _srgb(lineal: np.ndarray) -> np.ndarray:
    """La vuelta de `_lineal`, a 0-255."""
    v = np.clip(np.asarray(lineal, dtype=np.float64), 0.0, 1.0)
    g = np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)
    return np.clip(g, 0.0, 1.0) * 255.0


def encia_contigua(mascara: np.ndarray, dientes: np.ndarray,
                   lineal: np.ndarray) -> np.ndarray | None:
    """La mucosa pegada al cuello de UNA corona, en luz lineal. `(3,)` o `None`.

    ⚠️ **Es la tarjeta gris que la foto no lleva.** En una intraoral no hay referencia
    conocida en el encuadre, asi que el nivel absoluto de una corona es indistinguible de
    lo lejos que le llegase el flash. Pero la encia adherida SI es una superficie de color
    casi constante a lo largo de la arcada, esta a la misma distancia de la camara que el
    diente que toca y recibe la misma luz: sirve de sonda de iluminacion local.

    Se muestrea hacia el cuello —`y` menor, ver `HACIA_CERVICAL_SUPERIOR`— y solo donde no
    hay corona de nadie (`dientes`), para no medir el diente de al lado.
    """
    ys, xs = np.nonzero(mascara)
    if len(ys) == 0:
        return None
    techo = int(ys.min())
    banda = np.zeros_like(mascara)
    banda[max(0, techo - BANDA_ENCIA_PX):techo, int(xs.min()):int(xs.max()) + 1] = True
    banda &= ~dientes
    if int(banda.sum()) < MINIMO_PIXELES_ENCIA:
        return None
    pix = lineal[banda]
    claro = _lab(_srgb(pix))[:, 0]
    pix = pix[claro < np.percentile(claro, BRILLO_PCT)]
    return np.median(pix, axis=0)


def _theil_sen(x: np.ndarray, y: np.ndarray) -> float:
    """Pendiente robusta: la mediana de las pendientes de todos los pares.

    Con una docena de coronas y alguna con la sonda contaminada, un minimos cuadrados se
    va detras del punto malo; la mediana de pendientes no.
    """
    pend = [(y[j] - y[i]) / (x[j] - x[i])
            for i in range(len(x)) for j in range(i + 1, len(x))
            if abs(x[j] - x[i]) > 1e-6]
    return float(np.median(pend)) if pend else 0.0


# Cuanto mas roja que su corona tiene que ser una sonda para admitirse como mucosa, en `a*`.
#
# ⚠️ **La banda de encia se toma por geometria, y ahi arriba no siempre hay encia.** Se
# muestrea lo que queda por encima del cuello y no es corona de nadie: en una foto clinica
# eso puede ser un separador de plastico, un labio, el espejo o el fondo negro de la boca.
# Corregir una corona contra un separador blanco la deja con un color inventado y con toda
# la pinta de estar medido.
#
# ⚠️ **Y el criterio es DIRECCIONAL, no de dispersion.** El primer intento rechazaba las
# sondas que se apartaban mas de 3 MAD de las demas, y en el caso real tiro justo las dos
# buenas: la encia del 13 y la del 22 son papila, mas saturadas que la encia adherida
# (`a*` 36,1 y 31,2 frente a 25-30), no un separador. Rechazarlas dejaba esas dos piezas
# con el artefacto puesto y con la mucosa dentro de la muestra — peor que no filtrar nada.
# Lo que separa mucosa de no-mucosa no es apartarse de la media: es el SIGNO. Medido sobre
# el caso, las dieciseis sondas de encia estan entre 12,5 y 22,2 puntos de `a*` por encima
# de su corona; un plastico blanco, un espejo o el fondo estarian en cero o por debajo.
MARGEN_MUCOSA = 5.0


def sondas_de_mucosa(dientes: list[np.ndarray],
                     encias: list[np.ndarray]) -> np.ndarray:
    """Cuales de esas sondas son mucosa de verdad. `(n,)` de `bool`.

    Se compara en `a*` y no en `L*`: la claridad es justo lo que varia por la caida del
    flash —es el artefacto que se esta corrigiendo—, mientras que la mucosa es mas roja que
    el esmalte con cualquier luz. Ver `MARGEN_MUCOSA`.
    """
    if not encias:
        return np.zeros(0, bool)
    a_encia = _lab(_srgb(np.stack(encias)))[:, 1]
    a_diente = _lab(_srgb(np.stack(dientes)))[:, 1]
    return a_encia - a_diente >= MARGEN_MUCOSA


def ajuste_de_iluminacion(dientes: list[np.ndarray], encias: list[np.ndarray],
                          ) -> tuple[np.ndarray, np.ndarray] | None:
    """Referencia de encia y cuanto del diente predice la encia. `(ref, beta)` o `None`.

    ⚠️ **No se divide por la sonda, se le quita al diente solo lo que la sonda EXPLICA.**
    Dividir asume que la encia recibe exactamente la misma luz que el diente y nada mas, y
    es falso: la encia esta retraida respecto al plano vestibular y le entra sombra propia,
    asi que su rango es MAYOR que el del diente. Medido en un caso real: el diente recorre
    21,6 puntos de `L*` y la encia 24,8. Dividir por ella no aplana el degradado — lo
    invierte, y el molar mas oscuro sale como el diente mas claro de la boca.

    Lo que se hace es una regresion en log: `beta` es la pendiente de `log(diente)` contra
    `log(encia/ref)` por canal, y se resta `beta * log(encia/ref)`. `beta = 1` seria
    dividir; `beta = 0`, no tocar nada. Sale del dato —en ese mismo caso, 0,63 / 0,59 /
    0,69— y no de una constante elegida a mano.

    ⚠️ **Y esto tiene un coste que hay que declarar.** Un diente de verdad tambien se
    vuelve algo mas cromatico hacia atras, y esa parte va correlacionada con la posicion
    igual que la luz: al quitar la componente que la encia predice se va tambien un poco de
    ella. Se acepta porque la alternativa es dejar un artefacto de 21 puntos de `L*` que
    hace que el 21 salga blanco y el 27 marron siendo la misma boca.
    """
    if len(dientes) < MINIMO_CORONAS_SONDA:
        return None
    d = np.stack(dientes)
    e = np.stack(encias)
    ref = np.median(e, axis=0)
    beta = np.array([
        np.clip(_theil_sen(np.log(e[:, c] / ref[c]), np.log(d[:, c])), 0.0, 1.0)
        for c in range(3)
    ])
    return ref, beta


def _sin_mucosa(lab: np.ndarray, encia_lab: np.ndarray) -> np.ndarray:
    """Mascara de los pixeles que estan mas cerca del diente que de la encia, en `a*b*`.

    ⚠️ **Una mediana aguanta un pixel de encia, no un tercio de encia.** El docstring de
    `tono_por_tercios` dice que la mediana absorbe «algun pixel de encia colado en el
    borde», y es cierto mientras el blob sea la corona. Cuando la segmentacion se desborda
    sobre la mucosa —que es justo lo que hace en este caso, medido— entra mucha, y entonces
    la mediana se mueve: un canino salio con `a* 17,5` teniendo vecinos en `a* 7,2` y `7,4`.
    Eso no es un canino cromatico, es encia.

    Se separa por `a*b*` y no por `L*` a proposito: la iluminacion mueve sobre todo `L*`,
    asi que un umbral en claridad confundiria sombra con mucosa. En cromaticidad la encia y
    el esmalte estan lejos —`a*` 29 contra 8 en el caso medido— y la luz apenas los mueve.
    """
    centro = np.median(lab, axis=0)
    al_diente = np.linalg.norm(lab[:, 1:] - centro[1:], axis=1)
    a_la_encia = np.linalg.norm(lab[:, 1:] - encia_lab[1:], axis=1)
    return al_diente <= a_la_encia


@dataclass(frozen=True)
class _Lectura:
    """Una corona localizada en una foto, antes de saber con que luz se tomo.

    El color no se puede calcular en el mismo bucle que la localiza: la correccion de
    iluminacion se estima sobre todas las coronas de todas las fotos a la vez, asi que hace
    falta tenerlas todas antes de medir ninguna.
    """

    digest: str
    rgb: np.ndarray
    mascara: np.ndarray
    fdi: int
    encia: np.ndarray | None


def tonos_de_fotos(
    fotos: list[Path],
    vistas: Vistas | None,
    *,
    lado_conocido: dict[Path, int] | None = None,
) -> tuple[list[TonoPieza], list[str]]:
    """El color de cada pieza tomado de la foto que **mejor la ve**, y los motivos de gate.

    ⚠️ **Cada pieza se queda con la foto donde ocupa MAS PIXELES**, no con la primera ni
    con una media: un diente visto de frente y de cerca ocupa mas, y promediarlo con otra
    foto que lo ve de canto mezcla una medida buena con una estirada.

    ⚠️ **Una foto en la que no se sabe que diente es cada corona NO aporta color.** Hacen
    falta dos cosas que digan lo mismo: una persona y el escaneo.

    `lado_conocido` es lo que dice la persona: para cada foto, el codigo FDI de la primera
    corona que se ve ENTERA por la izquierda, o `NO_ES_TIRA`. Sin eso no hay color: los dos
    lados de la boca son un espejo, y una foto intraoral puede estar tomada con uno.

    `vistas` es lo que dice el escaneo (`tira_foto.mira_el_escaneo`), o `None` si no trae
    numero de diente. Que piezas hay sale de ahi, no de una lista de catorce.
    """
    lado_conocido = lado_conocido or {}
    mejor: dict[int, TonoPieza] = {}
    motivos: list[str] = []
    lecturas: list[_Lectura] = []
    piezas = [] if vistas is None else vistas.piezas
    if vistas is None:
        motivos.append(
            "color de las fotos: el escaneo no trae el numero de cada diente (`--fdi`), y sin "
            "el no se puede saber de que diente es cada color"
        )
    elif not piezas:
        motivos.append(
            "color de las fotos: el escaneo no tiene dientes de arriba, y en las fotos solo "
            "se lee la arcada de arriba"
        )
    for foto in fotos:
        if vistas is None or not piezas:
            break
        # ⚠️ Una periapical entre las fotos no es una foto a la que preguntarle el lado.
        if es_radiografia(foto):
            continue
        # El nombre del fichero no viaja: puede llevar datos del paciente.
        nombre = f"sha256:{_sha256(foto)[:16]}{foto.suffix}"
        primera = lado_conocido.get(foto)
        # ⚠️ **Una foto puede no servir, y eso tambien es una respuesta.** El gate pedia «de
        # que lado es» a dos fotos de un caso real que no eran vistas de lado de esta
        # arcada: una era de la CONTRARIA y la otra un primer plano de una sola pieza,
        # cuyas ocho «coronas» detectadas eran sus cuspides.
        if primera == NO_ES_TIRA:
            motivos.append(
                f"{nombre}: una persona ha dicho que no es una vista de lado de esta arcada, "
                "asi que no aporta color por pieza"
            )
            continue
        if primera is None:
            motivos.append(
                f"{nombre}: nadie ha dicho que diente es la primera corona que se ve entera por la "
                "izquierda. La foto sola no lo dice: los dos lados de la boca son un espejo, y "
                "puede estar tomada con uno. Hace falta que lo diga una persona (`--lado-foto`), o "
                "que diga que no es una vista de lado de la arcada de arriba. No aporta color"
            )
            continue
        if primera not in piezas:
            motivos.append(
                f"{nombre}: se dijo que empieza en la {primera}, y el escaneo no tiene esa pieza. "
                "No aporta color"
            )
            continue
        rgb, dientes, costura = dientes_de_la_foto(foto)
        tira = coronas_de_la_fila(dientes, costura, vistas)
        if tira is None or primera not in tira.primeras:
            # ⚠️ No se dice con que diente cuadraria. Lo que da garantia es que la persona y el
            # escaneo digan lo mismo cada uno por su lado; soplarselo a la persona lo estropea.
            motivos.append(
                f"{nombre}: la fila de dientes no cuadra con la del escaneo empezando por la "
                f"{primera}. Puede que empiece en otro diente, que la foto este en espejo o que el "
                "contorno de los dientes no se vea bien. No aporta color"
            )
            continue
        digest = _sha256(foto)
        lineal = _lineal(rgb)
        for fdi, mascara in tira.coronas:
            lecturas.append(_Lectura(
                digest=digest, rgb=rgb, mascara=mascara, fdi=fdi,
                encia=encia_contigua(mascara, dientes, lineal),
            ))

    # ── La caida del flash, estimada sobre TODAS las fotos a la vez ─────────
    #
    # ⚠️ **El ajuste es global y no por foto a proposito.** Cada foto ve media arcada y las
    # dos no comparten ninguna pieza, asi que ajustar una por su cuenta deja libre el nivel
    # de cada una y los dos lados quedan sin comparar entre si. Con una sola referencia de
    # encia para todo el caso, las dos mitades caen en la misma escala.
    candidatas = [c for c in lecturas if c.encia is not None]
    es_mucosa = sondas_de_mucosa(
        [np.median(_lineal(c.rgb[c.mascara]), axis=0) for c in candidatas],
        [c.encia for c in candidatas],  # type: ignore[misc]
    )
    descartadas = sorted({c.fdi for c, ok in zip(candidatas, es_mucosa, strict=True)
                          if not ok})
    validas_id = {id(c) for c, ok in zip(candidatas, es_mucosa, strict=True) if ok}
    con_sonda = [c for c in candidatas if id(c) in validas_id]
    ajuste = ajuste_de_iluminacion(
        [np.median(_lineal(c.rgb[c.mascara]), axis=0) for c in con_sonda],
        [c.encia for c in con_sonda],  # type: ignore[misc]
    )
    if ajuste is None:
        if lecturas:
            motivos.append(
                f"tono sin corregir de iluminacion: solo {len(con_sonda)} corona(s) de "
                f"{len(lecturas)} tienen mucosa contigua que muestrear y hacen falta "
                f"{MINIMO_CORONAS_SONDA}. Los colores declarados llevan dentro lo lejos "
                "que le llego el flash a cada pieza y NO son comparables entre si"
            )
    else:
        ref, beta = ajuste
        motivos.append(
            "tono corregido de iluminacion con la encia del propio paciente como "
            f"referencia ({len(con_sonda)} corona(s) con sonda de mucosa); se descuenta "
            "de cada pieza la parte que su encia contigua predice, con pendiente medida "
            f"{beta[0]:.2f}/{beta[1]:.2f}/{beta[2]:.2f} por canal. Quedan comparables "
            "entre si, pero el NIVEL absoluto sigue sin calibrar: la foto no lleva "
            "referencia gris"
        )
        if descartadas:
            motivos.append(
                "sonda de mucosa descartada por color: FDI "
                + ", ".join(str(f) for f in descartadas)
                + ". Lo que hay por encima de su cuello no tiene color de encia —un "
                "separador, un labio o el fondo de la boca—, asi que no sirve de "
                "referencia de iluminacion y esas piezas se declaran sin corregir"
            )
        sin_sonda = sorted({c.fdi for c in lecturas if c.encia is None} | set(descartadas))
        if sin_sonda:
            motivos.append(
                "sin sonda de mucosa: FDI "
                + ", ".join(str(f) for f in sin_sonda)
                + ". No tienen encia contigua visible en su foto, asi que su tono se "
                "declara SIN corregir y no es comparable con el de las demas piezas"
            )

    # ── Pase 2: el color de cada pieza, ya en la misma escala ───────────────
    for lect in lecturas:
        factor = None
        if ajuste is not None and lect.encia is not None and id(lect) in validas_id:
            ref, beta = ajuste
            factor = (ref / lect.encia) ** beta
        tercios = tono_por_tercios(lect.rgb, lect.mascara, HACIA_CERVICAL_SUPERIOR,
                                   factor=factor, encia=lect.encia)
        if tercios is None:
            continue
        n = int(lect.mascara.sum())
        if lect.fdi not in mejor or n > mejor[lect.fdi].n_pixeles:
            mejor[lect.fdi] = TonoPieza(
                fdi=lect.fdi, lab=tercios, n_pixeles=n, foto_sha256=lect.digest,
                correccion=None if factor is None else (float(beta[0]), float(beta[1]),
                                                        float(beta[2])),
            )
    # ⚠️ **Una pieza sin color medido tiene que DECIRSE.** Quien abre el contenedor ve
    # trece coronas con su color y una sin campo `color`, y no puede distinguir «no se
    # midio» de «se midio y salio gris»: lo unico que hay en el PLY para esa pieza es la
    # mediana de las demas. El motivo la nombra.
    sin_color = [f for f in piezas if f not in mejor]
    if fotos and not mejor:
        # ⚠️ **Ninguna foto aporta color, y eso hay que decirlo una vez y entero.** El aviso
        # de abajo se callaba cuando `mejor` estaba vacio —para no listar catorce piezas
        # cuando no se habia medido ninguna— y el resultado era un contenedor sin una sola
        # corona con color y sin ningun motivo que dijera por que.
        motivos.append(
            f"NINGUNA de las {len(fotos)} foto(s) aporta color por pieza: el contenedor no "
            "declara el color de ninguna corona y el campo gaussiano las pinta con el tono de "
            "respaldo, que NO es color del paciente. Los motivos de cada foto van arriba"
        )
    if sin_color and mejor:
        motivos.append(
            "sin color medido: FDI "
            + ", ".join(str(f) for f in sin_color)
            + ". Ninguna foto las ve de frente en una fila que cuadre con el escaneo, asi que "
            "el contenedor no declara su color y el campo gaussiano las pinta con la mediana de "
            "las coronas medidas, que NO es el color de esas piezas"
        )
    return [mejor[f] for f in sorted(mejor)], motivos


# La direccion al cuello dentro de la banda superior. **No es una suposicion**: la banda se
# construye cortando por encima de la costura oclusal, asi que el borde incisal es el lado
# que toca la costura —abajo— y el cuello el contrario. Sale de como se construyo la banda,
# no de la imagen.
#
# ⚠️ Se probo antes «la mitad con mas pixeles es la cervical» y acierta por el motivo
# equivocado: una corona es mas ESTRECHA por el cuello que por los contactos, y solo
# funcionaba porque la erosion de la costura recorta el borde incisal. Un acierto que
# depende de otro parametro no es un acierto.
HACIA_CERVICAL_SUPERIOR = (0.0, -1.0)


def tono_por_tercios(rgb: np.ndarray, mascara: np.ndarray,
                     hacia_cervical: tuple[float, float], *,
                     factor: np.ndarray | None = None,
                     encia: np.ndarray | None = None) -> np.ndarray | None:
    """`L*a*b*` por tercio cervical, medio e incisal. `(3, 3)` o `None`.

    **Por tercios y no un color por diente**, porque un diente no es de un color: se
    oscurece hacia el cuello y se vuelve translucido hacia el borde. Es como se toma el
    tono en clinica, y ademas da un degradado natural DENTRO de la pieza en vez de una
    mancha plana — sin necesidad de interpolar entre piezas, que es de donde salia el
    marron embarrado del visor.

    **Mediana y no media**: un pixel de encia colado en el borde del blob no mueve una
    mediana. **Y se tira el percentil `BRILLO_PCT` de `L*`** antes de nada.

    `hacia_cervical` es la direccion en la imagen que va del borde incisal al cuello. Se
    pasa medida y no supuesta.

    `factor` es la correccion de iluminacion de ESTA corona, en luz lineal y por canal (ver
    `ajuste_de_iluminacion`); `encia`, su sonda de mucosa, para rechazar los pixeles que no
    son diente (ver `_sin_mucosa`). Sin ellos la funcion mide lo mismo que antes, que es lo
    que pasa cuando la corona no tiene mucosa contigua que muestrear.
    """
    ys, xs = np.nonzero(mascara)
    if len(ys) < MINIMO_PIXELES:
        return None
    pix = np.asarray(rgb)[ys, xs]
    if factor is not None:
        pix = _srgb(_lineal(pix) * factor)
    lab = _lab(pix)
    sin_brillo = lab[:, 0] < np.percentile(lab[:, 0], BRILLO_PCT)
    if sin_brillo.sum() < MINIMO_POR_TERCIO * 3:
        return None
    lab = lab[sin_brillo]
    proy = (np.stack([xs, ys], axis=1).astype(np.float64)
            @ np.asarray(hacia_cervical, dtype=np.float64))[sin_brillo]
    if encia is not None:
        enc = encia if factor is None else encia * factor
        queda = _sin_mucosa(lab, _lab(_srgb(enc)[None])[0])
        # ⚠️ Tirar media corona no es limpiar un borde: si pasa, la mascara no es esta
        # pieza y el rechazo no arregla nada. Se deja el dato crudo y que lo vea el gate.
        if queda.mean() >= 1.0 - RECHAZO_MAXIMO and queda.sum() >= MINIMO_POR_TERCIO * 3:
            lab, proy = lab[queda], proy[queda]
    cortes = np.quantile(proy, [1 / 3, 2 / 3])
    # ⚠️ **De CERVICAL a INCISAL, y el orden importa mas de lo que parece.** `proy` crece
    # hacia el cuello, asi que la franja de proyeccion ALTA es la cervical: devolverlas en
    # el orden natural de los cortes da la lista al reves. Sin invertir aqui, un caso real
    # leia «a* 3,15 en cervical y 7,02 en incisal» —que contradice la anatomia, porque el
    # borde incisal es mas translucido y menos saturado— cuando el dato decia justo lo
    # contrario y bien. Un color por tercio sin saber que tercio es no vale para nada.
    franjas = [proy >= cortes[1],
               (proy >= cortes[0]) & (proy < cortes[1]),
               proy < cortes[0]]
    if any(f.sum() < MINIMO_POR_TERCIO for f in franjas):
        return None
    return np.stack([np.median(lab[f], axis=0) for f in franjas])


def dientes_de_la_foto(foto: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(rgb, qué píxeles son diente, fila de la línea de mordida en cada columna)`.

    Si la foto **no tiene eje cervical-incisal** —una oclusal— no hay dientes que medir: ver
    `COSTURA_MAXIMA`.
    """
    rgb, mascara, _ = mascara_diente(foto)
    arco = _arco(mascara)
    lum = np.asarray(rgb, dtype=np.float64).mean(axis=-1)
    costura = costura_oclusal(arco, lum)
    if not costura_es_real(arco, lum, costura):
        arco = np.zeros_like(arco)
    return rgb, arco, costura


def coronas_de_la_fila(dientes: np.ndarray, costura: np.ndarray, vistas: Vistas) -> Tira | None:
    """Que diente es cada corona de la fila de arriba (`tira_foto.lee_tira`), o `None`.

    Para saberlo se usa la fila entera; para el color se retira la sombra de la mordida.
    """
    tira = lee_tira(banda_superior(dientes, costura, margen=0), vistas)
    if tira is None:
        return None
    sin_sombra = banda_superior(dientes, costura)
    return replace(tira, coronas=[(fdi, m & sin_sombra) for fdi, m in tira.coronas])


def color_de_encia(fotos: list[Path]) -> np.ndarray | None:
    """`L*a*b*` de la mucosa, mediana sobre las fotos con eje cervical-incisal.

    ⚠️ **Tambien medido, y no es un detalle.** El marron embarrado que se ve en el visor
    sobre la encia vestibular no es un color de encia: es interpolacion tirando del vertice
    con color mas cercano, que ahi es una sombra interdental de la oclusal. Con un valor
    medido no hay nada que interpolar.

    ⚠️ **Es UN valor, y se probo a partirlo en dos.** La sospecha era que pintar el paladar
    con el color de la mucosa vestibular lo dejaba demasiado oscuro. Medido, no: paladar
    `L*55,4 a*24,6 b*23,8` contra vestibular `L*52,9 a*23,6 b*24,8`, **ΔE 2,9** — el umbral
    de lo que un ojo distingue. El paladar ES de ese color bajo el flash.

    ⚠️ Y por el camino se cayo la medida que motivaba el reparto. Tomar «lo que queda
    dentro de la herradura» como los huecos que el rellenado deja **no da el paladar**: la
    herradura esta abierta por detras, asi que el paladar conecta con el exterior y nunca
    queda encerrado. Sobre la oclusal de un caso real eso devolvia 65 fragmentos de 1.460
    px —huecos interproximales— y un ΔE de 15,4 que no era de ninguna mucosa. El paladar de
    verdad sale de la envolvente CONVEXA del arco menos los dientes: 464.000 px, 1,6 veces
    el area del propio arco.
    """
    from scipy import ndimage

    muestras = []
    for foto in fotos:
        try:
            rgb, mascara, _ = mascara_diente(foto)
        except Exception:  # noqa: BLE001 - una radiografia o un fichero que no abre
            continue
        arco = _arco(mascara)
        lum = np.asarray(rgb, dtype=np.float64).mean(axis=-1)
        if not arco.any() or not costura_es_real(arco, lum, costura_oclusal(arco, lum)):
            continue
        # La mucosa esta pegada al arco pero fuera de la mascara de diente.
        cerca = ndimage.binary_dilation(arco, np.ones((25, 25))) & ~mascara
        if cerca.sum() < MINIMO_PIXELES:
            continue
        lab = _lab(np.asarray(rgb)[cerca])
        lab = lab[lab[:, 0] < np.percentile(lab[:, 0], BRILLO_PCT)]
        if len(lab) >= MINIMO_PIXELES:
            muestras.append(np.median(lab, axis=0))
    return np.median(np.stack(muestras), axis=0) if muestras else None


def tonos_prestados(etiquetas: np.ndarray, tonos: list[TonoPieza]) -> list[TonoPieza]:
    """El tono con el que se pinta cada diente del escaneo que no tiene color medido.

    Es la mediana de las coronas medidas, tercio a tercio. No es el color de ese diente, pero
    si se le parece mas que el tono general de las fotos, que salia mas blanco: tapando una a
    una las coronas medidas, la diferencia baja a la mitad.
    """
    if not tonos:
        return []
    mediana = np.median(np.stack([t.lab for t in tonos]), axis=0)
    medidas = {0, *(t.fdi for t in tonos)}
    return [TonoPieza(int(f), mediana, n_pixeles=0, foto_sha256="")
            for f in np.unique(etiquetas) if int(f) not in medidas]


def pinta_malla(posiciones: np.ndarray, etiquetas: np.ndarray,
                tonos: list[TonoPieza], encia: np.ndarray | None,
                eje_oclusal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`(rgb por vertice, mascara de lo que quedo medido)`.

    Cada vertice recibe el color de SU pieza, interpolado entre los tres tercios a lo
    largo del eje oclusal — un degradado **dentro** de la corona, guiado por la anatomia.

    ⚠️ Esto sustituye a interpolar entre vertices vecinos, que es de donde salia el color
    raro: un vertice sin medida heredaba el del vertice medido mas cercano, y en la cara
    vestibular ese vecino es una sombra interdental de la foto oclusal. Aqui un vertice sin
    pieza reconocida no hereda de un vecino cualquiera: se queda sin declarar, y quien
    pinta decide que hacer con el.

    ⚠️ **Y el color de una pieza no se pinta mas alla de la altura de corona de tabla.**
    Esto no es cosmetica: la segmentacion etiqueta como diente el **70,2 %** de la malla
    cuando un experto etiqueta el 53,9 %, y en el caso real **11.800 vertices** con codigo
    FDI caen por debajo del arranque de las coronas. Sin cota pasaban dos cosas a la vez,
    las dos malas:

    - encia y paladar se pintaban con el tono de la pieza que los reclamo, y el modelo salia
      como un mosaico de colores — cada parche del color del diente que se lo llevo;
    - y los tres tercios se repartian sobre esa altura falsa, asi que el degradado
      **dentro** de la corona tambien salia mal: el «cervical» de un 27 que baja veinte
      milimetros por el paladar se estiraba sobre trece milimetros de encia.

    Lo que queda por debajo de la cota se pinta con el color de ENCIA, que tambien es
    medido. No se inventa nada: la cota solo dice donde NO se puede afirmar color de corona.
    """
    pos = np.asarray(posiciones, dtype=np.float64)
    etq = np.asarray(etiquetas)
    eje = np.asarray(eje_oclusal, dtype=np.float64)
    eje = eje / max(float(np.linalg.norm(eje)), 1e-12)
    rgb = np.zeros((len(pos), 3), np.uint8)
    medido = np.zeros(len(pos), bool)

    if encia is not None:
        rgb[etq == 0] = rgb_de_lab(np.asarray(encia))
        medido[etq == 0] = True

    from analysis_agents.dental import altura_admitida

    for tono in tonos:
        suyos = etq == tono.fdi
        if not suyos.any():
            continue
        idx = np.flatnonzero(suyos)
        altura = pos[idx] @ eje
        hi = float(altura.max())
        cota = altura_admitida(tono.fdi)
        suelo = float(altura.min()) if cota is None else max(
            float(altura.min()), hi - MARGEN_ALTURA * cota
        )
        corona = altura >= suelo
        if not corona.any():
            continue
        # Lo que la etiqueta reclama por debajo de la cota NO puede ser corona. Se queda
        # con el color de encia, que es medido, en vez de con el de la pieza.
        if encia is not None and not corona.all():
            rgb[idx[~corona]] = rgb_de_lab(np.asarray(encia))
            medido[idx[~corona]] = True

        idx, altura = idx[corona], altura[corona]
        lo = float(altura.min())
        # 0 en el cuello, 1 en el borde: el eje oclusal apunta a oclusal, o sea al borde.
        t = np.zeros_like(altura) if hi - lo < 1e-9 else (altura - lo) / (hi - lo)
        canales = [np.interp(t, [0.0, 0.5, 1.0], tono.lab[:, c]) for c in range(3)]
        lab = np.stack(canales, axis=1)
        rgb[idx] = np.stack([rgb_de_lab(v) for v in lab])
        medido[idx] = True
    return rgb, medido
