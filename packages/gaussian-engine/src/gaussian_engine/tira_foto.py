"""Qué diente es cada corona de una foto de lado, comprobado contra el escaneo.

De la foto se saca el contorno de la fila de arriba: por dónde va la encía y por dónde acaban los
dientes. El escaneo tiene ese mismo contorno, visto desde cualquier sitio y con el número de cada
corona. Aquí se busca el sitio desde el que los dos coinciden, y de ahí sale qué diente es cada
trozo de la foto.

**Por qué el contorno y no las coronas sueltas.** Hasta el 2026-12-31 la fila se partía en
coronas y se contaban sobre una tabla de catorce dientes, los tuviera el paciente o no: donde
falta uno, el color del de detrás se quedaba con el número del que falta. Casarla con las coronas
del escaneo tampoco bastó, porque la foto se parte mal a menudo. El contorno se lee casi sin error
y dice mucho más. Las dos medidas están en `docs/research/color-de-las-fotos.md`.

**Una fila vale si**, leída de cualquier otra forma o con la foto en espejo, se aparta del escaneo
claramente más (`lee_tira`). Además tiene que empezar en el diente que ha dicho una persona
(`tono_foto.tonos_de_fotos`).

⚠️ **Lo que no puede saber.** Si los dos lados de la boca son iguales, una foto en espejo cuadra
tan bien como la buena. Entonces ninguna de las dos da color.

Solo la arcada de arriba: es la única que `tono_foto` lee en una foto.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Las piezas de arriba en el orden en que se ven en una foto sin espejo: la derecha del
#: paciente a la izquierda. ⚠️ `sorted()` no vale: da 11, 12, ... 18, 21, ..., que empieza por
#: el incisivo, se va hasta la muela y salta de lado.
ARCO = (18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28)

#: Desde dónde se mira el escaneo: todo alrededor de la arcada, y de cerca a lejos.
GIROS = np.radians(np.arange(0, 360, 1))
DISTANCIAS_MM = (160.0, 220.0, 350.0)
#: Ancho de cada columna del contorno del escaneo.
PASO_MM = 0.5
#: De cada corona cuenta la cara que mira a la cámara. Lo que queda más atrás que esto son las
#: cúspides de dentro, y en la foto las tapan los dientes de abajo.
FONDO_MM = 4.0
#: Menos vértices que estos no son una corona: es una mota de la segmentación.
MINIMO_VERTICES = 50
#: Con más vértices que estos el contorno no mejora.
BASTANTES_VERTICES = 25_000

#: En cuántos sitios se compara el contorno, repartidos por el ancho de la fila.
MUESTRAS = 96
#: Lo que no cuenta a cada punta de la fila: son dientes vistos de canto, y ahí un grado de giro
#: mueve el contorno un milímetro.
PUNTA = 0.125
#: Cuánto pesa el cuello frente al borde. Menos, porque el borde lo da la forma del diente y el
#: cuello lo dan las etiquetas del escaneo, que se comen algo de encía donde el surco no se ve.
PESO_CUELLO = 0.3
#: Lo más arriba o abajo que puede estar la cámara, en radianes.
PICADO_MAXIMO = 0.4
#: Un punto que se aparta más que esto cuenta como si se apartara esto.
TOPE_MM = 2.0

#: Con menos coronas que estas, casi cualquier fila encaja en algún sitio.
MINIMO_CORONAS = 6
#: Cuántas veces peor tiene que cuadrar leída de otra forma, y con la foto en espejo. No hace falta
#: además un tope: una foto que no es de esta boca se aparta casi lo mismo se lea como se lea.
VENTAJA = 1.5

#: De una corona vista de canto no se toma el color: se ve poco, y con ella la de detrás.
VISTO_MINIMO = 0.6
#: Cuánto se puede apartar una corona suelta.
FUERA_MAXIMO_MM = 1.0
#: Lo más alta que puede ser la fila en la raya entre dos coronas, frente a la más baja de las dos.
MUESCA = 0.8
#: Lo que se deja sin leer a cada lado de una corona: ahí empieza la de al lado.
ORILLA = 0.1

#: Dónde cae cada muestra, de 0 a 1 a lo ancho de la fila, y cuánto pesa en el cuello y el borde.
_DONDE = (np.arange(MUESTRAS) + 0.5) / MUESTRAS
_PESO = np.where(np.abs(_DONDE - 0.5) < 0.5 - PUNTA, 1.0, 0.0) * np.array(
    [[PESO_CUELLO], [1 - PESO_CUELLO]])


@dataclass(frozen=True)
class Vistas:
    """El contorno de las coronas del escaneo desde cada sitio, en columnas de `PASO_MM`."""

    piezas: list[int]
    """Las que hay en el escaneo, en el orden de `ARCO`."""
    quien: np.ndarray
    """`(sitios, columnas)`: qué pieza se ve en cada columna, o -1."""
    alto: np.ndarray
    """`(sitios, 2, columnas)`: el cuello y el borde, en mm hacia abajo. `nan` si no hay."""
    fondo: np.ndarray
    """`(sitios, 2, columnas)`: cuánto se acercan a la cámara el cuello y el borde."""
    lados: np.ndarray
    """`(sitios, 2)`: la primera columna con diente y la siguiente a la última."""
    orden: np.ndarray
    """`(sitios,)`: si desde ahí los dientes se ven en el orden de `ARCO`. Desde detrás, no."""
    anchos: np.ndarray
    """`(piezas,)`: lo más ancha que se llega a ver cada una, en mm."""


def mira_el_escaneo(posiciones: np.ndarray, caras: np.ndarray, etiquetas: np.ndarray,
                    eje: np.ndarray) -> Vistas:
    """El contorno de las coronas del escaneo visto desde todas partes, a la altura de los dientes.

    `eje` es la dirección en que muerden los dientes, medida (`_eje_oclusal`).

    ⚠️ **Antes se limpian las etiquetas, solo para esto.** El modelo que las pone llama diente a
    parte de la encía, y el cuello saldría movido: donde hay surco se lleva a él. Y de cada diente
    se usa el trozo mayor, porque una mota suelta con su número también movería el contorno.
    """
    from analysis_agents.frontera import (
        COBERTURA_PLIEGUE_EXPERTO,
        FUERZA_PLIEGUE_EXPERTO,
        ancla_al_pliegue,
    )
    from analysis_agents.identidad import componente_principal

    pos = np.asarray(posiciones, dtype=np.float64)
    etq = np.asarray(etiquetas, dtype=np.int64).reshape(-1)
    etq, _ = ancla_al_pliegue(pos, np.asarray(caras, dtype=np.int64),
                              np.where(np.isin(etq, ARCO), etq, 0),
                              fuerza_minima=FUERZA_PLIEGUE_EXPERTO,
                              cobertura_minima=COBERTURA_PLIEGUE_EXPERTO)
    eje = np.asarray(eje, dtype=np.float64) / np.linalg.norm(eje)
    piezas = [f for f in ARCO if int((etq == f).sum()) >= MINIMO_VERTICES]
    sitios = len(GIROS) * len(DISTANCIAS_MM)
    if not piezas:
        nada = np.zeros((sitios, 0))
        return Vistas([], nada, nada[:, None], nada[:, None], np.zeros((sitios, 2), int),
                      np.zeros(sitios, bool), np.zeros(0))
    trozos = [componente_principal(pos, np.flatnonzero(etq == f)) for f in piezas]
    quien = np.repeat(np.arange(len(piezas)), [len(t) for t in trozos])
    salto = max(len(quien) // BASTANTES_VERTICES, 1)
    puntos, quien = pos[np.concatenate(trozos)][::salto], quien[::salto]
    a = np.linalg.svd(eje[None])[2][1]
    plano = np.stack([a, np.cross(eje, a)], axis=1)
    centros = np.array([(puntos[quien == i] @ plano).mean(0) for i in range(len(piezas))])
    medio = centros.mean(0)
    suelo, abajo, centros = puntos @ plano - medio, puntos @ eje, centros - medio
    abajo = abajo - np.median(abajo)

    mitad = int(np.linalg.norm(suelo, axis=1).max() * 1.4 / PASO_MM) + 2
    columnas = 2 * mitad + 1
    que = np.full((sitios, columnas), -1, dtype=np.int64)
    alto = np.full((sitios, 2, columnas), np.nan)
    fondo = np.full((sitios, 2, columnas), np.nan)
    lados = np.zeros((sitios, 2), dtype=np.int64)
    orden = np.zeros(sitios, dtype=bool)
    sitio = -1
    for giro in GIROS:
        n = np.array([np.cos(giro), np.sin(giro)])  # hacia la cámara
        u, cerca = suelo @ np.array([n[1], -n[0]]), suelo @ n
        # Las del otro lado de la boca dan la espalda: las tapan las de delante, y por un hueco
        # lo que se ve es encía.
        cara = (centros @ n >= -0.35 * np.linalg.norm(centros, axis=1))[quien]
        for distancia in DISTANCIAS_MM:
            sitio += 1
            aumento = distancia / (distancia - cerca)
            col = np.round(u * aumento / PASO_MM).astype(np.int64) + mitad
            # En cada columna se ve la corona que está más cerca, y de ella la cara de delante.
            delante = np.full((len(piezas), columnas), -np.inf)
            np.maximum.at(delante, (quien[cara], col[cara]), cerca[cara])
            visto = np.where(np.isfinite(delante.max(0)), delante.argmax(0), -1)
            suyo = np.flatnonzero(cara & (visto[col] == quien)
                                  & (cerca >= delante[quien, col] - FONDO_MM))
            y, z = abajo[suyo] * aumento[suyo], cerca[suyo] * aumento[suyo]
            por = np.lexsort((y, col[suyo]))
            c = col[suyo][por]
            corte = np.flatnonzero(np.diff(c)) + 1
            for k, puesto in enumerate((np.r_[0, corte], np.r_[corte - 1, len(c) - 1])):
                alto[sitio, k, c[puesto]] = y[por][puesto]
                fondo[sitio, k, c[puesto]] = z[por][puesto]
            # Una columna sin vértices entre dos que sí tienen es falta de puntos, no un hueco.
            for x in np.flatnonzero((visto[1:-1] < 0) & (visto[:-2] >= 0) & (visto[2:] >= 0)) + 1:
                visto[x] = visto[x - 1]
                alto[sitio, :, x] = alto[sitio, :, x - 1]
                fondo[sitio, :, x] = fondo[sitio, :, x - 1]
            que[sitio] = visto
            hay = np.flatnonzero(visto >= 0)
            lados[sitio] = hay[0], hay[-1] + 1
            pasos = np.diff(visto[hay])
            orden[sitio] = (pasos < 0).sum() <= 2 and pasos.sum() > 0
    anchos = PASO_MM * np.array([(que == i).sum(1).max() for i in range(len(piezas))])
    return Vistas(piezas, que, alto, fondo, lados, orden, anchos)


@dataclass(frozen=True)
class Contorno:
    """El contorno de la fila de dientes de una foto, en píxeles."""

    izquierda: int
    ancho: int
    alto: np.ndarray
    """`(2, MUESTRAS)`: la fila del cuello y la del borde en cada sitio, o `nan`."""

    def en_espejo(self) -> Contorno:
        return Contorno(self.izquierda, self.ancho, self.alto[:, ::-1])


def contorno(banda: np.ndarray) -> Contorno | None:
    """El contorno de `banda`, los píxeles que son diente de arriba."""
    hay = banda.sum(axis=0) >= 8
    x = np.flatnonzero(hay)
    if not len(x) or x[-1] - x[0] < MUESTRAS:
        return None
    izquierda, ancho = int(x[0]), int(x[-1] - x[0] + 1)
    trozo, hay = banda[:, izquierda:izquierda + ancho], hay[izquierda:izquierda + ancho]
    bordes = np.stack([trozo.argmax(axis=0), len(trozo) - trozo[::-1].argmax(axis=0)]).astype(float)
    bordes[:, ~hay] = np.nan
    medio = max(ancho // (2 * MUESTRAS), 1)
    alto = np.full((2, MUESTRAS), np.nan)
    for k, j in enumerate((_DONDE * ancho).astype(int)):
        cerca = bordes[:, max(j - medio, 0):j + medio + 1]
        if np.isfinite(cerca).any():
            alto[:, k] = np.nanmedian(cerca, axis=1)
    return Contorno(izquierda, ancho, alto)


@dataclass(frozen=True)
class Encaje:
    """La fila de la foto puesta encima del escaneo, desde el sitio en que mejor cuadra."""

    error_mm: float
    sitio: int
    ancho_mm: float
    columna: float
    """En qué columna del escaneo empieza la fila."""
    quien: np.ndarray
    """`(MUESTRAS,)`: qué pieza hay en cada sitio de la fila, o -1."""
    fuera_mm: np.ndarray
    """`(2, MUESTRAS)`: cuánto se aparta cada punto."""


def _compara(vistas: Vistas, foto: Contorno, sitio: np.ndarray, ancho: np.ndarray,
             columna: np.ndarray, vueltas: int, salto: int = 1,
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(error, piezas, cuánto se aparta cada punto)` de cada forma de poner la fila."""
    donde, cuenta = _DONDE[::salto], _PESO[:, ::salto]
    cual = np.round(columna[:, None] + donde * (ancho[:, None] / PASO_MM)).astype(np.int64)
    cual = np.clip(cual, 0, vistas.quien.shape[1] - 1)
    y = foto.alto[:, ::salto] * (ancho / foto.ancho)[:, None, None]
    caras = np.arange(2)[:, None]
    suyo = vistas.alto[sitio[:, None, None], caras, cual[:, None]]
    z = vistas.fondo[sitio[:, None, None], caras, cual[:, None]]
    sobra = y - suyo
    vale = np.isfinite(sobra)
    # Donde ni la foto ni el escaneo tienen diente, cuadran.
    falta = np.where(np.isnan(y) & np.isnan(suyo), 0.0, TOPE_MM)
    sobra, z = np.where(vale, sobra, 0.0), np.where(vale, z, 0.0)
    d = donde - 0.5
    peso = vale * cuenta
    m, b = np.empty((len(sitio), 3, 3)), np.empty((len(sitio), 3))
    for _ in range(vueltas):
        # Queda saber cuánto sube o baja la cámara, la altura y el ladeo: una recta en tres cosas.
        pz, pd = peso * z, peso * d
        for i, j, v in ((0, 0, pz * z), (0, 1, pz), (0, 2, pz * d), (1, 1, peso), (1, 2, pd),
                        (2, 2, pd * d)):
            m[:, i, j] = m[:, j, i] = v.sum((1, 2))
        m[:, range(3), range(3)] += 1e-6
        for i, v in enumerate((pz, peso, pd)):
            b[:, i] = (v * sobra).sum((1, 2))
        picado = np.clip(np.linalg.solve(m, b[..., None])[:, 0, 0], -PICADO_MAXIMO, PICADO_MAXIMO)
        resto = b[:, 1:] - m[:, 1:, 0] * picado[:, None]
        alto, ladeo = np.linalg.solve(m[:, 1:, 1:], resto[..., None])[..., 0].T
        fuera = np.abs(sobra - picado[:, None, None] * z - alto[:, None, None]
                       - ladeo[:, None, None] * d)
        # Con más peso a lo que ya cuadra: un trozo mal leído no se lleva la recta detrás.
        peso = vale * cuenta / np.maximum(fuera, 0.15)
    fuera = np.where(vale, np.minimum(fuera, TOPE_MM), falta)
    error = (fuera * cuenta).sum((1, 2)) / cuenta.sum()
    return error, vistas.quien[sitio[:, None], cual], fuera


def _en_medio(quien: np.ndarray) -> np.ndarray:
    """La pieza que queda en medio de cada fila, o la siguiente si ahí hay un hueco."""
    mitad = quien[:, quien.shape[1] // 2:]
    return mitad[np.arange(len(mitad)), (mitad >= 0).argmax(1)]


def encajes(vistas: Vistas, foto: Contorno) -> list[Encaje]:
    """Las mejores formas de leer la fila, de menos a más error. Una por cada pieza de en medio."""
    k = len(DISTANCIAS_MM)
    trozos = []
    for s in range(k // 2, len(vistas.quien), 2 * k):
        if not vistas.orden[s]:
            continue
        izq, der = vistas.lados[s]
        for mm in np.geomspace(28.0, 85.0, 56):
            if mm > (der - izq) * PASO_MM + 2:
                break
            x = np.arange(izq - 2, der - mm / PASO_MM + 2.1)
            trozos.append(np.stack([np.full(len(x), s), np.full(len(x), mm), x]))
    if not trozos:
        return []
    s_, a_, x_ = np.concatenate(trozos, axis=1)
    s_ = s_.astype(np.int64)
    error, medio = np.empty(len(s_)), np.empty(len(s_), dtype=np.int64)
    for i in range(0, len(s_), 2000):
        t = slice(i, i + 2000)
        error[t], quien, _ = _compara(vistas, foto, s_[t], a_[t], x_[t], 1, salto=2)
        medio[t] = _en_medio(quien)
    por_pieza = [np.flatnonzero(medio == p) for p in np.unique(medio[medio >= 0])]
    por_pieza = [i[np.argsort(error[i])[:3]] for i in por_pieza]
    salida = [min((_afina(vistas, foto, int(s_[j]), float(a_[j]), float(x_[j])) for j in i),
                  key=lambda e: e.error_mm) for i in por_pieza]
    return sorted(salida, key=lambda e: e.error_mm)


def _afina(vistas: Vistas, foto: Contorno, s: int, ancho: float, columna: float) -> Encaje:
    """El mejor encaje de los alrededores: otro giro, otra distancia, algo más ancha o corrida."""
    k = len(DISTANCIAS_MM)
    tres = np.array([-1.0, 0.0, 1.0])
    mejor: Encaje | None = None
    giro, mm, corre = 3, 0.03, 1.5
    while corre > 0.2:
        g = (s // k + (giro * tres).astype(np.int64)) % len(GIROS)
        ss, aa, xx = (v.ravel() for v in np.meshgrid(
            (g[:, None] * k + np.arange(k)).ravel(), ancho * (1 + mm * tres),
            columna + corre * tres, indexing="ij"))
        error, quien, fuera = _compara(vistas, foto, ss, aa, xx, 3)
        i = int(error.argmin())
        if mejor is None or error[i] < mejor.error_mm - 1e-3:
            s, ancho, columna = int(ss[i]), float(aa[i]), float(xx[i])
            mejor = Encaje(float(error[i]), s, ancho, columna, quien[i], fuera[i])
        else:
            giro, mm, corre = max(giro - 1, 1), mm / 2, corre / 2
    assert mejor is not None
    return mejor


@dataclass(frozen=True)
class Tira:
    """Una fila de coronas con el diente de cada una."""

    coronas: list[tuple[int, np.ndarray]]
    """`(FDI, máscara)` de las que se ven bien. Las de canto y las dudosas no están."""
    primeras: list[int]
    """Con cuál puede haber dicho una persona que empieza la fila. Si dijo otra, no vale."""
    error_mm: float


def lee_tira(banda: np.ndarray, vistas: Vistas) -> Tira | None:
    """La fila con el diente de cada corona, o `None` si no se puede saber.

    `banda` son los píxeles de la foto que son diente de arriba.
    """
    foto = contorno(banda)
    directas = [] if foto is None else encajes(vistas, foto)
    if foto is None or not directas:
        return None
    mejor = directas[0]
    otras = [e.error_mm for e in directas[1:] if (e.quien != mejor.quien).mean() > 0.5]
    vueltas = [e.error_mm for e in encajes(vistas, foto.en_espejo())]
    fila = list(dict.fromkeys(mejor.quien[mejor.quien >= 0].tolist()))
    if (len(fila) < MINIMO_CORONAS
            or min(otras + vueltas, default=np.inf) < VENTAJA * mejor.error_mm):
        return None
    # La persona dice la primera que se ve entera, y a su izquierda pueden asomar otras. Vale
    # cualquiera del principio de la fila, con un diente de margen a cada lado.
    entera = next((k for k, i in enumerate(fila) if _visto(vistas, mejor, i) >= VISTO_MINIMO), 0)
    hasta = fila[min(entera + 1, len(fila) - 1)]
    return Tira([(vistas.piezas[i], _mascara(banda, foto, mejor, i)) for i in fila
                 if _se_ve_bien(vistas, foto, mejor, i)],
                vistas.piezas[max(fila[0] - 1, 0):hasta + 1], mejor.error_mm)


def _visto(vistas: Vistas, encaje: Encaje, pieza: int) -> float:
    """Cuánto se ve de una pieza, de lo más ancha que se llega a ver."""
    mm = (encaje.quien == pieza).sum() / MUESTRAS * encaje.ancho_mm
    return float(mm / vistas.anchos[pieza])


def _se_ve_bien(vistas: Vistas, foto: Contorno, encaje: Encaje, pieza: int) -> bool:
    """Si de esa corona se puede tomar el color: se ve casi entera, cuadra y es una sola.

    ⚠️ **Lo último se mira en la foto.** Entre dos dientes la fila se estrecha: baja la encía por
    arriba y se abre un hueco por abajo. Si donde el escaneo pone el final de la corona la foto no
    se estrecha, esa raya cae en mitad de un diente: o la fila se ha corrido, o las etiquetas del
    escaneo cortan por donde no es.
    """
    j = np.flatnonzero(encaje.quien == pieza)
    alto = np.nan_to_num(foto.alto[1] - foto.alto[0], nan=0.0)
    cerca = max(round(MUESTRAS / encaje.ancho_mm), 1)  # 1 mm
    for k, vecina in ((j[0], j[0] - 1), (j[-1], j[-1] + 1)):
        if not 0 <= vecina < MUESTRAS:
            continue  # ahí acaba la fila
        entera = alto[j].max()
        if encaje.quien[vecina] >= 0:
            entera = min(entera, alto[encaje.quien == encaje.quien[vecina]].max())
        if alto[max(k - cerca, 0):k + cerca + 1].min() > MUESCA * entera:
            return False
    return bool(_visto(vistas, encaje, pieza) >= VISTO_MINIMO
                and encaje.fuera_mm[:, j].mean() <= FUERA_MAXIMO_MM)


def _mascara(banda: np.ndarray, foto: Contorno, encaje: Encaje, pieza: int) -> np.ndarray:
    """Los píxeles de una corona, sin los lados, que es donde empieza la siguiente."""
    j = np.flatnonzero(encaje.quien == pieza)
    izq, der = foto.izquierda + np.array([j[0], j[-1] + 1]) / MUESTRAS * foto.ancho
    orilla = ORILLA * (der - izq)
    mascara = banda.copy()
    mascara[:, :max(int(np.ceil(izq + orilla)), 0)] = False
    mascara[:, max(int(der - orilla), 0):] = False
    return mascara
