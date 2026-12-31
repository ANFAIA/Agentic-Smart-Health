"""Qué diente es cada corona de una foto de lado, comprobado contra el escaneo.

Una foto de lado da una fila de coronas, y el escaneo dice qué dientes hay, dónde están y
cuánto miden. Aquí se mira el escaneo desde todas partes y se busca un sitio desde el que se
vea esa misma fila: los mismos bordes y los mismos altos.

**Por qué no basta con contar.** Hasta el 2026-12-31 la fila se casaba con una tabla de anchos
de catorce dientes, los tuviera el paciente o no. Donde falta uno, el color del de detrás se
quedaba con el número del que falta; y dos coronas que salen juntas en la foto corren un puesto
a todas las demás. Ver `docs/research/color-de-las-fotos.md`.

**Una fila vale si** (`lee_tira`):

- empieza en el diente que ha dicho una persona;
- sus coronas están donde las pone el escaneo, con menos de `ERROR_MAXIMO_MM` de media;
- empezando en cualquier otro diente, o con la foto dada la vuelta, cuadra claramente peor.

⚠️ **Lo que no puede saber.** Si la foto está en espejo y la persona dice lo que parece, solo se
nota cuando los dos lados de la boca son distintos: los de una boca simétrica se confunden. Por
eso el lado lo sigue diciendo una persona, y no la geometría.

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
GIROS = np.radians(np.arange(0, 360, 2))
DISTANCIAS_MM = (150.0, 200.0, 280.0, 450.0)

#: Una corona que asoma menos que esto detrás de otra es como si no se viera.
ASOMA_MM = 0.75
#: Menos vértices que estos no son una corona: es una mota de la segmentación.
MINIMO_VERTICES = 50

#: Con menos coronas que estas, casi cualquier fila encaja en algún sitio.
MINIMO_CORONAS = 6
#: Cuánto se puede apartar una corona de donde la pone el escaneo: lo que se le van los bordes
#: más lo que se le va el alto, de media y sin contar la peor. La peor no cuenta porque una
#: punta de la fila sale a menudo cortada por el encuadre.
ERROR_MAXIMO_MM = 1.2
#: Lo más que se descuenta a todas las coronas del escaneo por la encía que llevan etiquetada.
SOBRA_MM = 1.5
#: Cuántas veces peor tiene que cuadrar cualquier otra forma de leer la fila.
VENTAJA = 2.0
#: Cuántos dientes antes o después del que dijo la persona puede empezar la fila. La primera
#: corona de la foto suele verse de canto, y el programa no siempre la separa de la siguiente.
ANTES, DESPUES = 1, 2

#: De una corona vista de canto no se toma el color: se ve poco más de media, y el trozo de la foto
#: suele llevar también la de detrás.
VISTO_MINIMO = 0.6
#: Un trozo con menos de la mitad del alto de su corona no es la corona: es un resto.
ALTO_MINIMO = 0.5
#: Lo que se deja sin leer a cada lado de una corona: ahí empieza la de al lado.
ORILLA = 0.1


@dataclass(frozen=True)
class Vistas:
    """El escaneo visto desde cada sitio: dónde caen los bordes de cada corona y qué alto da."""

    piezas: list[int]
    """Las que hay en el escaneo, en el orden de `ARCO`."""
    bordes: np.ndarray
    """`(sitios, piezas, 2)` en mm, de izquierda a derecha. `nan` si desde ahí no se ve."""
    altos: np.ndarray
    """`(sitios, piezas)` en mm, con la perspectiva puesta."""
    anchos: np.ndarray
    """`(piezas,)`: lo más ancha que se llega a ver cada una."""


def _contorno(p: np.ndarray, paso: float = 0.1) -> np.ndarray:
    """El contorno de una corona vista desde arriba, con un punto cada `paso` mm."""
    from scipy.spatial import ConvexHull

    c = p[ConvexHull(p).vertices]
    largo = np.linalg.norm(np.roll(c, -1, 0) - c, axis=1)
    return np.vstack([
        a + (b - a) * np.arange(0.0, 1.0, paso / max(float(d), paso))[:, None]
        for a, b, d in zip(c, np.roll(c, -1, 0), largo, strict=True)
    ])


def mira_el_escaneo(posiciones: np.ndarray, etiquetas: np.ndarray, eje: np.ndarray,
                    paso: float = 0.25) -> Vistas:
    """Las coronas del escaneo vistas desde todas partes, a la altura de los dientes.

    `eje` es la dirección en que muerden los dientes, medida (`_eje_oclusal`).

    De cada diente se usa su trozo mayor: una mota suelta con su número movería el borde. Y el
    alto se queda en el de la tabla si pasa de ahí, porque las etiquetas se desbordan sobre la
    encía.
    """
    from analysis_agents.dental import altura_admitida
    from analysis_agents.identidad import componente_principal

    pos = np.asarray(posiciones, dtype=np.float64)
    etq = np.asarray(etiquetas).reshape(-1)
    eje = np.asarray(eje, dtype=np.float64) / np.linalg.norm(eje)
    a = np.linalg.svd(eje[None])[2][1]
    plano = np.stack([a, np.cross(eje, a)], axis=1)
    piezas = [f for f in ARCO if int((etq == f).sum()) >= MINIMO_VERTICES]
    if not piezas:
        vacia = np.zeros((0, 0))
        return Vistas([], vacia[..., None], vacia, np.zeros(0))
    coronas = [pos[componente_principal(pos, np.flatnonzero(etq == f))] for f in piezas]
    contornos = [_contorno(c @ plano) for c in coronas]
    centros = np.array([c.mean(0) for c in contornos])
    altos = np.array([
        min(float(np.subtract(*np.quantile(c @ eje, (0.99, 0.01)))), altura_admitida(f) or np.inf)
        for c, f in zip(coronas, piezas, strict=True)
    ])
    medio = centros.mean(0)
    puntos, centros = np.vstack(contornos) - medio, centros - medio
    quien = np.repeat(np.arange(len(piezas)), [len(c) for c in contornos])

    bordes = np.full((len(GIROS) * len(DISTANCIAS_MM), len(piezas), 2), np.nan)
    altos_vistos = np.zeros(bordes.shape[:2])
    sitio = 0
    for giro in GIROS:
        n = np.array([np.cos(giro), np.sin(giro)])  # hacia la cámara
        derecha = np.array([n[1], -n[0]])           # la derecha de la foto
        u, cerca = puntos @ derecha, puntos @ n
        for lejos in DISTANCIAS_MM:
            col = np.round(u * lejos / (lejos - cerca) / paso).astype(int)
            primera = int(col.min())
            # En cada columna de la foto se ve la corona que está más cerca.
            fondo = np.full((len(piezas), int(col.max()) - primera + 1), -np.inf)
            np.maximum.at(fondo, (quien, col - primera), cerca)
            visto = np.where(np.isfinite(fondo.max(0)), fondo.argmax(0), -1)
            for i in range(len(piezas)):
                suyas = np.flatnonzero(visto == i)
                if len(suyas) * paso >= ASOMA_MM:
                    bordes[sitio, i] = (np.array([suyas[0], suyas[-1] + 1]) + primera - 0.5) * paso
            altos_vistos[sitio] = altos * lejos / (lejos - centros @ n)
            sitio += 1
    with np.errstate(invalid="ignore"):
        anchos = np.nanmax(np.nan_to_num(bordes[..., 1] - bordes[..., 0], nan=0.0), axis=0)
    return Vistas(piezas, bordes, altos_vistos, anchos)


@dataclass(frozen=True)
class _Encaje:
    """La fila puesta sobre unas piezas seguidas, desde el sitio en que mejor cuadra."""

    error_mm: float
    bordes_px: np.ndarray
    """`(n, 2)`: dónde pone el escaneo cada corona en la foto."""
    visto: np.ndarray
    """`(n,)`: qué parte de su ancho se ve desde ahí."""
    alto: np.ndarray
    """`(n,)`: el alto del trozo entre el que le toca."""


def _encaja(vistas: Vistas, desde: int, bordes: np.ndarray, altos: np.ndarray) -> _Encaje | None:
    """La fila `bordes`, `altos` (en píxeles) leída como las piezas `desde`, `desde + 1`..."""
    n = len(altos)
    j = vistas.bordes[:, desde:desde + n].reshape(len(vistas.bordes), -1)
    # Desde detrás los dientes salen en el orden contrario, y desde muchos sitios no se ven todos.
    valen = np.flatnonzero(np.isfinite(j).all(1) & (np.diff(j, axis=1) > -1e-6).all(1))
    if not len(valen):
        return None
    j, y = j[valen], np.asarray(bordes, dtype=np.float64).ravel()
    # Queda saber la escala y dónde empieza: una recta. Con más peso a lo que ya cuadra, para que
    # una corona mal cortada no se lleve la recta detrás.
    peso = np.ones_like(j)
    for _ in range(6):
        total = peso.sum(1)
        mj, my = (peso * j).sum(1) / total, (peso * y).sum(1) / total
        dj = j - mj[:, None]
        escala = (peso * dj * (y - my[:, None])).sum(1) / (peso * dj ** 2).sum(1)
        escala = np.maximum(escala, 1e-6)
        puestos = escala[:, None] * dj + my[:, None]
        fuera = np.abs(y - puestos) / escala[:, None]
        peso = 1.0 / np.maximum(fuera, 0.15)
    tocan = vistas.altos[valen, desde:desde + n]
    miden = np.asarray(altos, dtype=np.float64) / escala[:, None]
    # Las etiquetas del escaneo se comen algo de encía, y entonces todas sus coronas salen más
    # altas que en la foto. Lo que les sobra a todas por igual no dice nada de qué diente es cada
    # una.
    de_mas = np.clip(np.median(tocan - miden, axis=1), 0.0, SOBRA_MM)
    # Topes: una corona imposible cuenta como mala, no como todas las demás juntas.
    error = (np.minimum(fuera.reshape(len(j), n, 2).mean(2), 3.0)
             + np.minimum(np.abs(miden - tocan + de_mas[:, None]), 4.0))
    media = np.sort(error, axis=1)[:, :-1].mean(1)
    m = int(media.argmin())
    lados = j[m].reshape(n, 2)
    return _Encaje(float(media[m]), puestos[m].reshape(n, 2),
                   (lados[:, 1] - lados[:, 0]) / vistas.anchos[desde:desde + n],
                   miden[m] / tocan[m])


def _errores(encajes: list[_Encaje | None]) -> np.ndarray:
    return np.array([np.inf if e is None else e.error_mm for e in encajes])


@dataclass(frozen=True)
class Tira:
    """Una fila de coronas con el diente de cada una."""

    coronas: list[tuple[int, np.ndarray]]
    """`(FDI, máscara)` de las que se ven bien. Las de canto y los restos no están."""
    dientes: np.ndarray
    """La foto con cada trozo de diente numerado, y 0 donde no hay ninguno."""
    error_mm: float


def _miden(etiquetas: np.ndarray, orden: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Los bordes `(n, 2)` y los altos `(n,)` de cada trozo, sin los píxeles sueltos."""
    lados = [np.quantile(np.flatnonzero((etiquetas == k).any(axis=0)), (0.02, 0.98))
             for k in orden]
    altos = [np.subtract(*np.quantile(np.flatnonzero((etiquetas == k).any(axis=1)), (0.98, 0.02)))
             for k in orden]
    return np.asarray(lados), np.asarray(altos)


def lee_tira(formas: dict[int, tuple[np.ndarray, list[int]]], vistas: Vistas,
             primera: int) -> Tira | str:
    """La fila con el diente de cada corona, o por qué no se puede saber.

    `formas` son las maneras de partir la fila (`mascara_foto.particiones`) y `primera`, el
    diente que una persona ha dicho que es la corona de más a la izquierda.
    """
    if primera not in vistas.piezas:
        return f"se dijo que empieza en la {primera}, y el escaneo no tiene esa pieza"
    dicha = vistas.piezas.index(primera)
    cerca = range(max(dicha - ANTES, 0), dicha + DESPUES + 1)
    leidas = []
    for n, (etiquetas, orden) in formas.items():
        sitios = range(len(vistas.piezas) - n + 1)
        if n < MINIMO_CORONAS or not sitios:
            continue
        lados, altos = _miden(etiquetas, orden)
        ancho = etiquetas.shape[1]
        rectas = [_encaja(vistas, i, lados, altos) for i in sitios]
        vueltas = [_encaja(vistas, i, (ancho - lados)[::-1, ::-1], altos[::-1]) for i in sitios]
        leidas.append((etiquetas, orden, rectas, _errores(rectas), _errores(vueltas)))
    en_espejo = min((float(v.min()) for *_, v in leidas), default=np.inf)
    valen = []
    for etiquetas, orden, rectas, error, espejo in leidas:
        k = int(error.argmin())
        otras = np.concatenate([np.delete(error, k), espejo[cerca.start:cerca.stop]])
        if (k in cerca and error[k] <= min(ERROR_MAXIMO_MM, en_espejo)
                and otras.min(initial=np.inf) >= VENTAJA * error[k]):
            valen.append((float(error[k]), k, rectas[k], etiquetas, orden))
    if not valen:
        # ⚠️ No se dice con qué diente cuadraría. Lo que da garantía es que la persona y el
        # escaneo digan lo mismo cada uno por su lado; soplárselo a la persona lo estropea.
        return ("la fila de coronas no cuadra con la del escaneo empezando por la "
                f"{primera}. Puede que empiece en otro diente, que la foto esté en espejo o que "
                "las coronas no se distingan bien unas de otras")
    error_mm, k, encaje, etiquetas, orden = min(valen, key=lambda x: x[0])
    assert encaje is not None
    coronas = []
    for i, trozo in enumerate(orden):
        if encaje.visto[i] < VISTO_MINIMO or encaje.alto[i] < ALTO_MINIMO:
            continue
        izq, der = encaje.bordes_px[i]
        orilla = ORILLA * (der - izq)
        # ⚠️ Solo lo que cae donde el escaneo pone esa corona. Si el trozo de la foto lleva
        # además un pedazo de la de al lado, ese pedazo se queda fuera.
        mascara = etiquetas == trozo
        mascara[:, :max(int(np.ceil(izq + orilla)), 0)] = False
        mascara[:, max(int(der - orilla), 0):] = False
        coronas.append((vistas.piezas[k + i], mascara))
    return Tira(coronas, etiquetas, error_mm)
