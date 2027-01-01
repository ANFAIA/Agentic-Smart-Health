"""El color de una foto es del diente que dice, o no es de ninguno.

La boca de estas pruebas es inventada: catorce coronas con forma de barril puestas sobre un arco. De
ella salen el escaneo y las fotos, así que se sabe qué diente hay en cada píxel.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest
from gaussian_engine.tira_foto import Tira, Vistas, lee_tira, mira_el_escaneo
from gaussian_engine.tono_foto import NO_ES_TIRA, rgb_de_lab, tonos_de_fotos

# Del incisivo central a la segunda muela, en mm: lo ancha y lo alta que es cada corona, cuánto le
# falta para llegar a la altura en que muerden las demás, y lo honda que es. Las tres primeras, en
# cada lado: ninguna boca es igual por los dos.
ANCHOS = {1: (8.5, 6.5, 7.5, 7.0, 6.8, 10.2, 9.4), 2: (8.9, 6.0, 7.9, 6.6, 7.3, 9.8, 9.9)}
ALTOS = {1: (10.5, 9.2, 10.2, 8.6, 8.0, 7.4, 7.0), 2: (9.7, 10.3, 9.5, 9.8, 8.6, 8.0, 7.6)}
BORDES = {1: (0.0, 0.8, 0.0, 0.3, 0.5, 0.4, 0.9), 2: (0.6, 0.1, 1.0, 0.0, 0.0, 1.2, 0.5)}
FONDOS = (4.0, 4.0, 6.0, 7.0, 7.0, 8.0, 8.0)
EJE = np.array([0.0, 0.0, -1.0])
IZQUIERDA, DERECHA = -50, 50


class Corona(NamedTuple):
    centro: np.ndarray
    t: np.ndarray
    """La dirección del arco."""
    fuera: np.ndarray
    """Hacia el labio o la mejilla."""
    ancho: float
    fondo: float
    alto: float
    borde: float


Boca = dict[int, Corona]


def _boca(*faltan: int, simetrica: bool = False) -> Boca:
    """Las coronas de arriba, con el hueco donde falta una."""
    a = np.linspace(0, np.pi / 2, 5000)
    x, y = 28 * np.sin(a), 48 * (np.cos(a) - 1)  # media elipse: la arcada
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    boca = {}
    for cuadrante, lado in ((1, 1), (2, -1)):
        como = 1 if simetrica else cuadrante
        hasta = 0.0
        for n, ancho in enumerate(ANCHOS[como]):
            i = int(np.searchsorted(s, hasta + ancho / 2))
            hasta += ancho
            t = np.array([lado * (x[i + 1] - x[i]), y[i + 1] - y[i]])
            t /= np.linalg.norm(t)
            if 10 * cuadrante + n + 1 not in faltan:
                boca[10 * cuadrante + n + 1] = Corona(
                    np.array([lado * x[i], y[i]]), t, lado * np.array([-t[1], t[0]]),
                    ancho, FONDOS[n], ALTOS[como][n], BORDES[como][n])
    return boca


def _talle(altura: np.ndarray | float) -> np.ndarray:
    """Lo ancha que es una corona a cada altura: 0 es el borde que muerde y 1, el cuello."""
    return np.interp(altura, [0, 0.1, 0.35, 0.7, 0.9, 1], [0.7, 0.92, 1.0, 0.85, 0.55, 0.15])


# Las alturas de los anillos de vértices: los de la corona y, desde el cuello, los de su encía, que
# vuelve a abrirse.
CORONA = np.r_[np.linspace(0, 0.9, 16), 0.93, 0.96, 0.98, 1.0]
ENCIA = np.linspace(1.05, 1.4, 8)
VUELTA = 50


def _escaneo(boca: Boca, sobra: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Los vértices en mm, las caras y el diente de cada vértice. `sobra` son los anillos de encía
    que las etiquetas llaman diente."""
    a, j = np.linspace(0, 2 * np.pi, VUELTA, endpoint=False), np.arange(VUELTA)
    alturas = np.r_[CORONA, ENCIA]
    talle = np.r_[_talle(CORONA), np.interp(ENCIA, [1, ENCIA[-1]], [0.15, 1.05])]
    puntos, caras = [], []
    for n, (fdi, c) in enumerate(boca.items()):
        gira = 1 if fdi < 20 else -1  # para que las caras miren hacia fuera en los dos lados
        for k, h in enumerate(alturas):
            borde = c.centro + talle[k] * (np.cos(a)[:, None] * c.ancho / 2 * c.t
                                           + gira * np.sin(a)[:, None] * c.fondo / 2 * c.fuera)
            puntos.append(np.c_[borde, np.full(VUELTA, c.borde + h * c.alto)])
            if k:
                este = (n * len(alturas) + k) * VUELTA + np.c_[j, (j + 1) % VUELTA]
                caras += [np.c_[este[:, ::-1], este[:, 0] - VUELTA],
                          np.c_[este - VUELTA, este[:, 1]]]
    de_diente = np.arange(len(alturas)) < len(CORONA) + sobra
    return (np.vstack(puntos), np.vstack(caras),
            np.repeat(np.outer(list(boca), de_diente).ravel(), VUELTA))


def _foto(boca: Boca, giro: float, px: float = 6.0, lejos: float = 250.0) -> np.ndarray:
    """Qué diente se ve en cada píxel desde `giro` grados: 0 es de frente y 90, desde la derecha.

    Se pinta de lejos a cerca, y así lo de delante tapa lo de detrás. Las del otro lado de la boca,
    vistas por dentro, no salen: en una foto quedan a oscuras.
    """
    g = np.radians(giro)
    hacia_la_camara, derecha = np.array([np.sin(g), np.cos(g)]), np.array([-np.cos(g), np.sin(g)])
    medio = np.mean([c.centro for c in boca.values()], axis=0)
    vistas = []
    for fdi, c in boca.items():
        if c.fuera @ hacia_la_camara < -0.2:
            continue
        cerca = float((c.centro - medio) @ hacia_la_camara)
        escala = px * lejos / (lejos - cerca)
        media = np.hypot(c.ancho / 2 * (c.t @ derecha), c.fondo / 2 * (c.t @ hacia_la_camara))
        vistas.append((cerca, fdi, (c.centro - medio) @ derecha * escala, media * escala, escala))
    izq = min(u - m for _, _, u, m, _ in vistas) - 3 * px
    u_px = np.arange(int(max(u + m for _, _, u, m, _ in vistas) + 3 * px - izq)) + izq
    quien = np.zeros((int(15 * px), len(u_px)), int)
    for _, fdi, u, m, escala in sorted(vistas):
        c = boca[fdi]
        for fila in range(int(c.alto * escala)):
            quien[-1 - fila - int(c.borde * escala),
                  np.abs(u_px - u) <= m * _talle(fila / (c.alto * escala))] = fdi
    return quien


def _lee(quien: np.ndarray, vistas: Vistas) -> Tira | None:
    return lee_tira(quien > 0, vistas)


def _bien(tira: Tira | None, quien: np.ndarray) -> list[int]:
    """Los dientes con color, comprobando que cada uno se ha leído encima de él mismo."""
    assert tira is not None
    for fdi, mascara in tira.coronas:
        assert mascara.any() and (quien[mascara] == fdi).mean() > 0.8, fdi
    return [fdi for fdi, _ in tira.coronas]


def _mira(boca: Boca) -> Vistas:
    return mira_el_escaneo(*_escaneo(boca), EJE)


@pytest.fixture(scope="module")
def entera() -> Vistas:
    return _mira(_boca())


# --- de qué diente es cada corona ------------------------------------------------------------- #
@pytest.mark.parametrize("giro,ve,primera,no_vale", [
    (IZQUIERDA, {22, 23, 24, 25, 26}, 21, {17, 24}),
    (DERECHA, {16, 15, 14, 13, 12, 11}, 17, {14, 27}),
])
def test_cada_corona_es_su_diente(
    entera: Vistas, giro: int, ve: set[int], primera: int, no_vale: set[int]
) -> None:
    quien = _foto(_boca(), giro)
    tira = _lee(quien, entera)
    assert ve <= set(_bien(tira, quien))
    # Y la persona tiene que decir un diente del principio de la fila.
    assert tira is not None and primera in tira.primeras and not no_vale & set(tira.primeras)


@pytest.mark.parametrize("falta,giro", [
    (26, IZQUIERDA), (24, IZQUIERDA), (16, DERECHA), (12, DERECHA),
])
def test_donde_falta_un_diente_no_hereda_su_numero_el_de_detras(falta: int, giro: int) -> None:
    """⚠️ Es el fallo de antes: repartía los números contando, como si no faltara ninguno. Con un 26
    de menos, el color del 27 se escribía en el 26."""
    boca = _boca(falta)
    quien = _foto(boca, giro)
    leidos = _bien(_lee(quien, _mira(boca)), quien)
    assert falta not in leidos and falta + 1 in leidos and len(leidos) >= 4


def test_una_corona_que_apenas_se_ve_no_da_color(entera: Vistas) -> None:
    """El 12 asoma de canto detrás del 11, y la mayor parte de su trozo de foto es de otro."""
    quien = _foto(_boca(), -44)
    leidos = _bien(_lee(quien, entera), quien)
    assert 12 in quien and not {11, 12} & set(leidos) and {22, 23, 24} <= set(leidos)


def test_la_encia_que_llevan_las_etiquetas_no_estorba() -> None:
    """El modelo que numera el escaneo llama diente a parte de la encía. Si se ve el surco, el
    contorno se lee desde ahí."""
    quien = _foto(_boca(), IZQUIERDA)
    vistas = mira_el_escaneo(*_escaneo(_boca(), sobra=5), EJE)
    assert {22, 23, 24, 25, 26} <= set(_bien(_lee(quien, vistas), quien))


def test_el_diente_que_no_cuadra_se_queda_sin_color_y_los_demas_no() -> None:
    otro_23 = {f: c._replace(alto=c.alto + 4.0 * (f == 23)) for f, c in _boca().items()}
    quien = _foto(_boca(), IZQUIERDA)
    leidos = _bien(_lee(quien, _mira(otro_23)), quien)
    assert 23 not in leidos and {22, 24, 25, 26} <= set(leidos)


def test_si_el_escaneo_corta_un_diente_por_la_mitad_no_hay_color_de_el(entera: Vistas) -> None:
    """La raya entre el 24 y el 25 cae en mitad del 25, donde la foto no se estrecha: lo que el
    escaneo llama 24 lleva medio 25, y lo que llama 25, solo el otro medio."""
    puntos, caras, etiquetas = _escaneo(_boca())
    c = _boca()[25]
    medio = (etiquetas == 25) & ((puntos[:, :2] - c.centro) @ c.t < 0)
    etiquetas = np.where(medio, 24, etiquetas)
    quien = _foto(_boca(), IZQUIERDA)
    leidos = _bien(_lee(quien, mira_el_escaneo(puntos, caras, etiquetas, EJE)), quien)
    assert not {24, 25} & set(leidos) and {22, 23, 26} <= set(leidos)


# --- cuándo no se sabe ------------------------------------------------------------------------ #
@pytest.mark.parametrize("giro", [IZQUIERDA, DERECHA, 0])
def test_en_espejo_o_del_reves_no_hay_color(entera: Vistas, giro: int) -> None:
    """⚠️ La postura de la cámara que había antes daba por buenas las dos."""
    quien = _foto(_boca(), giro)
    assert _lee(quien[:, ::-1], entera) is None
    assert _lee(quien[::-1, ::-1], entera) is None


def test_si_los_dos_lados_son_iguales_no_se_sabe_si_esta_en_espejo() -> None:
    boca = _boca(simetrica=True)
    quien = _foto(boca, IZQUIERDA)
    vistas = _mira(boca)
    assert _lee(quien, vistas) is None and _lee(quien[:, ::-1], vistas) is None


def test_con_pocas_coronas_no_se_sabe(entera: Vistas) -> None:
    quien = _foto(_boca(), IZQUIERDA)
    assert _lee(np.where(np.isin(quien, (23, 24, 25, 26, 27)), quien, 0), entera) is None


def test_una_foto_sin_dientes_de_arriba_no_dice_nada(entera: Vistas) -> None:
    assert _lee(np.zeros((90, 400), int), entera) is None


def test_solo_se_mira_la_arcada_de_arriba() -> None:
    puntos, caras, etiquetas = _escaneo(_boca())
    abajo = mira_el_escaneo(puntos, caras, np.where(etiquetas, etiquetas + 20, 0), EJE)
    assert abajo.piezas == [] and _lee(_foto(_boca(), IZQUIERDA), abajo) is None


def test_una_mota_suelta_no_mueve_el_contorno_de_su_diente(entera: Vistas) -> None:
    """La segmentación deja a veces un puñado de vértices con el número de otro diente."""
    puntos, caras, etiquetas = _escaneo(_boca())
    sucias = etiquetas.copy()
    sucias[np.flatnonzero(etiquetas == 26)[:30]] = 21
    vistas = mira_el_escaneo(puntos, caras, sucias, EJE)
    del_21 = entera.quien == entera.piezas.index(21)
    cambia = np.abs(vistas.alto - entera.alto)[:, 0][del_21]
    assert np.quantile(cambia, 0.95) < 0.2


# --- de la foto al color de cada diente ------------------------------------------------------- #
def _lab(fdi: int) -> np.ndarray:
    """El esmalte de cada diente: todos igual de claros, y cada uno más amarillo que el anterior."""
    return np.array([76.0, 4.0, 3.0 + 2.2 * (7 * (fdi // 10 - 1) + fdi % 10)])


def _jpg(ruta: Path, boca: Boca, giro: float, px: float = 11.0) -> Path:
    """La foto en color: la fila de arriba, la línea de la mordida y una de abajo, sobre encía."""
    from PIL import Image

    quien = _foto(boca, giro, px)
    img = np.empty((int(24 * px), quien.shape[1], 3), np.uint8)
    img[:] = (196, 92, 92)
    hay = np.flatnonzero((quien > 0).any(axis=0))
    for x in range(hay[0], hay[-1] + 1):
        # Los de abajo llegan hasta los de arriba, y entre unos y otros queda la sombra.
        diente = np.flatnonzero(quien[:, x])
        muerde = int(diente[-1]) + 1 if len(diente) else len(quien)
        img[muerde:muerde + 3, x] = (30, 20, 20)
        img[muerde + 3:len(quien) + int(6 * px), x] = rgb_de_lab(np.array([74.0, 4.0, 18.0]))
    for fdi in boca:
        img[:len(quien)][quien == fdi] = rgb_de_lab(_lab(fdi))
    ruido = np.random.default_rng(7).integers(-4, 5, img.shape)
    Image.fromarray(np.clip(img + ruido, 0, 255).astype(np.uint8)).save(ruta, quality=95)
    return ruta


@pytest.fixture(scope="module")
def sin_el_15(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Vistas]:
    boca = _boca(15)
    return _jpg(tmp_path_factory.mktemp("fotos") / "lado.jpg", boca, giro=60), _mira(boca)


def _de_quien(lab: np.ndarray) -> int:
    """El diente que está pintado de ese color."""
    return min(_boca(), key=lambda f: float(np.linalg.norm(lab - _lab(f))))


def test_cada_tono_es_el_de_su_diente(sin_el_15: tuple[Path, Vistas]) -> None:
    """⚠️ Con esta misma foto, el código de antes escribía el color del 14 en el 15, que no está, el
    del 13 en el 14, y así hasta el 11."""
    foto, vistas = sin_el_15
    tonos, motivos = tonos_de_fotos([foto], vistas, lado_conocido={foto: 17})
    assert {17, 16, 14, 13, 12} <= {t.fdi for t in tonos}
    assert [_de_quien(t.lab[1]) for t in tonos] == [t.fdi for t in tonos]
    sin_color = next(m for m in motivos if m.startswith("sin color medido"))
    assert "27" in sin_color and "NO es el color de esas piezas" in sin_color
    assert "15" not in sin_color and "14" not in sin_color


def test_una_foto_girada_se_lee_como_la_ve_una_persona(
    sin_el_15: tuple[Path, Vistas], tmp_path: Path
) -> None:
    """Un móvil guarda la foto tumbada y apunta al lado que hay que girarla."""
    from PIL import Image

    foto, vistas = sin_el_15
    girada, exif = tmp_path / "girada.jpg", Image.Exif()
    exif[0x0112] = 6  # se ve derecha girándola un cuarto de vuelta a la derecha
    with Image.open(foto) as im:
        im.transpose(Image.Transpose.ROTATE_90).save(girada, quality=95, exif=exif)
    tonos, _ = tonos_de_fotos([girada], vistas, lado_conocido={girada: 17})
    assert {17, 16, 14, 13, 12} <= {t.fdi for t in tonos}
    assert [_de_quien(t.lab[1]) for t in tonos] == [t.fdi for t in tonos]


def test_sin_una_persona_que_diga_que_diente_es_no_hay_color(
    sin_el_15: tuple[Path, Vistas],
) -> None:
    foto, vistas = sin_el_15
    tonos, motivos = tonos_de_fotos([foto], vistas)
    assert tonos == []
    assert "espejo" in motivos[0] and "`--lado-foto`" in motivos[0]
    # El nombre del fichero no viaja: lleva datos del paciente.
    assert "lado.jpg" not in motivos[0] and "sha256:" in motivos[0]
    assert any("NINGUNA de las 1 foto(s)" in m for m in motivos)
    # Y no se listan además las trece piezas sin color: ya está dicho.
    assert not any("sin color medido" in m for m in motivos)


def test_una_foto_que_no_es_de_lado_no_da_color(sin_el_15: tuple[Path, Vistas]) -> None:
    """Un primer plano de una muela da ocho «coronas» que son sus cúspides."""
    foto, vistas = sin_el_15
    tonos, motivos = tonos_de_fotos([foto], vistas, lado_conocido={foto: NO_ES_TIRA})
    assert tonos == [] and "no es una vista de lado" in motivos[0]


def test_sin_el_numero_de_cada_diente_no_hay_color(sin_el_15: tuple[Path, Vistas]) -> None:
    foto, _ = sin_el_15
    tonos, motivos = tonos_de_fotos([foto], None, lado_conocido={foto: 17})
    assert tonos == [] and "`--fdi`" in motivos[0]


def test_cada_pieza_se_queda_con_la_foto_donde_mas_se_ve(
    sin_el_15: tuple[Path, Vistas], tmp_path: Path
) -> None:
    foto, vistas = sin_el_15
    cerca = _jpg(tmp_path / "cerca.jpg", _boca(15), giro=60, px=15.0)
    lado = {foto: 17, cerca: 17}
    sola = {t.fdi: t for t in tonos_de_fotos([foto], vistas, lado_conocido=lado)[0]}
    juntas = {t.fdi: t for t in tonos_de_fotos([foto, cerca], vistas, lado_conocido=lado)[0]}
    assert sola and all(juntas[f].n_pixeles > sola[f].n_pixeles for f in sola)


# --- lo que se pinta y lo que se dice de ello ------------------------------------------------- #
def test_sin_saber_de_que_diente_es_solo_se_pintan_dos_tonos(
    sin_el_15: tuple[Path, Vistas],
) -> None:
    """⚠️ Antes, aquí toda la malla se pintaba con el píxel que le tocaba a cada vértice desde una
    postura de cámara calculada, y la cabecera lo llamaba «colour MEASURED»."""
    from gaussian_engine.apariencia import _color_de_las_fotos, _comentarios_color

    foto, _ = sin_el_15
    puntos, caras, etiquetas = _escaneo(_boca(15))
    for numeros in (etiquetas, None):
        color, tonos, motivos, medidos, prestados = _color_de_las_fotos(puntos, caras, [foto],
                                                                         numeros, {})
        assert tonos == [] and medidos == prestados == 0 and motivos
        if numeros is not None:
            assert len(np.unique(color, axis=0)) == 2
    cabecera = " ".join(_comentarios_color({
        "n_vertices_malla": len(puntos), "n_vertices_por_pieza": medidos,
        "n_piezas_con_tono": len(tonos), "tonos_contra_escaneo": 1}))
    assert "TWO tones" in cabecera and "MEASURED" not in cabecera


def test_cada_diente_se_pinta_de_su_color_o_con_la_mediana(sin_el_15: tuple[Path, Vistas]) -> None:
    from gaussian_engine.apariencia import _color_de_las_fotos, _comentarios_color
    from gaussian_engine.tono_foto import _lab as a_lab

    foto, _ = sin_el_15
    puntos, caras, etiquetas = _escaneo(_boca(15))
    color, tonos, motivos, medidos, prestados = _color_de_las_fotos(
        puntos, caras, [foto], etiquetas, {foto: 17})
    con_tono = {t.fdi for t in tonos}
    for fdi in con_tono:
        pintado = a_lab(np.median(color[etiquetas == fdi], axis=0)[None])[0]
        assert _de_quien(pintado) == fdi
    # Las que ninguna foto ve llevan la mediana de las medidas, y no cuentan como medidas.
    resto = ~np.isin(etiquetas, [0, *con_tono])
    mediana = np.median([t.lab for t in tonos], axis=0)
    pintado = a_lab(color[resto].astype(float))
    assert resto.any() and prestados == int(resto.sum()) and medidos == int((~resto).sum())
    assert (pintado >= mediana.min(axis=0) - 1).all() and (pintado <= mediana.max(axis=0) + 1).all()
    assert any("mediana de las coronas medidas" in m for m in motivos)
    cabecera = " ".join(_comentarios_color({
        "n_vertices_malla": len(puntos), "n_vertices_por_pieza": medidos,
        "n_vertices_mediana": prestados, "n_piezas_con_tono": len(tonos),
        "tonos_contra_escaneo": 1})).replace("comment ", "")
    assert "MEASURED PER TOOTH" in cabecera and "checked against the scan" in cabecera
    assert f"{medidos} of {len(puntos)} vertices" in cabecera
    assert f"{prestados} are on crowns without a colour of their own" in cabecera
    assert "median of the measured crowns, which is NOT the colour of that tooth" in cabecera
    # Solo habla del tono general si alguno lo lleva, y el de una apariencia de antes lo llevaba.
    assert "flat fallback" not in cabecera
    de_antes = " ".join(_comentarios_color({
        "n_vertices_malla": 100, "n_vertices_por_pieza": 90, "n_piezas_con_tono": 12,
        "tonos_contra_escaneo": 1})).replace("comment ", "")
    assert "The other 10 use the flat fallback tone, which is NOT the patient's colour" in de_antes
