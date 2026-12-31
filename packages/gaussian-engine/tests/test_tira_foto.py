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

# Del incisivo central a la segunda muela, en mm.
ANCHOS = (8.5, 6.5, 7.5, 7.0, 6.8, 10.2, 9.4)
ALTOS = (10.5, 9.2, 10.2, 8.6, 8.0, 7.4, 7.0)
# Ninguna boca es igual por los dos lados: lo que cambian esos anchos en el izquierdo.
IZQUIERDO = (1.05, 0.93, 1.06, 0.94, 1.07, 0.96, 1.05)
FONDO = 8.0
EJE = np.array([0.0, 0.0, -1.0])
IZQUIERDA, DERECHA = -50, 50


class Corona(NamedTuple):
    centro: np.ndarray
    t: np.ndarray
    """La dirección del arco."""
    fuera: np.ndarray
    """Hacia el labio o la mejilla."""
    ancho: float
    alto: float


Boca = dict[int, Corona]


def _boca(*faltan: int) -> Boca:
    """Las coronas de arriba, con el hueco donde falta una."""
    x = np.linspace(0, 34, 5000)
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(-(x**2) / 17)))]
    boca = {}
    for cuadrante, lado in ((1, 1), (2, -1)):
        hasta = 0.0
        for n, (ancho, alto) in enumerate(zip(ANCHOS, ALTOS, strict=True), start=1):
            ancho *= IZQUIERDO[n - 1] if cuadrante == 2 else 1.0
            i = int(np.searchsorted(s, hasta + ancho / 2))
            hasta += ancho
            t = np.array([lado, -2 * x[i] / 17])
            t /= np.linalg.norm(t)
            if 10 * cuadrante + n not in faltan:
                boca[10 * cuadrante + n] = Corona(np.array([lado * x[i], -(x[i] ** 2) / 17]), t,
                                                  lado * np.array([-t[1], t[0]]), ancho, alto)
    return boca


def _talle(altura: np.ndarray | float) -> np.ndarray:
    """Lo ancha que es una corona a cada altura: 0 es el borde que muerde y 1, el cuello."""
    return np.interp(altura, [0, 0.3, 1], [0.9, 1.0, 0.72])


def _escaneo(boca: Boca) -> tuple[np.ndarray, np.ndarray]:
    """Los vértices, en mm, y el diente de cada uno."""
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    puntos = []
    for c in boca.values():
        for h in np.linspace(0, 1, 12):
            borde = c.centro + _talle(h) * (np.cos(a)[:, None] * c.ancho / 2 * c.t
                                            + np.sin(a)[:, None] * FONDO / 2 * c.fuera)
            puntos.append(np.c_[borde, np.full(len(a), h * c.alto)])
    return np.vstack(puntos), np.repeat(list(boca), 12 * len(a))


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
        media = np.hypot(c.ancho / 2 * (c.t @ derecha), FONDO / 2 * (c.t @ hacia_la_camara))
        vistas.append((cerca, fdi, (c.centro - medio) @ derecha * escala, media * escala,
                       c.alto * escala))
    izq = min(u - m for _, _, u, m, _ in vistas) - 3 * px
    u_px = np.arange(int(max(u + m for _, _, u, m, _ in vistas) + 3 * px - izq)) + izq
    quien = np.zeros((int(14 * px), len(u_px)), int)
    for _, fdi, u, m, alto_px in sorted(vistas):
        for fila in range(int(alto_px)):
            quien[-1 - fila, np.abs(u_px - u) <= m * _talle(fila / alto_px)] = fdi
    return quien


def _fila(quien: np.ndarray) -> list[int]:
    """Los dientes que se ven, de izquierda a derecha. Lo que asoma detrás de otro no es corona."""
    ancho = {int(f): int((quien == f).any(axis=0).sum()) for f in np.unique(quien) if f}
    vistos = [f for f, n in ancho.items() if n > 0.2 * max(ancho.values())]
    return sorted(vistos, key=lambda f: np.flatnonzero((quien == f).any(axis=0)).mean())


def _lee(quien: np.ndarray, vistas: Vistas, primera: int, *mas: np.ndarray) -> Tira | str:
    """Como si la foto se partiera bien en coronas. `mas` son otras formas de partirla."""
    formas = {len(_fila(q)): (q, _fila(q)) for q in (quien, *mas)}
    return lee_tira(formas, vistas, primera)


def _bien(tira: Tira | str, quien: np.ndarray) -> list[int]:
    """Los dientes con color, comprobando que cada uno se ha leído encima de él mismo."""
    assert isinstance(tira, Tira), tira
    for fdi, mascara in tira.coronas:
        assert mascara.any() and (quien[mascara] == fdi).mean() > 0.9, fdi
    return [fdi for fdi, _ in tira.coronas]


def _mira(boca: Boca) -> Vistas:
    return mira_el_escaneo(*_escaneo(boca), EJE)


@pytest.fixture(scope="module")
def entera() -> Vistas:
    return _mira(_boca())


# --- de qué diente es cada corona ------------------------------------------------------------- #
@pytest.mark.parametrize("giro,primera,ve", [
    (IZQUIERDA, 21, [21, 22, 23, 24, 25, 26, 27]),
    (DERECHA, 17, [17, 16, 15, 14, 13, 12, 11]),
])
def test_cada_corona_es_su_diente(entera: Vistas, giro: int, primera: int, ve: list[int]) -> None:
    quien = _foto(_boca(), giro)
    leidos = _bien(_lee(quien, entera, primera), quien)
    assert [f for f in leidos if f // 10 == primera // 10] == ve


@pytest.mark.parametrize("falta,giro,primera", [
    (26, IZQUIERDA, 21), (24, IZQUIERDA, 21), (22, IZQUIERDA, 21),
    (16, DERECHA, 17), (15, DERECHA, 17), (12, DERECHA, 17),
])
def test_donde_falta_un_diente_no_hereda_su_numero_el_de_detras(
    falta: int, giro: int, primera: int
) -> None:
    """⚠️ Es el fallo de antes: repartía los números contando, como si no faltara ninguno. Con un 26
    de menos, el color del 27 se escribía en el 26."""
    boca = _boca(falta)
    quien = _foto(boca, giro)
    leidos = _bien(_lee(quien, _mira(boca), primera), quien)
    lado = [f for f in boca if f // 10 == falta // 10]
    assert falta not in leidos and set(lado) <= set(leidos)


def test_dos_coronas_que_salen_juntas_no_corren_a_las_de_detras(entera: Vistas) -> None:
    quien = _foto(_boca(), IZQUIERDA)
    juntas = np.where(quien == 25, 24, quien)
    # Con las dos formas de partirla se queda con la buena. Con la mala sola, con ninguna.
    assert 25 in _bien(_lee(juntas, entera, 21, quien), quien)
    assert isinstance(_lee(juntas, entera, 21), str)


def test_una_corona_partida_en_dos_no_corre_a_las_de_detras(entera: Vistas) -> None:
    quien = _foto(_boca(), IZQUIERDA)
    columnas = np.flatnonzero((quien == 26).any(axis=0))
    partida = quien.copy()
    partida[:, :int(columnas.mean())][quien[:, :int(columnas.mean())] == 26] = 99
    assert 27 in _bien(_lee(partida, entera, 21, quien), quien)
    assert isinstance(_lee(partida, entera, 21), str)


def test_una_corona_que_apenas_se_ve_no_da_color(entera: Vistas) -> None:
    """El 11 asoma de canto detrás del 21: su trozo de foto lleva también del de al lado."""
    quien = _foto(_boca(), -62)
    assert _fila(quien)[0] == 11
    assert _bien(_lee(quien, entera, 21), quien)[0] == 21


def test_la_encia_que_llevan_las_etiquetas_no_estorba() -> None:
    """El modelo que numera el escaneo etiqueta como diente algo de encía, y todas sus coronas salen
    más altas que en la foto."""
    boca = {f: c._replace(alto=c.alto - 2.0) for f, c in _boca().items()}
    con_encia = {f: c._replace(alto=c.alto + 1.4) for f, c in boca.items()}
    quien = _foto(boca, IZQUIERDA)
    assert {21, 27} <= set(_bien(_lee(quien, _mira(con_encia), 21), quien))


# --- cuándo no se sabe ------------------------------------------------------------------------ #
@pytest.mark.parametrize("giro,primera", [(IZQUIERDA, 21), (DERECHA, 17), (0, 16)])
def test_en_espejo_o_del_reves_no_hay_color(entera: Vistas, giro: int, primera: int) -> None:
    """⚠️ La postura de la cámara que había antes daba por buenas las dos."""
    quien = _foto(_boca(), giro)
    assert isinstance(_lee(quien[:, ::-1], entera, primera), str)
    assert isinstance(_lee(quien[::-1, ::-1], entera, primera), str)


def test_en_espejo_y_diciendo_lo_que_parece_se_nota_por_lo_que_miden(entera: Vistas) -> None:
    """La foto del lado derecho en espejo parece la del izquierdo, y en esta boca los dos lados no
    miden lo mismo. Si midieran igual no se notaría: por eso hay que darle la vuelta a la foto
    antes."""
    assert isinstance(_lee(_foto(_boca(), DERECHA)[:, ::-1], entera, 21), str)


@pytest.mark.parametrize("falta", [None, 24])
def test_si_la_persona_se_equivoca_de_diente_no_sale_un_color_equivocado(
    falta: int | None,
) -> None:
    boca = _boca(*([falta] if falta else []))
    vistas, quien = _mira(boca), _foto(boca, IZQUIERDA)
    leidas = {c: _lee(quien, vistas, c) for c in boca}
    for tira in leidas.values():
        assert isinstance(tira, str) or _bien(tira, quien)
    # Por uno o dos dientes no pasa nada: la primera corona suele verse mal. Por más, se rechaza.
    assert all(isinstance(leidas[c], str) for c in (17, 16, 15, 25, 27))


def test_una_pieza_que_no_esta_en_el_escaneo_se_dice() -> None:
    boca = _boca(21)
    motivo = _lee(_foto(boca, IZQUIERDA), _mira(boca), 21)
    assert isinstance(motivo, str) and "el escaneo no tiene esa pieza" in motivo


def test_con_pocas_coronas_no_se_sabe(entera: Vistas) -> None:
    quien = _foto(_boca(), IZQUIERDA)
    cinco = np.where(np.isin(quien, _fila(quien)[-5:]), quien, 0)
    assert isinstance(_lee(cinco, entera, 23), str)


def test_solo_se_mira_la_arcada_de_arriba() -> None:
    puntos, etiquetas = _escaneo(_boca())
    assert mira_el_escaneo(puntos, etiquetas + 20, EJE).piezas == []


def test_una_mota_suelta_no_mueve_el_borde_de_su_diente(entera: Vistas) -> None:
    """La segmentación deja a veces un puñado de vértices con el número de otro diente."""
    puntos, etiquetas = _escaneo(_boca())
    sucias = etiquetas.copy()
    sucias[np.flatnonzero(etiquetas == 26)[:30]] = 21
    vistas = mira_el_escaneo(puntos, sucias, EJE)
    i = vistas.piezas.index(21)
    np.testing.assert_allclose(vistas.bordes[:, i], entera.bordes[:, i])


# --- de la foto al color de cada diente ------------------------------------------------------- #
def _lab(fdi: int) -> np.ndarray:
    """El esmalte de cada diente: todos igual de claros, y cada uno más amarillo que el anterior."""
    return np.array([76.0, 4.0, 3.0 + 2.2 * (7 * (fdi // 10 - 1) + fdi % 10)])


def _jpg(ruta: Path, boca: Boca, giro: float, px: float = 11.0) -> Path:
    """La foto en color: la fila de arriba, la línea de la mordida y una de abajo, sobre encía."""
    from PIL import Image

    quien = _foto(boca, giro, px)
    hay = np.flatnonzero((quien > 0).any(axis=0))
    fila = slice(hay[0], hay[-1] + 1)
    img = np.empty((int(24 * px), quien.shape[1], 3), np.uint8)
    img[:] = (196, 92, 92)
    arriba = img[:len(quien)]
    for fdi in boca:
        arriba[quien == fdi] = rgb_de_lab(_lab(fdi))
    img[len(quien):, fila][:3] = (30, 20, 20)
    img[len(quien) + 3:, fila][:int(6 * px)] = rgb_de_lab(np.array([74.0, 4.0, 18.0]))
    ruido = np.random.default_rng(7).integers(-4, 5, img.shape)
    Image.fromarray(np.clip(img + ruido, 0, 255).astype(np.uint8)).save(ruta, quality=95)
    return ruta


@pytest.fixture(scope="module")
def sin_el_24(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Vistas]:
    boca = _boca(24)
    return _jpg(tmp_path_factory.mktemp("fotos") / "lado.jpg", boca, IZQUIERDA), _mira(boca)


def _de_quien(lab: np.ndarray) -> int:
    """El diente que está pintado de ese color."""
    return min(_boca(), key=lambda f: float(np.linalg.norm(lab - _lab(f))))


def test_cada_tono_es_el_de_su_diente(sin_el_24: tuple[Path, Vistas]) -> None:
    """⚠️ Con esta misma foto, el código de antes escribía el color del 25 en el 24, que no está, y
    el del 26 en el 25."""
    pytest.importorskip("skimage")
    foto, vistas = sin_el_24
    tonos, motivos = tonos_de_fotos([foto], vistas, lado_conocido={foto: 21})
    assert {21, 22, 23, 25, 26, 27} <= {t.fdi for t in tonos}
    assert [_de_quien(t.lab[1]) for t in tonos] == [t.fdi for t in tonos]
    sin_color = next(m for m in motivos if m.startswith("sin color medido"))
    assert "17" in sin_color and "NO es color del paciente" in sin_color
    assert "24" not in sin_color and "25" not in sin_color
    # El número es el del escaneo, y ese lo pone un modelo: quien revisa el caso lo tiene que saber.
    assert any("el numero que tiene su diente en el escaneo" in m for m in motivos)


def test_sin_una_persona_que_diga_que_diente_es_no_hay_color(
    sin_el_24: tuple[Path, Vistas],
) -> None:
    foto, vistas = sin_el_24
    tonos, motivos = tonos_de_fotos([foto], vistas)
    assert tonos == []
    assert "espejo" in motivos[0] and "`--lado-foto`" in motivos[0]
    # El nombre del fichero no viaja: lleva datos del paciente.
    assert "lado.jpg" not in motivos[0] and "sha256:" in motivos[0]
    assert any("NINGUNA de las 1 foto(s)" in m for m in motivos)
    # Y no se listan además las trece piezas sin color: ya está dicho.
    assert not any("sin color medido" in m for m in motivos)


def test_una_foto_que_no_es_de_lado_no_da_color(sin_el_24: tuple[Path, Vistas]) -> None:
    """Un primer plano de una muela da ocho «coronas» que son sus cúspides."""
    foto, vistas = sin_el_24
    tonos, motivos = tonos_de_fotos([foto], vistas, lado_conocido={foto: NO_ES_TIRA})
    assert tonos == [] and "no es una vista de lado" in motivos[0]


def test_sin_el_numero_de_cada_diente_no_hay_color(sin_el_24: tuple[Path, Vistas]) -> None:
    foto, _ = sin_el_24
    tonos, motivos = tonos_de_fotos([foto], None, lado_conocido={foto: 21})
    assert tonos == [] and "`--fdi`" in motivos[0]


def test_las_piezas_en_duda_se_quedan_sin_color(sin_el_24: tuple[Path, Vistas]) -> None:
    pytest.importorskip("skimage")
    foto, vistas = sin_el_24
    en_duda = {21, 22, 23, 25, 26, 27}
    tonos, motivos = tonos_de_fotos([foto], vistas, lado_conocido={foto: 21}, en_duda=en_duda)
    assert not en_duda & {t.fdi for t in tonos}
    assert any("se quedan sin color aposta" in m and "27" in m for m in motivos)


def test_cada_pieza_se_queda_con_la_foto_donde_mas_se_ve(
    sin_el_24: tuple[Path, Vistas], tmp_path: Path
) -> None:
    pytest.importorskip("skimage")
    foto, vistas = sin_el_24
    cerca = _jpg(tmp_path / "cerca.jpg", _boca(24), IZQUIERDA, px=15.0)
    lado = {foto: 21, cerca: 21}
    sola = {t.fdi: t for t in tonos_de_fotos([foto], vistas, lado_conocido=lado)[0]}
    juntas = {t.fdi: t for t in tonos_de_fotos([foto, cerca], vistas, lado_conocido=lado)[0]}
    assert sola and all(juntas[f].n_pixeles > sola[f].n_pixeles for f in sola)


# --- lo que se pinta y lo que se dice de ello ------------------------------------------------- #
def _malla(boca: Boca) -> tuple[np.ndarray, np.ndarray]:
    """El escaneo con su encía, que es lo que dice hacia dónde muerden los dientes."""
    puntos, etiquetas = _escaneo(boca)
    encia = puntos[etiquetas > 0] + [0, 0, 11]
    return np.vstack([puntos, encia]), np.r_[etiquetas, np.zeros(len(encia), int)]


def test_sin_saber_de_que_diente_es_solo_se_pintan_dos_tonos(
    sin_el_24: tuple[Path, Vistas],
) -> None:
    """⚠️ Antes, aquí toda la malla se pintaba con el píxel que le tocaba a cada vértice desde una
    postura de cámara calculada, y la cabecera lo llamaba «colour MEASURED»."""
    from gaussian_engine.apariencia import _color_de_las_fotos, _comentarios_color

    foto, _ = sin_el_24
    puntos, etiquetas = _malla(_boca(24))
    for numeros in (etiquetas, None):
        color, tonos, motivos, medidos = _color_de_las_fotos(puntos, [foto], numeros, {})
        assert tonos == [] and medidos == 0 and motivos
        if numeros is not None:
            assert len(np.unique(color, axis=0)) == 2
    cabecera = " ".join(_comentarios_color({
        "n_vertices_malla": len(puntos), "n_vertices_por_pieza": medidos,
        "n_piezas_con_tono": len(tonos), "tonos_contra_escaneo": 1}))
    assert "TWO tones" in cabecera and "MEASURED" not in cabecera


def test_cada_diente_se_pinta_de_su_color_o_del_de_respaldo(sin_el_24: tuple[Path, Vistas]) -> None:
    pytest.importorskip("skimage")
    from gaussian_engine.apariencia import _color_de_las_fotos, _comentarios_color
    from gaussian_engine.tono_foto import _lab as a_lab

    foto, _ = sin_el_24
    puntos, etiquetas = _malla(_boca(24))
    color, tonos, _, medidos = _color_de_las_fotos(puntos, [foto], etiquetas, {foto: 21})
    con_tono = {t.fdi for t in tonos}
    for fdi in con_tono:
        pintado = a_lab(np.median(color[etiquetas == fdi], axis=0)[None])[0]
        assert _de_quien(pintado) == fdi
    # Las que ninguna foto ve llevan todas el mismo esmalte, que no es de ningún diente.
    resto = ~np.isin(etiquetas, [0, *con_tono])
    assert resto.any() and len(np.unique(color[resto], axis=0)) == 1
    assert medidos == int((~resto).sum())
    cabecera = " ".join(_comentarios_color({
        "n_vertices_malla": len(puntos), "n_vertices_por_pieza": medidos,
        "n_piezas_con_tono": len(tonos), "tonos_contra_escaneo": 1})).replace("comment ", "")
    assert "MEASURED PER TOOTH" in cabecera and "checked against the scan" in cabecera
    assert f"{medidos} of {len(puntos)} vertices" in cabecera
    assert f"The other {len(puntos) - medidos} use the flat fallback tone, which is NOT" in cabecera
