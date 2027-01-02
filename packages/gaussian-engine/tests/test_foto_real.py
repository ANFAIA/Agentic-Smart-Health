"""Poner una foto sobre el escaneo: la cámara, qué fotos valen y qué color lleva cada punto.

La boca es inventada y la cámara de cada foto se sabe (`boca_de_prueba`), así que se puede comprobar
que cada punto coge el color de su diente y no el del de al lado.
"""

from __future__ import annotations

from dataclasses import replace

import boca_de_prueba as bp
import numpy as np
import pytest
from gaussian_engine import foto_real as fr
from gaussian_engine.camara_foto import (
    ARRANQUES,
    CELDA_FINA_MM,
    Arcada,
    Boca,
    Caida,
    Camara,
    Encaje,
    Postura,
    _arranques,
    _el_de_delante,
    _foto,
    _juzga,
    _poligono,
    busca,
    prepara_boca,
    separacion,
    situa,
)
from gaussian_engine.dientes_foto import DienteFoto, en_espejo

TAM = (1500, 1000)


@pytest.fixture(scope="session")
def posturas(boca, frente) -> tuple[Postura, Postura]:
    """Lo que encaja la foto de frente, tal cual y en espejo."""
    return situa(boca, frente[0], TAM), situa(boca, en_espejo(frente[0], TAM[0]), TAM)


@pytest.fixture(scope="session")
def masticar(mallas) -> tuple[list[DienteFoto], Camara]:
    camara = bp.camara(bp.POR_ABAJO)
    return bp.foto([mallas[0]], camara)[0], camara


def _aparta(una: Camara, otra: Camara, puntos: np.ndarray) -> float:
    """Lo que se mueven en la foto, en mm, los dientes que se ven."""
    return float(np.linalg.norm(una.lleva(puntos)[0] - otra.lleva(puntos)[0], axis=1).mean()
                 / otra.escala)


# ── La cámara ───────────────────────────────────────────────────────────────────────────

def test_encuentra_la_camara_de_una_foto_de_frente(mallas, frente, posturas) -> None:
    _, _, camara = frente
    for malla, encajes in zip(mallas, (posturas[0].arriba, posturas[0].abajo), strict=True):
        delante = malla.v[(malla.q > 0) & (malla.q % 10 <= 4)]
        assert _aparta(encajes[0].camara, camara, delante) < 0.15
        assert encajes[0].error < 0.15


def test_los_numeros_solo_proponen(mallas, masticar) -> None:
    """Con un lado del escaneo numerado de otra manera, la cámara es la misma y se ve cuál falla."""
    dientes, camara = masticar
    v, f, q = mallas[0]
    corrido = np.where((q > 20) & (q < 27), q + 1, np.where(q == 27, 28, q))
    una = prepara_boca((v, f, corrido), None).arriba
    assert una is not None
    e = busca(una, dientes, TAM)[0]
    assert _aparta(e.camara, camara, v[q > 0]) < 0.25
    pares = {dientes[i].fdi: c.pieza for i, c in e.caidas.items()}
    assert all(b == (a + 1 if a > 20 else a) for a, b in pares.items()) and len(pares) >= 12


def test_de_lado_no_se_confunde_con_la_arcada_vista_desde_el_otro(mallas, boca) -> None:
    """Las cámaras que mejor casan a bulto son de otro sitio: la buena sale por los números."""
    camara = bp.camara(bp.DERECHA)
    dientes = bp.foto(list(mallas), camara)[0]
    suyos, otros = ([d for d in dientes if (d.fdi < 30) == arriba] for arriba in (True, False))
    lejos = [separacion(camara, c) for c, _ in _arranques(boca.arriba, _foto(suyos, otros, TAM))]
    assert min(lejos) < 1.5 < min(lejos[:ARRANQUES])
    assert separacion(camara, busca(boca.arriba, suyos, TAM, otros)[0].camara) < 0.5


def test_donde_no_se_sabe_por_donde_va_el_cuello_no_se_mira(boca, frente) -> None:
    dientes, _, camara = frente
    i = next(i for i, d in enumerate(dientes) if d.fdi == 11)
    # En la foto el cuello está un milímetro y medio más abajo: el escaneo llama diente a la encía.
    c = dientes[i].contorno
    dientes = [*dientes]
    dientes[i] = replace(dientes[i], contorno=np.column_stack(
        [c[:, 0], np.maximum(c[:, 1], c[:, 1].min() + 1.5 * camara.escala)]))
    foto = _foto([d for d in dientes if d.fdi < 30], (), TAM)
    sin = replace(boca.arriba, sin_cuello=np.array([11]))
    con, sin = (_juzga(x, foto, camara, CELDA_FINA_MM).caidas for x in (boca.arriba, sin))
    suyo = next(k for k, c in con.items() if c.pieza == 11)
    assert con[suyo].todo > 0.3 and sin[suyo].todo < 0.15
    assert sin[suyo].todo == sin[suyo].mm
    assert all(con[k].todo == sin[k].todo for k in con if k != suyo)


def test_la_nota_cuenta_el_borde_y_lo_que_no_se_comparte(boca, frente) -> None:
    dientes, _, camara = frente
    suyos = [d for d in dientes if d.fdi < 30]

    def juzga(dientes: list[DienteFoto], mm: float = 0.0) -> Encaje:
        corrida = replace(camara, sitio=camara.sitio + [mm * camara.escala, 0])
        return _juzga(boca.arriba, _foto(dientes, (), TAM), corrida, CELDA_FINA_MM)

    bien, corrida = juzga(suyos), juzga(suyos, 1.0)
    assert bien.nota < 0.1 and corrida.nota > 3 * bien.nota
    assert corrida.error > 3 * bien.error and corrida.sobra > 3 * bien.sobra
    # Los dientes de la foto a los que no les cae ninguno encima no comparten nada.
    lejos = [replace(d, contorno=d.contorno * [0.2, 0.1]) for d in suyos]
    assert juzga([*suyos, *lejos, *lejos]).sobra > 0.3


def test_sin_dientes_no_hay_camara(boca) -> None:
    assert busca(boca.arriba, [], TAM) == []


def test_la_distancia_a_un_contorno_lleva_signo_y_dice_por_donde_se_sale() -> None:
    """Una ele: tiene una esquina hacia dentro, que es donde se confunde dentro con fuera."""
    ele = np.array([[0.0, 0], [300, 0], [300, 100], [100, 100], [100, 300], [0, 300]])
    casos = [  # dónde, a cuánto y hacia dónde queda fuera
        ((50, 200), -50, None), ((150, 50), -50, None), ((-30, 150), 30, (-1, 0)),
        ((200, 130), 30, (0, 1)), ((130, 200), 30, (1, 0)), ((90, 90), -np.hypot(10, 10), None),
        ((330, 140), 50, (0.6, 0.8)), ((-30, -40), 50, (-0.6, -0.8)), ((100, 200), 0, (1, 0))]
    for contorno in (ele, ele[::-1]):
        p = _poligono(DienteFoto(11, 1.0, contorno), TAM)
        assert p is not None
        mm, hacia = p.distancia(np.array([c[0] for c in casos], dtype=float))
        assert np.allclose(mm, [c[1] for c in casos])
        for h, (_, _, fuera) in zip(hacia, casos, strict=True):
            assert fuera is None or np.allclose(h, fuera)


def test_se_ve_lo_de_delante_y_por_los_huecos_no_se_ve_lo_de_detras() -> None:
    """Delante, un plano con pocos puntos; detrás, otro. Uno de los de delante está repetido."""
    x, y = np.meshgrid(np.arange(0, 10, 0.5), np.arange(0, 10, 0.5))
    delante = np.column_stack([x.ravel(), y.ravel()])
    queda = np.random.default_rng(0).random(len(delante)) > 0.15
    delante = np.vstack([delante[queda], delante[queda][:1]])
    x, y = np.meshgrid(np.arange(-2, 12, 0.5), np.arange(-2, 12, 0.5))
    detras = np.column_stack([x.ravel(), y.ravel()])
    xy = np.vstack([delante, detras]) + 0.01
    fondo = np.repeat([1.0, 8.0], [len(delante), len(detras)])
    plano, prof, origen = _el_de_delante(xy, fondo, 0.5)
    i, j = ((np.array([5.0, 5.0]) - origen) / 0.5).astype(int)
    assert (prof[j - 6:j + 6, i - 6:i + 6] == 1.0).all()
    assert (plano[j - 6:j + 6, i - 6:i + 6] < len(delante)).all()
    assert prof[2, 2] == 8.0 and plano[0, 0] == -1
    assert plano[tuple(((xy[0] - origen) / 0.5).astype(int)[::-1])] == len(delante) - 1


# ── Qué fotos valen ─────────────────────────────────────────────────────────────────────

def test_una_foto_buena_vale_y_dice_que_dientes_se_pintan(boca, frente, posturas) -> None:
    s = fr.decide(boca, frente[0], TAM, *posturas)
    assert s.vale and s.arriba is not None and s.abajo is not None
    assert len(s.firmes) >= 20
    assert all(frente[0][i].fdi == pieza for pieza, i in s.firmes.items())


def test_si_una_arcada_no_encaja_vale_la_otra_salvo_que_diga_lo_contrario(
        boca, frente, posturas) -> None:
    def con(p: Postura, **notas: float) -> Postura:
        return replace(p, **{n: [replace(e, error=x, sobra=x) for e in getattr(p, n)]
                             for n, x in notas.items()})

    derecha, espejo = posturas
    derecha = con(derecha, arriba=0.5, abajo=0.10, juntas=0.4)
    s = fr.decide(boca, frente[0], TAM, derecha, con(espejo, arriba=0.5, abajo=0.3, juntas=0.5))
    assert s.vale and s.arriba is None and s.abajo is not None
    assert s.firmes and all(pieza > 30 for pieza in s.firmes)
    # La de arriba encaja en espejo, o las dos juntas: algo miente, y no se sabe qué.
    for notas in ({"arriba": 0.1, "juntas": 0.5}, {"arriba": 0.5, "juntas": 0.1}):
        s = fr.decide(boca, frente[0], TAM, derecha, con(espejo, abajo=0.3, **notas))
        assert not s.vale and not s.firmes


def test_una_arcada_que_sola_se_va_a_otro_sitio_lleva_la_camara_de_las_dos(
        boca, frente, posturas, monkeypatch) -> None:
    derecha, espejo = posturas
    c = derecha.abajo[0].camara
    monkeypatch.setattr(fr, "afina", lambda *_: [])

    def abajo(nota: float) -> fr.Situada:
        otra = replace(derecha.abajo[0], error=nota, sobra=nota,
                       camara=replace(c, sitio=c.sitio + 3 * c.escala))
        return fr.decide(boca, frente[0], TAM, replace(derecha, abajo=[otra]), espejo)

    s = abajo(0.3)
    assert s.vale and s.abajo is not None and s.abajo.camara is derecha.juntas[0].camara
    assert sum(pieza > 30 for pieza in s.firmes) >= 5
    # Si encaja muy bien por su lado, la boca no está cerrada igual en la foto: vale la suya.
    s = abajo(0.05)
    assert s.vale and s.abajo is not None and np.allclose(s.abajo.camara.sitio - c.sitio,
                                                          3 * c.escala)


def test_en_espejo_no_vale_y_lo_dice(boca, frente, posturas) -> None:
    derecha, espejo = posturas
    s = fr.decide(boca, en_espejo(frente[0], TAM[0]), TAM, espejo, derecha)
    assert s.motivo == fr.EN_ESPEJO and not s.firmes


def test_girada_no_vale(boca, frente, posturas) -> None:
    def vuelta(p: Postura) -> Postura:
        def una(e: Encaje) -> Encaje:
            c = e.camara
            return replace(e, camara=replace(c, giro=np.diag([-1.0, -1, 1]) @ c.giro,
                                             sitio=2 * c.eje - c.sitio))
        return Postura(*([una(e) for e in x] for x in (p.arriba, p.abajo, p.juntas)))

    del_reves = [replace(d, contorno=np.array(TAM) - d.contorno) for d in frente[0]]
    s = fr.decide(boca, del_reves, TAM, *(vuelta(p) for p in posturas))
    assert s.motivo == fr.GIRADA


def test_la_boca_de_otra_persona_no_vale(masticar, mallas) -> None:
    # Otros tamaños, otra forma y una muela menos.
    v, f, q = bp.arcada(True, faltan=(16,), semilla=9)
    v = v * [1.08, 0.9, 1.0]
    otra = prepara_boca((v, f, q), None)
    s = fr.situa_foto(otra, masticar[0], TAM)
    assert not s.vale
    assert s.motivo in (fr.NO_ENCAJA, fr.IGUAL_EN_ESPEJO, fr.OTROS_NUMEROS)


def test_con_pocos_dientes_no_se_decide_nada(boca, frente) -> None:
    assert fr.situa_foto(boca, frente[0][:4], TAM).motivo == fr.POCOS


def test_un_diente_con_otro_numero_o_fuera_de_su_sitio_no_se_pinta() -> None:
    dientes = [DienteFoto(f, 1.0, np.zeros((3, 2))) for f in (11, 12, 13, 14, 15)]
    bien = Caida(0, 0.1, 0.1, 1.0, 0.0, 0.9, 0.1)
    caidas = {0: replace(bien, pieza=11), 1: replace(bien, pieza=13),
              2: replace(bien, pieza=13, mm=0.8), 3: replace(bien, pieza=14, solo_mm=0.9),
              4: replace(bien, pieza=15, ajeno=0.3)}
    camara = bp.camara(bp.DE_FRENTE)
    assert fr._firmes(Encaje(camara, 0.1, 0.1, caidas), dientes) == {11: 0}


# ── El color ────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def pintada(mallas, boca, frente) -> fr.Pintura:
    dientes, mapa, camara = frente
    p = fr.pinta(*mallas[0], boca, "arriba", [bp.pinta_foto(mapa, dientes)],
                 [bp.situada(dientes, camara, sin=(12,))])
    assert p is not None
    return p


def _parecido_a(rgb: np.ndarray, color: np.ndarray) -> np.ndarray:
    """Lo que se aparta el tono, sin contar si es más claro o más oscuro."""
    a, b = (x / np.linalg.norm(x, axis=-1, keepdims=True) for x in (rgb, color))
    return np.linalg.norm(a - b, axis=-1)


def test_cada_punto_lleva_el_color_de_su_diente(pintada) -> None:
    m, de_foto = pintada.muestras, pintada.de == fr.DE_FOTO
    vistos = 0
    for codigo, color in bp.colores(np.unique(m.pieza[m.pieza > 0])).items():
        suyos = de_foto & (m.pieza == codigo)
        if codigo == 12 or not suyos.any():
            continue
        vistos += 1
        # Igualar la luz mueve un poco el matiz; nunca hasta el del diente de al lado.
        el_de_al_lado = bp.colores([codigo + 1])[codigo + 1]
        suyo, ajeno = (_parecido_a(pintada.rgb[suyos], c) for c in (color, el_de_al_lado))
        assert np.percentile(suyo / ajeno, 99) < 0.6, codigo
    assert vistos >= 8


def test_el_diente_que_no_casa_no_coge_ningun_pixel_y_lleva_el_tono_de_los_demas(pintada) -> None:
    suyos = pintada.muestras.pieza == 12
    assert (pintada.de[suyos] == fr.PRESTADO).all() and (pintada.foto[suyos] == -1).all()
    medio = np.median(pintada.rgb[suyos], axis=0)
    otros = np.median(pintada.rgb[(pintada.muestras.pieza > 0) & ~suyos], axis=0)
    assert np.abs(medio - otros).max() < 0.15


def test_lo_que_no_se_ve_del_diente_lleva_lo_que_se_ve_de_el(pintada) -> None:
    m = pintada.muestras
    color = bp.colores([11])[11]
    suyos = (m.pieza == 11) & (pintada.de == fr.DE_AL_LADO)
    assert suyos.sum() > 300
    assert np.percentile(_parecido_a(pintada.rgb[suyos], color), 95) < 0.06


@pytest.mark.parametrize("se_ve, se_parece_a", [(0.05, "los demás"), (0.6, "sí mismo")])
def test_de_una_esquina_no_se_saca_el_color_del_diente(se_ve: float, se_parece_a: str) -> None:
    """Del 48 se ven cuatro píxeles al fondo de la boca, y son grises. Los demás son amarillos."""
    n = 2000
    x = np.tile(np.linspace(0, 10, n), 4)
    pieza = np.repeat([45, 46, 47, 48], n)
    m = fr.Muestras(np.column_stack([x, 20.0 * pieza, 0 * x]), np.tile([0.0, 0, 1], (4 * n, 1)),
                    pieza, pieza, x)
    amarillo, gris = np.array([0.5, 0.4, 0.25]), np.array([0.3, 0.3, 0.32])
    color = np.where((pieza == 48)[:, None], gris, amarillo)
    clase = np.where((pieza != 48) | (x < 10 * se_ve), 1, 0)
    salida, de = fr._rellena(m, np.where(clase[:, None] > 0, color, 0.0), clase, np.ones(4 * n))
    lejos = (pieza == 48) & (x > 9.5)
    assert (de[lejos] == fr.DE_AL_LADO).all()
    a_los_demas, a_si_mismo = (np.linalg.norm(salida[lejos].mean(0) - c) for c in (amarillo, gris))
    assert (a_los_demas < a_si_mismo) == (se_parece_a == "los demás")
    # Y lo que se ve no se toca.
    assert (salida[clase > 0] == color[clase > 0]).all()


def test_la_encia_es_encia(pintada) -> None:
    suya = (pintada.muestras.pieza == 0) & (pintada.de == fr.DE_FOTO)
    assert suya.sum() > 200
    assert np.percentile(_parecido_a(pintada.rgb[suya], bp.ENCIA), 95) < 0.08


def test_dos_fotos_con_distinta_luz_no_dejan_un_escalon(mallas, boca, frente) -> None:
    dientes, mapa, camara = frente
    lado = bp.camara(bp.DERECHA)
    de_lado, mapa_lado = bp.foto(list(mallas), lado)
    fotos = [bp.pinta_foto(mapa, dientes), bp.pinta_foto(mapa_lado, de_lado, luz=0.5)]
    p = fr.pinta(*mallas[0], boca, "arriba", fotos, [
        bp.situada(dientes, camara), bp.situada(de_lado, lado)])
    assert p is not None and set(p.miradas) == {0, 1}
    # El 13 es del mismo color en las dos: se ve en parte en una y en parte en la otra.
    suyos = (p.muestras.pieza == 13) & (p.de == fr.DE_FOTO)
    una, otra = (p.rgb[suyos & (p.foto == k)] for k in (0, 1))
    assert min(len(una), len(otra)) > 50
    assert np.abs(np.median(una, axis=0) - np.median(otra, axis=0)).max() < 0.04


def test_un_agujero_en_la_corona_coge_el_color_del_diente(mallas, boca, frente) -> None:
    dientes, mapa, camara = frente
    v, f, q = mallas[0]
    centro = v[(q == 11) & (v[:, 1] > np.percentile(v[q == 11, 1], 90))].mean(0)
    agujero = (q == 11) & (np.linalg.norm(v - centro, axis=1) < 1.5)
    p = fr.pinta(v, f, np.where(agujero, 0, q), boca, "arriba", [bp.pinta_foto(mapa, dientes)],
                 [bp.situada(dientes, camara)])
    assert p is not None
    suyos = (p.muestras.pieza == 0) & (np.linalg.norm(p.muestras.puntos - centro, axis=1) < 1.0)
    assert suyos.sum() > 20 and (p.de[suyos] == fr.DE_FOTO).mean() > 0.95
    assert np.median(_parecido_a(p.rgb[suyos], bp.colores([11])[11])) < 0.06


def test_los_puntos_quedan_igualados(mallas) -> None:
    from scipy.spatial import cKDTree

    m = fr.muestrea(*mallas[0])
    suyos = m.puntos[m.pieza == 11]
    cerca = cKDTree(suyos).query(suyos, k=2)[0][:, 1]
    assert cerca.min() >= 0.8 * fr.PASO_DIENTE_MM - 1e-9
    assert np.percentile(cerca, 99) < 1.3 * fr.PASO_DIENTE_MM


def test_un_reflejo_y_el_labio_no_se_cogen(mallas, boca, frente) -> None:
    dientes, mapa, camara = frente
    foto = bp.pinta_foto(mapa, dientes)
    rgb = foto.rgb.copy()
    centro = camara.lleva(mallas[0].v[mallas[0].q == 11])[0].mean(0).astype(int)
    yy, xx = np.mgrid[:TAM[1], :TAM[0]]
    rgb[np.hypot(xx - centro[0], yy - centro[1]) < 12] = 255
    # Un labio muy iluminado por encima de los dientes de la derecha.
    encima = (mapa == 1) & (xx < 600)
    rgb[encima] = [255, 190, 190]
    p = fr.pinta(*mallas[0], boca, "arriba", [fr.Foto(rgb, dientes)],
                 [bp.situada(dientes, camara)])
    assert p is not None
    px = camara.lleva(p.muestras.puntos)[0]
    de_foto = p.de == fr.DE_FOTO
    assert not (de_foto & (np.hypot(*(px - centro).T) < 10) & (p.muestras.pieza == 11)).any()
    encia = de_foto & (p.muestras.pieza == 0)
    assert encia.any() and not (encia & (px[:, 0] < 560)).any()


@pytest.mark.parametrize("de_masticar", [False, True])
def test_la_sombra_de_la_mejilla_no_parece_una_caries(de_masticar: bool) -> None:
    """Dos manchas igual de oscuras en los dientes y en la encía: una a media foto y otra al fondo.

    La de media foto es de verdad: una corona de metal, un lunar. La del fondo es la mejilla. En la
    foto de la cara de masticar llega más luz: si es gris, como aquí, también es metal.
    """
    n = 4000
    x = np.tile(np.linspace(-1, 1, n), 2)
    diente = np.arange(2 * n) < n
    media, fondo = (x > 0.45) & (x < 0.55), (x > 0.88) & (x < 0.95)
    plano = (np.where(diente, 0.5, 0.15) * np.where(media | fondo, 0.3, 1.0))[:, None].repeat(3, 1)
    m = fr.Muestras(np.column_stack([30 * x, np.where(diente, 0, 20), 0 * x]),
                    np.tile([0.0, 0, 1], (2 * n, 1)), np.where(diente, 36, 0),
                    np.full(2 * n, 36), np.ones(2 * n))
    mirada = fr._Mirada(plano, np.where(diente, 1, 2).astype(np.int8), np.ones(2 * n),
                        np.column_stack([x, 0 * x]), np.ones(2 * n), de_masticar)
    luz = np.repeat(-1.5 * x[:, None] ** 2, 3, axis=1)
    salida, = fr._sin_labios_ni_sombras(m, [mirada], [luz], plano[None])
    queda = salida.clase > 0
    assert queda[diente & media].all() and queda[diente & fondo].any() == de_masticar
    assert queda[~diente & media].any() != de_masticar and not queda[~diente & fondo].any()
    assert (salida.peso > 0).tolist() == queda.tolist()
    # De lo que no está en sombra solo se va la orilla.
    assert queda[~(media | fondo)].mean() > 0.95


@pytest.mark.parametrize("color, donde, se_queda", [
    ([1.0, 0.45, 0.3], (7, 10), False),   # la mejilla, que entra por fuera y es roja
    ([0.55, 0.5, 0.45], (7, 10), True),   # una corona de metal
    ([1.0, 0.45, 0.3], (4, 6), True),     # una caries en medio de la muela
])
def test_en_la_cara_de_masticar_la_sombra_entra_por_fuera(
        color: list[float], donde: tuple[int, int], se_queda: bool) -> None:
    x, y = (c.ravel() for c in np.meshgrid(np.arange(0, 10, 0.17), np.arange(0, 10, 0.17)))
    n, mancha = len(x), (x >= donde[0]) & (x <= donde[1])
    m = fr.Muestras(np.column_stack([x, y, 0 * x]), np.tile([0.0, 0, 1], (n, 1)),
                    np.full(n, 27), np.full(n, 27), np.ones(n))
    plano = np.where(mancha[:, None], 0.5 * np.array(color), [0.8, 0.7, 0.55])
    mirada = fr._Mirada(plano, np.ones(n, np.int8), np.ones(n),
                        np.column_stack([0.76 + 0.02 * x, 0 * x]), np.ones(n), True)
    salida, = fr._sin_labios_ni_sombras(m, [mirada], [np.zeros((n, 3))], plano[None])
    queda = salida.clase > 0
    assert queda[mancha].all() if se_queda else not queda[mancha].any()
    assert queda[~mancha].mean() > 0.85


def test_si_lo_poco_que_se_ve_esta_en_sombra_no_se_pinta_nada(monkeypatch) -> None:
    n = 400
    oscuro = np.arange(n) > 0.6 * n
    sitio = np.column_stack([np.linspace(0.8, 0.95, n), np.zeros(n)])
    # Medio milímetro de una muela, y a un lado ya no llega la luz.
    m = fr.Muestras(np.column_stack([np.linspace(0, 0.5, n), np.zeros((n, 2))]),
                    np.tile([0.0, 0, 1], (n, 1)), np.full(n, 37), np.full(n, 37), np.ones(n))
    mirada = fr._Mirada(np.where(oscuro, 0.01, 0.5)[:, None].repeat(3, 1), np.ones(n, np.int8),
                        np.ones(n), sitio, np.ones(n))
    monkeypatch.setattr(fr, "_iguala_luz",
                        lambda *_: [np.where(oscuro, -1.0, 0.0)[:, None].repeat(3, 1)])
    assert fr.colorea(m, {0: mirada}, {}) is None


def test_una_mancha_no_se_alarga_a_lo_que_no_se_ve() -> None:
    """Se ve medio diente, con una fisura oscura justo al borde de lo que se ve."""
    x, y = (c.ravel() for c in np.meshgrid(np.arange(0, 8, 0.15), np.arange(0, 8, 0.15)))
    n = len(x)
    m = fr.Muestras(np.column_stack([x, y, 0 * x]), np.tile([0.0, 0, 1], (n, 1)),
                    np.full(n, 26), np.full(n, 26), y)
    visto, fisura = x < 4, (x > 3.6) & (x < 4) & (y > 3) & (y < 5)
    color = np.where(fisura[:, None], 0.05, 0.5) * visto[:, None] * np.ones((n, 3))
    salida, _ = fr._rellena(m, color, np.where(visto, 1, 0), np.ones(n))
    assert salida[~visto].min() > 0.4
    assert (salida[fisura] == 0.05).all()


def test_si_ninguna_foto_vale_no_se_pinta_nada(mallas, boca, frente) -> None:
    foto = bp.pinta_foto(frente[1], frente[0])
    assert fr.pinta(*mallas[0], boca, "arriba", [foto], [fr.Situada(fr.NO_ENCAJA)]) is None


def test_los_puntos_cubren_la_superficie_sin_huecos(mallas) -> None:
    from scipy.spatial import cKDTree

    v, f, q = mallas[0]
    m = fr.muestrea(v, f, q)
    assert set(np.unique(m.pieza)) == set(np.unique(q))
    centros = v[f].mean(1)
    diente = (q[f] > 0).all(1)
    lejos, _ = cKDTree(m.puntos).query(centros[diente])
    assert lejos.max() < 1.5 * fr.PASO_DIENTE_MM
    assert np.allclose(np.linalg.norm(m.normales, axis=1), 1, atol=1e-5)


def test_separacion_de_una_camara_consigo_misma() -> None:
    c = bp.camara(bp.DE_FRENTE)
    assert separacion(c, c) == 0
    assert separacion(c, replace(c, sitio=c.sitio + [20, 0])) == pytest.approx(1.0, rel=0.05)


def test_la_arcada_ordena_sus_dientes(boca: Boca) -> None:
    arcada: Arcada | None = boca.arriba
    assert arcada is not None
    fila = [17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27]
    assert arcada.piezas.tolist() in (fila, fila[::-1])
