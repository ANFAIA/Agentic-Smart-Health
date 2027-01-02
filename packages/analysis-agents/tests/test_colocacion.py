"""Colocar los dientes de la lista: sobre una arcada sintética con dientes de anchura de tabla."""

from __future__ import annotations

import numpy as np
import pytest
from analysis_agents.colocacion import (
    TRAMO_MM,
    Pesos,
    _coloca,
    _Perfil,
    _reetiqueta,
    coloca,
    cuadrantes_contables,
    despliega,
)
from analysis_agents.dental import ancho_admitido
from analysis_agents.denticion import Limites, Seguridad, codigos_de_arcada
from analysis_agents.margen_metricas import area_por_vertice
from core_schemas import Denticion

PASO = 0.5


def _curva(largo: float) -> tuple[np.ndarray, np.ndarray]:
    """Una arcada en U, en planta y con los incisivos delante (−y en LPS), por longitud."""
    t = np.linspace(-1, 1, 4001)
    x, y = 27 * np.sin(np.pi / 2 * t), -45 * (1 - np.abs(t) ** 2.2)
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    f = (largo + 4) / s[-1]
    x, y, s = f * x, f * y, f * s
    u = np.arange(0, largo, PASO) + 2
    return np.c_[np.interp(u, s, x), np.interp(u, s, y)], u


def _arcada(arcada: str, faltan: tuple[int, ...] = (), talla: float = 1.0):
    """`(pos, tri, experto, hueco)`: una tira de encía con un bulto por diente.

    Donde falta uno queda su sitio, a la altura de la encía; `hueco` marca los vértices de esos
    rebordes con el número que falta, para poder pintar un diente encima.
    """
    codigos = [c for c in codigos_de_arcada(arcada) if c % 10 < 8]
    anchos = [talla * float(ancho_admitido(c) or 0) for c in codigos]
    linea, _ = _curva(sum(anchos) + 16)
    n, w = len(linea), np.arange(-7, 7.01, PASO)
    tangente = np.gradient(linea, axis=0)
    normal = np.c_[-tangente[:, 1], tangente[:, 0]] / np.linalg.norm(tangente, axis=1)[:, None]
    bordes = 8 + np.r_[0, np.cumsum(anchos)]
    u = np.arange(n) * PASO
    dueno = np.searchsorted(bordes, u, side="right") - 1
    pos, experto, hueco = [], [], []
    for i in range(n):
        k = dueno[i]
        dentro = 0 <= k < len(codigos)
        c = codigos[k] if dentro else 0
        r = 2 * abs((u[i] - (bordes[k] + bordes[k + 1]) / 2) / anchos[k]) if dentro else 1.0
        alto = 9.0 - 2.0 * r**4 if dentro and c not in faltan else 0.0
        perfil = alto * np.clip(1.4 - (np.abs(w) / 4) ** 4, 0, 1) - 0.25 * np.abs(w)
        muerde = -1.0 if arcada == "upper" else 1.0
        planta = linea[i] + normal[i] * w[:, None]
        pos.append(np.c_[planta, muerde * perfil])
        corona = np.abs(w) < 4.3
        experto.append(np.where(corona & (alto > 0), c, 0))
        hueco.append(np.where(corona & dentro & (alto == 0), c, 0))
    m = len(w)
    a = (np.arange(n - 1)[:, None] * m + np.arange(m - 1)).ravel()
    tri = np.r_[np.c_[a, a + 1, a + m], np.c_[a + 1, a + m + 1, a + m]]
    return np.concatenate(pos), tri, np.concatenate(experto), np.concatenate(hueco)


def _lista(arcada: str, faltan: tuple[int, ...] = (), **otras: str) -> Denticion:
    piezas = {str(c): "ausente" if c in faltan or c % 10 == 8 else "presente"
              for c in codigos_de_arcada(arcada)}
    return Denticion(origen="odontograma", revisada=True,
                     piezas=piezas | {k.lstrip("d"): v for k, v in otras.items()})


def _cambia(etiquetas: np.ndarray, **numeros: int) -> np.ndarray:
    fuera = etiquetas.copy()
    for viejo, nuevo in numeros.items():
        fuera[etiquetas == int(viejo.lstrip("d"))] = nuevo
    return fuera


def _bien(pred: np.ndarray, experto: np.ndarray) -> set[int]:
    return {int(c) for c in np.unique(experto[experto > 0])
            if (pred[experto == c] == c).mean() >= 0.5}


CORRIDAS = {"lower": ((35,), {"d36": 35, "d37": 36}), "upper": ((14,), {"d15": 14, "d16": 15,
                                                                        "d17": 16})}


@pytest.mark.parametrize("arcada", ["lower", "upper"])
def test_el_corrimiento_de_detras_del_hueco_se_deshace_entero(arcada: str) -> None:
    faltan, corridos = CORRIDAS[arcada]
    pos, tri, experto, _ = _arcada(arcada, faltan)
    modelo = _cambia(experto, **corridos)
    r = coloca(pos, tri, modelo, _lista(arcada, faltan), arcada)
    np.testing.assert_array_equal(r.etiquetas, experto)
    assert r.cuadrantes == (faltan[0] // 10,) and not r.no_encontrados
    assert r.como_dict(modelo)["renumbered_from"] == {k.lstrip("d"): v
                                                      for k, v in corridos.items()}


def test_lo_que_ya_cuadra_con_la_lista_no_se_toca() -> None:
    pos, tri, experto, _ = _arcada("lower", (46,))
    r = coloca(pos, tri, experto, _lista("lower", (46,)), "lower")
    np.testing.assert_array_equal(r.etiquetas, experto)
    assert r.cuadrantes == ()


def test_un_diente_pintado_sobre_el_reborde_se_borra_y_lo_demas_no_se_mueve() -> None:
    pos, tri, experto, hueco = _arcada("lower", (36,))
    modelo = np.where(hueco == 36, 36, experto)
    r = coloca(pos, tri, modelo, _lista("lower", (36,)), "lower")
    np.testing.assert_array_equal(r.etiquetas, experto)
    assert r.cuadrantes == ()          # bastó con borrar: no hizo falta recolocar


def test_corrido_y_ademas_con_un_diente_pintado_en_el_hueco() -> None:
    """El reborde lleva el 35 y los de detrás van corridos al otro lado: 36 por 37, 37 por 38."""
    pos, tri, experto, hueco = _arcada("lower", (35,))
    modelo = np.where(hueco == 35, 36, _cambia(experto, d36=37, d37=38))
    r = coloca(pos, tri, modelo, _lista("lower", (35,)), "lower")
    assert _bien(r.etiquetas, experto) == set(np.unique(experto)) - {0}
    assert set(np.unique(r.etiquetas)) == set(np.unique(experto))


def test_dos_dientes_con_un_solo_numero_se_parten_por_su_anchura() -> None:
    pos, tri, experto, _ = _arcada("lower")
    r = coloca(pos, tri, _cambia(experto, d37=36), _lista("lower"), "lower")
    assert _bien(r.etiquetas, experto) == set(np.unique(experto)) - {0}
    assert (r.etiquetas == experto).mean() > 0.97


def test_el_lado_que_cuadra_hace_de_ancla() -> None:
    pos, tri, experto, _ = _arcada("lower", (34,))
    modelo = _cambia(experto, d35=34, d36=35, d37=36)
    modelo[np.flatnonzero(experto == 45)[:20]] = 46       # una imperfección en el lado bueno
    r = coloca(pos, tri, modelo, _lista("lower", (34,)), "lower")
    derecha = experto // 10 == 4
    np.testing.assert_array_equal(r.etiquetas[derecha], modelo[derecha])
    np.testing.assert_array_equal(r.etiquetas[~derecha], experto[~derecha])


def test_los_dos_lados_corridos_a_la_vez() -> None:
    pos, tri, experto, _ = _arcada("lower", (34, 45))
    modelo = _cambia(experto, d35=34, d36=35, d37=36, d46=45, d47=46)
    r = coloca(pos, tri, modelo, _lista("lower", (34, 45)), "lower")
    np.testing.assert_array_equal(r.etiquetas, experto)
    assert r.cuadrantes == (3, 4)


@pytest.mark.parametrize("talla", [0.88, 1.15])
def test_los_dientes_grandes_y_los_pequenos_se_colocan_a_su_talla(talla: float) -> None:
    pos, tri, experto, _ = _arcada("upper", (25,), talla)
    r = coloca(pos, tri, _cambia(experto, d26=25, d27=26), _lista("upper", (25,)), "upper")
    np.testing.assert_array_equal(r.etiquetas, experto)
    assert r.talla == pytest.approx(talla, abs=0.08)


def test_da_igual_como_este_puesta_la_malla() -> None:
    pos, tri, experto, _ = _arcada("lower", (35,))
    giro = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
    giro *= np.linalg.det(giro)
    r = coloca(pos @ giro.T + 40.0, tri, _cambia(experto, d36=35, d37=36),
               _lista("lower", (35,)), "lower")
    np.testing.assert_array_equal(r.etiquetas, experto)


def test_si_la_lista_se_salta_un_diente_que_esta_no_se_sigue() -> None:
    """Seguirla correría los de detrás y dejaría un molar sin nombre: decide una persona."""
    pos, tri, experto, _ = _arcada("lower")
    r = coloca(pos, tri, experto, _lista("lower", (35,)), "lower")
    np.testing.assert_array_equal(r.etiquetas, experto)
    assert r.contradichos == (3,) and r.cuadrantes == () and not r.no_encontrados


def test_un_lado_contradicho_no_impide_arreglar_el_otro() -> None:
    pos, tri, experto, _ = _arcada("lower", (45,))
    modelo = _cambia(experto, d46=45, d47=46)
    r = coloca(pos, tri, modelo, _lista("lower", (35, 45)), "lower")
    np.testing.assert_array_equal(r.etiquetas, experto)
    assert r.contradichos == (3,) and r.cuadrantes == (4,)


def test_una_lista_desfasada_no_corre_a_los_demas() -> None:
    """El 35 se extrajo después del informe: los demás conservan su número."""
    pos, tri, experto, _ = _arcada("lower", (35,))
    r = coloca(pos, tri, experto, _lista("lower"), "lower")
    np.testing.assert_array_equal(r.etiquetas, experto)
    assert r.no_encontrados == (35,)


def test_si_la_lista_confunde_cual_falta_el_numero_sale_mal() -> None:
    """Falta el 35 y la lista dice que falta el 36: el molar que hay sale, mal, como 35.

    Salen las cuentas, así que nada lo contradice. Por eso el aviso compara la lista con la
    salida de ANTES de colocar.
    """
    pos, tri, experto, _ = _arcada("lower", (35,))
    r = coloca(pos, tri, experto, _lista("lower", (36,)), "lower")
    assert 36 not in r.etiquetas
    assert (r.etiquetas[experto == 36] == 35).mean() > 0.5


def test_sin_saber_cuantos_dientes_hay_no_se_recoloca_y_se_dice() -> None:
    pos, tri, experto, _ = _arcada("lower", (35,))
    modelo = _cambia(experto, d36=35, d37=36)
    for otras in ({"d33": "no_examinada"}, {"d75": "presente"}):
        lista = _lista("lower", (35,), **otras)
        assert cuadrantes_contables(lista, "lower") == {4}
        r = coloca(pos, tri, modelo, lista, "lower")
        assert r.cuadrantes == () and r.sin_contar == (3,)
        np.testing.assert_array_equal(r.etiquetas, modelo)     # un diente que está no se borra


def test_no_saber_del_tercer_molar_no_impide_colocar() -> None:
    pos, tri, experto, _ = _arcada("lower", (35,))
    lista = _lista("lower", (35,), d38="no_examinada", d48="no_examinada")
    r = coloca(pos, tri, _cambia(experto, d36=35, d37=36), lista, "lower")
    np.testing.assert_array_equal(r.etiquetas, experto)


def test_un_diente_de_la_lista_que_no_esta_en_el_escaneo_se_declara() -> None:
    pos, tri, experto, _ = _arcada("lower", (37,))
    r = coloca(pos, tri, experto, _lista("lower"), "lower")
    assert r.no_encontrados == (37,)
    assert _bien(r.etiquetas, experto) == set(np.unique(experto)) - {0}


def test_si_el_modelo_no_ve_ningun_diente_no_se_inventa_nada() -> None:
    pos, tri, experto, _ = _arcada("lower", (35,))
    r = coloca(pos, tri, np.zeros_like(experto), _lista("lower", (35,)), "lower")
    assert not r.etiquetas.any() and r.cuadrantes == ()
    assert set(r.no_encontrados) == set(np.unique(experto)) - {0}


def test_en_un_lado_sin_dientes_no_queda_ninguno() -> None:
    lado = tuple(range(41, 49))
    pos, tri, experto, hueco = _arcada("lower", lado)
    r = coloca(pos, tri, np.where(hueco == 44, 44, experto), _lista("lower", lado), "lower")
    np.testing.assert_array_equal(r.etiquetas, experto)
    assert r.sin_contar == ()


def test_no_se_coloca_un_diente_sobre_el_reborde_aunque_el_modelo_lo_pinte() -> None:
    """El 37 ya no está. El modelo pinta uno en su sitio y la lista no se ha enterado."""
    pos, tri, experto, hueco = _arcada("lower", (35, 37))
    modelo = np.where(hueco == 37, 37, _cambia(experto, d36=35))
    r = coloca(pos, tri, modelo, _lista("lower", (35,)), "lower")
    assert _bien(r.etiquetas, experto) == set(np.unique(experto)) - {0}
    assert r.no_encontrados == (37,) and (r.etiquetas[hueco == 37] > 0).mean() < 0.2


@pytest.mark.parametrize("sitios", [{36: (12, 30), 37: (30, 48)}, {36: (12, 28), 37: (32, 48)}])
def test_la_corona_que_asoma_de_su_sitio_no_se_pierde(sitios: dict) -> None:
    """La tabla no acierta el milímetro: un diente se estira sobre lo que queda sin nombre."""
    tramo = np.arange(60)
    una_sola = np.where((tramo >= 8) & (tramo < 52), 36, 0)      # el modelo no separó los dos
    p = _Perfil(tramo, np.ones(60), [36, 37], np.zeros((61, 2)))
    r = _reetiqueta(una_sola, sitios, p, np.ones(60))
    assert r.tolist() == [0] * 8 + [36] * 22 + [37] * 22 + [0] * 8


def test_una_etiqueta_que_cubre_media_boca_se_parte_entera() -> None:
    """Son tantos dientes que ninguno llega a `TROZO`."""
    tramo = np.arange(80)
    p = _Perfil(tramo, np.ones(80), [], np.zeros((81, 0)))
    r = _reetiqueta(np.full(80, 36), {31 + k: (10 * k, 10 * k + 10) for k in range(8)}, p,
                    np.ones(80))
    np.testing.assert_array_equal(r, 31 + tramo // 10)


def test_el_arco_crece_de_derecha_a_izquierda_y_el_hueco_se_ve_en_la_altura() -> None:
    for arcada, falta in (("lower", 36), ("upper", 25)):
        pos, tri, experto, hueco = _arcada(arcada, (falta,))
        arco = despliega(pos, tri, experto > 0, area_por_vertice(pos, tri), arcada)
        assert arco is not None
        centros = [arco.s[experto == c].mean() for c in codigos_de_arcada(arcada)
                   if (experto == c).any()]
        assert np.all(np.diff(centros) > 0)
        dentro = np.unique((arco.s[hueco == falta] / TRAMO_MM).astype(int))[3:-3]
        assert np.nanmax(arco.altura[dentro]) < -6


# ── Con un modelo que dice lo seguro que está ───────────────────────────────────

def _seguridad(modelo: np.ndarray, **encia: float) -> Seguridad:
    """Un modelo seguro de todo lo que pinta, menos de los dientes que se digan: `d48=0.3`."""
    codigos = (0, *codigos_de_arcada("lower"))
    prob = np.full((len(modelo), len(codigos)), 0.005)
    prob[np.arange(len(modelo)), [codigos.index(c) for c in modelo]] = 0.9
    prob[modelo > 0, 0] = 0.03
    for c, p in encia.items():
        suyo = modelo == int(c.lstrip("d"))
        prob[suyo, 0], prob[suyo, codigos.index(int(c.lstrip("d")))] = p, 0.9 - p
    return Seguridad(prob, codigos, Limites(encia=0.12, numero=0.6, tamano=1.8))


def _con_encia_alta(pos: np.ndarray, experto: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Detrás del 47 la encía sube hasta la mordida, y el modelo pinta ahí un 48."""
    pos, modelo = pos.copy(), experto.copy()
    m = len(np.arange(-7, 7.01, PASO))                    # vértices de lado a lado, en `_arcada`
    detras = np.arange(len(pos)) // m < int(8 / PASO)
    w = np.arange(len(pos)) % m * PASO - 7
    pos[detras, 2] += 8.0 * np.clip(1.4 - (np.abs(w[detras]) / 5.5) ** 4, 0, 1)
    modelo[detras & (np.abs(w) < 6.0)] = 48
    return pos, modelo


def test_un_numero_pintado_en_la_encia_que_sube_se_borra_y_no_corre_a_nadie() -> None:
    """Por la altura parece un diente. Lo que dice que no lo es son las dudas del modelo."""
    pos, tri, experto, _ = _arcada("lower")
    pos, modelo = _con_encia_alta(pos, experto)
    lista = _lista("lower")
    sin_mirar = coloca(pos, tri, modelo, lista, "lower")
    assert sin_mirar.contradichos == (4,) and 48 in sin_mirar.etiquetas
    r = coloca(pos, tri, modelo, lista, "lower", seguridad=_seguridad(modelo, d48=0.3))
    np.testing.assert_array_equal(r.etiquetas, experto)
    assert r.contradichos == r.cuadrantes == ()


def test_si_el_modelo_esta_seguro_de_ese_diente_decide_una_persona() -> None:
    pos, tri, experto, _ = _arcada("lower")
    pos, modelo = _con_encia_alta(pos, experto)
    r = coloca(pos, tri, modelo, _lista("lower"), "lower", seguridad=_seguridad(modelo))
    np.testing.assert_array_equal(r.etiquetas, modelo)
    assert r.contradichos == (4,)


def test_cambiar_el_numero_a_un_diente_cuesta_mas_cuanto_mas_seguro_esta_el_modelo() -> None:
    """Sobran mm para un diente: o se corre el que hay, o falta uno. Lo dice lo seguro que está."""
    tramo = np.arange(24)
    etiqueta = np.where(tramo < 14, 46, 0)
    for seguro, esperado in ((0.98, 46), (0.30, 47)):
        creida = np.zeros((25, 2))
        creida[1:, 0] = np.cumsum(np.where(etiqueta == 46, seguro, 0.0))
        creida[1:, 1] = np.cumsum(np.where(etiqueta == 46, 1 - seguro, 0.0))
        area = np.c_[np.r_[0.0, np.cumsum(etiqueta == 46)], np.zeros(25)]
        p = _Perfil(tramo, (etiqueta > 0).astype(float), [46, 47], area, creida)
        puestos = _coloca([(46, True), (47, True)], p, 1.0, Pesos(otro_numero=1.0), 2.0)
        assert list(puestos) == [esperado]


def test_los_pesos_son_los_que_se_fijaron_antes_de_medir() -> None:
    p = Pesos()
    assert (p.anchura, p.sin_altura, p.sin_nombre, p.sin_nombre_detras) == (0.3, 4.0, 2.0, 0.5)
    assert (p.no_encontrado, p.mezcla, p.linea_media) == (1.25, 1.0, 1.0)
    assert (p.corrimiento, p.corrimiento_en_hueco) == (0.75, 0.1)
    assert (p.otro_numero, p.otro_numero_maximo, p.detras_seguro) == (0.15, 4.0, 1.0)
