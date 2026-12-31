"""Registro por el borde de cada diente (`fusion_agents.bordes`), sobre el maniquí de dos arcadas.

Cuánto se equivoca con anatomía de verdad no se prueba aquí: está en
`docs/research/registro-simulado.md`.
"""

from __future__ import annotations

import numpy as np
import pytest
from export_agents.anatomia import anatomical_frame
from fantasma_arcada import campo_cbct, escaneo_superior, rotacion
from fusion_agents import bordes
from fusion_agents.bordes import Rejilla, busca_borde, motivos, prepara_bordes
from fusion_agents.registration import quaternion_to_matrix
from scipy.spatial import cKDTree

# El marco del escáner, girado y desplazado respecto al CBCT como en un caso real.
ROT, TRAS = rotacion(np.array([1.0, 0.2, -0.1]), 105), np.array([3.0, 5.0, -2.0])
BOCA = rotacion(np.array([1.0, 0.0, 0.0]), 8)  # el plano oclusal no está horizontal


@pytest.fixture(scope="module")
def cbct():
    return campo_cbct(paso=0.4, inclinacion=BOCA, raices="realistas", esmalte="capa",
                      desenfoque_mm=0.4, oclusion="sobremordida",
                      cortes_z=np.arange(-20.0, 20.0, 0.4))  # corte a corte gasta menos memoria


@pytest.fixture(scope="module")
def escaneo():
    """`(vértices en su sitio, caras, FDI)`: 2 mm de encía van etiquetados como diente."""
    V, F, fdi = escaneo_superior(encia="cuello", desborde_mm=2.0)
    return V @ BOCA.T, F, fdi


def sin_dos_de_cada_tres_cortes(campo, hu):
    z = np.round(campo["centers"][:, 2], 3)
    alturas = np.unique(z)
    quedan = np.isin(z, alturas[np.random.default_rng(3).random(len(alturas)) < 1 / 3])
    return campo | {"centers": campo["centers"][quedan]}, hu[quedan]


def registra(campo, hu, W, F, fdi):
    """`(dónde deja los vértices, resultado, informe)`. `W` son los vértices en su sitio."""
    V = (W - TRAS) @ ROT  # como los escribe el escáner
    base, motivo = anatomical_frame(V, fdi)
    assert base is not None, motivo
    origen, destino, registrador, informe = prepara_bordes(
        campo, hu, V, F, fdi, np.stack([base.derecha, base.anterior, base.superior]))
    r = registrador(origen, destino)
    return V @ quaternion_to_matrix(r.rotation).T + r.translation, r, informe


def error(movidos, W, fdi):
    return np.linalg.norm(movidos - W, axis=1)[fdi > 0]


@pytest.fixture(scope="module")
def registrado(cbct, escaneo):
    return registra(*cbct, *escaneo)


def test_pone_las_coronas_en_su_sitio(registrado, escaneo):
    W, _, fdi = escaneo
    movidos, r, _ = registrado
    e = error(movidos, W, fdi)
    assert np.median(e) < 0.3 and e.max() < 0.5
    assert r.converged and r.rms_efectivo_mm < 0.45 and r.overlap_fraction > 0.6


def test_y_tambien_si_faltan_dos_de_cada_tres_cortes(cbct, escaneo):
    movidos, r, informe = registra(*sin_dos_de_cada_tres_cortes(*cbct), *escaneo)
    e = error(movidos, escaneo[0], escaneo[2])
    # Las cúspides del maniquí son elipsoides lisos y ahí la altura se ve peor que en una de verdad.
    assert np.median(e) < 0.7 and e.max() < 1.2
    assert informe["measured_fraction"] < 0.6  # lo que cae en un hueco no se mide


def test_no_depende_del_orden_del_fichero_ni_del_sentido_de_las_caras(cbct, escaneo, registrado):
    W, F, fdi = escaneo
    orden = np.random.default_rng(0).permutation(len(W))
    movidos, _, _ = registra(*cbct, W[orden], np.argsort(orden)[F][:, ::-1], fdi[orden])
    assert np.abs(movidos - registrado[0][orden]).max() < 0.02


def test_no_hay_azar(cbct, escaneo, registrado, monkeypatch):
    monkeypatch.setattr(np.random, "default_rng", lambda *_: pytest.fail("ha pedido azar"))
    assert np.array_equal(registra(*cbct, *escaneo)[0], registrado[0])


def test_un_diente_que_se_ha_movido_sale_por_su_nombre(cbct, escaneo, registrado):
    W, F, fdi = escaneo
    fuera = np.where((fdi == 13)[:, None], np.array([0.0, 0.0, 1.5]), 0.0)
    _, _, informe = registra(*cbct, W + fuera, F, fdi)
    assert informe["tooth_shift_mm"]["13"] == pytest.approx(1.5, abs=0.4)
    assert any("(13)" in m and "por su cuenta" in m for m in motivos(informe))
    assert not any("(13)" in m for m in motivos(registrado[2]))


def test_lo_declarado_nunca_baja_de_lo_que_no_se_puede_ver(registrado):
    u = registrado[2]["uncertainty"]
    assert u["U_median_mm"] >= u["systematic_mm"]
    assert all(v >= u["systematic_mm"] for v in u["per_tooth"].values())
    assert "no el error medido en este paciente" in motivos(registrado[2])[0]


def test_si_otra_pose_encaja_casi_igual_hay_veto(cbct, escaneo, registrado, monkeypatch):
    _, r, informe = registrado
    assert r.veto is None and informe["runner_up"]["relative_fit"] < 0.9
    monkeypatch.setattr(bordes, "EMPATE", informe["runner_up"]["relative_fit"] - 0.01)
    assert "encaja casi igual" in registra(*cbct, *escaneo)[1].veto


def test_dos_sitios_igual_de_buenos_se_vetan_aunque_la_busqueda_solo_traiga_uno(cbct, escaneo):
    """Un CBCT con dos copias de la boca, una 4,8 mm al lado de la otra. Las ocho candidatas son
    giros de la misma copia, así que la otra hay que ir a buscarla."""
    una, n = Rejilla.del_campo(*cbct), 12  # vóxeles de 0,4 mm
    gris = 0.5 * (una.gris[:, :, n:] + una.gris[:, :, :-n])
    k, i, j = np.nonzero(gris > bordes.FUERA)
    centros = np.c_[una.origen[1] + j * una.paso[1], una.origen[0] + i * una.paso[0], una.z[k]]
    _, r, informe = registra({"centers": centros}, gris[k, i, j], *escaneo)
    assert "encaja casi igual" in r.veto and informe["veto"] == r.veto
    assert informe["runner_up"]["apart_mm"] == pytest.approx(4.8, abs=0.3)


def test_unos_dientes_que_no_encuentran_su_sitio_tambien_cuentan_para_vetar(cbct, escaneo):
    """Cinco de delante, 3 mm atrás: a menos de 2 mm no encuentran su borde."""
    W, F, fdi = escaneo
    delante = np.isin(fdi, [12, 11, 21, 22, 23])[:, None]
    _, r, informe = registra(*cbct, W + delante * (0.0, 3.0, 0.0), F, fdi)
    assert "5 de 14 dientes no encajan" in r.veto
    assert [d for d, s in informe["tooth_shift_mm"].items() if s is None] == [
        "11", "12", "21", "22", "23"]
    assert not any("de mediana" in m for m in motivos(informe))  # vetado, no hay estimación


def test_un_escaneo_que_no_es_de_esa_boca_se_veta(cbct, escaneo):
    """La misma arcada, un 15 % más larga de delante atrás."""
    W, F, fdi = escaneo
    _, r, _ = registra(*cbct, W * (1.0, 1.15, 1.0), F, fdi)
    assert r.veto is not None


def test_donde_el_cbct_no_tiene_un_diente_lo_dice(cbct, escaneo):
    """Falta el 16 en el CBCT: lo pusieron después, o el escáner etiqueta como diente otra cosa."""
    campo, hu = cbct
    W, F, fdi = escaneo
    sitio = campo["centers"] + campo["origin"]
    otro = fdi[fdi > 0][cKDTree(W[fdi > 0]).query(sitio)[1]] != 16
    _, r, informe = registra(campo | {"centers": campo["centers"][otro]}, hu[otro], W, F, fdi)
    assert informe["tooth_shift_mm"]["16"] is None and r.veto is None
    assert any("donde el escáner tiene 16" in m for m in motivos(informe))


def test_sin_dientes_en_el_cbct_no_hay_registro(cbct, escaneo):
    campo, hu = cbct
    with pytest.raises(ValueError, match="borde en el CBCT"):
        registra(campo, np.full(len(hu), 310.0), *escaneo)


def test_con_un_corte_en_las_coronas_dice_que_no_puede(cbct, escaneo):
    """Ninguna pose llegaba al mínimo de vértices, todas valían cero, y se dividía por él."""
    campo, hu = cbct
    z = np.round(campo["centers"][:, 2], 3)
    quedan = np.isin(z, np.unique(z)[7::25])  # uno cada 10 mm: uno solo cruza las coronas
    with pytest.raises(ValueError, match="algún corte del CBCT"):
        registra(campo | {"centers": campo["centers"][quedan]}, hu[quedan], *escaneo)


def test_el_borde_se_encuentra_entre_dos_voxeles_y_sin_umbral():
    """Una pared que baja de 1200 o de 2000 a cero: el borde es el mismo."""
    x = np.arange(-6, 6.01, 0.3)
    z, y, q = np.meshgrid(x, x, x, indexing="ij")
    centros = np.stack([q, y, z], -1).reshape(-1, 3)
    for alto in (1200.0, 2000.0):
        hu = alto / (1 + np.exp((centros[:, 0] - 0.47) / 0.15))
        duro = hu >= 300
        rejilla = Rejilla.del_campo({"centers": centros[duro]}, hu[duro])
        r, pendiente, medido = busca_borde(
            rejilla, np.zeros((1, 3)), np.array([[1.0, 0.0, 0.0]]), 2.0)
        assert medido[0] and pendiente[0] > 0 and r[0] == pytest.approx(0.47, abs=0.05)
