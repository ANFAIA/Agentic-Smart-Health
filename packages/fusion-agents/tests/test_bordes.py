"""Registro por el borde de cada diente (`fusion_agents.bordes`), sobre el maniquí de dos arcadas.

Cuánto se equivoca con anatomía de verdad no se prueba aquí: está en
`docs/research/registro-simulado.md`.
"""

from __future__ import annotations

import json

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


@pytest.fixture(scope="module", autouse=True)
def casi_recto():
    """Las coronas del maniquí son casi cilindros: 1,5 mm más arriba todavía encaja un 60 %, el
    doble que una boca. Aquí el aviso de que el paciente se movió salta más tarde."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(bordes, "SE_MOVIO", 0.7)
        yield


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


@pytest.mark.parametrize("voxel", [0.3, 0.249, 0.249 / 1.0275, 0.125, 0.075])
def test_la_rejilla_tiene_cada_voxel_en_su_sitio(voxel):
    """Con el tamaño redondeado a la centésima quedaban corridos, y había planos vacíos."""
    x = -31.7 + np.arange(int(60 / voxel)) * voxel
    sitio = np.stack(np.meshgrid(x, x[:20], [0.0, 0.5], indexing="ij"), axis=-1).reshape(-1, 3)
    origen = sitio.mean(axis=0)
    faltan = np.isin(sitio[:, 0], x[[7, 8, 30]])  # donde no hay nada denso no hay vóxel
    campo = {"centers": (sitio - origen).astype(np.float32)[~faltan], "origin": origen}
    rejilla = Rejilla.del_campo(campo, 1000 + sitio[~faltan, 0])  # el gris dice dónde está
    assert rejilla.gris.shape == (2, 20, len(x))
    _, _, j = np.nonzero(rejilla.gris != bordes.FUERA)
    assert len(j) == (~faltan).sum()
    np.testing.assert_allclose(rejilla.origen[1] + j * rejilla.paso[1],
                               rejilla.gris[rejilla.gris != bordes.FUERA] - 1000, atol=0.001)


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


def test_el_informe_se_puede_guardar_en_json(registrado):
    assert json.loads(json.dumps(registrado[2])) == registrado[2]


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


def dos_bocas(cbct, voxeles, segunda):
    """El CBCT con dos copias de la boca, una al lado de la otra: así sale si el paciente se mueve a
    media toma. `segunda`, qué parte del gris es de la segunda."""
    una = Rejilla.del_campo(*cbct)  # vóxeles de 0,4 mm
    gris = (1 - segunda) * una.gris[:, :, voxeles:] + segunda * una.gris[:, :, :-voxeles]
    k, i, j = np.nonzero(gris > bordes.FUERA)
    centros = np.c_[una.origen[1] + j * una.paso[1], una.origen[0] + i * una.paso[0], una.z[k]]
    return {"centers": centros}, gris[k, i, j]


def test_dos_sitios_igual_de_buenos_se_vetan_aunque_la_busqueda_solo_traiga_uno(cbct, escaneo):
    """Las dos copias, a 4,8 mm. Las ocho candidatas son giros de la misma, así que la otra hay que
    ir a buscarla."""
    _, r, informe = registra(*dos_bocas(cbct, 12, 0.5), *escaneo)
    assert "encaja casi igual" in r.veto and informe["veto"] == r.veto
    assert informe["runner_up"]["apart_mm"] == pytest.approx(4.8, abs=0.3)


def test_si_el_paciente_se_movio_a_media_toma_se_veta(cbct, escaneo, registrado):
    """Las dos copias, a 2 mm: se elegía una con confianza de sobra y sin decir nada."""
    _, r, informe = registra(*dos_bocas(cbct, 5, 0.5), *escaneo)
    assert r.veto.startswith("en el CBCT la boca sale dos veces, a ")
    assert informe["second_image"]["apart_mm"] == pytest.approx(2.0, abs=0.35)
    assert informe["second_image"]["relative_fit"] > 0.9
    assert registrado[1].veto is None and not any("se moviera" in m for m in motivos(registrado[2]))


def test_si_al_lado_encaja_a_medias_se_avisa_y_se_declara_esa_distancia(
        cbct, escaneo, registrado, monkeypatch):
    lado = registrado[2]["second_image"]
    monkeypatch.setattr(bordes, "SE_MOVIO", lado["relative_fit"] - 0.01)
    _, r, informe = registra(*cbct, *escaneo)
    assert r.veto is None and informe["uncertainty"]["U_median_mm"] == lado["apart_mm"]
    [aviso] = [m for m in motivos(informe) if "el paciente se moviera durante la toma" in m]
    assert f"hasta a {lado['apart_mm']:.1f} mm de su sitio" in aviso


def hacia_atras(W, fdi, dientes, mm):
    return W + np.isin(fdi, dientes)[:, None] * (0.0, mm, 0.0)


DE_DELANTE = [12, 11, 21, 22, 23]


@pytest.mark.parametrize("mm", [1.6, 3.0])
def test_si_se_han_movido_unos_dientes_se_apoya_en_los_demas(cbct, escaneo, mm):
    """Como al cerrar huecos con una ortodoncia. Se vetaba, con los demás en su sitio. A más de 2 mm
    los de delante ni siquiera encuentran su borde."""
    W, F, fdi = escaneo
    donde, r, informe = registra(*cbct, hacia_atras(W, fdi, DE_DELANTE, mm), F, fdi)
    assert r.veto is None and informe["veto"] is None
    quietos = [int(d) for d in informe["supported_by"]]
    assert not set(quietos) & set(DE_DELANTE) and len(quietos) >= 7
    suyos = np.isin(fdi, quietos)
    assert np.median(np.linalg.norm(donde - W, axis=1)[suyos]) < 0.3
    assert r.rms_overlap_mm < 0.45  # solo cuentan los que siguen en su sitio
    [aviso] = [m for m in motivos(informe) if "ortodoncia" in m]
    assert f"se apoya solo en {len(quietos)} de los 14 dientes" in aviso
    assert not any("se moviera" in m for m in motivos(informe))


def test_si_ningun_grupo_llega_a_la_mitad_se_veta(cbct, escaneo):
    """Los de delante hacia atrás y los de un lado hacia fuera: quedan cinco, cuatro y cinco."""
    W, F, fdi = escaneo
    un_lado = np.isin(fdi, [24, 25, 26, 27])[:, None] * (3.0, 0.0, 0.0)
    _, r, informe = registra(*cbct, hacia_atras(W, fdi, DE_DELANTE, 3.0) + un_lado, F, fdi)
    assert r.veto is not None and informe["supported_by"] is None
    assert not any("de mediana" in m for m in motivos(informe))  # vetado, no hay estimación


def test_con_todo_en_su_sitio_no_se_apoya_en_unos_pocos(registrado):
    assert registrado[2]["supported_by"] is None


def test_un_escaneo_que_no_es_de_esa_boca_se_veta(cbct, escaneo):
    """La misma arcada, un 15 % más larga de delante atrás."""
    W, F, fdi = escaneo
    _, r, informe = registra(*cbct, W * (1.0, 1.15, 1.0), F, fdi)
    assert r.veto is not None
    assert informe["scale"] is None  # de una pose que no vale no se saca un tamaño


@pytest.mark.parametrize("k", [1.028, 0.972])
def test_si_las_dos_pruebas_no_miden_lo_mismo_lo_dice_y_no_toca_la_pose(
        cbct, escaneo, monkeypatch, k):
    W, F, fdi = escaneo
    movidos, r, informe = registra(*cbct, W / k, F, fdi)
    e = informe["scale"]
    assert r.veto is None and e["cbct_over_scan"] == pytest.approx(k, abs=0.004)
    P, de = W[fdi > 0], fdi[fdi > 0] == int(e["farthest_tooth"])
    assert e["farthest_tooth"] in ("17", "27")
    assert e["farthest_tooth_mm"] == pytest.approx(
        abs(e["cbct_over_scan"] - 1) * np.linalg.norm(P[de].mean(0) - P.mean(0)), rel=0.05)
    [aviso] = [m for m in motivos(informe) if "no se sabe cuál" in m]
    assert f"un {abs(e['cbct_over_scan'] - 1):.1%} {'más' if k > 1 else 'menos'} que" in aviso
    assert f"queda a {e['farthest_tooth_mm']:.1f} mm de su sitio" in aviso

    monkeypatch.setattr(bordes, "mide_escala", lambda _, p, n: (1.0, p, n))
    sin_medirla, _, informe = registra(*cbct, W / k, F, fdi)
    assert np.array_equal(movidos, sin_medirla)
    assert not any("no se sabe cuál" in m for m in motivos(informe))


def test_si_los_dientes_no_encajan_por_el_tamano_el_veto_lo_dice(cbct, escaneo, monkeypatch):
    """Se veta igual, pero «no son de la misma boca» no era la explicación."""
    W, F, fdi = escaneo
    monkeypatch.setattr(bordes, "NO_ENCAJAN", 0.25)
    _, r, informe = registra(*cbct, W / 1.045, F, fdi)
    assert "dientes no encajan" in r.veto
    assert f"con el escaneo un {informe['scale']['cbct_over_scan'] - 1:.1%} más grande sí" in r.veto
    [sueltos] = [m for m in motivos(informe) if "por su cuenta se irían" in m]
    assert "o es por el tamaño" in sueltos


def test_si_miden_lo_mismo_no_dice_nada(registrado):
    assert registrado[2]["scale"]["cbct_over_scan"] == pytest.approx(1, abs=0.005)
    assert not any("no se sabe cuál" in m for m in motivos(registrado[2]))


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


def cortado(campo, hu, W, fdi, fuera):
    """El CBCT sin lo que queda por debajo de las cúspides de arriba: `fuera`, qué parte de las
    coronas no sale."""
    alto = campo["centers"][:, 2] + campo["origin"][2]
    queda = alto > np.quantile(W[fdi > 0, 2], fuera)
    return campo | {"centers": campo["centers"][queda]}, hu[queda]


@pytest.mark.parametrize("fuera", [0.2, 0.5])
def test_si_el_cbct_se_acaba_a_media_corona_la_pose_no_se_va(cbct, escaneo, fuera):
    """La media de lo que caía dentro subía moviendo la corona: con la mitad fuera, 1,1 mm."""
    W, F, fdi = escaneo
    movidos, r, informe = registra(*cortado(*cbct, W, fdi, fuera), W, F, fdi)
    assert r.veto is None and np.median(error(movidos, W, fdi)) < 0.3
    assert informe["crowns_cut_off"] == pytest.approx(fuera, abs=0.03)
    assert informe["scale"] is None
    assert max(informe["tooth_shift_mm"].values()) < 1
    [aviso] = [m for m in motivos(informe) if "se acaba a media corona" in m]
    assert f"deja fuera el {informe['crowns_cut_off']:.0%} de las coronas" in aviso


def test_con_el_cbct_entero_el_ajuste_es_el_de_siempre(cbct, escaneo, registrado, monkeypatch):
    def no_toca(*_, **__):
        raise AssertionError("las coronas caen dentro")

    monkeypatch.setattr(bordes, "pega_al_borde", no_toca)
    movidos, _, informe = registra(*cbct, *escaneo)
    assert np.array_equal(movidos, registrado[0])
    assert informe["crowns_cut_off"] == 0
    assert not any("media corona" in m for m in motivos(informe))


@pytest.mark.parametrize("limite, vale, dice", [
    ("SIN_CORONAS", 0.4, "con lo que queda no se sabe a qué altura van"),
    ("DENTRO_MINIMO", 0.6, "con tan poco no se sabe dónde va")])
def test_un_cbct_que_casi_no_trae_coronas_se_veta(cbct, escaneo, monkeypatch, limite, vale, dice):
    """Con la punta de cinco dientes en el borde del volumen llegaba a dar 0,7 de confianza."""
    W, F, fdi = escaneo
    monkeypatch.setattr(bordes, limite, vale)
    _, r, informe = registra(*cortado(*cbct, W, fdi, 0.5), W, F, fdi)
    assert r.veto.endswith(dice)
    assert not any("media corona" in m for m in motivos(informe))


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
