"""Los dos registros con los que se compara el nuestro: que hagan lo que dicen y que la cuenta sea
justa. Sin fabricar ningún paciente."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import registro_comparado as rc  # noqa: E402
from fusion_agents.registration import rotacion_de_vector  # noqa: E402
from ingestion_agents.cbct_agent import Serie  # noqa: E402

ARRIBA = np.array([0.0, 0.0, 1.0])
CODIGOS = (16, 14, 13, 12, 22, 23, 24, 26)  # de un extremo al otro de la arcada


PERFIL = np.array([[0, 0], [3.2, 0], [4, 2.5], [3.9, 5], [3, 8], [2.2, 14], [0.8, 20], [0, 20.5]])


def diente(ancho: float = 1.0, fondo: float = 1.0, paso: float = 0.3) -> rc.Superficie:
    """Un diente torneado, con la cara que muerde en z = 0 y 20 mm de alto: 8 de corona."""
    puntos, normales = [], []
    for (r0, z0), (r1, z1) in zip(PERFIL[:-1], PERFIL[1:], strict=True):
        for u in np.arange(0, 1, paso / np.hypot(r1 - r0, z1 - z0)):
            r = r0 + u * (r1 - r0)
            giro = np.arange(0, 2 * np.pi, paso / max(r, paso / 6))
            puntos.append(np.c_[r * np.cos(giro), r * np.sin(giro), np.full(len(giro), z0 + u * (
                z1 - z0))])
            normales.append(np.c_[(z1 - z0) * np.cos(giro), (z1 - z0) * np.sin(giro),
                                  np.full(len(giro), r0 - r1)])
    escala = np.array([ancho, fondo, 1.0])
    N = np.vstack(normales) / escala
    return rc.Superficie(np.vstack(puntos) * escala, N / np.linalg.norm(N, axis=1, keepdims=True))


def boca() -> dict[int, rc.Superficie]:
    dientes = {}
    for k, q in enumerate(CODIGOS):
        a = np.pi * (k + 0.5) / len(CODIGOS)
        sitio = np.array([-28 * np.cos(a), -32 * np.sin(a), 0.3 * (k % 3)])
        s = diente(0.9 + 0.04 * k, 1.0 - 0.03 * k)
        dientes[q] = rc.Superficie(s.puntos + sitio, s.normales)
    return dientes


def escaneado(dientes, R, t, mueve=None):
    """`(P, N, fdi)`: los 7 mm de abajo de cada diente, en un marco que va al CBCT con `(R, t)`."""
    P, N, fdi = [], [], []
    for q, s in dientes.items():
        corona = s.puntos[:, 2] < s.puntos[:, 2].min() + 7.0
        P.append(s.puntos[corona] + (mueve or {}).get(q, 0.0))
        N.append(s.normales[corona])
        fdi.append(np.full(corona.sum(), q))
    return (np.vstack(P) - t) @ R, np.vstack(N) @ R, np.concatenate(fdi)


POSE = rotacion_de_vector(np.array([1.2, -0.4, 0.7])), np.array([12.0, -35.0, 50.0])


def fallo(pose, P):
    """Cuánto se aparta cada punto de donde lo pondría la pose buena, en mm."""
    return np.linalg.norm(P @ pose[0].T + pose[1] - (P @ POSE[0].T + POSE[1]), axis=1)


def test_la_superficie_sale_en_su_sitio_con_los_cortes_salteados_y_mira_hacia_fuera():
    z = np.sort(np.random.default_rng(0).choice(np.arange(-8, 8, 0.3), 30, replace=False))
    z = np.r_[-8.3, z, 8.3]
    y, x = np.arange(-8, 8, 0.3), np.arange(-9, 9, 0.3)
    r = np.sqrt(z[:, None, None] ** 2 + y[:, None] ** 2 + x**2)
    s = rc.superficie(5.0 - r, 0.0, (z, y, x))
    lejos = np.linalg.norm(s.puntos, axis=1)
    assert len(s.puntos) > 1000 and np.abs(lejos - 5.0).max() < 0.1
    hacia = np.einsum("ij,ij->i", s.normales, s.puntos) / lejos
    assert hacia.min() > 0.9 and np.median(hacia) > 0.999


def test_cada_voxel_de_la_red_es_del_diente_mas_cercano_y_lo_lejano_de_ninguno():
    """Dos dientes de 4 vóxeles en una fila de 20; la red marca 15 seguidos."""
    fila = np.arange(20)
    dientes = {q: (np.zeros(3, int), (np.abs(fila - c) - 2.0)[None, None])
               for q, c in ((14, 4.0), (15, 9.0))}
    prob = ((fila >= 2) & (fila < 17)).astype(float)[None, None]
    partes, dice = rc.reparte(dientes, prob)
    assert np.flatnonzero(partes[14][0, 0]).tolist() == [2, 3, 4, 5, 6]
    assert np.flatnonzero(partes[15][0, 0]).tolist() == [7, 8, 9, 10, 11]
    assert dice == pytest.approx(2 * 6 / (15 + 6))  # dentro de los dientes: 3, 4, 5 y 8, 9, 10


def test_las_dos_segmentaciones_se_leen_del_mismo_fichero_y_sin_las_motas(tmp_path):
    z = y = x = np.arange(0, 12, 0.5)
    r = np.sqrt((z[:, None, None] - 6) ** 2 + (y[:, None] - 6) ** 2 + (x - 6) ** 2)
    red = np.clip(128 - 40 * (r - 3.0), 0, 255)  # una bola algo más pequeña que la de verdad
    red[1, 1, 1] = 255
    np.savez(tmp_path / "x-0.npz", dientes=[16], o16=np.zeros(3, int), d16=(r - 4.0), p16=red)
    for cual, radio in (("exacta", 4.0), ("red", 3.0)):
        quedan = np.arange(len(z)) % 3 != 1
        s = rc.superficies(tmp_path / "x-0.npz", (z, y, x), quedan, cual)[16]
        assert np.abs(np.linalg.norm(s.puntos - 6, axis=1) - radio).max() < 0.15


def test_los_centroides_con_raiz_dejan_la_arcada_corrida_y_solo_con_la_corona_casi_no():
    dientes = boca()
    P, _, fdi = escaneado(dientes, *POSE)
    entero = fallo(rc.por_centroides(P, fdi, dientes), P)
    corona = fallo(rc.arranque(P, fdi, dientes, ARRIBA), P)
    assert entero.min() > 4.0 and corona.max() < 0.5


def test_el_publicado_llega_al_sitio_desde_los_centroides():
    dientes = boca()
    P, N, fdi = escaneado(dientes, *POSE)
    for segmentacion in rc.KIM:
        pose, poses, destino = rc.kim(P, N, fdi, dientes, segmentacion)
        assert fallo(pose, P).max() < 0.05
        assert set(poses) == set(CODIGOS)
        assert rc.encajan(P, fdi, destino, pose) == 1.0


def test_la_etapa_fina_endereza_un_extremo_que_el_escaner_ha_doblado():
    """Los dos últimos dientes, corridos: un solo movimiento no puede poner bien toda la arcada."""
    dientes, mueve = boca(), {24: np.array([0.3, 0.0, 0.0]), 26: np.array([0.5, 0.0, 0.0])}
    P, N, fdi = escaneado(dientes, *POSE, mueve)
    gruesa, poses, _ = rc.kim(P, N, fdi, dientes, "exacta")
    suyo = P[fdi == 26]
    bueno = suyo @ POSE[0].T + POSE[1] - mueve[26]

    def aparta(pose):
        return np.linalg.norm(suyo @ pose[0].T + pose[1] - bueno, axis=1).mean()

    assert aparta(gruesa) > 0.3 and aparta(poses[26]) < 0.1


def test_sin_nada_a_mano_el_ajuste_se_queda_donde_estaba():
    dientes = boca()
    P, N, fdi = escaneado(dientes, *POSE)
    lejos = POSE[0], POSE[1] + 200.0
    R, t = rc.icp(P, N, fdi, rc.Destino(dientes), *lejos, topes=(1.0,))
    assert np.array_equal(R, lejos[0]) and np.array_equal(t, lejos[1])


def test_el_contorno_de_la_imagen_sale_donde_el_gris_cruza_el_umbral():
    gris = np.zeros((40, 40, 40), np.float32)
    gris[10:30, 10:30, 10:30] = 2000.0
    serie = Serie(volume=gris, spacing=(0.5, 0.5, 0.5), patient_id="", huecos=0, z_es_superior=True,
                  z=5.0 + 0.5 * np.arange(40), origin_xy=(-3.0, 2.0))
    destino = rc.contorno(serie, np.ones(40, bool), np.array([[6.0, 11.0, 14.0]]))
    assert destino.puntos.min(0) == pytest.approx([1.75, 6.75, 9.75])
    assert destino.puntos.max(0) == pytest.approx([11.75, 16.75, 19.75])


def una_arcada(etiquetas):
    """Un escaneo de cuatro vértices por diente, con las etiquetas del clínico 14, 15 y 16."""
    fdi = np.repeat([14, 15, 16], 4)
    V = np.random.default_rng(1).normal(size=(12, 3)) + np.repeat([0, 20, 40], 4)[:, None]
    F = np.arange(12).reshape(4, 3)
    return rc.Escaneo(V, F, np.asarray(etiquetas), fdi, V + 1.0, ARRIBA, ARRIBA)


def test_los_numeros_se_casan_con_los_del_escaneo_solo_si_es_el_suyo():
    """El modelo ha numerado 15 y 16 como 16 y 17."""
    e = una_arcada(np.repeat([14, 16, 17], 4))
    dientes = {q: diente() for q in (14, 15, 16)}
    *_, fdi, casados = e.entrada(dientes, "red", suyo=True)
    assert set(casados) == {14, 16, 17} and casados[16] is not dientes[16]
    assert np.array_equal(casados[16].puntos, dientes[15].puntos) and len(fdi) == 12
    *_, fdi, casados = e.entrada(dientes, "red", suyo=False)
    assert set(casados) == {14, 16} and set(fdi) == {14, 16}
    *_, fdi, casados = e.entrada(dientes, "exacta", suyo=True)
    assert set(casados) == {14, 15, 16}


def test_el_error_mueve_cada_diente_con_su_pose_y_lo_que_no_tiene_con_el_mas_cercano():
    e = una_arcada(np.repeat([14, 15, 0], 4))
    buena, mala = (np.eye(3), np.ones(3)), (np.eye(3), np.ones(3) + [0.0, 0.0, 2.0])
    r = e.error({14: buena, 15: mala}, e.etiquetas)
    assert r["max_mm"] == pytest.approx(2.0) and r["vertical_mm"] == pytest.approx(4 / 3)


def fila(k, mediana, maximo=1.0, **mas):
    return {"patient": f"x/{k // 2}", "arch": ("inferior", "superior")[k % 2], "mode": "auto",
            "slices_removed": False, "commit": "abc", "seconds": 1.0, "rotation_deg": 0.5,
            "error": {"median_mm": mediana, "max_mm": maximo, "vertical_mm": 0.0}} | mas


def test_gana_quien_queda_mas_cerca_en_20_de_24_y_no_saca_a_ninguno_del_limite():
    nuestro = [fila(k, 0.15) for k in range(24)]

    def frente(cerca, maximo=1.0, mm=0.05):
        return rc.compara([fila(k, mm if k < cerca else 0.3, maximo) for k in range(24)], nuestro)

    assert [frente(c)["winner"] for c in (20, 19, 5, 4)] == ["other", "tie", "tie", "ours"]
    assert frente(24, maximo=1.6)["winner"] == "tie", "más cerca, pero saca escaneos del límite"
    assert frente(24)["matters"] is True and frente(24, mm=0.12)["matters"] is False
    sin_pose = rc.compara([fila(k, 0.05) for k in range(23)] + [{"patient": "x/11", "arch": "z"}],
                          nuestro)
    assert sin_pose["winner"] == "tie" and sin_pose["other_closer"] == 23
    assert rc.compara(nuestro[:5], nuestro[:5])["winner"] is None
    with pytest.raises(ValueError, match="no son los mismos"):
        rc.compara(nuestro[:5], nuestro)


def test_la_tabla_dice_quien_se_da_la_vuelta_y_quien_avisa():
    nuestras = [fila(k, 0.15, vetoed=False) for k in range(24)] + [
        fila(k, 0.0, mode=rc.DE_OTRO, vetoed=True) for k in range(24)]
    suyas = [fila(k, 0.05, mode="kim-exacta", warned=k == 0, rotation_deg=170.0 if k == 1 else 0.1)
             for k in range(24)] + [
        {**fila(k, 0.0), "mode": "kim-exacta" + rc.CON_OTRO, "warned": k > 2} for k in range(24)]
    r = rc.resume(suyas, nuestras)
    c = r["series"]["completa"]["kim-exacta"]
    assert (c["flipped"], c["good_warned"], c["other_person_warned"]) == (1, 1, [21, 24])
    texto = rc.informe_md(r)
    assert "| 0.05 (0.05–0.05) | 1.00 | 1.00 | 24 de 24 | 1 | 1 de 24 | 21 de 24 |" in texto
    assert "(se juzga) | 24 | 0 | -0.100 | el otro |" in texto
