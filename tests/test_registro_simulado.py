"""La medida del error sobre los simulados: que diga la distancia que hay, ni más ni menos."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import registro_simulado as rs  # noqa: E402
from export_agents.stl import write_binary_stl  # noqa: E402
from fusion_agents.registration import matrix_to_quaternion, rotacion_de_vector  # noqa: E402
from ingestion_agents.cbct_agent import Serie  # noqa: E402
from ingestion_agents.mesh_agent import read_mesh  # noqa: E402


def serie(cortes=100, paso=0.3):
    return Serie(volume=np.zeros((cortes, 4, 4), np.float32), spacing=(0.3, 0.3, paso),
                 patient_id="", z=-30.0 + np.arange(cortes) * paso, huecos=0, z_es_superior=True)


def test_con_huecos_solo_faltan_cortes_en_las_coronas_y_queda_uno_de_cada_tres():
    entera = serie(200)
    s = rs.con_huecos(entera, "apartados-1/3")
    centro = np.abs(entera.z - entera.z.mean()) <= 11.0
    estan = np.isin(entera.z, s.z)
    assert estan[np.abs(entera.z - entera.z.mean()) > 12.0].all()
    assert estan[centro].mean() == pytest.approx(1 / 3, abs=0.03)
    assert np.diff(s.z).max() == pytest.approx(1.5) and s.huecos > 0
    assert len(s.volume) == len(s.z)


def test_cada_paciente_de_cada_grupo_pierde_sus_cortes():
    unos = [rs.con_huecos(serie(200), p).z for p in ("diseno/3", "apartados-1/3", "apartados-1/4")]
    assert np.array_equal(unos[0], rs.con_huecos(serie(200), "diseno/3").z)
    assert not np.array_equal(unos[0], unos[1]) and not np.array_equal(unos[1], unos[2])


def test_el_error_vertical_es_positivo_hacia_la_raiz():
    sitio = np.random.default_rng(0).normal(size=(500, 3)) * 20
    raiz = np.array([0.0, 0.0, 1.0])
    e = rs.error_de(sitio + 1.2 * raiz, sitio, raiz)
    assert e == pytest.approx({"median_mm": 1.2, "p95_mm": 1.2, "max_mm": 1.2, "vertical_mm": 1.2})
    assert rs.error_de(sitio - 0.5 * raiz, sitio, raiz)["vertical_mm"] == pytest.approx(-0.5)


def arcada():
    """Una rejilla ondulada con dos «piezas»: basta para leer un STL y contar vértices."""
    x, y = np.meshgrid(np.arange(30.0), np.arange(20.0), indexing="ij")
    V = np.c_[x.ravel(), y.ravel(), np.sin(x.ravel() / 4) * 2]
    i = np.arange(600).reshape(30, 20)
    F = np.vstack([np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:]], -1).reshape(-1, 3),
                   np.stack([i[:-1, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 3)])
    fdi = np.where(x.ravel() < 10, 16, np.where(x.ravel() < 20, 11, 0))
    return V, F, fdi


def paciente(carpeta: Path, R: np.ndarray, t: np.ndarray) -> None:
    V, F, fdi = arcada()
    (carpeta / "fdi-superior").mkdir(parents=True)
    write_binary_stl(carpeta / "escaneo-superior.stl", V, F)
    leido = read_mesh(carpeta / "escaneo-superior.stl")["positions"]
    orden = np.array([np.argmin(np.linalg.norm(V - v, axis=1)) for v in leido])
    np.savez(carpeta / "verdad.npz", superior_sitio=(V @ R.T + t)[orden],
             superior_fdi=fdi[orden], boca_a_cbct=np.c_[np.eye(3), [0.0, 0.0, 7.0]])
    np.save(carpeta / "fdi-superior" / "etiquetas_upper.npy", fdi[orden])


@pytest.fixture
def medida(tmp_path, monkeypatch):
    """`(carpeta de salida, qué se ha pedido registrar)` de un paciente cuyo registro falla 0,8 mm
    hacia la raíz con `auto` y lanza una excepción con el anatómico."""
    R, t = rotacion_de_vector(np.array([0.1, 0.4, -0.2])), np.array([3.0, -40.0, 12.0])
    paciente(tmp_path / "diseno" / "0", R, t)
    llamadas = []

    class Falso:
        def __init__(self, *_, **kw):
            assert kw["cbct_recorte_dental"] is True  # como en `caso_completo.py`

        def run(self, caso):
            return caso

        def fuse(self, r, *, registro, dos_arcadas, etiquetas_origen, malla):
            llamadas.append((registro, rs.por_cortes.plano_oclusal_del_esmalte(np.arange(9.0))))
            assert dos_arcadas and (etiquetas_origen > 0).any() and malla.name.startswith("escaneo")
            if registro == "anatomico":
                raise RuntimeError("se ha roto")
            tr = SimpleNamespace(rotation=matrix_to_quaternion(R),
                                 translation=t + np.array([0.0, 0.0, 0.8]))
            return SimpleNamespace(
                registration_report={"method": rs.POR_CORTES, "occlusal_plane_mm": 8.5,
                                     "threshold_spread_mm": {"median": 0.3}}, hitl_reasons=[],
                snapshot=SimpleNamespace(provenance=SimpleNamespace(transform=tr, confidence=0.9)))

    monkeypatch.setattr(rs, "IngestionPipeline", Falso)
    monkeypatch.setattr(rs.cbct_agent, "_read_series", lambda _: serie())
    monkeypatch.setattr(rs, "limpia", lambda V, e: (e, {}))
    salida = tmp_path / "medida"
    salida.mkdir()
    rs.mide_escaneo(tmp_path / "diseno" / "0", "superior", salida, "abc123")
    return salida, llamadas


def test_mide_la_distancia_a_la_verdad_y_no_repite_lo_hecho(medida, tmp_path):
    salida, llamadas = medida
    filas = [json.loads(p.read_text()) for p in sorted(salida.glob("*.json"))]
    assert len(filas) == len(llamadas) == 5
    for f in (f for f in filas if f["mode"] != "anatomico"):
        assert f["error"]["median_mm"] == pytest.approx(0.8, abs=1e-3)
        assert f["error"]["vertical_mm"] == pytest.approx(0.8, abs=1e-3)
        assert f["floor"]["max_mm"] < 1e-3 and f["rotation_deg"] < 0.01
        assert set(f["per_tooth"]) == {"16", "11"} and f["declared_mm"] == 0.3
        assert f["plane_error_mm"] == 8.5 - 7.0 and f["commit"] == "abc123"
    rs.mide_escaneo(tmp_path / "diseno" / "0", "superior", salida, "abc123")
    assert len(llamadas) == 5  # lo ya medido no se repite


def test_s7_registra_el_escaneo_del_siguiente_con_sus_etiquetas_y_no_mide_error(
        medida, tmp_path, monkeypatch):
    paciente(tmp_path / "diseno" / "1", np.eye(3), np.zeros(3))
    pedidos = []
    fuse = rs.IngestionPipeline.fuse
    monkeypatch.setattr(rs.IngestionPipeline, "fuse", lambda self, r, **kw: (
        pedidos.append((kw["registro"], kw["malla"].parent.name, r.mesh.parent.name)),
        fuse(self, r, **kw))[1])
    salida = tmp_path / "con-otro"
    salida.mkdir()
    rs.mide_escaneo(tmp_path / "diseno" / "0", "superior", salida, "abc123", ("auto", "bordes"),
                    tmp_path / "diseno" / "1")
    assert pedidos == [("auto", "0", "0"), ("bordes", "0", "0"), ("bordes", "1", "1")] * 2
    de_otro = json.loads(
        (salida / "diseno-0-superior-bordes-con-el-escaneo-de-otro-huecos.json").read_text())
    assert "error" not in de_otro and de_otro["vetoed"] is False and de_otro["confidence"] == 0.9


def test_solo_s4_usa_el_plano_oclusal_verdadero(medida):
    producto = rs.por_cortes.plano_oclusal_del_esmalte(np.arange(9.0))
    assert producto != 7.0
    assert medida[1] == [("auto", producto), ("anatomico", producto), ("auto", producto),
                         ("anatomico", producto), ("auto", 7.0)]


def test_un_registro_que_lanza_una_excepcion_se_anota_y_cuenta_como_sin_pose(medida):
    f = json.loads((medida[0] / "diseno-0-superior-anatomico-completa.json").read_text())
    assert f["exception"] == "RuntimeError: se ha roto" and "error" not in f
    r = rs.resume([f])
    assert r["conditions"]["anatomico, completa"]["criteria"]["S3"]["without_pose"] == 1
    assert "ninguno da pose" in rs.informe_md(r)


def fila(maximo=1.0, *, mediana=0.3, declara=0.5, confianza=0.9, vertical=0.0, k=0,
         arcada="superior", huecos=True, modo="auto", metodo=rs.POR_CORTES, plano=0.0,
         vetado=False):
    """Un escaneo medido. Con `maximo=None`, uno que no dio pose."""
    f = {"mode": modo, "slices_removed": huecos, "arch": arcada, "patient": f"x/{k}",
         "seconds": 1.0, "commit": "abc123", "method": metodo, "plane_error_mm": plano,
         "vetoed": vetado}
    return f if maximo is None else f | {
        "error": {"median_mm": mediana, "max_mm": maximo, "vertical_mm": vertical},
        "confidence": confianza, "declared_mm": declara}


def test_s1_exige_que_los_24_queden_dentro_y_sin_pose_es_un_fallo():
    assert rs.criterios([fila(1.5)] * 24)["S1"] == {"met": True, "count": 24, "of": 24}
    assert rs.criterios([fila(1.5)] * 23 + [fila(1.51)])["S1"]["met"] is False
    assert rs.criterios([fila()] * 23 + [fila(None)])["S1"] == {
        "met": False, "count": 23, "of": 24}
    # Un registro vetado sale con confianza cero, y cuenta por su error como cualquier otro.
    assert rs.criterios([fila()] * 23 + [fila(confianza=0.0)])["S1"]["met"] is True


def test_si_faltan_escaneos_no_se_dice_ni_si_ni_no():
    c = rs.criterios([fila()] * 22 + [fila(9.0, confianza=0.1)])
    assert [c[q]["met"] for q in ("S1", "S2", "S3")] == [None] * 3


def test_s2_pide_20_de_24_y_dice_cuanto_se_declara():
    cubre, no = fila(mediana=0.5, declara=0.5), fila(mediana=0.51, declara=0.5)
    assert rs.criterios([cubre] * 20 + [no] * 4)["S2"]["met"] is True
    assert rs.criterios([cubre] * 19 + [no] * 5)["S2"]["met"] is False
    nada = rs.criterios([fila(mediana=27.0, declara=41.0)] * 20 + [fila(declara=None)] * 3
                        + [fila(None)])["S2"]
    assert nada == {"met": True, "count": 20, "of": 24, "declared_median_mm": 41.0}


def test_s3_mira_si_los_que_fallan_salen_con_poca_confianza():
    avisa, calla = fila(4.0, confianza=0.69), fila(4.0, confianza=0.7)
    assert rs.criterios([avisa] * 9 + [calla] + [fila()] * 14)["S3"] == {
        "met": True, "count": 9, "of": 10, "without_pose": 0, "trusted": 15}
    s3 = rs.criterios([avisa] * 8 + [calla] + [fila(None)] + [fila()] * 14)["S3"]
    assert (s3["met"], s3["count"], s3["of"], s3["without_pose"]) == (False, 8, 9, 1)


def test_s3_no_se_puede_evaluar_sin_ningun_fallo_que_mirar():
    assert rs.criterios([fila()] * 24)["S3"]["met"] is None
    assert rs.criterios([fila(None)] * 24)["S3"]["met"] is None


def test_s4_lo_decide_el_plano_verdadero_y_solo_cuentan_los_que_van_por_cortes():
    def superiores(modo, alturas, **kw):
        return [fila(vertical=v, k=k, modo=modo, **kw) for k, v in enumerate(alturas)]

    verdadero = superiores(rs.CON_EL_PLANO, [0.1, 0.9] * 5)
    clasicos = superiores(rs.CON_EL_PLANO, [20.0, 30.0], metodo="ICP clásico")
    producto = superiores("auto", [2.0] * 11, plano=-2.6) + [fila(vertical=2.0, plano=3.0)]
    otros = [fila(vertical=9.0, arcada="inferior"), fila(vertical=9.0, huecos=False)]
    s4 = rs.sesgo_vertical([*verdadero, *clasicos, *producto, *otros])
    assert s4[rs.CON_EL_PLANO] == {"n": 10, "of": 12, "mean_mm": pytest.approx(0.5),
                                   "plane_error_mm": [0.0] * 10, "met": True}
    assert s4["auto"]["mean_mm"] == 2.0 and "met" not in s4["auto"]
    assert (s4["auto"]["plane_error_mm"][0], s4["auto"]["plane_error_mm"][-1]) == (-2.6, 3.0)
    fuera = rs.sesgo_vertical(superiores(rs.CON_EL_PLANO, [0.8] * 12))
    assert fuera[rs.CON_EL_PLANO]["met"] is False
    assert rs.sesgo_vertical(verdadero)[rs.CON_EL_PLANO]["met"] is None  # faltan dos
    nueve = [*verdadero[:9], *clasicos, *clasicos[:1]]
    assert rs.sesgo_vertical(nueve)[rs.CON_EL_PLANO]["met"] is None  # solo nueve van por cortes


def test_el_resultado_no_vale_si_el_simulador_no_se_parece():
    def parecido(ok, pacientes=2):
        return {"simulated": [{}] * pacientes, "comparison": {"width_mm": {"ok": True},
                                                              "noise": {"ok": ok}}}

    filas = [fila(k=0), fila(k=1)]
    assert rs.resume(filas, parecido(True))["validity"] == {"met": True, "outside": []}
    mal = rs.resume(filas, parecido(False))
    assert mal["validity"] == {"met": False, "outside": ["noise"]}
    assert "NO VALE: se salen noise" in rs.informe_md(mal)
    assert "sin comprobar" in rs.informe_md(rs.resume(filas))
    with pytest.raises(ValueError, match="no es de estos pacientes"):
        rs.resume(filas, parecido(True, pacientes=6))


def test_el_informe_dice_cada_criterio_con_que_metodo_y_con_que_codigo():
    filas = [fila(4.0, confianza=0.8, declara=1.0, k=k) for k in range(20)] \
        + [fila(3.0, confianza=0.6, metodo="ICP clásico", declara=1.0, k=k) for k in range(3)] \
        + [fila(None, k=23)] \
        + [fila(vertical=1.2, k=k, modo=rs.CON_EL_PLANO) for k in range(12)]
    texto = rs.informe_md(rs.resume(filas))
    assert "Medido con el código de `abc123`" in texto
    assert "| 21 por_cortes, 3 ICP clásico |" in texto
    assert "| no: dentro de 1.5 mm en toda la corona, 0 de 24 " in texto
    assert "sí: lo declarado cubre el error mediano en 23 de 24; declara 1.00 mm" in texto
    assert "no: 3 de los 23 que fallan" in texto and "sin pose, 1; llegan a 0.7, 20 de 23" in texto
    assert "12 de 12 superiores van por cortes y quedan de media a +1.20 mm" in texto
    assert "¿Se sostiene? no." in texto


def dos_registros(auto, bordes, de_otro=lambda k: fila(None, vetado=True)):
    """Los 24 escaneos de un grupo en las dos series: con `auto`, con `bordes` y, también con
    `bordes`, los de otra persona. Cada uno da una `fila`."""
    return [f(k) | {"mode": modo, "slices_removed": h, "patient": f"x/{k // 2}",
                    "arch": ("superior", "inferior")[k % 2]}
            for h in (False, True) for k in range(24)
            for modo, f in (("auto", auto), ("bordes", bordes), (rs.DE_OTRO, de_otro))]


PARECIDO = {"simulated": [{}] * 12, "comparison": {"width_mm": {"ok": True}}}
MALO, BUENO = fila(6.0, mediana=4.0, confianza=0.5), fila(0.6, mediana=0.2)


def test_s5_pide_ganar_en_20_de_24_y_no_estropear_ninguno():
    r = rs.gana(dos_registros(lambda k: MALO, lambda k: BUENO))
    assert r["completa"] == {"met": True, "closer": 24, "of": 24, "lost": 0}
    peor = rs.gana(dos_registros(lambda k: MALO if k < 19 else fila(1.0, mediana=0.1),
                                 lambda k: BUENO))
    assert peor["con huecos"] == {"met": False, "closer": 19, "of": 24, "lost": 0}
    estropea = rs.gana(dos_registros(lambda k: MALO if k else fila(1.2, mediana=0.9),
                                     lambda k: BUENO if k else fila(1.6, mediana=0.5)))
    assert estropea["completa"] == {"met": False, "closer": 24, "of": 24, "lost": 1}
    assert rs.gana(dos_registros(lambda k: fila(None), lambda k: BUENO))["completa"]["closer"] == 24
    faltan = [x for x in dos_registros(lambda k: MALO, lambda k: BUENO)
              if (x["mode"], x["patient"]) != ("bordes", "x/11")]
    assert rs.gana(faltan)["completa"] == {"met": None, "closer": 22, "of": 22, "lost": 0}


def test_s6_y_s7_cuentan_los_buenos_vetados_y_los_de_otro_sin_vetar():
    def dos_series(buenos_vetados, de_otro_vetados):
        return rs.vetos(dos_registros(
            lambda k: MALO, lambda k: BUENO | {"vetoed": k < buenos_vetados},
            lambda k: fila(None, vetado=k < de_otro_vetados)))["completa"]

    assert dos_series(2, 22) == {"S6": {"met": True, "count": 2, "of": 24},
                                 "S7": {"met": True, "count": 22, "of": 24}}
    assert dos_series(3, 21)["S6"]["met"] is False and dos_series(3, 21)["S7"]["met"] is False
    # Vetar uno que está mal es lo que tiene que hacer: no cuenta en contra.
    r = rs.vetos(dos_registros(lambda k: MALO, lambda k: MALO | {"vetoed": True}))
    assert r["con huecos"]["S6"] == {"met": True, "count": 0, "of": 0}


def test_auto_solo_cambia_si_se_cumple_todo():
    def decide(bordes, parecido=PARECIDO, de_otro=lambda k: fila(None, vetado=True)):
        r = rs.resume(dos_registros(lambda k: MALO, bordes, de_otro), parecido)
        return r["change_auto"], rs.informe_md(r)

    si, texto = decide(lambda k: BUENO)  # ninguno falla: S3 no tiene nada que mirar y no lo impide
    assert si is True and "¿Pasa `auto` a usar `bordes`? sí." in texto
    assert "`bordes` veta 0 de los 24 buenos" in texto and "24 de los 24 escaneos de otra" in texto
    avisa = fila(2.0, mediana=1.0, declara=1.5, confianza=0.3)
    assert decide(lambda k: BUENO if k > 3 else avisa)[0] is True  # 20 dentro bastan
    assert decide(lambda k: BUENO if k > 4 else avisa)[0] is False  # 19, no
    assert decide(lambda k: fila(0.6, mediana=0.2, declara=0.1))[0] is False  # S2
    assert decide(lambda k: BUENO if k else avisa | {"confidence": 0.9})[0] is False  # S3
    assert decide(lambda k: BUENO | {"vetoed": k < 3})[0] is False  # S6
    assert decide(lambda k: BUENO, de_otro=lambda k: fila(None, vetado=k > 2))[0] is False  # S7
    assert decide(lambda k: BUENO if k else fila(None))[0] is False  # sin pose no hay aviso
    assert decide(lambda k: BUENO, PARECIDO | {"comparison": {"noise": {"ok": False}}})[0] is False
    assert decide(lambda k: BUENO, None)[0] is None
