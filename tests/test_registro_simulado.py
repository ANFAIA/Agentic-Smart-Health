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


@pytest.mark.parametrize("arriba", [True, False])
def test_cortada_deja_fuera_esa_parte_de_la_corona_por_el_lado_de_las_cuspides(arriba):
    entera = serie()
    corona = np.column_stack([np.zeros((101, 2)), np.linspace(entera.z[30], entera.z[70], 101)])
    raiz = np.array([0.0, 0.1, 1.0 if arriba else -1.0])
    corta = rs.cortada(entera, corona, 0.25, raiz)
    dentro = (corona[:, 2] >= corta.z[0]) & (corona[:, 2] <= corta.z[-1])
    assert dentro.mean() == pytest.approx(0.75, abs=0.02)
    assert corta.z[-1 if arriba else 0] == entera.z[-1 if arriba else 0]
    assert corta.volume.shape[0] == len(corta.z) < len(entera.z)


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


def test_la_limpieza_llena_los_huecos_de_las_coronas_y_quita_las_motas_de_la_encia():
    V, _, fdi = arcada()
    sucias = fdi.copy()
    sucias[[5 * 20 + 9, 15 * 20 + 9]] = 0  # un hueco en cada pieza
    sucias[25 * 20 + 9] = 11  # y una mota en la encía
    assert np.array_equal(rs.limpia(V, sucias), fdi)


def test_lo_que_declara_cada_registro():
    assert rs.dispersion_declarada({"uncertainty": {"U_median_mm": 0.27}}) == 0.27
    assert rs.dispersion_declarada({"seed_spread_mm": {"median": 2.5, "max": 40.0}}) == 2.5
    assert rs.dispersion_declarada({}) is None


@pytest.fixture
def medida(tmp_path, monkeypatch):
    """`(carpeta de salida, qué se ha pedido registrar)` de un paciente cuyo registro falla 0,8 mm
    hacia la raíz con `auto` y lanza una excepción con `clasico`."""
    R, t = rotacion_de_vector(np.array([0.1, 0.4, -0.2])), np.array([3.0, -40.0, 12.0])
    paciente(tmp_path / "diseno" / "0", R, t)
    llamadas = []

    class Falso:
        def __init__(self, *_, **kw):
            assert kw["cbct_recorte_dental"] is True  # como en `caso_completo.py`

        def run(self, caso):
            return caso

        def fuse(self, r, *, registro, dos_arcadas, etiquetas_origen, malla):
            llamadas.append(registro)
            assert dos_arcadas and (etiquetas_origen > 0).any() and malla.name.startswith("escaneo")
            if registro == "clasico":
                raise RuntimeError("se ha roto")
            tr = SimpleNamespace(rotation=matrix_to_quaternion(R),
                                 translation=t + np.array([0.0, 0.0, 0.8]))
            return SimpleNamespace(
                registration_report={"method": "fusion_agents.bordes",
                                     "uncertainty": {"U_median_mm": 0.3}}, hitl_reasons=[],
                snapshot=SimpleNamespace(provenance=SimpleNamespace(transform=tr, confidence=0.9)))

    monkeypatch.setattr(rs, "IngestionPipeline", Falso)
    monkeypatch.setattr(rs.cbct_agent, "_read_series", lambda _: serie())
    monkeypatch.setattr(rs, "limpia", lambda V, e: e)
    salida = tmp_path / "medida"
    salida.mkdir()
    rs.mide_escaneo(tmp_path / "diseno" / "0", "superior", salida, "abc123", rs.REGISTROS)
    return salida, llamadas


def test_mide_la_distancia_a_la_verdad_y_no_repite_lo_hecho(medida, tmp_path):
    salida, llamadas = medida
    filas = [json.loads(p.read_text()) for p in sorted(salida.glob("*.json"))]
    assert len(filas) == len(llamadas) == 4
    for f in (f for f in filas if f["mode"] == "auto"):
        assert f["error"]["median_mm"] == pytest.approx(0.8, abs=1e-3)
        assert f["error"]["vertical_mm"] == pytest.approx(0.8, abs=1e-3)
        assert f["floor"]["max_mm"] < 1e-3 and f["rotation_deg"] < 0.01
        assert set(f["per_tooth"]) == {"16", "11"} and f["declared_mm"] == 0.3
        assert f["commit"] == "abc123"
    rs.mide_escaneo(tmp_path / "diseno" / "0", "superior", salida, "abc123", rs.REGISTROS)
    assert len(llamadas) == 4  # lo ya medido no se repite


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
    rs.mide_escaneo(tmp_path / "diseno" / "0", "superior", salida, "abc123", ("clasico", "auto"),
                    tmp_path / "diseno" / "1")
    assert pedidos == [("clasico", "0", "0"), ("auto", "0", "0"), ("auto", "1", "1")] * 2
    de_otro = json.loads(
        (salida / "diseno-0-superior-auto-con-el-escaneo-de-otro-huecos.json").read_text())
    assert "error" not in de_otro and de_otro["vetoed"] is False and de_otro["confidence"] == 0.9


def test_si_el_paciente_se_movio_se_mide_el_error_con_cada_copia(medida, tmp_path):
    """El registro del ejemplo falla 0,8 mm en altura, y la segunda copia está a 3 mm de lado."""
    (tmp_path / "diseno" / "0" / "cbct.json").write_text(json.dumps({"jump_mm": [3.0, 0.0, 0.0]}))
    salida = tmp_path / "movido"
    salida.mkdir()
    rs.mide_escaneo(tmp_path / "diseno" / "0", "superior", salida, "abc123")
    f = json.loads((salida / "diseno-0-superior-auto-completa.json").read_text())
    assert f["error"]["median_mm"] == pytest.approx(0.8, abs=1e-3)
    assert f["error_other_copy"]["median_mm"] == pytest.approx(np.hypot(0.8, 3.0), abs=1e-3)
    sin_salto = json.loads((medida[0] / "diseno-0-superior-auto-completa.json").read_text())
    assert "error_other_copy" not in sin_salto


@pytest.mark.parametrize("como, cuales", [
    ("alinear", {13, 12, 11, 21, 22, 23}), ("retraer", {13, 12, 11, 21, 22, 23}),
    ("ensanchar", {15, 14, 24, 25})])
def test_una_ortodoncia_mueve_coronas_enteras_y_dice_cuales(como, cuales):
    fdi = np.repeat([0, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25], 20)
    arco = np.linspace(-1.2, 1.2, 10)
    sitio = np.vstack([[0.0, 0.0, 0.0], np.c_[-30 * np.sin(arco), 30 * np.cos(arco), 0 * arco]])
    V = np.repeat(sitio, 20, axis=0) + np.random.default_rng(0).normal(0, 1, (220, 3))

    nuevo, movidos = rs.mueve_dientes(V, fdi, como, "0/superior")

    assert set(movidos) == cuales
    cuanto = nuevo - V
    assert np.allclose(cuanto[~np.isin(fdi, movidos)], 0)
    for d in movidos:
        suyo = cuanto[fdi == d]
        assert np.allclose(suyo, suyo[0])
        assert np.linalg.norm(suyo[0]) == pytest.approx(3.0 if como == "retraer" else 1.5)
    if como == "retraer":  # el frente de esta arcada mira hacia +y
        assert (cuanto[fdi == 11][:, 1] < -2.9).all()
    if como == "ensanchar":  # la derecha del paciente cae en +x
        assert (cuanto[fdi == 15][:, 0] > 1.4).all() and (cuanto[fdi == 25][:, 0] < -1.4).all()


def test_con_ortodoncia_el_error_es_de_los_que_no_se_han_movido(medida, tmp_path, monkeypatch):
    """La 11, 3 mm más allá en el escaneo. Al guardarlo y volver a leerlo cambia el orden de los
    vértices, y cada uno tiene que llevarse su etiqueta y su sitio."""
    monkeypatch.setattr(rs, "mueve_dientes", lambda V, fdi, como, semilla: (
        V + (fdi == 11)[:, None] * (0.0, 0.0, -3.0), [11]))
    salida = tmp_path / "retraer"
    salida.mkdir()
    rs.mide_escaneo(tmp_path / "diseno" / "0", "superior", salida, "abc123", ortodoncia="retraer")

    [ruta] = salida.glob("*.json")  # solo la serie completa, y sin el escaneo de otra persona
    f = json.loads(ruta.read_text())
    assert f["orthodontics"] == "retraer" and f["moved_teeth"] == [11]
    assert f["error"]["max_mm"] == pytest.approx(0.8, abs=1e-3)
    assert set(f["per_tooth"]) == {"16"}


def test_con_ortodoncia_cuenta_los_que_acepta_y_en_que_dientes_se_apoya():
    def fila(veto=False, peor=0.5, apoyo=None, confianza=0.8):
        return {"orthodontics": "alinear", "vetoed": veto, "error": {"max_mm": peor},
                "moved_teeth": [11, 21], "confidence": 0.0 if veto else confianza,
                "report": {"supported_by": apoyo}}

    r = rs.con_ortodoncia([fila(apoyo=["16", "26"]), fila(apoyo=["16", "11"], confianza=0.6),
                           fila(peor=2.0), fila(veto=True)])

    assert r == {"how": "alinear", "of": 4, "accepted": 3, "only_on_some_teeth": 2,
                 "accepted_inside": 2, "trusted": 2, "supporting_teeth": 4,
                 "supporting_but_moved": 1}
    assert rs.con_ortodoncia([{"orthodontics": None}]) is None


def test_antes_es_auto_sin_mirar_si_el_cbct_se_acaba_a_media_corona(medida, tmp_path, monkeypatch):
    vistos = []
    fuse = rs.IngestionPipeline.fuse
    monkeypatch.setattr(rs.IngestionPipeline, "fuse", lambda self, r, **kw: (
        vistos.append((kw["registro"], rs.bordes.CORTADA < 1, rs.bordes.SIN_CORONAS < 1)),
        fuse(self, r, **kw))[1])
    salida = tmp_path / "comparado"
    salida.mkdir()
    rs.mide_escaneo(tmp_path / "diseno" / "0", "superior", salida, "abc123", ("auto", rs.ANTES))
    assert vistos == [("auto", True, True), ("auto", False, False)] * 2
    assert (salida / "diseno-0-superior-antes-completa.json").is_file()


def test_un_registro_que_lanza_una_excepcion_se_anota_y_cuenta_como_sin_pose(medida):
    f = json.loads((medida[0] / "diseno-0-superior-clasico-completa.json").read_text())
    assert f["exception"] == "RuntimeError: se ha roto" and "error" not in f
    r = rs.resume([f])
    assert r["conditions"]["clasico, completa"]["criteria"]["S3"]["without_pose"] == 1
    assert "ninguno da pose" in rs.informe_md(r)


def fila(maximo=1.0, *, mediana=0.3, declara=0.5, confianza=0.9, k=0,
         metodo="fusion_agents.bordes", vetado=False):
    """Un escaneo medido. Con `maximo=None`, uno que no dio pose."""
    f = {"mode": "auto", "slices_removed": True, "patient": f"x/{k}", "seconds": 1.0,
         "commit": "abc123", "method": metodo, "vetoed": vetado}
    return f if maximo is None else f | {
        "error": {"median_mm": mediana, "max_mm": maximo, "vertical_mm": 0.0},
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


def test_cada_corte_va_aparte_y_el_informe_dice_cual():
    filas = [fila() | {"cut_off": 0.5} for _ in range(24)]
    assert "deja fuera el 50% de las coronas" in rs.informe_md(rs.resume(filas))
    with pytest.raises(ValueError, match="distintas alturas"):
        rs.resume([*filas, fila()])


def test_el_informe_dice_cada_criterio_con_que_metodo_y_con_que_codigo():
    filas = [fila(4.0, confianza=0.8, declara=1.0, k=k) for k in range(20)] \
        + [fila(3.0, confianza=0.6, metodo="ICP clásico", declara=1.0, k=k) for k in range(3)] \
        + [fila(None, k=23)]
    texto = rs.informe_md(rs.resume(filas))
    assert "Medido con el código de `abc123`" in texto
    assert "| 21 bordes, 3 ICP clásico |" in texto
    assert "| no: dentro de 1.5 mm en toda la corona, 0 de 24 " in texto
    assert "sí: lo declarado cubre el error mediano en 23 de 24; declara 1.00 mm" in texto
    assert "no: 3 de los 23 que fallan" in texto and "sin pose, 1; llegan a 0.7, 20 de 23" in texto


def un_grupo(suyo, de_otro=lambda k: fila(None, vetado=True)):
    """Los 24 escaneos de un grupo en las dos series, y los de otra persona en su lugar. Cada uno da
    una `fila`."""
    return [f(k) | {"mode": modo, "slices_removed": h}
            for h in (False, True) for k in range(24)
            for modo, f in (("auto", suyo), (rs.DE_OTRO, de_otro))]


def test_s6_y_s7_cuentan_los_buenos_vetados_y_los_de_otro_sin_vetar():
    def completa(buenos_vetados, de_otro_vetados):
        return rs.vetos(un_grupo(lambda k: fila(vetado=k < buenos_vetados),
                                 lambda k: fila(None, vetado=k < de_otro_vetados)))["completa"]

    assert completa(2, 22) == {"S6": {"met": True, "count": 2, "of": 24},
                               "S7": {"met": True, "count": 22, "of": 24, "trusted": 0}}
    assert completa(3, 21)["S6"]["met"] is False and completa(3, 21)["S7"]["met"] is False
    # Uno de otro puede no vetarse y aun así quedar por debajo del umbral: se cuenta aparte.
    r = rs.vetos(un_grupo(lambda k: fila(),
                          lambda k: fila(None) | {"confidence": 0.9 if k == 0 else 0.5}))
    assert r["completa"]["S7"] == {"met": False, "count": 0, "of": 24, "trusted": 1}
    # Vetar uno que está mal es lo que tiene que hacer: no cuenta en contra.
    r = rs.vetos(un_grupo(lambda k: fila(6.0, vetado=True)))
    assert r["con huecos"]["S6"] == {"met": True, "count": 0, "of": 0}


def test_si_el_paciente_se_movio_cuenta_en_cuantos_se_nota_y_mira_las_dos_copias():
    def movido(k):
        """Diez se vetan, doce se avisan y dos pasan sin decir nada."""
        return fila(vetado=k < 10, mediana=0.2, declara=1.8 if k < 22 else 0.3) | {
            "error_other_copy": {"median_mm": 1.7, "max_mm": 2.0, "vertical_mm": 0.0},
            "report": {"second_image": {"apart_mm": 1.8, "relative_fit": 0.6, "moved": k < 22}}}

    r = rs.resume(un_grupo(movido))
    assert r["moved"]["completa"] == {"of": 24, "vetoed": 10, "warned": 12, "covered": 12}
    assert "de 24, `auto` veta 10 y avisa en otros 12" in rs.informe_md(r)
    assert rs.resume(un_grupo(lambda k: fila()))["moved"]["con huecos"]["warned"] == 0


def test_el_informe_dice_a_quien_veta_y_a_quien_no():
    texto = rs.informe_md(rs.resume(un_grupo(lambda k: fila())))
    assert "`auto` veta 0 de los 24 buenos" in texto and "24 de los 24 escaneos de otra" in texto
