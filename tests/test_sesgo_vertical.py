"""La predicción del sesgo vertical de R1 (`scripts/sesgo_vertical.py`).

Todo sintético: ningún dato de paciente, y ninguna variante de la familia del protocolo se
registra aquí con el muestreo de R1 (eso es la medida, y se hace una vez, desde el commit del
pre-registro). De la familia solo se construyen campos con un muestreo inventado, para ver que
el fantasma recibe los cortes pedidos. El de punta a punta usa la losa de prueba de
`tests/test_incertidumbre_arranque.py` como «R1» y una variante que no está en la familia. Se
prueban las negativas de `main` antes de tocar ningún dato, el ciclo del `run-record.json`, la
regla de la predicción y la redacción fijada de la lectura.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest

# Fixtures de módulo que se calculan una vez y comparten varios tests: en el CI sus
# consumidores van al mismo trozo para no recalcularlos en cada uno (`conftest.py` raíz).
CI_MISMO_TROZO = ("pose_losa",)

RAIZ = Path(__file__).resolve().parents[1]


def _carga(nombre: str, ruta: Path):
    if nombre in sys.modules:
        return sys.modules[nombre]
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    assert spec and spec.loader
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = modulo
    spec.loader.exec_module(modulo)
    return modulo


sv = _carga("sesgo_vertical", RAIZ / "scripts" / "sesgo_vertical.py")
ia = sv.ia
rn = sv.rn
fa = ia.fantasma_arcada()

HEAD = "a" * 40
LOSA_TEST = {**ia.LOSA, "paso": 0.5, "z_desde": -2.0, "z_hasta": 8.0, "paso_z": 0.5,
             "quita": (2.1, 3.9)}
"""La losa de `test_incertidumbre_arranque.py`: hace de R1, con plano del modo del esmalte."""
VARIANTE_TEST = {"id": "T1", "campo": {"paso": 0.4, "paso_z": 0.45, "quita": (2.2, 3.9),
                                       "raices": "realistas"},
                 "escaneo": {}, "plano": 0.0, "gradiente": False}
"""Una variante que no está en la familia (sin desenfoque, barata)."""


# --------------------------------------------------------------------------- #
# La familia y el muestreo, sin registrar
# --------------------------------------------------------------------------- #
def test_la_familia_es_la_bateria_sin_f1_ni_f11() -> None:
    assert sv.FAMILIA_IDS == ("F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F12")
    por_id = {c["id"]: c for c in ia.BATERIA}
    assert [c["id"] for c in sv.FAMILIA] == list(sv.FAMILIA_IDS)
    assert all(c is por_id[c["id"]] for c in sv.FAMILIA)        # copiadas, no reescritas
    assert all(c["plano"] == 0.0 and "inclinacion" not in c["campo"] for c in sv.FAMILIA)
    # La familia entra en la huella del script.
    valores = sv.huella_constantes()["script_values"]
    assert [c["id"] for c in valores["FAMILIA"]] == list(sv.FAMILIA_IDS)


def _muestreo(paso: float = 0.8, cortes=None) -> dict:
    if cortes is None:
        # Un muestreo inventado (no el de R1): rejilla de 0,15, banda con un hueco de 2,1 mm.
        cortes = np.r_[np.arange(-18.0, 1.5, 0.45), [1.65, 2.4, 4.5, 5.25],
                       np.arange(6.6, 20.0, 0.6)]
    cortes = np.asarray(cortes)
    return {"in_plane_step": {"used_mm": paso}, "fine_grid_mm": 0.15,
            "relative_slices_mm": [float(z) for z in cortes],
            "relative_band_slices_mm": [float(z) for z in cortes if 1.5 <= z <= 6.0]}


def test_con_muestreo_cambia_el_muestreo_y_nada_mas() -> None:
    m = _muestreo()
    firma = inspect.signature(fa.campo_cbct)
    for base in sv.FAMILIA:
        antes = json.dumps(base, sort_keys=True, default=str)
        c = sv.con_muestreo(base, m)
        assert json.dumps(base, sort_keys=True, default=str) == antes   # no muta la batería
        assert c["id"] == f"{base['id']}-A" and c["escaneo"] == base["escaneo"]
        assert c["plano"] == base["plano"]
        assert "quita" not in c["campo"] and c["campo"]["paso"] == 0.8
        assert c["campo"]["paso_z"] == 0.15 and c["campo"]["cortes_z"] == tuple(
            m["relative_slices_mm"])
        anatomia = {k: v for k, v in base["campo"].items()
                    if k not in sv.PARAMETROS_DE_MUESTREO}
        assert {k: c["campo"][k] for k in anatomia} == anatomia
        firma.bind(**c["campo"])


@pytest.mark.parametrize("ident", ["F3", "F4"])
def test_el_fantasma_de_la_familia_tiene_los_cortes_pedidos(ident) -> None:
    """Solo el campo (`campo_de`): ni escaneo ni registro. F3 sin desenfoque, F4 con él."""
    m = _muestreo()
    base = next(c for c in sv.FAMILIA if c["id"] == ident)
    campo, hu, _ = ia.campo_de(sv.con_muestreo(base, m))
    assert sv.mismos_cortes(sv.cortes_de_banda(campo, 0.0), m["relative_band_slices_mm"])
    assert hu.min() >= 300.0


def _campo_sintetico(alturas, plano: float, paso: float = 0.3) -> dict:
    g = np.arange(0.0, 6.0, paso)
    gx, gy = np.meshgrid(g, g, indexing="ij")
    xy = np.c_[gx.ravel(), gy.ravel()]
    c = np.vstack([np.c_[xy, np.full(len(xy), plano + z)] for z in alturas])
    origen = np.array([4.8, -33.7, 40.1])
    return {"centers": (c - origen).astype(np.float32), "origin": origen}


def test_muestreo_de_lee_el_paso_y_las_alturas_respecto_al_plano() -> None:
    alturas = [-1.2, -0.75, -0.3, 0.15, 0.6, 1.05, 1.65, 2.4, 4.5, 5.25, 6.6, 7.05, 7.5]
    plano = 29.4321
    campo = _campo_sintetico(alturas, plano)
    m = sv.muestreo_de(campo, plano, "upper")
    assert m["n_slices"] == len(alturas) and m["on_grid"] and m["max_snap_mm"] < 1e-4
    assert np.allclose(m["relative_slices_mm"], alturas, atol=1e-4)
    assert np.allclose(m["relative_band_slices_mm"], [1.65, 2.4, 4.5, 5.25], atol=1e-4)
    assert m["band_slices_preserved"] and m["series"]["slices_in_band"] == 4
    assert np.allclose(m["r1_band_slices_minus_plane_mm"], [1.65, 2.4, 4.5, 5.25], atol=1e-4)
    assert m["series"]["sparse"]                     # 2,1 mm frente a un paso mediano de 0,45
    assert m["in_plane_step"]["used_mm"] == 0.3
    # Una altura fuera de la rejilla de 0,15 mm se ve, no se redondea en silencio.
    fuera = sv.muestreo_de(_campo_sintetico([*alturas[:-1], 7.52], plano), plano, "upper")
    assert not fuera["on_grid"] and fuera["max_snap_mm"] == pytest.approx(0.02, abs=1e-4)


def test_en_rejilla_ancla_en_la_primera() -> None:
    llevadas, residuo = sv.en_rejilla(np.array([0.21661, 0.0666, 1.8666]), paso=0.15)
    assert residuo == pytest.approx(1e-5, abs=1e-6)
    assert np.allclose(llevadas, [0.0666, 0.2166, 1.8666])


def test_compara_serie_exige_banda_hueco_y_dispersion_no_el_paso_mediano() -> None:
    r1 = {"slices_in_band": 4, "max_gap_mm": 1.95, "sparse": True, "median_step_mm": 0.45,
          "band_mm": [31.0, 35.5]}
    assert sv.compara_serie({**r1, "median_step_mm": 0.3, "band_mm": [1.5, 6.0]}, r1)["matches"]
    for clave, otro in (("slices_in_band", 5), ("max_gap_mm", 0.75), ("sparse", False)):
        f = sv.compara_serie({**r1, clave: otro}, r1)
        assert not f["matches"] and f["compared"][clave] == [otro, r1[clave]]


# --------------------------------------------------------------------------- #
# El signo: b y el vector del TRE de la puntuación dicen lo mismo
# --------------------------------------------------------------------------- #
def _rigida(semilla: int) -> np.ndarray:
    rng = np.random.default_rng(semilla)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return rn._4x4(R, rng.normal(scale=30.0, size=3))


@pytest.mark.parametrize("delta", [0.5, -0.5])
def test_el_signo_de_b_es_el_del_tre_vertical(delta) -> None:
    """Una pose que deja el escáner +δ en la z del CBCT da b = +δ aquí y componente vertical
    +δ en `puntua_tre_caso_a.vector_tre`, con T = `reg.ct_to_ios` = la inversa de la pose."""
    ptc = _carga("puntua_tre_caso_a", RAIZ / "scripts" / "puntua_tre_caso_a.py")
    rng = np.random.default_rng(3)
    V = rng.normal(scale=20.0, size=(200, 3))           # el escáner, en su marco
    P_verdad = _rigida(7)                               # escáner → CBCT, la verdad
    verdad = rn.aplica(P_verdad, V)
    P = rn._4x4(np.eye(3), np.array([0.0, 0.0, delta])) @ P_verdad
    b = sv.sesgo(sv.diferencia(P, V, verdad))
    assert b["vertical_mean_mm"] == pytest.approx(delta, abs=1e-9)
    assert b["vertical_median_mm"] == pytest.approx(delta, abs=1e-9)
    T = np.linalg.inv(P)                                # ct_to_ios
    rot, tr = ptc.descompone(T)
    for k in (0, 57, 199):
        v = ptc.vector_tre(rot, tr, verdad[k], V[k])    # c_k = verdad, s_k = escáner
        assert v == pytest.approx([0.0, 0.0, delta], abs=1e-9)


# --------------------------------------------------------------------------- #
# La predicción y la lectura
# --------------------------------------------------------------------------- #
def _fila(i: str, b: float | None) -> dict:
    if b is None:
        return {"config": {"id": i}, "registered": False, "error_type": "ValueError"}
    return {"config": {"id": i}, "registered": True,
            "bias": {"vertical_mean_mm": b, "vertical_median_mm": b + 0.01}}


def test_la_prediccion_es_la_mediana_y_el_rango_de_las_variantes() -> None:
    p = sv.prediccion_de([_fila("a", 0.5), _fila("b", 0.3), _fila("c", 0.6), _fila("d", 0.4)])
    q = p["prediction"]
    assert q["point_mm"] == pytest.approx(0.45) and q["interval_mm"] == [0.3, 0.6]
    assert q["width_mm"] == pytest.approx(0.3) and p["failed"] == [] and p["n_variants"] == 4
    assert p["per_variant_median_mm"]["a"] == pytest.approx(0.51)


def test_sin_todas_las_variantes_no_hay_prediccion() -> None:
    p = sv.prediccion_de([_fila("a", 0.5), _fila("b", None), _fila("c", 0.6)])
    assert p["prediction"] is None and p["failed"] == ["b"] and "§11" in p["reason"]
    assert sv.prediccion_de([])["prediction"] is None


PRED = {"point_mm": 0.45, "interval_mm": [0.3, 0.6], "width_mm": 0.3}


@pytest.mark.parametrize("media, desacuerdo, legible, dentro, frase", [
    (0.45, 0.1, True, True, sv.FRASE_DENTRO),
    (0.3, 0.1, True, True, sv.FRASE_DENTRO),            # los extremos cuentan como dentro
    (0.6, 0.3, True, True, sv.FRASE_DENTRO),            # desacuerdo igual a la anchura: se lee
    (0.61, 0.1, True, False, sv.FRASE_FUERA),
    (-0.2, 0.1, True, False, sv.FRASE_FUERA),
    (0.45, 0.31, False, None, sv.FRASE_ILEGIBLE),        # el desacuerdo supera la anchura
])
def test_la_lectura_con_dos_observadoras(media, desacuerdo, legible, dentro, frase) -> None:
    r = sv.lectura(media, PRED, observadoras=2, desacuerdo_vertical_mm=desacuerdo)
    assert r["conformant"] and r["readable"] is legible and r["inside"] is dentro
    assert r["reading"] == frase


def test_la_lectura_con_una_observadora_no_es_conforme() -> None:
    r = sv.lectura(0.7, PRED, observadoras=1)
    assert not r["conformant"] and r["readable"] is None and r["inside"] is False
    assert r["reading"].startswith(sv.FRASE_FUERA) and "no conforme" in r["reading"]
    with pytest.raises(ValueError, match="desacuerdo"):
        sv.lectura(0.4, PRED, observadoras=2)
    assert sv.lectura(0.4, None, observadoras=2)["reading"] == sv.FRASE_SIN_PREDICCION


# --------------------------------------------------------------------------- #
# main: las negativas, antes de tocar ningún dato
# --------------------------------------------------------------------------- #
@pytest.fixture
def disciplina(tmp_path, monkeypatch) -> Path:
    principal = tmp_path / "principal"
    (principal / rn.ANOTACIONES / "anotadora-1").mkdir(parents=True)
    monkeypatch.setattr(sv, "checkout_principal", lambda: principal)
    monkeypatch.setattr(sv, "_revision", lambda: {"git_head": HEAD, "git_dirty": False,
                                                  "git_diff_sha256": None,
                                                  "untracked_code": []})
    monkeypatch.setattr(sv, "_git_rastrea", lambda ruta: True)
    monkeypatch.setattr(sv, "_documento_sin_cambios", lambda ruta: True)
    monkeypatch.setattr(sv, "_blob", lambda ruta: "b" * 40)
    monkeypatch.setattr(sv, "_entorno", lambda: {"python": "x"})
    return principal


def _referencia(raiz: Path, contenido: bytes = b"no es R1") -> Path:
    ref = raiz / "ref"
    (ref / "export").mkdir(parents=True, exist_ok=True)
    (ref / "export" / "caso.uos").write_bytes(contenido)
    (ref / "run-record.json").write_text(json.dumps(
        {"code": {"git_head": "57eb021" + "0" * 33, "git_dirty": False}}))
    return ref


def _nada_escrito(principal: Path) -> bool:
    return not (principal / sv.SALIDAS).exists()


def _args(ref: Path | str = "/x/NOMBRE") -> list[str]:
    return ["x", "prediccion", "--referencia", str(ref)]


def test_main_se_niega_con_el_codigo_sucio(disciplina, monkeypatch) -> None:
    monkeypatch.setattr(sv, "_revision", lambda: {"git_head": HEAD, "git_dirty": True})
    with pytest.raises(SystemExit, match="sucio"):
        sv.main(_args())
    assert _nada_escrito(disciplina)


@pytest.mark.parametrize("doc", [sv.PROTOCOLO, sv.PREREGISTRO_TRE])
@pytest.mark.parametrize("que, patron", [("sin_versionar", "no está en git"),
                                         ("con_cambios", "cambios sin confirmar")])
def test_main_se_niega_si_un_documento_no_esta_fijado(disciplina, monkeypatch, doc, que,
                                                     patron) -> None:
    if que == "sin_versionar":
        monkeypatch.setattr(sv, "_git_rastrea", lambda ruta: ruta != doc)
    else:
        monkeypatch.setattr(sv, "_documento_sin_cambios", lambda ruta: ruta != doc)
    with pytest.raises(SystemExit, match=patron):
        sv.main(_args())
    assert _nada_escrito(disciplina)


def test_main_se_niega_con_entregas_en_la_carpeta_fija(disciplina, tmp_path) -> None:
    (disciplina / rn.ANOTACIONES / "anotadora-1" / "cbct.mrk.json").write_text("{}")
    with pytest.raises(SystemExit, match="entrega"):
        sv.main(_args(_referencia(tmp_path)))
    assert _nada_escrito(disciplina)


def test_main_se_niega_con_otro_contenedor(disciplina, tmp_path) -> None:
    with pytest.raises(SystemExit, match="SHA-256"):
        sv.main(_args(_referencia(tmp_path)))
    assert _nada_escrito(disciplina)


def test_main_se_niega_si_la_nota_de_la_incertidumbre_cambio_de_r1(disciplina, tmp_path,
                                                                  monkeypatch) -> None:
    monkeypatch.setattr(ia, "CONTENEDOR_R1_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="ya no apunta a R1"):
        sv.main(_args(_referencia(tmp_path)))
    assert _nada_escrito(disciplina)


@pytest.mark.parametrize("previa", [HEAD[:12], "e" * 12])
def test_main_se_niega_a_repetir_desde_cualquier_commit(disciplina, tmp_path, previa) -> None:
    (disciplina / sv.SALIDAS / previa).mkdir(parents=True)
    with pytest.raises(SystemExit, match="ya existe una ejecución"):
        sv.main(_args(_referencia(tmp_path)))
    assert sorted(p.name for p in (disciplina / sv.SALIDAS).iterdir()) == [previa]


@pytest.mark.parametrize("crudo", [["prediccion", "--ref", "/r"], ["pred", "--referencia", "/r"],
                                   ["prediccion", "--referencia=/r", "--sal=x"],
                                   ["prediccion"]])
def test_el_analizador_no_acepta_abreviaturas_ni_extras(crudo) -> None:
    with pytest.raises(SystemExit):
        sv.analizador().parse_args(crudo)


def test_el_argv_registrado_no_lleva_rutas() -> None:
    args = sv.analizador().parse_args(["prediccion", "--referencia=/home/p/NOMBRE/run-6"])
    assert sv.argv_registrado(args) == ["scripts/sesgo_vertical.py", "prediccion",
                                        "--referencia", "<referencia>"]


# --------------------------------------------------------------------------- #
# main: el ciclo del run-record, con la losa de prueba haciendo de R1
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def losa():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ia, "LOSA", LOSA_TEST)
        return ia.construye({"id": "R", "campo": "losa", "escaneo": {}, "plano": None,
                             "gradiente": False})


@pytest.fixture(scope="module")
def pose_losa(losa) -> np.ndarray:
    """La pose del pipeline sobre la losa, una vez por módulo.

    Cinco tests la calculaban igual (contornos y once ICP) con la misma losa, que ya es de
    módulo. Ningún parche de `disciplina` ni de `_como_r1` toca lo que lee `rn.prepara_a`, y
    la pose solo entra en `rn.Datos` o en un producto que crea una matriz nueva; queda de
    solo lectura para que una escritura en el sitio falle en vez de contaminar."""
    corona, destino, reg, _ = rn.prepara_a(losa.campo, losa.hu, losa.V, losa.etq)
    T = rn.pose_de(reg(corona, destino))
    T.flags.writeable = False
    return T


def _como_r1(disciplina, tmp_path, monkeypatch, losa, pose_losa, *,
             reproduce: bool = True) -> Path:
    T = pose_losa
    if not reproduce:
        T = rn._4x4(np.eye(3), np.array([0.0, 0.0, 0.05])) @ T
    datos = rn.Datos(campo=losa.campo, hu=losa.hu, V=losa.V, etq=losa.etq, T_ref=T,
                     entradas={"reference_uos_sha256": "d" * 64})
    monkeypatch.setattr(sv, "comprueba_r1", lambda ref: (ref / "export" / "caso.uos", {}))
    monkeypatch.setattr(rn, "carga_referencia", lambda *a: datos)
    # La losa tiene cortes cada 0,5 mm y una losa a 0,15: su rejilla común es de 0,05 mm.
    monkeypatch.setattr(sv, "PASO_FINO_MM", 0.05)
    return _referencia(tmp_path)


def _registro(principal: Path) -> dict:
    return json.loads((principal / sv.SALIDAS / HEAD[:12] / "run-record.json").read_text())


def test_de_punta_a_punta_con_una_familia_de_prueba(disciplina, tmp_path, monkeypatch,
                                                    losa, pose_losa) -> None:
    ref = _como_r1(disciplina, tmp_path, monkeypatch, losa, pose_losa)
    rota = {**VARIANTE_TEST, "id": "T2", "escaneo": {"no_existe": 1}}
    monkeypatch.setattr(sv, "FAMILIA", (VARIANTE_TEST,))
    assert sv.main(_args(ref)) == 0
    salida = disciplina / sv.SALIDAS / HEAD[:12]
    rr = _registro(disciplina)
    assert rr["status"] == "ok" and rr["error_type"] is None
    assert rr["argv"] == ["scripts/sesgo_vertical.py", "prediccion", "--referencia",
                          "<referencia>"]
    assert [d["path"] for d in rr["protocol"]] == [sv.PROTOCOLO, sv.PREREGISTRO_TRE]
    guarda = rr["annotations_guard"]
    assert guarda["path"] == rn.ANOTACIONES and guarda["empty"] is True
    assert [c["empty"] for c in guarda["checks"]] == [True, True]
    assert guarda["checks"][0]["at"] <= guarda["checks"][1]["at"]
    assert rr["inputs"]["phantom_sha256"] and rr["constants"]["sha256"]
    assert set(rr["outputs"]) == {"V0.json", "muestreo.json", "T1-A.json", "prediccion.json"}
    for nombre, sha in rr["outputs"].items():
        assert hashlib.sha256((salida / nombre).read_bytes()).hexdigest() == sha
    m = json.loads((salida / "muestreo.json").read_text())
    assert m["on_grid"] and m["band_slices_preserved"] and m["matches_preparation_report"]
    assert m["in_plane_step"]["used_mm"] == 0.5
    t1 = json.loads((salida / "T1-A.json").read_text())
    assert t1["registered"] and t1["config"]["campo"]["paso"] == 0.5
    assert t1["series_vs_r1"]["matches"]
    assert sv.mismos_cortes(t1["band_slices_mm"], m["relative_band_slices_mm"])
    assert "start_spread_mm" not in t1["preparation_report"]       # la pose no la necesita
    assert set(t1["tips_descriptive"]["per_tooth_mm"]) == {str(f) for f in sv.PUNTAS_FDI}
    p = json.loads((salida / "prediccion.json").read_text())
    b = t1["bias"]["vertical_mean_mm"]
    assert p["prediction"] == {"point_mm": b, "interval_mm": [b, b], "width_mm": 0.0}
    assert p["correction_applied"] is False and "toward +S" in p["sign_convention"]
    # Una segunda ejecución no pisa la primera.
    with pytest.raises(SystemExit, match="ya existe"):
        sv.main(_args(ref))
    # Y otra, con una variante que lanza, no predice.
    import shutil

    shutil.rmtree(disciplina / sv.SALIDAS)
    monkeypatch.setattr(sv, "FAMILIA", (VARIANTE_TEST, rota))
    assert sv.main(_args(ref)) == 0
    p = json.loads((salida / "prediccion.json").read_text())
    assert p["prediction"] is None and p["failed"] == ["T2-A"]
    t2 = json.loads((salida / "T2-A.json").read_text())
    assert not t2["registered"] and t2["error_type"] == "TypeError"


def test_v0_que_no_reproduce_detiene_sin_predecir(disciplina, tmp_path, monkeypatch,
                                                  losa, pose_losa) -> None:
    ref = _como_r1(disciplina, tmp_path, monkeypatch, losa, pose_losa, reproduce=False)
    assert sv.main(_args(ref)) == 2
    rr = _registro(disciplina)
    assert rr["status"] == "aborted" and rr["aborted"] == "V0"
    assert set(rr["outputs"]) == {"V0.json"}


def test_un_muestreo_fuera_de_rejilla_detiene_sin_predecir(disciplina, tmp_path, monkeypatch,
                                                           losa, pose_losa) -> None:
    ref = _como_r1(disciplina, tmp_path, monkeypatch, losa, pose_losa)
    monkeypatch.setattr(sv, "PASO_FINO_MM", 0.07)
    assert sv.main(_args(ref)) == 2
    rr = _registro(disciplina)
    assert rr["status"] == "aborted" and rr["aborted"] == "muestreo"
    assert set(rr["outputs"]) == {"V0.json", "muestreo.json"}


def test_un_fallo_queda_en_el_run_record(disciplina, tmp_path, monkeypatch, losa,
                                         pose_losa) -> None:
    ref = _como_r1(disciplina, tmp_path, monkeypatch, losa, pose_losa)

    def revienta(*_a, **_k):
        raise RuntimeError("fallo de prueba")

    monkeypatch.setattr(sv, "evalua_familia", revienta)
    with pytest.raises(RuntimeError):
        sv.main(_args(ref))
    rr = _registro(disciplina)
    assert rr["status"] == "error" and rr["error_type"] == "RuntimeError"
    assert rr["finished_at"] is not None and set(rr["outputs"]) == {"V0.json",
                                                                   "muestreo.json"}


def test_una_entrega_durante_la_ejecucion_deja_sin_prediccion(disciplina, tmp_path,
                                                             monkeypatch, losa,
                                                             pose_losa) -> None:
    """§6: la guarda se repite justo antes de escribir `prediccion.json`."""
    ref = _como_r1(disciplina, tmp_path, monkeypatch, losa, pose_losa)
    monkeypatch.setattr(sv, "FAMILIA", (VARIANTE_TEST,))
    real = sv.evalua_familia

    def con_entrega(*a, **k):
        filas = real(*a, **k)
        (disciplina / rn.ANOTACIONES / "anotadora-1" / "cbct.mrk.json").write_text("{}")
        return filas

    monkeypatch.setattr(sv, "evalua_familia", con_entrega)
    assert sv.main(_args(ref)) == 2
    rr = _registro(disciplina)
    assert rr["status"] == "aborted" and rr["aborted"] == "anotaciones"
    assert rr["annotations_guard"]["empty"] is False
    assert [c["empty"] for c in rr["annotations_guard"]["checks"]] == [True, False]
    assert set(rr["outputs"]) == {"V0.json", "muestreo.json", "T1-A.json"}
    assert not (disciplina / sv.SALIDAS / HEAD[:12] / "prediccion.json").exists()
