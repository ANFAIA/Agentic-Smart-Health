"""La dispersión con la semilla del camino clásico (`scripts/dispersion_semilla.py`).

Todo sintético: ningún dato de paciente, y **ninguna configuración de la batería** del
protocolo se construye ni se registra aquí (eso se hace una vez, desde el commit del
pre-registro). El fantasma de estos tests es una losa densa más pequeña y más gruesa que la de
D1, inyectada con `monkeypatch`, con un escaneo de menos resolución. Se prueban las negativas
de `main` antes de tocar ningún dato, el ciclo del `run-record.json`, que una configuración
que lanza se escribe y no se pierde, los grupos de P2, la regla de envío y el orden del
cronómetro de P3.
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
CI_MISMO_TROZO = ("sin_semilla",)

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


ds = _carga("dispersion_semilla", RAIZ / "scripts" / "dispersion_semilla.py")
rn = ds.rn
ia = ds.ia
fa = ds.fantasma_arcada()

HEAD = "c" * 40
# Una losa densa más pequeña y gruesa que la de D1 (rejilla de 0,6 mm, cortes cada 0,6 de −2
# a 8 mm): barata, densa en la banda y distinta de toda configuración de la batería.
LOSA_TEST = {**ds.LOSA_DENSA, "paso": 0.6, "z_desde": -2.0, "z_hasta": 8.0, "paso_z": 0.6,
             "losa_z": 0.4}
CONFIG_TEST = {"id": "T1", "campo": "losa_densa", "escaneo": {"nu": 24, "nv": 16},
               "plano": None, "objetivos": 1}


# --------------------------------------------------------------------------- #
# La batería, sin construirla
# --------------------------------------------------------------------------- #
def test_la_bateria_es_la_anterior_sin_el_hueco() -> None:
    """D2…D12 son F2…F12 con los mismos argumentos menos `quita`; D1 es la losa sin hueco."""
    assert [c["id"] for c in ds.BATERIA] == [f"D{i}" for i in range(1, 13)]
    campo = inspect.signature(fa.campo_cbct)
    escaneo = inspect.signature(fa.escaneo_superior)
    for d, f in zip(ds.BATERIA, ia.BATERIA, strict=True):
        escaneo.bind(**d["escaneo"])
        assert d["escaneo"] == f["escaneo"] and d["plano"] == f["plano"]
        if d["campo"] == "losa_densa":
            assert f["campo"] == "losa"
            assert ds.LOSA_DENSA == {k: v for k, v in ia.LOSA.items() if k != "quita"}
            continue
        assert "quita" not in d["campo"]
        assert d["campo"] == {k: v for k, v in f["campo"].items() if k != "quita"}
        argumentos = dict(d["campo"])
        argumentos.pop("inclinacion", None)
        campo.bind(**argumentos)
    # La batería entra en la huella: cambiarla cambia el hash de las constantes del script.
    valores = ds.huella_constantes()["script_values"]
    assert valores["BATERIA"][2]["campo"]["raices"] == "realistas"
    assert "fusion_agents.semilla" in ds.huella_constantes()["values"]


def _objetivos_del_codigo(config: dict) -> int:
    """§2.3: lo que se deduce de `campo_cbct` sin construir nada. La losa es toda 2200; con
    desenfoque hay valores continuos entre los cinco umbrales; sin él, dentina (1600 o 1200)
    y esmalte (2200), que parten los cinco umbrales en dos grupos."""
    if config["campo"] == "losa_densa":
        return 1
    return 5 if config["campo"].get("desenfoque_mm", 0.0) > 0 else 2


def test_los_grupos_salen_de_la_bateria() -> None:
    assert ds.GRUPO_P2 == tuple(c["id"] for c in ds.BATERIA)       # toda la batería
    assert ds.P2_MINIMO == 10                                      # 80 % de 12, hacia arriba
    assert [ds.minimo_cubiertas(n) for n in (1, 4, 5, 7, 10, 12)] == [1, 4, 4, 6, 8, 10]
    for c in ds.BATERIA:
        assert c["objetivos"] == _objetivos_del_codigo(c), c["id"]


def test_las_constantes_de_b_son_las_de_la_medida_3() -> None:
    assert rn.CONTENEDOR_SHA256["B"] == ds.CONTENEDOR_B_SHA256
    assert rn.COMMIT_REFERENCIA["B"] == ds.COMMIT_B
    assert ds.DOS_ARCADAS is True and rn.ARCADA_B == "maxilar"
    assert rn.SEMILLA_PIPELINE == 0 and rn.UMBRAL_VUELTA_MM == ds.VUELTA_SEMILLA_MM
    # Las vueltas de la medida 3 entre las semillas 1…8 son las de mediana > 5 mm.
    vueltas = tuple(s for s, m in zip(range(1, 9), ds.MEDIDA3_B_MEDIANAS_MM, strict=True)
                    if m > ds.VUELTA_SEMILLA_MM)
    assert vueltas == ds.MEDIDA3_B_VUELTAS


# --------------------------------------------------------------------------- #
# Criterios y regla de envío, con filas a mano
# --------------------------------------------------------------------------- #
def _fila(i: str, cubre: bool, objetivos: int = 2, p1: bool = True, sana: bool = True,
          t: tuple = (1.0, 9.0), clasico: bool = True) -> dict:
    d = {"seeds": list(range(1, 9)), "median": 0.4, "max": 2.0, "vertical": 0.1,
         "flips": 1, "not_converged": 0, "per_seed_median": [0.4] * 8}
    if not sana:
        d["median"] = float("nan")
    return {"config": {"id": i, "objetivos": objetivos}, "registered": True, "covered": cubre,
            "covered_max": True, "covered_vertical": False, "converged": True,
            "target_sets_declaration_holds": True, "chosen_pose_is_flip": False,
            "pipeline_path": {"classic": clasico, "outcome": "SerieDensa"},
            "P1": {"pass": p1, "max_mm": 0.0 if p1 else 0.2}, "seed_spread_mm": d,
            "seconds_without_seeds": t[0], "seconds_with_seeds": t[1],
            "error": {"median_mm": 0.3}}


def _lanzada(i: str, paso: str = "construye") -> dict:
    return {"config": {"id": i, "objetivos": 2}, "registered": False, "failed_step": paso,
            "error_type": "ValueError", "message": "roto"}


def test_p2_se_lee_en_toda_la_bateria(monkeypatch) -> None:
    ids = [f"D{i}" for i in range(1, 13)]
    monkeypatch.setattr(ds, "GRUPO_P2", tuple(ids))
    c = ds.criterios([_fila(i, cubre=k < 10) for k, i in enumerate(ids)])
    assert c["P2"]["pass"] and c["P2"]["n"] == 12 and c["P2"]["minimum_covered"] == 10
    c = ds.criterios([_fila(i, cubre=k < 9) for k, i in enumerate(ids)])
    assert not c["P2"]["pass"] and c["P2"]["covered"] == 9
    assert c["phantom_part"]["decides_wording_only"] == {
        "P2": False, "docs_must_say_seed_spread_does_not_bound_error": True}
    # Una que lanza cuenta como no cubierta dentro del grupo.
    c = ds.criterios([*[_fila(i, cubre=True) for i in ids[:11]], _lanzada(ids[11])])
    assert c["P2"]["pass"] and c["P2"]["covered"] == 11
    assert c["P2"]["not_registered_count_as_uncovered"] == ["D12"]
    c = ds.criterios([*[_fila(i, cubre=True) for i in ids[:9]],
                      *[_lanzada(i) for i in ids[9:]]])
    assert not c["P2"]["pass"] and c["not_registered"][0]["id"] == "D10"


def test_criterios_p1_p4_y_lo_descriptivo() -> None:
    filas = [_fila("A", True, objetivos=1), _fila("B", False, objetivos=5, t=(2.0, 4.0)),
             _fila("C", True, objetivos=5, clasico=False)]
    c = ds.criterios(filas)
    assert c["P1"]["pass"] and c["P4"]["pass"] and "P3" not in c
    assert c["P4"]["flips"] == {"A": 1, "B": 1, "C": 1}
    assert c["target_sets_descriptive"]["by_declared_target_sets"] == {
        "1": {"ids": ["A"], "covered": 1}, "5": {"ids": ["B", "C"], "covered": 1}}
    assert c["pipeline_path_descriptive"]["not_classic_in_auto"] == ["C"]
    r = c["phantom_time_ratio_descriptive"]
    assert r["criterion"] is None and r["factor"] == pytest.approx(22.0 / 4.0)
    assert c["phantom_part"]["decides_shipping"] == {"P1_phantom": True, "P4_phantom": True}
    c = ds.criterios([_fila("A", True, p1=False), _fila("B", True, sana=False)])
    assert c["P1"]["failing"] == ["A"] and c["P4"]["failing"] == ["B"]
    assert c["phantom_part"]["decides_shipping"] == {"P1_phantom": False,
                                                     "P4_phantom": False}


@pytest.mark.parametrize("paso", ds.PASOS)
def test_una_configuracion_que_lanza_falla_p1_y_p4(paso) -> None:
    """§4: P1 y P4 se piden en las 12. Una que lanza, en el paso que sea, falla los dos,
    aunque todas las demás pasen."""
    filas = [*[_fila(f"D{i}", True) for i in range(1, 12)], _lanzada("D12", paso)]
    c = ds.criterios(filas)
    assert not c["P1"]["pass"] and not c["P4"]["pass"]
    assert c["P1"]["not_registered_count_as_failing"] == ["D12"]
    assert c["P4"]["not_registered_count_as_failing"] == ["D12"]
    assert c["P1"]["n"] == 12 and c["P1"]["n_registered"] == 11
    assert c["not_registered"][0]["failed_step"] == paso
    assert c["phantom_part"]["decides_shipping"] == {"P1_phantom": False,
                                                     "P4_phantom": False}
    assert ds.decision_de_envio(c, _partes()[1])["failed"] == ["P1_phantom", "P4_phantom"]


def test_una_excepcion_dentro_de_la_medida_es_fallo_de_p4(tmp_path, monkeypatch) -> None:
    """Lo que la medida le haría a `fuse`: lanza con `mide_semilla=True` y no sin ella. Se
    escribe el paso, y P4 (y P1) del fantasma fallan. Sin construir ningún fantasma."""
    f = ia.Fantasma(campo={}, hu=np.zeros(1), V=np.zeros((3, 3)), etq=np.ones(3, dtype=int),
                    corona=np.ones(3, dtype=bool), verdad=np.zeros((3, 3)), plano=None)
    monkeypatch.setattr(ds, "construye", lambda config: f)
    monkeypatch.setattr(ds, "ruta_del_pipeline", lambda *a: {"classic": True,
                                                             "outcome": "SerieDensa"})

    def prepara(*_a, mide_semilla, **_k):
        if mide_semilla:
            raise IndexError("la medida revienta a propósito")
        return np.zeros((3, 3)), np.zeros((3, 3)), {}

    monkeypatch.setattr(ds, "prepara", prepara)
    filas = ds.evalua_bateria(({"id": "X1", "objetivos": 1},), tmp_path, {})
    assert filas[0]["failed_step"] == "con_medida" and filas[0]["error_type"] == "IndexError"
    assert json.loads((tmp_path / "X1.json").read_text())["failed_step"] == "con_medida"
    c = ds.criterios(filas)
    assert c["phantom_part"]["decides_shipping"] == {"P1_phantom": False,
                                                     "P4_phantom": False}


def _partes(p1f=True, p4f=True, p2=True, b=(True, True, True)):
    fantasma = {"phantom_part": {
        "decides_shipping": {"P1_phantom": p1f, "P4_phantom": p4f},
        "decides_wording_only": {"P2": p2,
                                 "docs_must_say_seed_spread_does_not_bound_error": not p2}}}
    if b is None:
        return fantasma, None
    return fantasma, {"b_part": {"decides_shipping": {"P1_b": b[0], "P3_b": b[1],
                                                      "P4_b": b[2]}}}


@pytest.mark.parametrize("partes, se_queda, fallan, sin_evaluar", [
    (dict(), True, [], []),
    (dict(p2=False), True, [], []),                                    # P2 no decide
    (dict(p1f=False), False, ["P1_phantom"], []),
    (dict(p4f=False), False, ["P4_phantom"], []),
    (dict(b=(False, True, True)), False, ["P1_b"], []),
    (dict(b=(True, False, True)), False, ["P3_b"], []),
    (dict(b=(True, True, False)), False, ["P4_b"], []),
    (dict(b=None), False, [], ["P1_b", "P3_b", "P4_b"]),               # b sin ejecutar o en V0
    (dict(b=(True, None, True)), False, [], ["P3_b"]),
    (dict(fantasma=None), False, [], ["P1_phantom", "P4_phantom"]),     # sin criterios.json
    (dict(fantasma=None, b=None), False, [],
     ["P1_phantom", "P4_phantom", "P1_b", "P3_b", "P4_b"]),
])
def test_la_regla_de_envio_junta_las_dos_partes(partes, se_queda, fallan,
                                               sin_evaluar) -> None:
    sin_fantasma = "fantasma" in partes
    partes = {k: v for k, v in partes.items() if k != "fantasma"}
    fantasma, b = _partes(**partes)
    d = ds.decision_de_envio(None if sin_fantasma else fantasma, b)
    assert d["ships"] is se_queda and d["mide_semilla_default"] is se_queda
    assert d["failed"] == fallan and d["not_evaluated"] == sin_evaluar
    if sin_fantasma:
        assert d["docs_must_say_seed_spread_does_not_bound_error"] is None
    else:
        assert d["docs_must_say_seed_spread_does_not_bound_error"] is (
            partes.get("p2", True) is False)
    assert any("P3 no se evaluó" in x for x in d["declared"]) == ("P3_b" in sin_evaluar)
    assert any("del fantasma no se evaluaron" in x for x in d["declared"]) == sin_fantasma


def test_p3_es_el_tiempo_que_anade_la_medida_en_b() -> None:
    p3 = ds.p3_de([2.0, 1.8], [19.0, 18.5])
    assert p3["pass"] and p3["extra_seconds"] == pytest.approx(16.7)
    assert p3["limit_s"] == ds.P3_LIMITE_S == 120.0
    assert ds.p3_de([2.0, 2.0], [122.0, 130.0])["pass"]                # justo en el límite
    assert not ds.p3_de([2.0, 2.1], [122.5, 125.0])["pass"]


def test_cronometra_calienta_y_sigue_el_orden_fijo(monkeypatch) -> None:
    # Un reloj falso que solo avanza lo que dura cada llamada: el calentamiento 7 s, y las
    # cuatro cronometradas 2, 18, 1,5 y 16,5 s. Si el calentamiento entrara, se vería.
    reloj = [0.0]
    monkeypatch.setattr(ds.time, "perf_counter", lambda: reloj[0])
    llamadas: list[bool] = []
    duraciones = iter([7.0, 2.0, 18.0, 1.5, 16.5])

    def prepara_b(datos, *, mide_semilla):
        llamadas.append(mide_semilla)
        reloj[0] += next(duraciones)
        return ("con" if mide_semilla else "sin", len(llamadas))

    monkeypatch.setattr(ds, "prepara_b", prepara_b)
    datos = rn.Datos(campo={}, hu=np.zeros(0), V=np.zeros((0, 3)), etq=np.zeros(0),
                     T_ref=np.eye(4), entradas={})
    p3, sin = ds.cronometra(datos)
    assert llamadas == [False, False, True, False, True]          # calentamiento + ORDEN_P3
    assert p3["order"] == ["without", "with", "without", "with"]
    assert p3["seconds_without"] == [2.0, 1.5] and p3["seconds_with"] == [18.0, 16.5]
    assert p3["extra_seconds"] == pytest.approx(15.0) and p3["pass"]
    assert sin == ("sin", 4)                                       # el último sin la medida


def test_p5_compara_con_la_medida_3_sin_decidir_nada() -> None:
    d = {"seeds": list(range(1, 9)), "flips": 2,
         "per_seed_median": list(ds.MEDIDA3_B_MEDIANAS_MM)}
    p5 = ds.p5_de(d)
    assert p5["criterion"] is None and p5["same_flip_count_as_measure3"]
    assert p5["per_seed_median_same_as_measure3"] and p5["of"] == 8
    assert p5["measure3_flips_from_scratch"] == {"flips": 7, "runs": 20}
    otra = ds.p5_de({**d, "flips": 3, "per_seed_median": [0.0] * 8})
    assert not otra["same_flip_count_as_measure3"]
    assert not otra["per_seed_median_same_as_measure3"]


def test_sana_exige_finitos_y_enteros() -> None:
    d = {"median": 0.4, "max": 2.0, "vertical": 0.1, "flips": 0, "not_converged": 0,
         "per_seed_median": [0.1] * 8}
    assert ds.sana(d)
    assert not ds.sana(None) and not ds.sana({**d, "max": float("inf")})
    assert not ds.sana({**d, "flips": 1.0}) and not ds.sana({**d, "per_seed_median": [0.1]})


# --------------------------------------------------------------------------- #
# Sobre un fantasma pequeño (no es de la batería)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def pequeno():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ds, "LOSA_DENSA", LOSA_TEST)
        return ds.construye(CONFIG_TEST)


@pytest.fixture(scope="module")
def sin_semilla(pequeno) -> tuple:
    """`ds.prepara` del fantasma pequeño sin la medida de semilla, una vez por módulo.

    Tres tests la pedían con las mismas entradas (`rn.ARCADA_B` es «maxilar») y las semillas
    del camino clásico son fijas. Nadie la escribe: el test de P1 construye otro informe con
    `{**sin[2], ...}` y el de B solo saca la pose. El origen no se congela porque, con pocos
    vértices, `nubes_para_registro` puede devolver el mismo array que `pequeno.V`."""
    f = pequeno
    return ds.prepara(f.campo, f.hu, f.V, f.etq, arcada="maxilar", mide_semilla=False)


@pytest.fixture(scope="module")
def pose_b(sin_semilla) -> np.ndarray:
    """La pose del ICP sobre `sin_semilla`, una vez por módulo. Solo entra en `rn.Datos` o en
    un producto que crea otra matriz; queda de solo lectura por si alguien la escribiera."""
    # El test de B pedía `rn.ARCADA_B`; si deja de ser «maxilar», compartir ya no vale.
    if rn.ARCADA_B != "maxilar":
        raise RuntimeError("rn.ARCADA_B ya no es «maxilar»: `pose_b` no puede compartirse")
    o, d, _ = sin_semilla
    T = rn.pose_de(ds.icp(o, d))
    T.flags.writeable = False
    return T


def test_el_fantasma_pequeno_va_por_el_camino_clasico(pequeno) -> None:
    f = pequeno
    ruta = ds.ruta_del_pipeline(f.campo, f.hu, f.V, f.etq)
    assert ruta["classic"] and ruta["outcome"] == "SerieDensa"


def test_la_pose_es_la_misma_con_y_sin_la_semilla(pequeno, sin_semilla) -> None:
    f = pequeno
    con = ds.prepara(f.campo, f.hu, f.V, f.etq, arcada="maxilar", mide_semilla=True)
    sin = sin_semilla
    p1 = ds.misma_pose(con, sin, f.V[f.etq > 0])
    assert p1["pass"] and p1["max_mm"] == 0.0 and all(p1["identical"].values())
    assert con[2]["seed_spread_mm"]["population"] == "crown"
    # P1 ve cualquier cambio del informe que no sea la dispersión.
    otro = (sin[0], sin[1], {**sin[2], "n_objetivo": -1})
    p1 = ds.misma_pose(con, otro, f.V[f.etq > 0])
    assert not p1["pass"] and not p1["identical"]["report_without_seed_spread"]


@pytest.fixture
def disciplina(tmp_path, monkeypatch) -> Path:
    """Árbol limpio, protocolo versionado y sin cambios en una copia principal falsa. Cada
    test rompe una sola cosa."""
    principal = tmp_path / "principal"
    principal.mkdir()
    monkeypatch.setattr(ds, "checkout_principal", lambda: principal)
    monkeypatch.setattr(ds, "_revision", lambda: {"git_head": HEAD, "git_dirty": False,
                                                  "git_diff_sha256": None,
                                                  "untracked_code": []})
    monkeypatch.setattr(ds, "_git_rastrea", lambda ruta: True)
    monkeypatch.setattr(ds, "_protocolo_sin_cambios", lambda: True)
    monkeypatch.setattr(ds, "_blob_del_protocolo", lambda: "b" * 40)
    monkeypatch.setattr(ds, "_entorno", lambda: {"python": "x"})
    return principal


def _referencia(raiz: Path, contenido: bytes = b"no es B") -> Path:
    ref = raiz / "ref"
    (ref / "export").mkdir(parents=True)
    (ref / "export" / "caso.uos").write_bytes(contenido)
    (ref / "run-record.json").write_text(json.dumps(
        {"code": {"git_head": "eef9d27" + "0" * 33, "git_dirty": False}}))
    return ref


def _nada_escrito(principal: Path) -> bool:
    return not (principal / ds.SALIDAS).exists()


@pytest.mark.parametrize("sub", [["fantasma"], ["b", "--referencia", "/x/NOMBRE"]])
def test_main_se_niega_con_el_codigo_sucio(disciplina, monkeypatch, sub) -> None:
    monkeypatch.setattr(ds, "_revision", lambda: {"git_head": HEAD, "git_dirty": True})
    with pytest.raises(SystemExit, match="sucio"):
        ds.main(["x", *sub])
    assert _nada_escrito(disciplina)


@pytest.mark.parametrize("que, patron", [("sin_versionar", "no está en git"),
                                         ("con_cambios", "cambios sin confirmar")])
def test_main_se_niega_si_el_protocolo_no_esta_fijado(disciplina, monkeypatch, que,
                                                      patron) -> None:
    if que == "sin_versionar":
        monkeypatch.setattr(ds, "_git_rastrea", lambda ruta: False)
    else:
        monkeypatch.setattr(ds, "_protocolo_sin_cambios", lambda: False)
    with pytest.raises(SystemExit, match=patron):
        ds.main(["x", "fantasma"])
    assert _nada_escrito(disciplina)


def test_main_b_se_niega_con_otro_contenedor(disciplina, tmp_path) -> None:
    with pytest.raises(SystemExit, match="SHA-256"):
        ds.main(["x", "b", "--referencia", str(_referencia(tmp_path))])
    assert _nada_escrito(disciplina)


def test_main_b_se_niega_con_otro_commit_o_arbol_sucio(disciplina, tmp_path) -> None:
    ref = _referencia(tmp_path)
    (ref / "run-record.json").write_text(json.dumps(
        {"code": {"git_head": "57eb021" + "0" * 33, "git_dirty": False}}))
    with pytest.raises(SystemExit, match="eef9d27"):
        ds.main(["x", "b", "--referencia", str(ref)])
    (ref / "run-record.json").write_text(json.dumps(
        {"code": {"git_head": "eef9d27" + "0" * 33, "git_dirty": True}}))
    with pytest.raises(SystemExit, match="git_dirty"):
        ds.main(["x", "b", "--referencia", str(ref)])
    assert _nada_escrito(disciplina)


def test_main_b_se_niega_si_la_medida_3_cambio_de_referencia(disciplina, tmp_path,
                                                            monkeypatch) -> None:
    monkeypatch.setitem(rn.CONTENEDOR_SHA256, "B", "0" * 64)
    with pytest.raises(SystemExit, match="ya no es la fijada"):
        ds.main(["x", "b", "--referencia", str(_referencia(tmp_path))])
    assert _nada_escrito(disciplina)


def test_main_se_niega_si_la_salida_existe(disciplina) -> None:
    (disciplina / ds.SALIDAS / f"fantasma-{HEAD[:12]}").mkdir(parents=True)
    with pytest.raises(SystemExit, match="ya existe"):
        ds.main(["x", "fantasma"])


def test_main_se_niega_a_repetir_desde_otro_commit(disciplina, tmp_path) -> None:
    (disciplina / ds.SALIDAS / f"fantasma-{'e' * 12}").mkdir(parents=True)
    with pytest.raises(SystemExit, match="ya existe una ejecución de `fantasma`"):
        ds.main(["x", "fantasma"])
    assert not (disciplina / ds.SALIDAS / f"fantasma-{HEAD[:12]}").exists()
    # Otro subcomando no cuenta: b llega hasta su referencia y se niega por ella.
    with pytest.raises(SystemExit, match="SHA-256"):
        ds.main(["x", "b", "--referencia", str(_referencia(tmp_path))])


@pytest.mark.parametrize("crudo", [["b", "--ref", "/r"], ["b", "--referencia=/r", "--sal=x"],
                                   ["fant"], ["fantasma", "--referencia", "/r"], ["B"]])
def test_el_analizador_no_acepta_abreviaturas_ni_extras(crudo) -> None:
    with pytest.raises(SystemExit):
        ds.analizador().parse_args(crudo)


def test_el_argv_registrado_no_lleva_rutas() -> None:
    ap = ds.analizador()
    assert ds.argv_registrado(ap.parse_args(["b", "--referencia=/home/p/NOMBRE/run"])) == [
        "scripts/dispersion_semilla.py", "b", "--referencia", "<referencia>"]
    assert ds.argv_registrado(ap.parse_args(["fantasma"])) == [
        "scripts/dispersion_semilla.py", "fantasma"]


# --------------------------------------------------------------------------- #
# main: el ciclo del run-record
# --------------------------------------------------------------------------- #
def _registro(principal: Path, sub: str) -> dict:
    ruta = principal / ds.SALIDAS / f"{sub}-{HEAD[:12]}" / "run-record.json"
    return json.loads(ruta.read_text())


def test_fantasma_de_punta_a_punta_con_una_bateria_reducida(disciplina, monkeypatch) -> None:
    monkeypatch.setattr(ds, "LOSA_DENSA", LOSA_TEST)
    real = ds.construye

    def construye(config):
        if config["id"] == "T2":
            raise ValueError("fantasma roto a propósito")
        if config["id"] == "T3":
            raise IndexError("fallo inesperado a propósito")
        return real(config)

    bateria = (CONFIG_TEST, {**CONFIG_TEST, "id": "T2"}, {**CONFIG_TEST, "id": "T3"})
    monkeypatch.setattr(ds, "construye", construye)
    monkeypatch.setattr(ds, "BATERIA", bateria)
    monkeypatch.setattr(ds, "GRUPO_P2", tuple(c["id"] for c in bateria))
    assert ds.main(["x", "fantasma"]) == 0
    salida = disciplina / ds.SALIDAS / f"fantasma-{HEAD[:12]}"
    rr = _registro(disciplina, "fantasma")
    assert rr["status"] == "ok" and rr["error_type"] is None
    assert rr["argv"] == ["scripts/dispersion_semilla.py", "fantasma"]
    assert rr["protocol"] == {"path": ds.PROTOCOLO, "git_blob": "b" * 40}
    assert rr["seeds"] == list(range(1, 9)) and rr["constants"]["sha256"]
    assert set(rr["outputs"]) == {"T1.json", "T2.json", "T3.json", "criterios.json"}
    for nombre, sha in rr["outputs"].items():
        assert hashlib.sha256((salida / nombre).read_bytes()).hexdigest() == sha
    t1 = json.loads((salida / "T1.json").read_text())
    assert t1["registered"] and t1["P1"]["pass"] and t1["P1"]["max_mm"] == 0.0
    assert t1["pipeline_path"]["outcome"] == "SerieDensa"
    d = t1["seed_spread_mm"]
    assert d["seeds"] == list(range(1, 9)) and d["population"] == "crown"
    assert t1["U_seed_mm"] == d["median"] and isinstance(t1["covered"], bool)
    assert any("semilla del submuestreo" in m for m in t1["gate_lines"])
    # La losa de prueba es un solo valor: el árbitro no tiene entre qué elegir.
    assert t1["arbiter_target_sets"] == 1 and t1["target_sets_declaration_holds"]
    t2 = json.loads((salida / "T2.json").read_text())
    assert not t2["registered"] and t2["error_type"] == "ValueError"
    assert t2["failed_step"] == "construye"
    assert "fantasma roto a propósito" in t2["traceback"]
    c = json.loads((salida / "criterios.json").read_text())
    # T1 pasa P1 y P4, pero T2 y T3 lanzan: los dos fallan en el fantasma (§4).
    assert not c["P1"]["pass"] and not c["P4"]["pass"] and "P3" not in c
    assert c["P1"]["failing"] == [] and c["P4"]["failing"] == []
    assert c["P1"]["not_registered_count_as_failing"] == ["T2", "T3"]
    assert c["P2"]["n"] == 3 and c["P2"]["minimum_covered"] == 3 and not c["P2"]["pass"]
    assert c["not_registered"] == [
        {"id": "T2", "failed_step": "construye", "error_type": "ValueError",
         "message": "fantasma roto a propósito"},
        {"id": "T3", "failed_step": "construye", "error_type": "IndexError",
         "message": "fallo inesperado a propósito"}]
    with pytest.raises(SystemExit, match="ya existe"):
        ds.main(["x", "fantasma"])


def test_un_fallo_queda_en_el_run_record(disciplina, monkeypatch) -> None:
    def revienta(*_a, **_k):
        raise RuntimeError("fallo de prueba")

    monkeypatch.setattr(ds, "evalua_bateria", revienta)
    with pytest.raises(RuntimeError):
        ds.main(["x", "fantasma"])
    rr = _registro(disciplina, "fantasma")
    assert rr["status"] == "error" and rr["error_type"] == "RuntimeError"
    assert rr["finished_at"] is not None and rr["outputs"] == {}


@pytest.mark.parametrize("reproduce", [True, False])
def test_b_de_punta_a_punta_sobre_el_fantasma(disciplina, tmp_path, monkeypatch, pequeno,
                                              pose_b, reproduce: bool) -> None:
    f = pequeno
    T = pose_b
    if not reproduce:
        T = rn._4x4(np.eye(3), np.array([0.0, 0.0, 0.05])) @ T
    datos = rn.Datos(campo=f.campo, hu=f.hu, V=f.V, etq=f.etq, T_ref=T,
                     entradas={"reference_uos_sha256": "d" * 64})
    monkeypatch.setattr(ds, "comprueba_b", lambda ref: (ref / "export" / "caso.uos", {}))
    monkeypatch.setattr(rn, "carga_referencia", lambda *a: datos)
    codigo = ds.main(["x", "b", "--referencia", str(_referencia(tmp_path))])
    rr = _registro(disciplina, "b")
    salida = disciplina / ds.SALIDAS / f"b-{HEAD[:12]}"
    assert rr["argv"] == ["scripts/dispersion_semilla.py", "b", "--referencia", "<referencia>"]
    v0 = json.loads((salida / "V0.json").read_text())
    assert v0["por_cortes"].startswith("SerieDensa")
    if not reproduce:
        assert codigo == 2 and rr["status"] == "aborted" and rr["aborted"] == "V0"
        assert set(rr["outputs"]) == {"V0.json"}
        return
    assert codigo == 0 and rr["status"] == "ok"
    assert set(rr["outputs"]) == {"V0.json", "declaracion.json"}
    dec = json.loads((salida / "declaracion.json").read_text())
    assert dec["P1"]["pass"] and dec["P4"]["pass"]
    assert dec["P3"]["order"] == ["without", "with", "without", "with"]
    assert dec["P3"]["extra_seconds"] == pytest.approx(
        dec["P3"]["min_seconds_with"] - dec["P3"]["min_seconds_without"])
    assert dec["b_part"]["decides_shipping"] == {"P1_b": True, "P3_b": True, "P4_b": True}
    assert dec["seed_spread_mm"]["population"] == "crown"
    assert dec["P5"]["criterion"] is None and dec["P5"]["of"] == 8
    assert dec["gate_lines"][0].startswith("la pose cambia con la semilla del submuestreo")
