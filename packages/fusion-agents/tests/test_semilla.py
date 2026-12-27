"""La dependencia de la semilla del camino clásico: se declara y no cambia la pose.

Todo sobre un campo pequeño y aleatorio (el del test del árbitro de `test_preparacion.py`):
ningún fantasma de la batería de `registro-dispersion-semilla.md` se registra aquí.
"""

from __future__ import annotations

import inspect
from functools import partial

import numpy as np
import pytest
from fusion_agents import icp, nubes_para_registro
from fusion_agents import semilla as semilla_mod
from fusion_agents.registration import RegistrationResult, quaternion_to_matrix
from fusion_agents.semilla import (
    N_SEMILLAS_DISPERSION,
    SEMILLA_CLASICA,
    VUELTA_SEMILLA_MM,
    dispersion_semilla,
    motivos,
    poblacion,
    prepara_clasico,
    semillas_de_dispersion,
)


def _caso(n: int = 6000, n_escaneo: int = 600) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """`(campo, hu, vertices, etiquetas)`: un núcleo de «esmalte» y un escaneo que casa con él.

    Con menos vértices que `MUESTRA` el escaneo no se submuestrea, así que la semilla solo
    entra por el árbitro y por las escalas gruesas del ICP: barato y aun así aleatorio."""
    rng = np.random.default_rng(1)
    centros = rng.normal(0, 12, (n, 3))
    hu = rng.uniform(300, 1300, n)
    centros[:1200] = rng.normal(0, 2.5, (1200, 3))
    hu[:1200] = rng.uniform(1850, 2000, 1200)
    vertices = centros[:n_escaneo] + rng.normal(0, 0.2, (n_escaneo, 3))
    etiquetas = np.where(np.arange(n_escaneo) % 3 == 0, 0, 11)
    return {"centers": centros, "origin": np.array([1.0, -2.0, 0.5])}, hu, vertices, etiquetas


@pytest.fixture(scope="module")
def caso():
    return _caso()


@pytest.fixture(scope="module")
def con_y_sin(caso):
    campo, hu, V, etq = caso
    con = prepara_clasico(campo, V, arcada=None, hu=hu, etiquetas=etq)
    sin = prepara_clasico(campo, V, arcada=None, hu=hu, etiquetas=etq, mide_semilla=False)
    return con, sin


def test_las_semillas_son_las_ocho_siguientes_a_la_del_pipeline() -> None:
    assert SEMILLA_CLASICA == 0 and N_SEMILLAS_DISPERSION == 8
    assert semillas_de_dispersion() == (1, 2, 3, 4, 5, 6, 7, 8)
    assert semillas_de_dispersion(10) == tuple(range(11, 19))
    # La semilla del pipeline es la que `nubes_para_registro` e `icp` usan por defecto.
    assert inspect.signature(nubes_para_registro).parameters["semilla"].default == SEMILLA_CLASICA
    assert inspect.signature(icp).parameters["seed"].default == SEMILLA_CLASICA
    assert VUELTA_SEMILLA_MM == 5.0


def test_prepara_clasico_apagado_es_el_camino_de_siempre_bit_a_bit(caso, con_y_sin) -> None:
    campo, hu, V, _ = caso
    antes = nubes_para_registro(campo, V, arcada=None, hu=hu, registrar=icp)
    _, sin = con_y_sin
    assert sin[0].tobytes() == antes[0].tobytes() and sin[1].tobytes() == antes[1].tobytes()
    assert sin[2] == antes[2] and "seed_spread_mm" not in sin[2]


def test_la_pose_es_la_misma_con_y_sin_la_medida(con_y_sin) -> None:
    (o1, d1, inf1), (o2, d2, inf2) = con_y_sin
    assert o1.tobytes() == o2.tobytes() and d1.tobytes() == d2.tobytes()
    assert {k: v for k, v in inf1.items() if k != "seed_spread_mm"} == inf2
    r1, r2 = icp(o1, d1), icp(o2, d2)
    assert r1.rotation == r2.rotation and r1.translation == r2.translation


def test_la_dispersion_se_declara_con_su_poblacion(caso, con_y_sin) -> None:
    _, _, _, etq = caso
    (_, _, inf), _ = con_y_sin
    d = inf["seed_spread_mm"]
    assert d["seeds"] == [1, 2, 3, 4, 5, 6, 7, 8] and d["population"] == "crown"
    assert d["n_vertices"] == int((etq > 0).sum()) and "population_reason" not in d
    for clave in ("median", "max", "vertical"):
        assert np.isfinite(d[clave]) and d[clave] >= 0.0
        assert d[clave] == round(d[clave], 2)
    assert d["median"] <= d["max"]
    assert isinstance(d["flips"], int) and isinstance(d["not_converged"], int)
    assert len(d["per_seed_median"]) == len(d["per_seed_target_hu"]) == 8


def test_la_semilla_del_pipeline_reproduce_la_referencia(caso, con_y_sin) -> None:
    campo, hu, V, etq = caso
    (o, dst, _), _ = con_y_sin
    d = dispersion_semilla(campo, V, o, dst, arcada=None, hu=hu, etiquetas=etq,
                           semillas=[SEMILLA_CLASICA])
    assert d["median"] == 0.0 and d["max"] == 0.0 and d["vertical"] == 0.0
    assert d["flips"] == 0


@pytest.mark.parametrize("etiquetas, motivo", [
    (None, "sin etiquetas"),
    (np.zeros(3, dtype=int), "no corresponden"),
    (np.zeros(600, dtype=int), "ninguna etiqueta"),
])
def test_sin_etiquetas_de_ese_escaneo_se_mide_sobre_todo_y_se_dice(caso, etiquetas,
                                                                   motivo) -> None:
    _, _, V, _ = caso
    X, nombre, por_que = poblacion(V, etiquetas)
    assert nombre == "all" and len(X) == len(V) and motivo in (por_que or "")


def test_todo_el_escaneo_cambia_la_linea_del_gate(caso) -> None:
    campo, hu, V, _ = caso
    _, _, inf = prepara_clasico(campo, V, arcada=None, hu=hu)
    d = inf["seed_spread_mm"]
    assert d["population"] == "all" and d["n_vertices"] == len(V)
    assert "sin etiquetas" in d["population_reason"]
    assert "los vértices del escaneo" in motivos(inf)[0]


def _falsa(vueltas: dict[int, tuple[float, bool]], real=icp):
    """Un `icp` que, para las semillas de `vueltas`, devuelve la pose de referencia trasladada
    `dx` mm en x (y sin converger si se pide); el resto, el de verdad."""
    def registra(source, target, *, seed=0, **kw):
        r = real(source, target, seed=seed, **kw)
        if seed not in vueltas:
            return r
        dx, converge = vueltas[seed]
        return RegistrationResult(rotation=(1.0, 0.0, 0.0, 0.0), translation=(dx, 0.0, 0.0),
                                  rms_mm=r.rms_mm, iterations=r.iterations, converged=converge)
    return registra


def test_las_vueltas_y_las_que_no_convergen_se_cuentan(caso, con_y_sin, monkeypatch) -> None:
    campo, hu, V, etq = caso
    (o, dst, _), _ = con_y_sin
    identidad = _falsa({})
    # La referencia, la identidad; la semilla 3 a 40 mm y la 5 a 30 mm sin converger. Las
    # demás registran de verdad y quedan a unos 2 mm (el `origin` del campo).
    monkeypatch.setattr(semilla_mod, "icp", _falsa({3: (40.0, True), 5: (30.0, False)}))

    def referencia(source, target):
        r = identidad(source, target)
        return RegistrationResult(rotation=(1.0, 0.0, 0.0, 0.0), translation=(0.0, 0.0, 0.0),
                                  rms_mm=r.rms_mm, iterations=r.iterations, converged=True)

    d = dispersion_semilla(campo, V, o, dst, arcada=None, hu=hu, etiquetas=etq,
                           registrar=referencia)
    assert d["flips"] == 2 and d["not_converged"] == 1
    assert d["per_seed_median"][2] == 40.0 and d["per_seed_median"][4] == 30.0
    assert d["max"] >= 40.0
    lineas = motivos({"seed_spread_mm": d})
    assert len(lineas) == 2
    assert "1 de esas semillas no convergen" in lineas[0]
    assert lineas[1] == ("2 de 8 semillas dan una pose a más de 5 mm de la elegida: la pose "
                         "no está fijada por los datos")


@pytest.mark.parametrize("dx, vuelta", [(VUELTA_SEMILLA_MM, False), (5.01, True)])
def test_la_vuelta_es_la_mediana_estrictamente_por_encima(caso, monkeypatch, dx,
                                                          vuelta) -> None:
    """La regla de la medida 3: mediana > 5 mm, estrictamente. Vértices enteros, para que
    `(x + 5) − x` sea 5 exacto."""
    campo, hu, V, etq = caso
    V = np.round(V)
    fija = RegistrationResult(rotation=(1.0, 0.0, 0.0, 0.0), translation=(0.0, 0.0, 0.0),
                              rms_mm=0.0, iterations=1, converged=True)
    movida = RegistrationResult(rotation=(1.0, 0.0, 0.0, 0.0), translation=(dx, 0.0, 0.0),
                                rms_mm=0.0, iterations=1, converged=True)
    monkeypatch.setattr(semilla_mod, "icp", lambda s, t, *, seed=0, **kw: movida)
    d = dispersion_semilla(campo, V, V, V, arcada=None, hu=hu, etiquetas=etq,
                           semillas=[1], registrar=lambda s, t: fija)
    assert d["per_seed_median"] == [round(dx, 2)] and d["flips"] == int(vuelta)
    assert d["vertical"] == 0.0


def test_la_altura_es_la_media_de_dz_de_la_peor_semilla(caso, monkeypatch) -> None:
    campo, hu, V, etq = caso
    fija = RegistrationResult(rotation=(1.0, 0.0, 0.0, 0.0), translation=(0.0, 0.0, 0.0),
                              rms_mm=0.0, iterations=1, converged=True)
    por_semilla = {1: (0.0, 0.0, 0.3), 2: (0.0, 0.0, -0.7)}
    monkeypatch.setattr(semilla_mod, "icp", lambda s, t, *, seed=0, **kw: RegistrationResult(
        rotation=(1.0, 0.0, 0.0, 0.0), translation=por_semilla[seed], rms_mm=0.0,
        iterations=1, converged=True))
    d = dispersion_semilla(campo, V, V, V, arcada=None, hu=hu, etiquetas=etq,
                           semillas=[1, 2], registrar=lambda s, t: fija)
    assert d["vertical"] == 0.7 and d["median"] == 0.5 and d["max"] == 0.7


@pytest.mark.parametrize("error", [ValueError, IndexError, RuntimeError])
def test_si_no_se_puede_medir_se_dice_y_lo_demas_no_cambia(caso, monkeypatch, error) -> None:
    campo, hu, V, etq = caso

    def revienta(*_a, **_k):
        raise error("menos de tres puntos")

    monkeypatch.setattr(semilla_mod, "dispersion_semilla", revienta)
    o, dst, inf = prepara_clasico(campo, V, arcada=None, hu=hu, etiquetas=etq)
    antes = nubes_para_registro(campo, V, arcada=None, hu=hu, registrar=icp)
    assert "seed_spread_mm" not in inf and "menos de tres puntos" in inf["sin_dispersion_semilla"]
    assert {k: v for k, v in inf.items() if k != "sin_dispersion_semilla"} == antes[2]
    assert o.tobytes() == antes[0].tobytes() and dst.tobytes() == antes[1].tobytes()


def test_el_gate_dice_que_es_precision(con_y_sin) -> None:
    (_, _, con), (_, _, sin) = con_y_sin
    d = con["seed_spread_mm"]
    lineas = motivos(con)
    assert lineas[0] == (
        "la pose cambia con la semilla del submuestreo (8 semillas): las coronas se mueven "
        f"{d['median']} mm de mediana y {d['max']} de máximo, {d['vertical']} mm en altura"
        + (f"; {d['not_converged']} de esas semillas no convergen" if d["not_converged"]
           else "")
        + ". Es precisión: no acota el error")
    assert len(lineas) == 1 + int(d["flips"] > 0)
    assert motivos(sin) == []


def test_la_pose_de_referencia_es_la_del_cuaternion(caso, con_y_sin) -> None:
    """La pose se aplica por el cuaternión, como la guarda el pipeline (`Provenance`)."""
    (o, dst, _), _ = con_y_sin
    r = icp(o, dst)
    X = o[:10]
    esperado = X @ quaternion_to_matrix(r.rotation).T + np.asarray(r.translation)
    assert np.array_equal(semilla_mod._mueve(r, X), esperado)


def test_con_otro_registrador_no_se_mide_y_se_dice(caso, con_y_sin, monkeypatch) -> None:
    """Las semillas repiten `icp`: frente a otro registrador compararían dos algoritmos. No se
    mide, `sin_dispersion_semilla` lo dice y lo devuelto es lo de siempre."""
    campo, hu, V, etq = caso

    def no_deberia(*_a, **_k):
        raise AssertionError("no se mide con otro registrador")

    monkeypatch.setattr(semilla_mod, "dispersion_semilla", no_deberia)
    otro = partial(icp, trim=0.1)
    o, dst, inf = prepara_clasico(campo, V, arcada=None, hu=hu, etiquetas=etq, registrar=otro)
    _, (o2, d2, inf2) = con_y_sin
    assert "seed_spread_mm" not in inf and "`icp` por defecto" in inf["sin_dispersion_semilla"]
    assert {k: v for k, v in inf.items() if k != "sin_dispersion_semilla"} == inf2
    assert o.tobytes() == o2.tobytes() and dst.tobytes() == d2.tobytes()
    # Con el `icp` por defecto, sí: el del agente del pipeline.
    monkeypatch.setattr(semilla_mod, "dispersion_semilla", lambda *a, **k: {"seeds": []})
    _, _, inf = prepara_clasico(campo, V, arcada=None, hu=hu, etiquetas=etq, registrar=icp)
    assert inf["seed_spread_mm"] == {"seeds": []}
