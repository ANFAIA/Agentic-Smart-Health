"""`entrena_fdi_abierto.py`: el reparto y lo que se le cambia a cada arcada, sin datos reales."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

RUTA = Path(__file__).resolve().parent.parent / "scripts/entrena_fdi_abierto.py"
_spec = importlib.util.spec_from_file_location("entrena_fdi_abierto", RUTA)
assert _spec and _spec.loader
ea = importlib.util.module_from_spec(_spec)
sys.modules["entrena_fdi_abierto"] = ea
_spec.loader.exec_module(ea)

from analysis_agents.dental import ancho_admitido  # noqa: E402
from analysis_agents.denticion import Tallas, area_minima, area_normal  # noqa: E402

PASO = 0.6
QUIETA = ea.Receta(escala_mm=1.0, giro=0.0, escala=0.0)


def _malla(arcada: str, faltan: tuple[int, ...] = ()) -> tuple[np.ndarray, ...]:
    """`(pos, tri, códigos, normales)`: una tira de encía en U con un bulto por diente."""
    derecha, izquierda = ea.fp.CUADRANTES[arcada]
    codigos = [10 * derecha + p for p in range(7, 0, -1)] + [
        10 * izquierda + p for p in range(1, 8)]
    anchos = np.array([float(ancho_admitido(c) or 0) for c in codigos])
    t = np.linspace(-1, 1, 4001)
    x, y = 27 * np.sin(np.pi / 2 * t), -45 * (1 - np.abs(t) ** 2.2)
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    f = (anchos.sum() + 20) / s[-1]
    u = np.arange(0, anchos.sum() + 16, PASO) + 2
    linea = np.c_[np.interp(u, f * s, f * x), np.interp(u, f * s, f * y)]
    tangente = np.gradient(linea, axis=0)
    normal = np.c_[-tangente[:, 1], tangente[:, 0]] / np.linalg.norm(tangente, axis=1)[:, None]
    w = np.arange(-9, 9.01, PASO)
    bordes = 8 + np.r_[0, np.cumsum(anchos)]
    muerde = -1.0 if arcada == "upper" else 1.0
    pos, etiquetas = [], []
    for i, ui in enumerate(u - 2):
        k = int(np.searchsorted(bordes, ui, side="right")) - 1
        c = codigos[k] if 0 <= k < len(codigos) else 0
        r = 2 * abs(ui - (bordes[k] + bordes[k + 1]) / 2) / anchos[k] if c else 1.0
        alto = 9.0 - 2.0 * r**4 if c and c not in faltan else 0.0
        corona = np.abs(w) < 4.3
        perfil = alto * np.clip(1.4 - (np.abs(w) / 4) ** 4, 0, 1) - 0.25 * np.abs(w)
        pos.append(np.c_[linea[i] + normal[i] * w[:, None], muerde * perfil])
        etiquetas.append(np.where(corona & (alto > 0), c, 0))
    n, m = len(u), len(w)
    a = (np.arange(n - 1)[:, None] * m + np.arange(m - 1)).ravel()
    tri = np.r_[np.c_[a, a + 1, a + m], np.c_[a + 1, a + m + 1, a + m]]
    P, arriba = np.concatenate(pos), np.array([0.0, 0.0, muerde])
    return P, tri, np.concatenate(etiquetas), ea._normales(P, tri, np.tile(arriba, (len(P), 1)))


def _arcada(arcada: str = "lower", faltan: tuple[int, ...] = ()):  # type: ignore[no-untyped-def]
    pos, tri, y, N = _malla(arcada, faltan)
    return ea.arcada_lista(f"x_{arcada}", pos, tri, y, N)


@pytest.fixture(scope="module")
def inferior():  # type: ignore[no-untyped-def]
    return _arcada("lower")


def _filas(n: int) -> list[dict]:
    completo = [11, 12, 13, 14, 15, 16, 17]
    return [{"case": f"{i:03d}", "arch": "upper" if i % 2 else "lower",
             "codes": [c + (0 if i % 2 else 30) for c in completo if i % 3 or c != 14]}
            for i in range(n)]


def test_el_reparto_no_comparte_arcadas_y_deja_fuera_las_del_ejemplo() -> None:
    filas = [*_filas(120), {"case": "000101", "arch": "lower", "codes": [31, 32]},
             {"case": "000128", "arch": "upper", "codes": [11, 12]}]
    p = ea.reparto(filas)
    assert not set(p["entrenar"]) & set(p["elegir"])
    assert sorted(p["entrenar"] + p["elegir"]) == p["todas"] and len(p["todas"]) == 120
    assert not set(p["todas"]) & set(ea.EJEMPLO)
    assert ea.reparto(filas[::-1]) == p
    con_hueco = {ea.bh.nombre(f) for f in _filas(120) if len(f["codes"]) == 6}
    assert abs(len(con_hueco & set(p["elegir"])) - len(con_hueco) / 4) <= 1


def test_las_del_primer_examen_solo_entran_en_la_parte_que_las_nombra(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    abiertas, test = _filas(20), [{**f, "case": f"9{f['case']}"} for f in _filas(4)]
    monkeypatch.setattr(ea.bh, "arcadas_abiertas", lambda: abiertas)
    monkeypatch.setattr(ea.bh, "arcadas_de_indice", lambda carpeta: test)
    suyas = {ea.bh.nombre(f) for f in test}
    assert set(ea.arcadas_de("test")) == suyas and not set(ea.arcadas_de("todas")) & suyas
    assert ea.arcadas_de("con-test") == sorted({*ea.arcadas_de("todas"), *suyas}
                                               - set(ea.CORRIDAS))
    # Y cada una se busca donde está.
    monkeypatch.setattr(ea.fp, "NPZ", tmp_path)
    monkeypatch.setattr(ea.bh, "ABIERTAS", tmp_path / "abiertas")
    (tmp_path / "abiertas").mkdir()
    (tmp_path / "abiertas/uno.npz").touch()
    assert ea.ruta_de("uno") == tmp_path / "abiertas/uno.npz"
    assert ea.ruta_de("otro") == tmp_path / "test/otro.npz"


def _pesos(semilla: int, arcadas: int = 157, **cambia) -> dict:  # type: ignore[no-untyped-def]
    return {"state_dict": {"w": semilla}, "name": f"con {arcadas}", "epochs": 600, "seed": semilla,
            "part": "todas", "train_arches": arcadas, "train_ids_sha256": f"{arcadas}",
            "tooth_sizes": {"de": arcadas}, "history": [semilla], "run_record": {},
            "version": None, **cambia}


def test_un_entrenamiento_sale_como_estaba_y_varios_juntos() -> None:
    assert ea.reune([_pesos(3)], "v2") == {**_pesos(3), "version": "v2", "limits": ea.LIMITES}
    tres = ea.reune([_pesos(0), _pesos(1), _pesos(0, 196)], "v2")
    assert tres["state_dicts"] == [{"w": 0}, {"w": 1}, {"w": 0}] and "state_dict" not in tres
    assert tres["seed"] == [0, 1, 0] and tres["train_arches"] == [157, 157, 196]
    # Las tallas, del que ha visto más arcadas.
    assert tres["tooth_sizes"] == {"de": 196} and tres["name"] == "con 196 · 3 juntos"
    assert tres["epochs"] == 600 and tres["version"] == "v2"


@pytest.mark.parametrize("otro", [_pesos(0), _pesos(1, epochs=300)])
def test_no_se_juntan_dos_recetas_ni_dos_veces_el_mismo(otro: dict) -> None:
    with pytest.raises(ValueError, match="receta|iguales"):
        ea.reune([_pesos(0), otro], "v2")


def test_cada_codigo_tiene_su_salida() -> None:
    assert ea.a_clase(np.array(ea.CODIGOS)).tolist() == list(range(33))


def test_la_arcada_queda_en_su_marco_y_desplegada(inferior) -> None:  # type: ignore[no-untyped-def]
    a = inferior
    assert a.orden.tolist() == [47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37]
    centros = {int(c): a.pos[a.y == c].mean(axis=0) for c in a.orden}
    assert centros[31][1] > centros[37][1] and centros[41][1] > centros[47][1]   # delante
    assert centros[46][0] > 0 > centros[36][0]                # a la derecha en la inferior
    assert a.pos[a.y > 0, 2].mean() > a.pos[a.y == 0, 2].mean()
    assert (np.diff(a.extremos.mean(axis=1)) > 0).all()


def test_el_reborde_cierra_donde_habia_un_diente(inferior) -> None:  # type: ignore[no-untyped-def]
    a = inferior
    m = a.y == 36
    assert a.plano[m, 2].max() < np.percentile(a.pos[m, 2], 30)     # queda a la altura de la encía
    np.testing.assert_allclose(a.plano[a.dueno == 0], a.pos[a.dueno == 0], atol=1e-5)
    assert a.encoge[m].mean() < 0.8


def _muestra(a, receta, fuera, monkeypatch, semilla=0, puntos=6000):  # type: ignore[no-untyped-def]
    monkeypatch.setattr(ea, "quita_dientes", lambda *_: fuera)
    return ea.muestra(a, np.random.default_rng(semilla), receta, puntos)


def _centro(p: np.ndarray, y: np.ndarray, codigo: int) -> np.ndarray:
    return np.asarray(p[y == ea.a_clase(np.array([codigo]))[0]].mean(axis=0))


def test_sin_un_diente_queda_encia_baja_y_nadie_lleva_su_numero(
        inferior, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    p0, _, y0 = _muestra(inferior, QUIETA, {}, monkeypatch)
    p1, n1, y1 = _muestra(inferior, QUIETA, {36: 0.0}, monkeypatch)
    clase = int(ea.a_clase(np.array([36]))[0])
    assert clase in y0 and clase not in y1
    sitio = _centro(p0, y0, 36)
    cerca0 = np.linalg.norm(p0[:, :2] - sitio[:2], axis=1) < 2.0
    # La muestra va centrada en su media, que cambia un poco al bajar el diente: de ahí la holgura.
    cerca1 = np.linalg.norm(p1[:, :2] - sitio[:2], axis=1) < 2.0
    assert cerca1.any() and p1[cerca1, 2].mean() < p0[cerca0, 2].mean() - 3.0
    assert set(np.unique(y1[cerca1])) <= {0}
    np.testing.assert_allclose(np.linalg.norm(n1, axis=1), 1.0, atol=1e-4)


def test_cerrar_el_hueco_acerca_los_de_detras_y_no_mueve_el_otro_lado(
        inferior, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    abierto = _muestra(inferior, QUIETA, {35: 0.0}, monkeypatch)
    cerrado = _muestra(inferior, QUIETA, {35: 1.0}, monkeypatch)

    def entre(m, a: int, b: int) -> float:  # type: ignore[no-untyped-def]
        return float(np.linalg.norm(_centro(m[0], m[2], a) - _centro(m[0], m[2], b)))

    ancho = float(ancho_admitido(35) or 0)
    assert entre(abierto, 34, 36) - entre(cerrado, 34, 36) == pytest.approx(ancho, abs=1.5)
    assert entre(cerrado, 36, 37) == pytest.approx(entre(abierto, 36, 37), abs=0.6)
    for par in ((44, 46), (31, 34), (41, 47)):
        assert entre(cerrado, *par) == pytest.approx(entre(abierto, *par), abs=0.3)


def test_la_base_con_que_se_cierra_una_malla_es_encia(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    pos, tri, y, N = _malla("lower")
    suelo = pos[::7] - [0, 0, 25.0]
    a = ea.arcada_lista("x_lower", pos, tri, y, N, (suelo, np.tile([0, 0, -1.0], (len(suelo), 1))))
    sin, con = (_muestra(a, ea.Receta(escala_mm=1.0, giro=0.0, escala=0.0, base=b), {},
                         monkeypatch) for b in (0.0, 1.0))
    assert len(sin[2]) == len(con[2]) == 6000
    hondo = con[0][:, 2] < con[0][con[2] > 0, 2].mean() - 15
    assert not (sin[0][:, 2] < sin[0][sin[2] > 0, 2].mean() - 15).any()
    assert 0.05 * 6000 - 1 <= hondo.sum() <= 0.5 * 6000 and not con[2][hondo].any()
    assert con[1][hondo, 2].max() < -0.9                          # y mira hacia fuera


@pytest.mark.parametrize("arcada", ["upper", "lower"])
def test_en_el_espejo_cada_numero_cambia_de_lado(arcada: str, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    a = _arcada(arcada)
    normal = _muestra(a, QUIETA, {}, monkeypatch)
    espejo = _muestra(a, ea.Receta(escala_mm=1.0, giro=0.0, escala=0.0, espejo=1.0), {},
                      monkeypatch)
    derecha, izquierda = ea.fp.CUADRANTES[arcada]
    for p in (1, 4, 7):
        uno = _centro(normal[0], normal[2], 10 * derecha + p)
        otro = _centro(espejo[0], espejo[2], 10 * izquierda + p)
        np.testing.assert_allclose(uno * [-1, 1, 1], otro, atol=0.15)
    # Y sigue siendo una boca: con sus números, el arco gira hacia donde tiene que girar.
    codigos = np.array(ea.CODIGOS)[espejo[2]]
    assert not ea.fp.en_espejo(espejo[0].astype(float), codigos, arcada)


def test_la_misma_semilla_epoca_y_arcada_dan_la_misma_muestra(inferior) -> None:  # type: ignore[no-untyped-def]
    for receta in ea.RECETAS.values():
        una, otra = (ea.muestra(inferior, np.random.default_rng([3, 7, 1]), receta, 2048)
                     for _ in range(2))
        for x, z in zip(una, otra, strict=True):
            np.testing.assert_array_equal(x, z)
        assert np.isfinite(una[0]).all() and np.isfinite(una[1]).all()
        np.testing.assert_allclose(np.linalg.norm(una[1], axis=1), 1.0, atol=1e-4)


def test_solo_se_quitan_dientes_con_otro_detras_o_los_del_fondo(inferior) -> None:  # type: ignore[no-untyped-def]
    receta = ea.Receta(hueco=0.6, corto=0.3)
    vistos = set()
    for i in range(300):
        fuera = ea.quita_dientes(inferior, np.random.default_rng(i), receta)
        for c, cierre in fuera.items():
            assert 0.0 <= cierre <= 1.0
            if c % 10 == 7:
                assert cierre == 0.0            # el último no deja hueco que cerrar
            vistos.add(c % 10)
    assert vistos >= {1, 4, 5, 6, 7}
    assert ea.quita_dientes(inferior, np.random.default_rng(0), ea.Receta()) == {}


def test_los_dos_lados_pesan_lo_mismo_si_se_entrena_en_el_espejo() -> None:
    a = _arcada("lower", faltan=(36,))
    con, sin = ea.pesos_de_clase([a], True), ea.pesos_de_clase([a], False)
    k36, k46 = ea.a_clase(np.array([36, 46]))
    assert con[k36] == pytest.approx(con[k46]) and con[k36] > 0
    assert sin[k36] == 0.0 and sin[k46] > 0      # una clase que no sale nunca no cuenta
    assert con.max() <= ea.PESO_MAXIMO


def test_las_poses_son_giros_pequenos_y_el_espejo_de_cada_uno() -> None:
    for nombre, P in ea.POSES.items():
        np.testing.assert_allclose(P @ P.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(P) == pytest.approx(-1.0 if nombre.endswith("-espejo") else 1.0)
        assert P[2, 2] > 0.95 and P[1, 1] > 0.95      # los dientes arriba, los incisivos delante
    assert set(ea.POSES_DEL_MODELO) <= set(ea.POSES)
    np.testing.assert_allclose(ea.gira(2, 90) @ [1, 0, 0], [0, 1, 0], atol=1e-12)


def test_las_tallas_salen_de_las_arcadas_y_las_entiende_el_programa() -> None:
    arcadas = [_arcada("lower"), _arcada("upper")]
    for a in arcadas:                       # no hay terceros molares: se les pone uno a cada lado
        fondo = int(a.orden[0])
        a.y[a.y == fondo] = fondo + 1
        a.orden[0] = fondo + 1
    tallas = Tallas(**ea.tallas_de(arcadas))
    inferior_ = arcadas[0]
    assert area_normal(36, tallas) == pytest.approx(
        np.median([inferior_.area[inferior_.y == c].sum() for c in (36, 46)]), abs=0.1)
    ochos = [float(a.area[a.y == c].sum()) for a in arcadas for c in a.orden if c % 10 == 8]
    assert area_minima(48, tallas) == pytest.approx(np.percentile(ochos, 5), abs=0.1)
