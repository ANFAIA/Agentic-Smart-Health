"""La puntuación del TRE del caso A (`scripts/puntua_tre_caso_a.py`).

Todo sintético: ningún punto de ninguna observadora y ningún dato de paciente. Las entregas se
escriben en el formato de §3 del pre-registro (`.mrk.json` de 3D Slicer), una en LPS y otra en
RAS, con un punto fuera de un corte real y otro dudoso por su descripción. `tre_puntos.py`, la
herramienta fijada, se ejecuta de verdad sobre ellas con un `.uos` simulado; el script nuevo lee
sus salidas y recalcula. Respuestas conocidas: una transformada exacta da TRE 0, un
desplazamiento vertical conocido da esa componente con su signo.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fusion_agents.registration import quaternion_to_matrix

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


pt = _carga("puntua_tre_caso_a", RAIZ / "scripts" / "puntua_tre_caso_a.py")
tp = pt.tp

ETIQUETAS = ["16-mv", "14-v", "13-c", "11-i", "21-i", "23-c", "24-v", "26-mv"]
F = np.array([-1.0, -1.0, 1.0])
# Una serie dispersa: cortes cada 0,45 mm con un hueco de 1,95 entre 24,4 y 26,35.
ALTURAS = np.round(np.concatenate([np.arange(20.35, 24.5, 0.45), np.arange(26.35, 32.0, 0.45)]),
                   3)
HEAD = "c" * 40


def _transformada() -> np.ndarray:
    """DICOM → fichero STL: un giro grande y una traslación, como `reg.ct_to_ios`."""
    q = np.array([0.7, 0.2, -0.6, 0.3])
    m = np.eye(4)
    m[:3, :3] = quaternion_to_matrix(tuple(q / np.linalg.norm(q)))
    m[:3, 3] = [12.0, -40.0, 75.0]
    return m


def _cbct() -> dict[str, np.ndarray]:
    """Un punto por diente, cada uno exactamente sobre un corte real."""
    xs = np.linspace(-25, 25, len(ETIQUETAS))
    return {k: np.array([x, -40.0 + abs(x) * 0.6, ALTURAS[3 + 2 * i]])
            for i, (k, x) in enumerate(zip(ETIQUETAS, xs, strict=True))}


def _aplica(m: np.ndarray, p: np.ndarray) -> np.ndarray:
    return m[:3, :3] @ p + m[:3, 3]


def _mrk(ruta: Path, puntos: dict[str, np.ndarray], sistema: str,
         descripciones: dict[str, str] | None = None) -> Path:
    """El `.mrk.json` que guarda 3D Slicer, con `sistema` en `coordinateSystem`."""
    descripciones = descripciones or {}
    control = [{"id": str(i + 1), "label": k, "description": descripciones.get(k, ""),
                "associatedNodeID": "", "position": list(map(float, v)),
                "orientation": [-1.0, -0.0, -0.0, -0.0, -1.0, -0.0, 0.0, 0.0, 1.0],
                "selected": True, "locked": False, "visibility": True,
                "positionStatus": "defined"}
               for i, (k, v) in enumerate(puntos.items())]
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps({
        "@schema": "https://raw.githubusercontent.com/slicer/slicer/master/Modules/Loadable/"
                   "Markups/Resources/Schema/markups-schema-v1.0.3.json#",
        "markups": [{"type": "Fiducial", "coordinateSystem": sistema,
                     "coordinateUnits": "mm", "locked": False, "fixedNumberOfControlPoints":
                     False, "labelFormat": "%N-%d", "lastUsedControlPointNumber": len(control),
                     "controlPoints": control, "measurements": [], "display": {}}]}, indent=2))
    return ruta


def _entregas(tmp: Path, desplazamiento_z: float = 0.0, una: bool = False,
              stl_obs2: str = "ras") -> tuple[Path, Path | None, np.ndarray]:
    """Dos entregas en el formato de §3.

    - Observadora 1: todo en LPS, STL cargado como LPS.
    - Observadora 2: ficheros en RAS, el CBCT desplazado 0,2 mm en el plano (sigue sobre su
      corte) y el escáner con el mismo desplazamiento llevado por el registro. Su 23-c está
      0,3 mm por encima de su corte (0,15 del siguiente), y su 21-i lleva una descripción de duda.

    El escáner de las dos es el CBCT llevado por la transformada, más `desplazamiento_z` en la
    z del CBCT: la componente vertical que el script tiene que recuperar.
    """
    m = _transformada()
    cbct = _cbct()
    dz = np.array([0.0, 0.0, desplazamiento_z])
    obs1 = tmp / "entregas" / "a"
    _mrk(obs1 / "cbct.mrk.json", cbct, "LPS")
    _mrk(obs1 / "escaner.mrk.json", {k: _aplica(m, c + dz) for k, c in cbct.items()}, "LPS")
    if una:
        return obs1, None, m
    delta = np.array([0.2, 0.0, 0.0])
    cbct2 = {k: c + delta for k, c in cbct.items()}
    cbct2["23-c"] = cbct2["23-c"] + [0.0, 0.0, 0.3]
    esc2_fichero = {k: _aplica(m, c + delta + dz) for k, c in cbct.items()}
    obs2 = tmp / "entregas" / "b"
    _mrk(obs2 / "cbct.mrk.json", {k: v * F for k, v in cbct2.items()}, "RAS",
         {"21-i": "dudoso: borde incisal desgastado"})
    # Con el STL cargado como RAS, Slicer guarda en RAS las coordenadas del fichero.
    esc2 = esc2_fichero if stl_obs2 == "ras" else {k: v * F for k, v in esc2_fichero.items()}
    _mrk(obs2 / "escaner.mrk.json", esc2, "RAS")
    return obs1, obs2, m


def _triangulos(puntos_fichero: list[np.ndarray]) -> np.ndarray:
    """Un triángulo de ~1 mm alrededor de cada punto del escáner, en coordenadas del fichero."""
    tri = []
    for p in puntos_fichero:
        tri.append([p + [1.0, 0.0, 0.0], p + [-0.5, 0.9, 0.0], p + [-0.5, -0.9, 0.0]])
    return np.array(tri)


def _manifiesto(m: np.ndarray):
    return SimpleNamespace(
        assets=[SimpleNamespace(kind=SimpleNamespace(value="volume"), frame="frame.ct_001")],
        registrations=[SimpleNamespace(id="reg.ct_to_ios", source_frame="frame.ct_001",
                                       target_frame="frame.ios_master",
                                       transform_4x4_row_major=m.ravel().tolist())])


@pytest.fixture
def entorno(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Copia principal simulada: carpeta de entregas vacía, sin git sucio ni datos reales."""
    checkout = tmp_path / "checkout"
    (checkout / pt.rn.ANOTACIONES / "x").mkdir(parents=True)
    monkeypatch.setattr(pt, "checkout_principal", lambda: checkout)
    monkeypatch.setattr(pt, "_revision", lambda: {"git_head": HEAD, "git_dirty": True})
    monkeypatch.setattr(pt, "_entorno", lambda: {})
    monkeypatch.setattr(pt, "lee_declaracion", lambda c: {"U_mm": 1.62, "sha256": "d"})
    monkeypatch.setattr(tp, "alturas_de_la_serie", lambda d: ALTURAS.copy())
    return SimpleNamespace(checkout=checkout, tmp=tmp_path, monkeypatch=monkeypatch)


def _tre_puntos(puntuacion: Path, nombre: str, m: np.ndarray, pares: list[tuple[Path, Path]],
                stl: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Los comandos de §5 tal cual, con el `.uos` simulado."""
    monkeypatch.setattr(tp, "read_manifest", lambda ruta: _manifiesto(m))
    argv = ["tre_puntos.py", "--uos", "x.uos"]
    for c, _ in pares:
        argv += ["--cbct-puntos", str(c)]
    for _, e in pares:
        argv += ["--ios-puntos", str(e)]
    argv += ["--stl-cargado-como", stl, "--cbct-serie", "serie",
             "--salida", str(puntuacion / nombre)]
    monkeypatch.setattr(sys, "argv", argv)
    assert tp.main() == 0


def _sin_colocar(ruta: Path, etiqueta: str) -> None:
    """Deja `etiqueta` sin colocar, en la posición por omisión, como la guarda Slicer."""
    datos = json.loads(ruta.read_text())
    for c in datos["markups"][0]["controlPoints"]:
        if c["label"] == etiqueta:
            c["positionStatus"], c["position"] = "undefined", [0.0, 0.0, 0.0]
    ruta.write_text(json.dumps(datos))


def _cadena(e, desplazamiento_z: float = 0.0, una: bool = False, dudosos: str = "21-i",
            prediccion: Path | None = None, sin_colocar: str | None = None) -> dict:
    """previo → §5 (conjunto y por observadora) → puntua, todo en modo ensayo."""
    obs1, obs2, m = _entregas(e.tmp, desplazamiento_z, una)
    if sin_colocar is not None:
        _sin_colocar(obs1 / "escaner.mrk.json", sin_colocar)
    puntuacion = e.tmp / "ensayo"
    fichero = [_aplica(m, c) for c in _cbct().values()]
    e.monkeypatch.setattr(pt, "carga_stl", lambda c: _triangulos(fichero))
    e.monkeypatch.setattr(pt, "matriz_de", lambda n, c: ("reg.ct_to_ios", m.ravel(),
                                                          {"path": n, "sha256": "x"}))
    comunes = ["--obs1", str(obs1)] + (["--obs2", str(obs2)] if obs2 else []) \
        + ["--puntuacion", str(puntuacion), "--ensayo"]
    stl = ["--stl-obs1", "lps"] + (["--stl-obs2", "ras"] if obs2 else [])
    assert pt.main(["x", "previo", *comunes, *stl]) == 0
    previo = json.loads((puntuacion / "previo" / "previo.json").read_text())
    esc2 = (puntuacion / previo["scanner_file_for_tre_puntos"]["obs2"]) if obs2 else None
    pares = [(obs1 / "cbct.mrk.json", obs1 / "escaner.mrk.json")]
    if obs2:
        pares.append((obs2 / "cbct.mrk.json", esc2))
    _tre_puntos(puntuacion, "R1", m, pares, "lps", e.monkeypatch)
    if obs2:
        for i, par in enumerate(pares):
            _tre_puntos(puntuacion, f"R1-obs{i + 1}", m, [par], "lps", e.monkeypatch)
    argv = ["x", "puntua", *comunes, "--dudosos", dudosos, "--cbct-serie", "serie"]
    if prediccion is not None:
        argv += ["--prediccion", str(prediccion)]
    assert pt.main(argv) == 0
    salida = puntuacion / f"ensayo-{HEAD[:12]}"
    registro = json.loads((salida / "run-record.json").read_text())
    assert registro["status"] == "ok" and "puntuacion.json" in registro["outputs"]
    return {"previo": previo, **json.loads((salida / "puntuacion.json").read_text()),
            "md": (salida / "puntuacion.md").read_text(), "record": registro}


# --------------------------------------------------------------------------- #
# Respuestas conocidas, por la cadena entera
# --------------------------------------------------------------------------- #
def test_transformada_exacta_da_tre_nulo_y_vertical_nula(entorno) -> None:
    r = _cadena(entorno)
    r1 = r["registrations"]["R1"]
    assert r1["conformant"] and r1["n"] == 6
    assert r1["tre_mm"]["max"] < 1e-9 and abs(r1["vertical_mm"]["mean"]) < 1e-9
    # Fuera de un corte real (obs2) y dudoso por descripción: fuera, con su motivo.
    assert set(r1["excluded"]) == {"23-c", "21-i"}
    assert any("fuera de un corte real (0.15 mm)" in m for m in r1["excluded"]["23-c"])
    assert any("dudoso" in m for m in r1["excluded"]["21-i"])
    # El desacuerdo es el desplazamiento de la observadora 2, en el CBCT y en el escáner.
    for f in r1["points"]:
        assert f["disagreement_cbct_mm"] == pytest.approx(0.2)
        assert f["disagreement_ios_mm"] == pytest.approx(0.2)
        assert f["disagreement_cbct_vertical_mm"] == pytest.approx(0.0, abs=1e-9)
        assert f["U_mm"] == pytest.approx(np.sqrt(0.08 + f["height_floor_mm"] ** 2))
        assert f["A1"] == "cumple"
    assert r1["A1"]["verdict"] == "cumple" and r1["A1"]["quadrants"] == [1, 2]
    # Sensibilidad por observadora: las dos dan cero.
    assert [s["n"] for s in r1["per_observer"]] == [7, 6]
    assert all(s["tre_mm"]["max"] < 1e-9 for s in r1["per_observer"])
    # Las descripciones se listan en `previo`, para fijar las dudas antes de puntuar.
    assert r["previo"]["descriptions"][1]["cbct"] == {"21-i": "dudoso: borde incisal desgastado"}
    assert r["registrations"]["R2"] is None and r["registrations"]["R2b"] is None
    assert "ENSAYO" in r["md"]


@pytest.mark.parametrize("dz", [0.5, -0.5])
def test_desplazamiento_vertical_conocido_sale_con_su_signo(entorno, dz: float) -> None:
    r1 = _cadena(entorno, desplazamiento_z=dz)["registrations"]["R1"]
    for f in r1["points"]:
        assert f["vertical_mm"] == pytest.approx(dz)
        assert f["tre_mm"] == pytest.approx(abs(dz))
        assert np.allclose(f["vector_lps_mm"], [0.0, 0.0, dz])
    assert r1["vertical_mm"]["mean"] == pytest.approx(dz)


def test_agregados_por_tipo(entorno) -> None:
    r1 = _cadena(entorno, desplazamiento_z=0.5)["registrations"]["R1"]
    tipos = r1["per_type"]
    assert tipos["molar"]["labels"] == ["16-mv", "26-mv"]
    assert tipos["premolar"]["labels"] == ["14-v", "24-v"]
    assert tipos["canino"]["labels"] == ["13-c"]          # 23-c, fuera de corte
    assert tipos["incisivo"]["labels"] == ["11-i"]        # 21-i, dudoso
    assert "otro" not in tipos
    assert tipos["molar"]["tre_mm"]["median"] == pytest.approx(0.5)
    assert tipos["molar"]["vertical_mm"]["mean"] == pytest.approx(0.5)
    assert tipos["canino"]["disagreement_cbct_mm"]["max"] == pytest.approx(0.2)


def test_una_sola_entrega_es_no_conforme(entorno) -> None:
    r = _cadena(entorno, una=True, dudosos="")
    r1 = r["registrations"]["R1"]
    assert not r1["conformant"] and "no conforme" in r1["not_conformant"]
    assert "A1" not in r1 and "U_mm" not in r1["points"][0]
    assert r1["n"] == 8 and r1["per_observer"] == []
    u = r["readings"]["R1_declared_uncertainty"]
    assert u["done"] and "not_conformant" in u
    assert "No conforme" in r["md"]


def _prediccion(ruta: Path, intervalo: list[float] | None, **registro) -> Path:
    """Un `prediccion.json` con la forma que escribe `scripts/sesgo_vertical.py`, y su
    `run-record.json` al lado (por omisión, el de una ejecución buena)."""
    bloque = None if intervalo is None else {
        "point_mm": float(np.mean(intervalo)), "interval_mm": intervalo,
        "width_mm": intervalo[1] - intervalo[0]}
    ruta.write_text(json.dumps({"stage": "prediccion", "schema": pt.ESQUEMA_PREDICCION,
                                "prediction": bloque, "reason": None}))
    rr = {"status": "ok", "code": {"git_dirty": False},
          "annotations_guard": {"empty": True, "checks": [{"empty": True}, {"empty": True}]},
          **registro}
    (ruta.parent / "run-record.json").write_text(json.dumps(rr))
    return ruta


def test_lecturas_de_r1(entorno, tmp_path: Path) -> None:
    prediccion = _prediccion(tmp_path / "prediccion.json", [0.2, 0.9])
    r = _cadena(entorno, desplazamiento_z=0.5, prediccion=prediccion)
    u = r["readings"]["R1_declared_uncertainty"]
    assert u["tre_median_mm"] == pytest.approx(0.5) and u["covered"]
    assert u["reading"] == "compatible con la incertidumbre declarada"
    p = r["readings"]["R1_vertical_prediction"]
    assert p["done"] and p["inside"] and p["conformant"]
    assert p["mean_vertical_mm"] == pytest.approx(0.5)
    assert p["vertical_disagreement_mm"] == pytest.approx(0.0, abs=1e-9)
    assert p["reading"] == "compatible con el sesgo vertical del fantasma"
    assert "«compatible con el sesgo vertical del fantasma»" in r["md"]


def test_lectura_de_la_prediccion_sin_ella(entorno) -> None:
    # Sin predicción en la copia principal: la lectura no se hace, y se dice.
    p = _cadena(entorno, desplazamiento_z=-0.5)["readings"]["R1_vertical_prediction"]
    assert not p["done"] and p["reading"].startswith("no se hace")


def test_lectura_de_la_prediccion_con_una_entrega(entorno, tmp_path: Path) -> None:
    prediccion = _prediccion(tmp_path / "prediccion.json", [0.2, 0.4])
    p = _cadena(entorno, desplazamiento_z=0.5, una=True, dudosos="",
                prediccion=prediccion)["readings"]["R1_vertical_prediction"]
    assert p["done"] and not p["inside"] and not p["conformant"]
    assert "no conforme" in p["reading"]


@pytest.mark.parametrize("registro, motivo", [
    ({"status": "aborted"}, "`aborted`"),
    ({"code": {"git_dirty": True}}, "árbol limpio"),
    ({"annotations_guard": {"empty": True, "checks": [{"empty": True}]}}, "entregas vacía"),
    ({"annotations_guard": {"empty": False,
                            "checks": [{"empty": True}, {"empty": False}]}}, "entregas vacía"),
])
def test_una_prediccion_que_no_consta_antes_de_las_entregas_no_se_lee(
        entorno, tmp_path: Path, registro, motivo) -> None:
    prediccion = _prediccion(tmp_path / "prediccion.json", [0.2, 0.9], **registro)
    p = _cadena(entorno, desplazamiento_z=0.5, prediccion=prediccion)
    lec = p["readings"]["R1_vertical_prediction"]
    assert not lec["done"] and lec["reading"].startswith("no se hace")
    assert any(motivo in x for x in lec["problems"])


def test_sin_run_record_la_prediccion_no_se_lee(tmp_path: Path) -> None:
    ruta = _prediccion(tmp_path / "prediccion.json", [0.2, 0.9])
    (tmp_path / "run-record.json").unlink()
    assert pt.lee_prediccion(ruta)["problems"] == ["la predicción no tiene su run-record.json"]


def test_en_real_la_prediccion_se_anota_antes_que_las_entregas(tmp_path: Path,
                                                               monkeypatch) -> None:
    """§11: su SHA-256 en el pre-registro, en un commit anterior al de cualquier entrega."""
    ruta = _prediccion(tmp_path / "prediccion.json", [0.2, 0.9])
    sha = pt._sha(ruta)
    entrega = pt.Entrega(papel="observadora 1", cbct={}, escaner_lps={},
                         sha256={"cbct": "c" * 64, "escaner": "e" * 64})
    commits = {sha: "P", "c" * 64: "E", "e" * 64: "E"}
    monkeypatch.setattr(pt, "_primer_commit", lambda texto: commits.get(texto))
    monkeypatch.setattr(pt, "_antecesor_estricto", lambda a, b: (a, b) == ("P", "E"))
    monkeypatch.setattr(pt, "_texto_protocolo", lambda: "nada")
    assert "no está anotado" in pt.lee_prediccion(ruta, [entrega], False)["problems"][0]
    monkeypatch.setattr(pt, "_texto_protocolo", lambda: f"prediccion.json {sha}")
    assert pt.lee_prediccion(ruta, [entrega], False)["problems"] == []
    # Anotada en el mismo commit que una entrega, o después: no consta antes.
    commits[sha] = "E"
    problemas = pt.lee_prediccion(ruta, [entrega], False)["problems"]
    assert len(problemas) == 2 and all("commit anterior" in x for x in problemas)
    # En ensayo no se mira el documento.
    assert pt.lee_prediccion(ruta, [entrega], True)["problems"] == []


def test_la_prediccion_por_omision_es_la_unica(tmp_path: Path) -> None:
    assert pt.busca_prediccion(tmp_path, None) is None
    for c in ("a" * 12, "b" * 12):
        (tmp_path / pt.PREDICCIONES / c).mkdir(parents=True)
        _prediccion(tmp_path / pt.PREDICCIONES / c / "prediccion.json", [0.1, 0.2])
        if c.startswith("a"):
            assert pt.busca_prediccion(tmp_path, None).parent.name == c
    with pytest.raises(SystemExit, match="2 predicciones"):
        pt.busca_prediccion(tmp_path, None)
    otra = tmp_path / "x.json"
    otra.write_text(json.dumps({"stage": "V0"}))
    with pytest.raises(SystemExit, match="no es un"):
        pt.lee_prediccion(otra)


# --------------------------------------------------------------------------- #
# Lo que se niega
# --------------------------------------------------------------------------- #
def test_un_tre_json_de_otras_entregas_se_rechaza(entorno) -> None:
    r = _cadena(entorno)
    assert r["registrations"]["R1"]["n"] == 6
    conjunto = json.loads((entorno.tmp / "ensayo" / "R1" / "tre.json").read_text())
    conjunto["existing_registration"]["per_point_mm"]["16-mv"] = 0.3
    obs1, obs2, m = _entregas(entorno.tmp)
    obs = [pt.Observadora(cbct=pt.lee_puntos(o / "cbct.mrk.json"),
                          escaner=pt.a_coordenadas_stl(pt.lee_puntos(o / "escaner.mrk.json"),
                                                       s))
           for o, s in ((obs1, "LPS"), (obs2, "RAS"))]
    with pytest.raises(SystemExit, match="no sale de estas entregas"):
        pt.puntua_registro("R1", m.ravel(), obs, ALTURAS, {"21-i"}, conjunto, [None, None])


def test_puntuar_sin_previo_se_niega(entorno) -> None:
    obs1, obs2, _ = _entregas(entorno.tmp)
    with pytest.raises(SystemExit, match="previo"):
        pt.main(["x", "puntua", "--obs1", str(obs1), "--obs2", str(obs2), "--puntuacion",
                 str(entorno.tmp / "p"), "--ensayo", "--dudosos", "", "--cbct-serie", "s"])


def test_el_ensayo_se_niega_con_entregas_o_bajo_puntos_anatomicos(entorno) -> None:
    obs1, _, _ = _entregas(entorno.tmp, una=True)
    dentro = entorno.checkout / pt.PUNTOS / "puntuacion-x"
    with pytest.raises(SystemExit, match="Un ensayo no lee"):
        pt.main(["x", "previo", "--obs1", str(obs1), "--stl-obs1", "lps",
                 "--puntuacion", str(dentro), "--ensayo"])
    (entorno.checkout / pt.rn.ANOTACIONES / "x" / "cbct.mrk.json").write_text("{}")
    with pytest.raises(SystemExit, match="ya tiene algún fichero"):
        pt.main(["x", "previo", "--obs1", str(obs1), "--stl-obs1", "lps",
                 "--puntuacion", str(entorno.tmp / "p"), "--ensayo"])


def test_la_puntuacion_real_exige_arbol_limpio_y_entregas_anotadas(entorno) -> None:
    obs1, _, _ = _entregas(entorno.tmp, una=True)
    argv = ["x", "previo", "--obs1", str(obs1), "--stl-obs1", "lps",
            "--puntuacion", str(entorno.tmp / "p")]
    with pytest.raises(SystemExit, match="sucio"):
        pt.main(argv)
    entorno.monkeypatch.setattr(pt, "_revision", lambda: {"git_head": HEAD, "git_dirty": False})
    entorno.monkeypatch.setattr(pt, "comprueba_protocolo", lambda: {"path": pt.PROTOCOLO})
    with pytest.raises(SystemExit, match="carpeta de"):
        pt.main(argv)
    # Entrega en su carpeta y puntuación en su sitio, pero sin el SHA-256 anotado (§3).
    entrega = entorno.checkout / pt.rn.ANOTACIONES / "x"
    for f in ("cbct.mrk.json", "escaner.mrk.json"):
        (entrega / f).write_bytes((obs1 / f).read_bytes())
    real = ["x", "previo", "--obs1", str(entrega), "--stl-obs1", "lps", "--puntuacion"]
    with pytest.raises(SystemExit, match="no está anotado"):
        pt.main([*real, str(entorno.checkout / pt.PUNTOS / "puntuacion-x")])
    # Y la puntuación nunca dentro de la carpeta de entregas.
    with pytest.raises(SystemExit, match="fuera de la carpeta de entregas"):
        pt.main([*real, str(entrega / "p")])


def test_la_lista_de_dudosos_se_lee_del_preregistro() -> None:
    texto = ("Se cita «Dudosos fijados antes de puntuar:» en medio de una frase.\n"
             "**Dudosos fijados antes de puntuar:** 21-i, 13-c.\n")
    assert pt.dudosos_anotados(texto) == [{"21-i", "13-c"}]
    assert pt.dudosos_anotados("- Dudosos fijados antes de puntuar: ninguno.") == [set()]
    assert pt.dudosos_anotados("nada aquí") == []


def test_la_puntuacion_real_exige_los_dudosos_anotados(tmp_path: Path, monkeypatch) -> None:
    """§6: la lista de `--dudosos` es la única anotada, y no cambia entre puntuaciones."""
    base = tmp_path / "puntuacion-x"
    monkeypatch.setattr(pt, "_texto_protocolo", lambda: "sin línea")
    with pytest.raises(SystemExit, match="0 líneas"):
        pt.comprueba_dudosos(set(), base)
    doble = f"{pt.LINEA_DUDOSOS} ninguno.\n{pt.LINEA_DUDOSOS} 21-i.\n"
    monkeypatch.setattr(pt, "_texto_protocolo", lambda: doble)
    with pytest.raises(SystemExit, match="2 líneas"):
        pt.comprueba_dudosos(set(), base)
    monkeypatch.setattr(pt, "_texto_protocolo", lambda: f"{pt.LINEA_DUDOSOS} 21-i.\n")
    with pytest.raises(SystemExit, match="no es la lista anotada"):
        pt.comprueba_dudosos(set(), base)
    pt.comprueba_dudosos({"21-i"}, base)
    previa = base / "lectura-aaaaaaaaaaaa"
    previa.mkdir(parents=True)
    (previa / "run-record.json").write_text(json.dumps(
        {"argv": ["scripts/puntua_tre_caso_a.py", "puntua", "--dudosos", "", "--cbct-serie",
                  "<serie CBCT>"]}))
    with pytest.raises(SystemExit, match="otra lista de dudosos"):
        pt.comprueba_dudosos({"21-i"}, base)


def test_un_punto_sin_colocar_no_entra_en_la_prueba_del_convenio(entorno) -> None:
    """Su posición por omisión, (0, 0, 0), dejaría el convenio sin resolver; no es una marca."""
    r = _cadena(entorno, una=True, dudosos="", sin_colocar="24-v")
    conv = r["previo"]["convention"][0]
    assert r["previo"]["resolved"] and conv["used"] == "LPS"
    assert conv["not_placed_excluded"] == ["24-v"] and "24-v" not in conv["distance_mm_declared"]
    r1 = r["registrations"]["R1"]
    assert r1["n"] == 7 and any("sin colocar" in m for m in r1["excluded"]["24-v"])


def test_un_dudoso_que_nadie_marco_se_rechaza(entorno) -> None:
    with pytest.raises(SystemExit, match="nadie marcó"):
        _cadena(entorno, dudosos="21-l")


def test_el_argv_guardado_no_lleva_rutas(entorno) -> None:
    r = _cadena(entorno)
    argv = " ".join(r["record"]["argv"])
    assert str(entorno.tmp) not in argv and "<observadora 2>" in argv


# --------------------------------------------------------------------------- #
# Piezas sueltas
# --------------------------------------------------------------------------- #
def test_a1_por_punto() -> None:
    eps = pt.EPSILON_MM
    assert pt.a1_punto(eps - 0.5, 0.4) == "cumple"
    assert pt.a1_punto(eps - 0.5, 0.5) == "cumple"                  # ≤
    assert pt.a1_punto(eps + 0.5, 0.4) == "falla"
    assert pt.a1_punto(eps + 0.5, 0.5) == "indeterminado"           # no es > ε
    assert pt.a1_punto(eps - 0.1, 0.3) == "indeterminado"


def _filas(veredictos: list[str], etiquetas: list[str] | None = None) -> list[dict]:
    etiquetas = etiquetas or ETIQUETAS[:len(veredictos)]
    return [{"label": k, "A1": v} for k, v in zip(etiquetas, veredictos, strict=True)]


def test_a1_por_registro() -> None:
    assert pt.a1_registro(_filas(["cumple"] * 6, ETIQUETAS[:3] + ETIQUETAS[5:]))["verdict"] \
        == "cumple"
    # n < 6: indeterminado aunque cumplan todos.
    assert pt.a1_registro(_filas(["cumple"] * 5))["verdict"] == "indeterminado"
    # Un solo cuadrante: indeterminado.
    solo_q1 = ["16-mv", "14-v", "13-c", "11-i", "17-mv", "15-v"]
    assert pt.a1_registro(_filas(["cumple"] * 6, solo_q1))["verdict"] == "indeterminado"
    # Uno que falla basta, también con n < 6.
    assert pt.a1_registro(_filas(["cumple", "falla"]))["verdict"] == "falla"
    assert pt.a1_registro(_filas(["cumple"] * 7 + ["indeterminado"]))["verdict"] \
        == "indeterminado"


def test_lecturas_del_veto_y_del_sesgo() -> None:
    r = {"conformant": True, "n": 6, "A1": {"verdict": "falla"},
         "vertical_mm": {"mean": 2.0}, "height_floor_mm_mean": 0.6,
         "disagreement_cbct_vertical_mm_mean": 0.4}
    assert pt.lectura_veto(r)["reading"] == pt.LECTURA_VETO["falla"]
    s = pt.lectura_sesgo(r)
    assert s["exceeds"] and s["threshold_mm"] == pytest.approx(1.0)
    assert s["reading"] == pt.LECTURA_SESGO
    assert pt.LECTURA_SESGO == "es coherente con el sesgo de §11. No prueba su causa."
    assert "registro-anatomico.md" in s["reference_note"]
    r["vertical_mm"]["mean"] = 1.0                                  # igual no supera
    assert not pt.lectura_sesgo(r)["exceeds"]
    r["vertical_mm"]["mean"] = -3.0                                 # hacia la corona
    assert not pt.lectura_sesgo(r)["exceeds"]
    assert pt.lectura_veto({"conformant": False}) is None
    assert pt.lectura_sesgo({"conformant": False, "n": 3}) is None


def test_lectura_de_la_u_declarada() -> None:
    r1 = {"n": 6, "conformant": True, "tre_mm": {"median": 1.7}}
    u = pt.lectura_u_r1(r1, {"U_mm": 1.62})
    assert not u["covered"] and u["reading"] == pt.LECTURA_U_R1[False]
    assert not pt.lectura_u_r1(r1, None)["done"]


def test_distancia_a_superficie() -> None:
    tri = np.array([[[0.0, 0, 0], [4, 0, 0], [0, 4, 0]]])
    puntos = np.array([[1.0, 1.0, 0.3],       # sobre el interior
                       [-1.0, -1.0, 0.0],     # frente al vértice (0, 0, 0)
                       [2.0, -0.5, 0.0],      # frente a la arista inferior
                       [3.0, 3.0, 0.0]])      # frente a la hipotenusa
    d = pt.distancia_a_superficie(puntos, tri)
    assert np.allclose(d, [0.3, np.sqrt(2), 0.5, np.sqrt(2)])


def test_prueba_del_convenio_del_stl() -> None:
    fichero = {"16-mv": np.array([20.0, -30.0, 10.0]), "26-mv": np.array([-20.0, -30.0, 10.0])}
    tri = _triangulos(list(fichero.values()))
    # Cargado como LPS: las coordenadas LPS son las del fichero.
    p = pt.prueba_convenio(fichero, tri, "lps")
    assert p["used"] == "LPS" and not p["corrected"]
    # Declaró RAS pero cargó como LPS: falla con el declarado y pasa con el contrario.
    p = pt.prueba_convenio(fichero, tri, "ras")
    assert p["used"] == "LPS" and p["corrected"]
    # Ni con uno ni con otro: sin resolver.
    lejos = {k: v + [0, 0, 3.0] for k, v in fichero.items()}
    assert not pt.prueba_convenio(lejos, tri, "lps")["resolved"]


def test_convenios_distintos_se_igualan_sin_tocar_el_original(tmp_path: Path) -> None:
    origen = _mrk(tmp_path / "e.mrk.json", {"11-i": np.array([1.0, 2.0, 3.0])}, "RAS")
    antes = origen.read_bytes()
    pt.convierte_escaner(origen, tmp_path / "c.mrk.json")
    assert origen.read_bytes() == antes
    convertido = pt.lee_puntos(tmp_path / "c.mrk.json")["11-i"]
    assert np.allclose(pt.a_coordenadas_stl({"k": convertido}, "LPS")["k"],
                       pt.a_coordenadas_stl(pt.lee_puntos(origen), "RAS")["11-i"])


def test_puntos_sin_colocar_y_descripciones(tmp_path: Path) -> None:
    ruta = _mrk(tmp_path / "c.mrk.json", {"11-i": np.zeros(3), "21-i": np.ones(3)}, "LPS",
                {"21-i": "no estoy segura"})
    datos = json.loads(ruta.read_text())
    datos["markups"][0]["controlPoints"][0]["positionStatus"] = "undefined"
    ruta.write_text(json.dumps(datos))
    sin, desc = pt._extras(ruta)
    assert sin == ["11-i"] and desc == {"21-i": "no estoy segura"}


def test_tipos_por_fdi() -> None:
    assert [pt.tipo(k) for k in ETIQUETAS] == ["molar", "premolar", "canino", "incisivo",
                                               "incisivo", "canino", "premolar", "molar"]
    assert pt.tipo("17-mv") == "otro" and pt.tipo("espina") == "otro"
