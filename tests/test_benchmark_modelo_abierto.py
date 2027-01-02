"""`benchmark_modelo_abierto.py`: qué cuenta como un diente bien y qué se lee de un informe.

Las frases son inventadas: los informes de Bite2Text no se copian aquí.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

RUTA = Path(__file__).resolve().parent.parent / "scripts/benchmark_modelo_abierto.py"
_spec = importlib.util.spec_from_file_location("benchmark_modelo_abierto", RUTA)
assert _spec and _spec.loader
ba = importlib.util.module_from_spec(_spec)
sys.modules["benchmark_modelo_abierto"] = ba
_spec.loader.exec_module(ba)

CODIGOS = [17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27]
LADO = 12.0      # mm de cada diente, cuadrado: 144 mm², más de medio de cualquiera


def _fila_de_dientes(faltan: tuple[int, ...] = ()) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(pos, tri, experto)`: una tira plana con un cuadrado por diente y encía a los lados."""
    x = np.arange(0, LADO * len(CODIGOS) + 0.01, 1.0)
    y = np.arange(-LADO, 2 * LADO + 0.01, 1.0)
    X, Y = np.meshgrid(x, y, indexing="ij")
    pos = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)]
    a = (np.arange(len(x) - 1)[:, None] * len(y) + np.arange(len(y) - 1)).ravel()
    tri = np.r_[np.c_[a, a + len(y), a + 1], np.c_[a + 1, a + len(y), a + len(y) + 1]]
    cual = np.minimum((pos[:, 0] // LADO).astype(int), len(CODIGOS) - 1)
    experto = np.where((pos[:, 1] >= 0) & (pos[:, 1] <= LADO), np.array(CODIGOS)[cual], 0)
    experto[np.isin(experto, faltan)] = 0
    return pos, tri, experto


def test_con_los_numeros_del_experto_todo_esta_bien() -> None:
    pos, tri, y = _fila_de_dientes()
    m = ba.mide_arcada(pos, tri, y, y, "upper")
    assert m["right"] == m["teeth"] == sorted(CODIGOS)
    assert not (m["lost"] or m["invented"] or m["damaged"] or m["split_crowns"])
    assert [(q["kind"], q["right"]) for q in m["quadrants"]] == [("complete", True)] * 2


def test_numeros_corridos_detras_de_un_hueco() -> None:
    """Falta la 16 y el modelo llama 16 a la 17: un diente mal, uno inventado, ninguno perdido."""
    pos, tri, y = _fila_de_dientes(faltan=(16,))
    m = ba.mide_arcada(pos, tri, np.where(y == 17, 16, y), y, "upper")
    assert set(m["teeth"]) - set(m["right"]) == {17}
    assert m["invented"] == [16] and m["lost"] == []
    uno, otro = m["quadrants"]
    assert (uno["kind"], uno["right"], uno["invented"]) == ("gap", False, [16])
    assert (otro["kind"], otro["right"], otro["invented"]) == ("complete", True, [])


def test_un_diente_que_queda_en_encia_esta_perdido_y_media_corona_robada_la_parte() -> None:
    pos, tri, y = _fila_de_dientes()
    pred = np.where(y == 21, 0, y)
    pred[(y == 14) & (pos[:, 1] > 0.7 * LADO)] = 13
    m = ba.mide_arcada(pos, tri, pred, y, "upper")
    assert m["lost"] == [21] and m["split_crowns"] == [14] and 14 in m["right"]
    assert m["damaged"] == [21] and m["invented"] == []      # dañada es que pasa a ser encía


def test_el_resumen_cuenta_dientes_cuadrantes_y_avisos() -> None:
    pos, tri, y = _fila_de_dientes(faltan=(16,))
    fila = {v: ba.mide_arcada(pos, tri, p, y, "upper")
            for v, p in (("libre", np.where(y == 17, 16, y)), ("lista", y))}
    for q in fila["libre"]["quadrants"]:
        q["alert"] = q["quadrant"] == 1
    libre, lista = (ba.resume([fila, fila], v) for v in ba.VARIANTES)
    assert (libre["right"], libre["teeth"], libre["invented"]) == (24, 26, 2)
    assert (lista["right"], lista["invented"]) == (26, 0)
    assert libre["gap"] == {"quadrants": 2, "right": 0, "whole": 0}
    assert lista["gap"]["whole"] == lista["complete"]["whole"] == 2
    assert libre["alerts"] == {"when_wrong": 2, "wrong": 2, "when_right": 0, "right": 2}
    assert libre["missing"] == {"arches": 2, "teeth": 26, "right": 24}
    entera = {v: ba.mide_arcada(*_fila_de_dientes(), _fila_de_dientes()[2], "upper")
              for v in ba.VARIANTES}
    entera["libre"]["quadrants"] = [{**q, "alert": False} for q in entera["libre"]["quadrants"]]
    juntas = ba.resume([fila, entera], "libre")
    assert juntas["teeth"] == 27 and juntas["missing"] == {"arches": 1, "teeth": 13, "right": 12}
    tabla = ba.tabla({"uno": libre, "otro": libre})
    assert "| Dientes con su número | 24 de 26 (92.3%) | 24 de 26 (92.3%) |" in tabla


@pytest.mark.parametrize(("informe", "faltan"), [
    ("In arcata risultano assenti gli elementi 15 e 25.", {15, 25}),
    ("Non è presente in arcata superiore l'elemento 36.", {36}),
    ("Non sono presenti in arcata 14-24 e il 34.", {14, 24, 34}),
    ("La classe molare non è definibile per la mancanza dell'elemento 46, il canino è in prima.",
     {46}),
    ("Gli elementi 12 e 22 sono assenti.", {12, 22}),
    ("Si nota l'assenza in arcata inferiore degli elementi 35-45 e il 31 è ruotato.", {35, 45}),
    ("Prima classe molare, cross bite sul 12 e sul 22.", set()),
    ("Affollamento assente in arcata superiore, lieve sul 33.", set()),
])
def test_el_informe_dice_que_dientes_faltan(informe: str, faltan: set[int]) -> None:
    assert ba.dientes_que_faltan(informe) == faltan


@pytest.mark.parametrize("informe", [
    "Non è presente il 15, ancora in arcata il deciduo.",         # hay uno de leche en su sitio
    "Assente il 36, sostituito da un ponte.",                     # repuesto
    "Assente il 45 con il 85 in arcata.",                         # el de leche, por su número
    "Sono assenti gli elementi 35-37.",                           # ¿dos o el tramo entero?
    "Si nota l'assenza di un premolare nel primo quadrante.",     # no dice cuál
    "Il 13 non è ancora erotto.",
])
def test_con_dudas_el_informe_no_cuenta(informe: str) -> None:
    assert ba.dientes_que_faltan(informe) is None


def test_dos_informes_que_no_coinciden_dejan_el_cuadrante_sin_saber() -> None:
    uno, otro = "Sono assenti gli elementi 15 e 36.", "Sono assenti gli elementi 15 e 37."
    assert ba.faltan_por_cuadrante([uno, otro]) == {1: {5}, 2: set(), 3: None, 4: set()}
    assert ba.faltan_por_cuadrante([uno, "Prima classe molare."])[3] == {6}
    assert ba.faltan_por_cuadrante([uno, "Manca il 15, con il 55 in arcata."]) is None
    assert ba.faltan_por_cuadrante([]) is None


@pytest.mark.parametrize(("piezas", "faltan", "posible"), [
    ({1, 2, 3, 4, 5, 6, 7}, set(), True),
    ({1, 2, 3, 4, 5, 6}, set(), True),          # al último no siempre llega el escáner
    ({1, 2, 3, 4, 5}, set(), False),
    ({1, 2, 3, 5, 6, 7}, set(), False),         # nadie dice que falte la 4
    ({1, 2, 3, 4, 5, 7}, {6}, True),
    ({1, 2, 3, 4, 5, 6}, {6}, False),           # la 7, con el número de la que falta
    ({1, 2, 3, 4, 5}, {6}, False),              # la de detrás del hueco, sin número
    ({1, 2, 3, 4, 5, 6}, {7}, True),
    ({1, 2, 3, 4, 5}, {6, 7}, True),            # acaba en el 5, y detrás no hay nada
    ({1, 2, 3, 5, 6}, {4}, True),
    (set(), set(), False),
])
def test_los_numeros_de_un_cuadrante_pueden_ser_o_no(piezas: set[int], faltan: set[int],
                                                     posible: bool) -> None:
    assert ba.secuencia_posible(piezas, faltan) is posible


def test_solo_hay_hueco_si_queda_un_diente_detras() -> None:
    assert ba.hay_hueco({6}) and ba.hay_hueco({4, 7}) and ba.hay_hueco({1, 2})
    assert not ba.hay_hueco({7}) and not ba.hay_hueco({6, 7}) and not ba.hay_hueco(set())


@pytest.mark.parametrize(("piezas", "foto", "iguales"), [
    ({1, 2, 3, 4, 5, 6, 7}, {1, 2, 3, 4, 5, 6, 7}, True),
    ({1, 2, 3, 4, 5, 6, 7}, {1, 2, 3, 4, 5, 6}, True),      # la foto no llega al último
    ({1, 2, 3, 4, 5, 6}, {1, 2, 3, 5, 6, 7}, False),        # falta la 4 y están todas corridas
    ({1, 2, 3, 4, 5, 6, 7}, {1, 2, 3, 5, 6, 7}, False),     # una de más
    ({1, 2, 4, 5}, {1, 2, 4, 5, 6}, True),
    (set(), {1, 2, 3}, False),
])
def test_los_numeros_del_escaneo_son_los_de_la_foto(piezas: set[int], foto: set[int],
                                                    iguales: bool) -> None:
    assert ba.mismos_numeros(piezas, foto) is iguales


def test_los_dientes_de_las_fotos_van_al_paciente_y_al_cuadrante_suyos(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "marcas").mkdir()
    (tmp_path / "patient_id_mapping.csv").write_text(
        "iop_compass_v4,iop_compass_v5,bite2text_v03\nPatient_9,Patient_3,F1\n"
        "Patient_6,,\nPatient_5,Patient_5,F2\n")
    (tmp_path / "marcas/IOP_Upper_3.json").write_text(json.dumps(
        {"teeth": [{"FDI_NUM": str(c)} for c in (11, 12, 14, 18, 21)]}))
    (tmp_path / "marcas/IOP_Upper_5.json").write_text('{"teeth": [{"FDI_NUM": "11"}]}')
    monkeypatch.setattr(ba, "IOP", tmp_path)
    monkeypatch.setattr(ba.bmo, "casos_de", lambda parte: ["F2"])
    # Sin foto de la arcada de abajo no se sabe nada de ella, y los guardados no se miran.
    assert ba.numeros_de_las_fotos(["F1", "F2", "F3"]) == {
        "F1": {1: {1, 2, 4}, 2: {1}}, "F2": {}, "F3": {}}
    monkeypatch.setattr(ba, "IOP", tmp_path / "no-esta")
    assert ba.numeros_de_las_fotos(["F1"]) == {"F1": {}}


def test_en_la_clinica_se_cuenta_si_avisa_donde_los_numeros_no_son_los_de_la_foto(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ba.bmo, "casos_de", lambda parte: [])
    monkeypatch.setattr(ba.bmo, "resume", lambda filas, medida: {})
    filas = [{"case": "F1", "quadrants": [
        {"missing": None, "photo": foto, "as_in_photo": iguales, "alert": avisa}
        for foto, iguales, avisa in (
            ([1, 2, 3, 4, 5, 6, 7], True, False), ([1, 2, 3, 4, 5, 6], True, True),
            ([1, 2, 3, 5, 6, 7], False, True), ([1, 2, 3, 5, 6], False, False),
            ([1, 2, 3, 4], True, False), (None, None, True))]}]
    r = ba.resume_clinica(filas)
    assert r["photos"] == {"complete": {"quadrants": 2, "right": 2},
                           "gap": {"quadrants": 2, "right": 0},
                           "short": {"quadrants": 1, "right": 1}}
    assert r["alerts"] == {"wrong": {"quadrants": 2, "alerted": 1},
                           "right": {"quadrants": 3, "alerted": 1}}


def _resumen(bien: int, *, completos: int = 98, huecos: int = 7, inventados: int = 20,
             danadas: int = 3, borde: float = 0.10, hundidas: int = 0, donde_falta: int = 195
             ) -> dict:
    """El de una parte con 40 arcadas y 500 dientes, 200 de ellos donde falta alguno."""
    return {"right": bien, "teeth": 500, "invented": inventados, "damaged": danadas,
            "contact_p50_mm": borde, "arches": 40, "arches_under_half": hundidas,
            "missing": {"arches": 17, "teeth": 200, "right": donde_falta},
            "complete": {"right": completos, "quadrants": 100},
            "gap": {"right": huecos, "quadrants": 14}}


def _clinica(nada: int = 860, huecos: int = 60, resalte: bool = True) -> dict:
    return {"nothing_missing": {"possible": nada, "quadrants": 900},
            "gap": {"possible": huecos, "quadrants": 110},
            "overjet": {"lower_limit": -0.05, "pass": resalte}}


def _claves(criterios: list) -> set[str]:
    return {c.clave for c in criterios if not c.cumple}


def test_un_modelo_igual_que_c3_cumple_todo() -> None:
    a = {"libre": _resumen(480), "lista": _resumen(495)}
    assert not _claves(ba.para_publicar(a, _clinica()))
    assert not _claves(ba.para_sustituir(a, a, _clinica(), _clinica()))


@pytest.mark.parametrize(("libre", "lista", "clinica", "falla"), [
    ({"bien": 449}, {}, {}, "P1"),
    ({}, {"bien": 474}, {}, "P2"),
    ({"hundidas": 2}, {}, {}, "P3"),
    ({"danadas": 11}, {}, {}, "P4"),
    ({"borde": 0.26}, {}, {}, "P5"),
    ({}, {}, {"nada": 764}, "P6"),
])
def test_cada_criterio_de_publicar_puede_fallar_solo(libre: dict, lista: dict, clinica: dict,
                                                    falla: str) -> None:
    a = {"libre": _resumen(**{"bien": 480, **libre}), "lista": _resumen(**{"bien": 495, **lista})}
    assert _claves(ba.para_publicar(a, _clinica(**clinica))) == {falla}


def test_acertar_poco_donde_faltan_dientes_no_impide_publicarlo_y_si_sustituir_a_c3() -> None:
    a = {"libre": _resumen(480), "lista": _resumen(495, donde_falta=189)}
    assert not _claves(ba.para_publicar(a, _clinica()))
    assert _claves(ba.para_sustituir(a, a, _clinica(), _clinica())) == {"P7"}


@pytest.mark.parametrize(("libre", "lista", "clinica", "falla"), [
    ({"bien": 474}, {}, {}, "S1"),               # cinco dientes de margen de 500, y pierde seis
    ({}, {"bien": 489}, {}, "S2"),
    ({"completos": 96}, {}, {}, "S3"),
    ({"huecos": 6}, {}, {}, "S4"),
    ({"inventados": 21}, {}, {}, "S5"),
    ({"danadas": 9}, {}, {}, "S6"),
    ({"borde": 0.16}, {}, {}, "S7"),
    ({}, {}, {"nada": 850}, "S8"),
    ({}, {}, {"huecos": 59}, "S9"),
    ({}, {}, {"resalte": False}, "S10"),
])
def test_cada_criterio_de_sustituir_puede_fallar_solo(libre: dict, lista: dict, clinica: dict,
                                                     falla: str) -> None:
    c3 = {"libre": _resumen(480), "lista": _resumen(495)}
    a = {"libre": _resumen(**{"bien": 480, **libre}), "lista": _resumen(**{"bien": 495, **lista})}
    assert _claves(ba.para_sustituir(a, c3, _clinica(**clinica), _clinica())) == {falla}


@pytest.mark.parametrize(("curvas", "conserva", "cumple"), [
    ({}, {}, True),
    ({"renumbered": {"16": 17}}, {}, False),
    ({"only_annotated": [11]}, {"11": 0.0}, False),
    ({}, {"17": 0.84}, False),
])
def test_el_escaneo_clinico_pide_todos_los_dientes_marcados(curvas: dict, conserva: dict,
                                                           cumple: bool) -> None:
    puntuado = {"curves": {"renumbered": {}, "only_annotated": [], **curvas},
                "labels": {"per_tooth": {str(f): {"retained": conserva.get(str(f), 0.99)}
                                         for f in (11, 16, 17)}}}
    c = ba.dientes_marcados(puntuado, [11, 16, 17])
    assert (c.clave, c.cumple) == ("S11", cumple)
    assert c.medido == ("3 de 3" if cumple else "2 de 3")


def test_la_lista_usa_lo_seguro_que_esta_el_modelo_y_los_avisos_tambien() -> None:
    pos, tri, y = _fila_de_dientes()
    codigos = (0, *ba.codigos_de_arcada("upper"))
    prob = np.full((len(y), len(codigos)), 0.01)
    prob[np.arange(len(y)), [codigos.index(c) for c in y]] = 0.9
    prob[y == 16] = 0.2
    presentes = set(CODIGOS)
    seguridad = ba.Seguridad(prob, codigos, ba.Limites(encia=0.12, numero=0.6, tamano=1.8))
    sin = ba.cadena(pos, tri, y, "upper", ba.VARA, presentes)
    con = ba.cadena(pos, tri, y, "upper", ba.VARA, presentes, seguridad)
    assert (sin[1], con[1]) == (set(), {1})
    np.testing.assert_array_equal(sin[0]["lista"], con[0]["lista"])


@pytest.mark.parametrize(("parte", "duda"), [("clinica", 0.2), ("clinica", 0.9), ("examen", 0.2)])
def test_lo_que_guarda_predice_es_lo_que_lee_medida(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    parte: str, duda: float) -> None:
    """De una arcada recién numerada, con lo que el modelo cree de ella, a su fila del resultado."""
    pos, tri, y = _fila_de_dientes()
    prob = np.full((len(y), len(ba.ea.CODIGOS)), 1e-4)
    prob[np.arange(len(y)), [ba.ea.CODIGOS.index(c) for c in y]] = 0.9
    prob[y == 16, ba.ea.CODIGOS.index(16)] = duda
    limites = ba.Limites(encia=0.12, numero=0.6, tamano=1.8)
    monkeypatch.setattr(ba, "SALIDA", tmp_path)
    monkeypatch.setattr(ba, "malla_de", lambda parte, caso: (pos, tri, y))
    monkeypatch.setattr(ba, "_faltan", lambda paciente: None)
    carpeta = ba.ruta_pred(ba.ABIERTO, parte)
    carpeta.mkdir(parents=True)
    (carpeta / "modelo.json").write_text(json.dumps({"limits": ba.asdict(limites)}))
    ba.guarda(carpeta / "F1_upper.npz", y, {}, np.log(prob), ba.ea.CODIGOS, limites)
    np.testing.assert_array_equal(ba.cruda_de(ba.ABIERTO, parte, "F1_upper"), y)
    if parte == "clinica":
        fila = ba._un_paciente((ba.ABIERTO, parte, "F1", ["upper"], ba.VARA, {}))
        avisos = {q["quadrant"]: q["alert"] for q in fila["quadrants"]}
    else:
        fila = ba._una((ba.ABIERTO, parte, "F1_upper", ba.VARA))
        avisos = {q["quadrant"]: q["alert"] for q in fila["libre"]["quadrants"]}
    assert avisos == {1: duda < 0.6, 2: False}


def test_el_escaneo_clinico_tiene_que_ir_con_los_pesos_fijados(tmp_path: Path) -> None:
    (tmp_path / "fdi_upper.json").write_text('{"checkpoint": {"sha256": "otros pesos"}}')
    with pytest.raises(SystemExit, match="pesos fijados"):
        ba.caso_clinico(tmp_path, tmp_path)


def test_el_reparto_no_deja_ninguna_arcada_ni_repite() -> None:
    casos = [str(i) for i in range(10)]
    partes = [ba.reparte(casos, f"{i}/3") for i in (1, 2, 3)]
    assert sorted(sum(partes, [])) == casos and partes[1] == ["1", "4", "7"]
    assert ba.reparte(casos, "1/1") == casos
    with pytest.raises(SystemExit, match="I/N"):
        ba.reparte(casos, "4/3")


def test_lo_cerrado_se_abre_una_vez_y_con_los_pesos_fijados(tmp_path: Path,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ba, "SALIDA", tmp_path)
    limpio = {"git_head": "a" * 40, "git_dirty": False}
    cc = type("cc", (), {"revision_de_codigo": staticmethod(lambda: limpio),
                         "entorno_de_software": staticmethod(dict)})
    monkeypatch.setitem(sys.modules, "caso_completo", cc)
    assert ba._registro_de_una_vez()["code"] == limpio
    for parte in ba.UNA_VEZ:
        for modelo in ba.PESOS:
            ruta = ba.ruta_pred(modelo, parte) / "modelo.json"
            ruta.parent.mkdir(parents=True)
            ruta.write_text('{"sha256": "otros pesos"}')
    with pytest.raises(SystemExit, match="pesos fijados"):
        ba.medida(ba.argparse.Namespace(trabajos=1))
    limpio["git_dirty"] = True
    with pytest.raises(SystemExit, match="sin confirmar"):
        ba._registro_de_una_vez()
    (tmp_path / "medida.json").write_text("{}")
    with pytest.raises(SystemExit, match="una sola vez"):
        ba._registro_de_una_vez()
