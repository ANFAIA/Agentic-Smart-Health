"""`benchmark_color_real.py`: el visor de gaussianas, la comparación con la foto y los criterios."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from gaussian_engine.camara_foto import Encaje

RAIZ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ / "scripts"), str(RAIZ / "packages/gaussian-engine/tests")]

import benchmark_color_real as b  # noqa: E402
import boca_de_prueba as bp  # noqa: E402

CAMARA = b.Camara(np.eye(3), np.array([100.0, 80.0]), 20.0, 1 / 300, np.zeros(3),
                  np.array([100.0, 80.0]))


def _disco(centros: np.ndarray, mm: float = 0.11) -> dict[str, np.ndarray]:
    """Discos que miran a la cámara."""
    n = len(centros)
    return {"means": centros.astype(np.float32), "quats": np.tile([0.0, 1, 0, 0], (n, 1)),
            "scales": np.log(np.tile([mm, mm, 0.3 * mm], (n, 1))),
            "opacities": np.full(n, np.log(0.97 / 0.03))}


def _plano(z: float, paso: float = 0.2, lado: float = 2.0) -> np.ndarray:
    x, y = np.meshgrid(np.arange(-lado, lado, paso), np.arange(-lado, lado, paso))
    return np.column_stack([x.ravel(), y.ravel(), np.full(x.size, z)])


def test_una_gaussiana_cae_donde_dice_la_camara() -> None:
    centro = np.array([[1.0, -0.5, 0.0]])
    salida = b.mira_gaussianas(_disco(centro), CAMARA, 0.5, (200, 160), [np.array([[1.0, 0, 0]])])
    assert salida is not None
    (im,), alfa, cual, origen = salida
    y, x = np.unravel_index(alfa.argmax(), alfa.shape)
    assert np.allclose(np.array([x, y]) + origen + 0.5, CAMARA.lleva(centro)[0][0] * 0.5, atol=0.6)
    assert alfa.max() <= 0.97 and im[y, x].tolist() == pytest.approx([1, 0, 0])
    # A una desviación típica queda e^-1/2 de lo que hay en el centro.
    assert (alfa > 0.97 * np.exp(-0.5)).sum() == pytest.approx(np.pi * 1.1**2, abs=2)
    de_espaldas = _disco(centro) | {"quats": np.array([[1.0, 0, 0, 0]])}
    assert b.mira_gaussianas(de_espaldas, CAMARA, 0.5, (200, 160), []) is None


def test_lo_de_delante_tapa_lo_de_detras() -> None:
    delante, detras = _plano(0.0), _plano(2.0)
    colores = np.repeat([[1.0, 0, 0], [0, 0, 1.0]], [len(delante), len(detras)], axis=0)
    for orden in (slice(None), slice(None, None, -1)):
        params = _disco(np.concatenate([delante, detras])[orden])
        salida = b.mira_gaussianas(params, CAMARA, 0.5, (200, 160), [colores[orden]])
        assert salida is not None
        (im,), alfa, cual, origen = salida
        x, y = (np.array([100, 80]) * 0.5 - origen).astype(int)
        trozo = (slice(y - 8, y + 8), slice(x - 8, x + 8))
        assert alfa[trozo].min() > 0.95 and im[trozo][..., 0].min() > 0.8


def test_la_misma_imagen_con_otra_luz_se_parece_y_sin_una_mancha_menos() -> None:
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:60, :80]
    dibujo = np.full((60, 80, 3), (0.80, 0.74, 0.62)) + rng.normal(0, 0.01, (60, 80, 3))
    dibujo[20:30, 30:45] = (0.45, 0.35, 0.28)
    sitio = np.stack([xx, yy], -1).reshape(-1, 2) / 80 * 2 - 1
    luz = np.exp(0.5 * sitio[:, :1] - 0.3 * sitio[:, 1:] ** 2)
    foto = b.fr._lineal(dibujo.reshape(-1, 3) * 255) * luz
    uno, pieza = np.ones(len(sitio)), np.zeros(len(sitio), int)
    igual = b._se_parece(dibujo.reshape(-1, 3), foto, sitio, uno, pieza)
    sin_mancha = np.broadcast_to([0.80, 0.74, 0.62], (4800, 3))
    liso = b._se_parece(sin_mancha, foto, sitio, uno, pieza)
    assert igual["delta_e"] < 0.3 and igual["detail"] > 0.95
    assert liso["detail"] < 0.5 and liso["delta_e"] > igual["delta_e"]


def test_por_dentro_se_queda_lejos_de_los_bordes() -> None:
    mapa = np.zeros((40, 60), int)
    mapa[10:30, 10:30], mapa[10:30, 30:50] = 11, 21
    dentro = b._por_dentro(mapa, 3) & (mapa > 0)
    assert dentro[20, 20] and not dentro[20, 29] and not dentro[20, 31] and not dentro[11, 20]


def test_el_mapa_dice_de_quien_es_cada_pixel() -> None:
    v: dict[str, Any] = {"contornos": {11: [np.array([[0.0, 0], [10, 0], [10, 10], [0, 10]])],
                                       21: [np.array([[20.0, 0], [30, 0], [30, 10], [20, 10]])]}}
    assert b._mapa(v, [[5, 5], [25, 5], [15, 5], [-3, 5], [500, 5]]).tolist() == [11, 21, 0, 0, 0]


def test_un_diente_en_media_luna_es_de_quien_dice_el_experto() -> None:
    """Su centro cae en el de al lado, pero lo que hay dentro del contorno es suyo."""
    media_luna = np.array([[0.0, 0], [60, 0], [60, 8], [8, 8], [8, 60], [0, 60]])
    otro = np.array([[8.0, 8], [60, 8], [60, 60], [8, 60]])
    v: dict[str, Any] = {"contornos": {21: [otro], 22: [media_luna]}}
    assert b._de_quien(v, media_luna) == 22 and b._de_quien(v, otro) == 21
    assert b._de_quien(v, media_luna + 300) == 0


def test_donde_cae_cada_diente_lo_dice_el_contorno_y_no_el_numero() -> None:
    malla = bp.arcada(True)
    boca, camara = b.prepara_boca(tuple(malla), None), bp.camara(bp.POR_ABAJO)
    dientes, mapa = bp.foto([malla], camara)
    m = b.fr.muestrea(*malla)

    def cae(mm: float) -> dict[str, Any]:
        """La red y la cámara, corridas las dos. El experto, no, y a la última muela la llama 18."""
        px = np.array([0, mm * camara.escala])
        c = replace(camara, sitio=camara.sitio + px)
        leidos = [replace(d, contorno=d.contorno + px) for d in dientes]
        v = {"contornos": {18 if d.fdi == 17 else d.fdi: [d.contorno] for d in dientes}}
        s, foto = bp.situada(leidos, c), bp.pinta_foto(mapa, leidos)
        mirada = b.fr._mira_foto(foto, s.arriba, s.firmes, boca.arriba, m)
        salida = b._donde_cae(boca, "arriba", m, mirada, c, foto, v)
        assert salida is not None
        return salida

    bien = cae(0.0)
    assert len(bien) == len(dientes)
    for p, x in bien.items():
        assert x["whose"] == (18 if p == 17 else p)
        assert x["share"] > 0.95 and x["contour_mm"] < 0.2
    # Un diente más allá, cada uno cae casi entero en el siguiente, y el contorno lo delata.
    mal = cae(9.0)
    assert [mal[p]["whose"] for p in (12, 13, 14)] == [13, 14, 15]
    assert all(mal[p]["share"] > 0.5 and mal[p]["contour_mm"] > b.MISMO_DIENTE_MM
               for p in (12, 13, 14))


def _fila(caso: str, **cambia: Any) -> dict[str, Any]:
    """Un paciente con una foto buena."""
    no = dict.fromkeys(b.CON, b.fr.NO_ENCAJA)
    foto = {"rejected": dict.fromkeys(b.CON, ""), "mirrored_rejected": dict(no),
            "upside_down_rejected": dict(no), "mirrored_by_clinic": False,
            "quarter_turns_by_clinic": 0, "confirmed": dict.fromkeys(b.CON, [10, 0]),
            "marks_flipped": False,
            "numbers": [[11, 11, 11], [12, 12, 12], [24, 25, 25]]} | cambia
    pieza = {"points": 100, "whose": 11, "share": 1.0, "other": 0.0, "contour_mm": 0.1}
    comparada = {"pixels": 300, "photos": {"delta_e": 2.0, "detail": 0.5},
                 "three_tones": {"delta_e": 4.0, "detail": 0.1},
                 "everything_seen": {"pixels": 400, "photos": {"delta_e": 5.0},
                                     "three_tones": {"delta_e": 4.0}}}
    pintada = {} if foto["rejected"]["las dos"] else {
        "Center": {"11": pieza, "12": pieza | {"whose": 12}}}
    return {"case": caso, "photos": {"Center": foto}, "somebody_else": {"Center": dict(no)},
            "jaws": {"arriba": {"painted": pintada, "own_pixel": 0.5,
                                "compared": {"Center": comparada} if pintada else {}}},
            "seconds": 1.0}


def test_si_todo_va_bien_se_cumple_todo() -> None:
    r = b.resume([_fila("A"), _fila("B")])
    assert all(c["pass"] for c in r["criteria"].values())
    assert r["numbers"] == {"teeth": 6, "scan_right": 4, "both_agree": 4, "both_agree_and_right": 4,
                            "patients_where_both_are_wrong": 0}
    r = b.resume([_fila("A", numbers=[[16, 16, 17], [11, 11, 0]]), _fila("B")])
    assert r["numbers"]["patients_where_both_are_wrong"] == 1
    assert r["criteria"]["C5_colour_error_ratio"]["value"] == 0.5
    # Lo que va relleno no cuenta en C5: se da al lado.
    assert r["colour_on_everything_seen"] == {"better": 0, "of": 2, "error_ratio": 1.25,
                                              "pixels_in_C5": 0.75}
    # Cinco vistas marcó el experto de cada uno, y de la clínica solo se ha encontrado una.
    assert r["views_without_a_photo"] == 8 and r["failed"] == {"patients": [], "photos": []}


@pytest.mark.parametrize("cae, mal", [
    ({"whose": 13, "contour_mm": None}, True),          # en el de al lado, y sin que le encaje
    ({"whose": 13, "contour_mm": 0.9}, True),
    ({"whose": None, "share": 0.0}, True),              # donde el experto no vio ningún diente
    ({"whose": 12, "share": 0.4, "other": 0.3}, True),  # repartido entre varios
    ({"whose": 13, "contour_mm": 0.1}, False),          # el mismo diente con otro número
])
def test_un_diente_con_los_pixeles_de_otro_se_cuenta_y_se_dice_cual(
        cae: dict[str, Any], mal: bool) -> None:
    fila = _fila("A")
    fila["jaws"]["arriba"]["painted"]["Center"]["12"] |= cae
    r = b.resume([fila, _fila("B")])
    assert r["criteria"]["C1_teeth_with_somebody_elses_pixels"]["pass"] is not mal
    assert [x[:3] for x in r["wrong_teeth"]] == [["A", "Center", 12]] * mal
    assert r["other_number"]["teeth"] == (cae["whose"] != 12) and r["misplaced"] == []
    assert r["other_number"]["right_in_another_photo"] == 0
    # Si ni la mitad de los dientes lleva su número, la foto está mal puesta: nada la salva.
    fila["jaws"]["arriba"]["painted"]["Center"]["11"] |= {"whose": 12}
    fila["jaws"]["arriba"]["painted"]["Center"]["12"] |= {"whose": 13, "contour_mm": 0.1}
    r = b.resume([fila])
    assert r["misplaced"] == [("A", "Center")] and len(r["wrong_teeth"]) == 2


@pytest.mark.parametrize("cambia", [
    {"mirrored_rejected": {"las dos": b.fr.NO_ENCAJA, "arriba": "", "abajo": b.fr.NO_ENCAJA}},
    {"upside_down_rejected": dict.fromkeys(b.CON, "")},
    {"mirrored_by_clinic": True, "mirrored_rejected": dict.fromkeys(b.CON, "")},
])
def test_una_foto_que_no_debe_y_da_color_no_pasa(cambia: dict[str, Any]) -> None:
    """También si solo se cuela teniendo una arcada, o si era la clínica quien la dio en espejo."""
    r = b.resume([_fila("A", **cambia)])
    assert not r["criteria"]["C2_photos_that_must_not_give_colour"]["pass"]


def test_si_quien_cambia_el_numero_es_el_experto_se_dice() -> None:
    """La misma muela del escaneo: 12 en una foto y 13 en otra, según él."""
    fila = _fila("A", numbers=[[12, 12, 13]])
    fila["photos"]["PatientLeft"] = fila["photos"]["Center"] | {"numbers": [[12, 12, 12]]}
    suyas = fila["jaws"]["arriba"]["painted"]
    suyas["PatientLeft"] = {p: dict(x) for p, x in suyas["Center"].items()}
    suyas["Center"]["12"] |= {"whose": 13}
    r = b.resume([fila])
    assert (r["other_number"]["teeth"], r["other_number"]["right_in_another_photo"]) == (1, 1)
    assert r["numbers"]["patients_where_both_are_wrong"] == 0


def test_las_que_no_deben_dar_color_se_cuentan_por_tipos() -> None:
    en_espejo = {"mirrored_by_clinic": True, "rejected": dict.fromkeys(b.CON, b.fr.EN_ESPEJO),
                 "mirrored_rejected": dict.fromkeys(b.CON, "")}
    tumbada = {"quarter_turns_by_clinic": 2, "mirrored_rejected": {
        "las dos": b.fr.EN_ESPEJO, "arriba": "", "abajo": b.fr.NO_ENCAJA}}
    r = b.resume([_fila("A"), _fila("B", **en_espejo), _fila("C", **tumbada)])
    assert r["must_not_give_colour"] == {
        # A y C volteadas, que tal cual ya valen; y B, que la dio en espejo la clínica.
        "mirrored": {"attempts": 9, "could_not_anyway": 6, "let_through": 1},
        # C la entregaron del revés: dada la vuelta está derecha.
        "upside down": {"attempts": 6, "could_not_anyway": 0, "let_through": 0},
        "somebody else": {"attempts": 9, "could_not_anyway": 0, "let_through": 0}}
    assert r["criteria"]["C2_photos_that_must_not_give_colour"]["of"] == 24


def test_una_foto_que_falla_no_da_color_y_se_dice_por_que() -> None:
    fila = _fila("A")
    fila["photos"]["Upper"] = {"error": "OSError: cortada"}
    entero = {"case": "B", "error": "ValueError: raro", "jaws": {}, "somebody_else": {},
              "photos": {"Center": {"error": "ValueError: raro"}}, "seconds": 1.0}
    r = b.resume([fila, entero])
    assert r["criteria"]["C3_photos_with_colour"] == {"value": 1, "of": 3, "pass": False}
    assert r["criteria"]["C3_patients_without_any"] == {"value": 1, "of": 2, "pass": False}
    assert r["failed"] == {"patients": [("B", "ValueError: raro")], "photos": [
        ("A", "Upper", "OSError: cortada"), ("B", "Center", "ValueError: raro")]}


def test_los_pacientes_sin_ninguna_foto_cuentan() -> None:
    sin = _fila("A", rejected=dict.fromkeys(b.CON, b.fr.NO_ENCAJA))
    r = b.resume([sin, *(_fila(x) for x in "BCDE")])
    assert r["without_any"] == ["A"]
    assert not r["criteria"]["C3_patients_without_any"]["pass"]
    assert r["criteria"]["C3_photos_with_colour"]["value"] == 4


def test_si_la_marca_esta_del_reves_el_fallo_no_es_de_la_foto() -> None:
    """Los autores voltearon una foto que estaba bien: sus números son los del otro lado."""
    una = _fila("A", mirrored_by_clinic=True, marks_flipped=True)
    for p in una["jaws"]["arriba"]["painted"]["Center"].values():
        p |= {"whose": 21}
    filas = [una, _fila("B")]
    fiado, mirado = b.resume(filas, fiarse=True), b.resume(filas)
    for nombre in ("C1_photos_misplaced", "C1_teeth_with_somebody_elses_pixels",
                   "C2_photos_that_must_not_give_colour"):
        assert not fiado["criteria"][nombre]["pass"] and mirado["criteria"][nombre]["pass"]
    # La foto sigue dando color, y volteada sigue sin tener que darlo.
    assert mirado["criteria"]["C3_photos_with_colour"]["value"] == 2
    una["photos"]["Center"]["mirrored_rejected"]["las dos"] = ""
    assert b.resume(filas)["let_through"] == [("A", "Center", "mirrored", "las dos")]


def test_si_la_clinica_la_dio_en_espejo_y_nadie_lo_vio_acertar_no_es_un_fallo() -> None:
    una = _fila("A", mirrored_by_clinic=False, marks_flipped=True,
                rejected=dict.fromkeys(b.CON, b.fr.EN_ESPEJO),
                mirrored_rejected=dict.fromkeys(b.CON, ""))
    r = b.resume([una, _fila("B")])
    assert r["criteria"]["C2_photos_that_must_not_give_colour"]["pass"]
    assert r["marks_flipped"] == [("A", "Center", "left mirrored by the authors")]
    assert not b.resume([una | {"photos": {"Center": una["photos"]["Center"] | {
        "marks_flipped": False}}}, _fila("B")])["criteria"][
            "C2_photos_that_must_not_give_colour"]["pass"]


@pytest.mark.parametrize("espejo, vale, arriba, abajo, juntas, mal", [
    # mejor sin voltear, aunque abajo dude
    (True, False, (0.09, 0.20), (0.11, 0.15), (0.08, 0.21), True),
    (True, False, (0.29, 0.13), None, None, False),                  # bien volteada
    (True, False, None, (0.11, 0.15), None, False),                  # no está claro
    (True, False, (0.20, 0.60), None, None, False),                  # ninguna encaja de verdad
    (True, False, None, None, None, False),
    (False, False, (0.20, 0.09), None, None, False),                 # volteada tampoco vale
    (False, True, (0.20, 0.09), None, None, True),                   # la dejaron en espejo
    (False, True, (0.12, 0.09), None, None, False),
    (False, True, (0.09, 0.20), None, None, False),
])
def test_que_se_equivocaron_de_lado_lo_dice_el_escaneo(
        monkeypatch: pytest.MonkeyPatch, espejo: bool, vale: bool, arriba: Any, abajo: Any,
        juntas: Any, mal: bool) -> None:
    lados = iter(b.Postura(*([] if x is None else [Encaje(CAMARA, x[k], x[k], {})]
                             for x in (arriba, abajo, juntas))) for k in (0, 1))
    monkeypatch.setattr(b, "situa", lambda *_: next(lados))
    monkeypatch.setattr(b, "lectura_del_experto", lambda _: {"fotos": {"Center": {
        "tal_cual": [], "tam": [10, 10]}}})
    assert b._marcas_del_otro_lado(None, "A", "Center", {"espejo": espejo}, vale) is mal
    assert b._marcas_del_otro_lado(None, "A", "Center", None, True) is False


def test_de_una_foto_sin_marcas_solo_se_sabe_si_da_color() -> None:
    una = _fila("A", mirrored_by_clinic=None, quarter_turns_by_clinic=None, numbers=[],
                confirmed=dict.fromkeys(b.CON))
    una["jaws"]["arriba"]["painted"]["Center"] = None
    r = b.resume([una, _fila("B")])
    assert r["criteria"]["C3_photos_with_colour"] == {"value": 2, "of": 2, "pass": True}
    assert r["criteria"]["C1_photos_misplaced"]["of"] == 1


@pytest.mark.parametrize("codigo, antes, para", [
    ({"git_dirty": True, "git_head": "a"}, None, "commit limpio"),
    ({"git_dirty": None, "git_head": "a"}, None, "git no lo dice"),
    ({"git_dirty": None, "git_head": None}, None, "git no lo dice"),
    ({"git_dirty": False, "git_head": "b"}, {"git_dirty": False, "git_head": "a"}, "otro código"),
    ({"git_dirty": False, "git_head": "a"}, {"git_dirty": False, "git_head": "a"}, None),
])
def test_el_examen_se_mide_con_un_solo_codigo_y_sin_nada_a_medias(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, codigo: dict, antes: dict | None,
        para: str | None) -> None:
    import json

    import caso_completo

    monkeypatch.setattr(caso_completo, "revision_de_codigo", lambda: codigo)
    monkeypatch.setattr(b, "carpeta", lambda parte, que: tmp_path / parte / que)
    (tmp_path / "examen/medida").mkdir(parents=True)
    if antes:
        (tmp_path / "examen/medida/codigo.json").write_text(json.dumps(antes))
    b._carpeta_nueva("diseno", "medida")  # con el diseño no se mira
    if para is None:
        assert b._carpeta_nueva("examen", "medida") == tmp_path / "examen/medida"
    else:
        with pytest.raises(SystemExit, match=para):
            b._carpeta_nueva("examen", "medida")


def test_el_examen_no_se_lee_con_otros_pesos(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("gaussian_engine.dientes_foto.carga",
                        lambda _: type("L", (), {"sha256": "otros"}))
    monkeypatch.setattr(b, "PESOS_SHA256", "los buenos")
    with pytest.raises(SystemExit, match="PESOS_SHA256"):
        b.lee("examen", tmp_path / "red.pt")


def _con_dos_fotos(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Dos pacientes, con dos fotos cada uno, y lo que se escriba, en una carpeta de prueba."""
    monkeypatch.setattr(b, "carpeta", lambda parte, que: tmp_path / que)
    monkeypatch.setattr(b.iop, "reparto", lambda: {"diseno": ["A", "B"]})
    monkeypatch.setattr(b.iop, "foto_de_la_clinica", lambda caso, vista: (
        Path(f"{caso}-{vista}.jpg") if vista in ("Center", "Upper") else None))


def test_una_foto_que_no_se_puede_leer_no_para_la_lectura(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import json

    _con_dos_fotos(monkeypatch, tmp_path)
    fallo: list[Exception] = [ValueError("sin contorno")]

    class Lector:
        sha256 = "los buenos"

        def lee(self, rgb: np.ndarray) -> list[Any]:
            if rgb.shape[0] == 7:
                raise fallo[0]
            return []

    def abre(ruta: Path) -> np.ndarray:
        if ruta.stem == "A-Upper":
            raise SyntaxError("broken PNG file")
        return np.zeros((7 if ruta.stem == "B-Center" else 4, 6, 3), np.uint8)

    monkeypatch.setattr("gaussian_engine.dientes_foto.carga", lambda _: Lector())
    monkeypatch.setattr(b.fr, "abre_foto", abre)
    # Si lo que falla es la tarjeta, se para y de ese paciente no se escribe nada.
    fallo[0] = RuntimeError("CUDA out of memory")
    with pytest.raises(RuntimeError, match="CUDA"):
        b.lee("diseno", tmp_path)
    assert {p.name for p in (tmp_path / "lecturas").glob("[AB].*")} == {"A.json"}
    fallo[0] = ValueError("sin contorno")
    b.lee("diseno", tmp_path)
    a, b_ = (json.loads((tmp_path / f"lecturas/{c}.json").read_text())["fotos"] for c in "AB")
    assert a["Upper"] == {"error": "SyntaxError: broken PNG file"} and a["Center"]["tam"] == [6, 4]
    assert b_["Center"] == {"error": "ValueError: sin contorno"} and b_["Upper"]["tam"] == [6, 4]


def test_un_paciente_o_una_foto_que_fallan_no_paran_a_los_demas(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import json

    _con_dos_fotos(monkeypatch, tmp_path)
    (tmp_path / "lecturas").mkdir()
    buena = {"tam": [6, 4], "tal_cual": [], "del_reves": []}
    for caso in "AB":
        (tmp_path / f"lecturas/{caso}.json").write_text(json.dumps({"fotos": {
            "Center": buena, "Upper": {"error": "SyntaxError: rota"}}}))
    monkeypatch.setattr(b, "boca_de", lambda caso: (None, {}))
    monkeypatch.setattr(b, "_no_debe", lambda *_: ({"las dos": "no"}, {}))
    foto: list[Any] = [lambda *_: ({"rejected": {"las dos": ""}}, "foto", "situada", None)]
    monkeypatch.setattr(b, "_mide_foto", lambda *que: foto[0](*que))

    bien = b.mide_caso(("diseno", "A", "B", False))
    assert bien["photos"] == {"Center": {"rejected": {"las dos": ""}},
                              "Upper": {"error": "SyntaxError: rota"}}
    assert bien["somebody_else"] == {"Center": {"las dos": "no"}} and "error" not in bien
    # Falla al situar una: solo esa.
    foto[0] = lambda *_: 1 / 0
    una = b.mide_caso(("diseno", "A", "B", False))
    assert una["photos"]["Center"] == {"error": "ZeroDivisionError: division by zero"}
    # Falla lo de todo el paciente: ninguna da color.
    monkeypatch.setattr(b, "boca_de", lambda caso: {}[caso])
    entero = b.mide_caso(("diseno", "A", "B", False))
    assert entero["error"] == "KeyError: 'A'"
    assert entero["photos"] == dict.fromkeys(("Center", "Upper"), {"error": "KeyError: 'A'"})
    # Sin memoria no se apunta nada: al volver a lanzarlo puede salir.
    def sin_memoria(caso: str) -> Any:
        raise MemoryError

    monkeypatch.setattr(b, "boca_de", sin_memoria)
    with pytest.raises(MemoryError):
        b.mide_caso(("diseno", "A", "B", False))


def test_lo_que_se_corta_a_medias_no_se_da_por_hecho(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def se_corta(self: Path, otro: Path) -> Any:
        raise KeyboardInterrupt

    b._escribe(tmp_path / "A.json", {"case": "A"})
    monkeypatch.setattr(Path, "replace", se_corta)
    with pytest.raises(KeyboardInterrupt):
        b._escribe(tmp_path / "B.json", {"case": "B"})
    assert [p.name for p in tmp_path.glob("*.json")] == ["A.json"]


def test_el_examen_se_mide_y_se_resume_entero(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import json

    monkeypatch.setattr(b, "carpeta", lambda parte, que: tmp_path / que)
    monkeypatch.setattr(b, "PESOS_SHA256", "los buenos")
    monkeypatch.setattr(b.iop, "reparto", lambda: {"examen": ["A", "B"]})
    for que in ("lecturas", "medida"):
        (tmp_path / que).mkdir()
    (tmp_path / "medida/A.json").write_text("{}")

    def leida(caso: str, pesos: str) -> None:
        (tmp_path / f"lecturas/{caso}.json").write_text(json.dumps({"weights_sha256": pesos}))

    leida("A", "los buenos")
    for hace in (lambda: None, lambda: leida("B", "otros")):
        hace()
        with pytest.raises(SystemExit, match="faltan fotos por leer"):
            b._leidas_con_los_pesos_dichos("examen", ["A", "B"])
    leida("B", "los buenos")
    b._leidas_con_los_pesos_dichos("examen", ["A", "B"])
    monkeypatch.setattr("sys.argv", ["benchmark_color_real.py", "resume", "examen"])
    with pytest.raises(SystemExit, match="medido entero"):
        b.main()
