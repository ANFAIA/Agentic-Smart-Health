"""Los dos registros que no comparten nada: que el ICP encuentre su sitio solo, que `E` vea lo que
dice ver, y que nadie se caiga de la cuenta."""

from __future__ import annotations

import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parent),
                str(Path(__file__).resolve().parent.parent / "scripts")]

import registro_dos_metodos as dm  # noqa: E402
from fusion_agents.registration import rotacion_de_vector  # noqa: E402
from test_registro_en_personas import GIRO, arcada, pose  # noqa: E402

A_LPS = np.diag([-1.0, -1.0, 1.0]) @ GIRO.T  # de cómo escribe el escáner a los ejes del CBCT


@pytest.fixture(scope="module")
def boca() -> dict[str, dm.Escaneo]:
    return {"upper": arcada(1), "lower": arcada(-1)}


@pytest.fixture(scope="module")
def abierta(boca) -> dm.cbct_agent.Serie:
    """Un CBCT de mentira con la boca abierta 4 mm y la cabeza algo girada. Sigue por arriba y por
    abajo, como el de una cabeza."""
    R = rotacion_de_vector(np.radians([6.0, -3.0, 5.0])) @ A_LPS
    s = dm.rp.de_mentira(replace(boca["upper"], V=boca["upper"].V @ R.T),
                         replace(boca["lower"], V=boca["lower"].V @ R.T - [0, 0, 4.0]))
    dz = s.spacing[2]
    k = dz * np.arange(1, round(12 / dz) + 1)
    return replace(s, z=np.r_[s.z[0] - k[::-1], s.z, s.z[-1] + k], volume=np.pad(
        s.volume, ((len(k), len(k)), (0, 0), (0, 0)), constant_values=50.0))


def en_su_sitio(e: dm.Escaneo, baja: float) -> np.ndarray:
    R = rotacion_de_vector(np.radians([6.0, -3.0, 5.0])) @ A_LPS
    return e.coronas @ R.T - [0, 0, baja]


# --- los dos registros ------------------------------------------------------- #
def test_cada_uno_ve_la_mitad_de_los_dientes(boca) -> None:
    e = boca["upper"]
    impares, pares = (dm.la_mitad(e, pares=q).fdi for q in (False, True))
    assert set(np.unique(impares)) == {0, 11, 13, 15, 17, 21, 23, 25, 27}
    assert set(np.unique(pares)) == {0, 12, 14, 16, 22, 24, 26}
    assert np.array_equal(impares + pares, e.fdi)


@pytest.mark.parametrize(("arcada", "baja"), [("upper", 0.0), ("lower", 4.0)])
def test_el_icp_encuentra_su_sitio_solo_con_los_pares(boca, abierta, arcada: str, baja: float
                                                      ) -> None:
    """Sin decirle nada de dónde va, y en todas las coronas: también en las que no ha visto."""
    d = dm.icp_solo(dm.la_mitad(boca[arcada], pares=True), dm.contorno(abierta))
    lejos = np.linalg.norm(dm.rp.lleva(d, boca[arcada].coronas) - en_su_sitio(boca[arcada], baja),
                           axis=1)
    assert np.median(lejos) < 0.3 and lejos.max() < 0.5
    assert d["fit"] > 0.4


def test_sin_numeros_no_hay_icp(boca, abierta) -> None:
    sin = replace(boca["upper"], fdi=0 * boca["upper"].fdi)
    with pytest.raises(ValueError):
        dm.icp_solo(sin, dm.contorno(abierta))


def test_e_es_lo_que_no_cuadran_los_dos_y_no_ve_lo_que_les_pase_a_la_vez(boca, tmp_path: Path,
                                                                         monkeypatch) -> None:
    vistos: list[list[int]] = []

    def coloca(ingerido, escaneos, carpeta):
        vistos.extend(sorted(set(np.unique(e.fdi % 2)) - {0} or {0}) for e in escaneos.values())
        return {a: pose(GIRO, np.array([0.3, 0, 0])) for a in escaneos}

    monkeypatch.setattr(dm.rp, "coloca", coloca)
    monkeypatch.setattr(dm, "icp_solo", lambda e, donde: {
        "rotation": GIRO, "translation": np.zeros(3), "fit": 0.5})
    r = dm.con_los_dos(None, ("contorno",), boca, tmp_path)
    for clave in ("E", "E_used"):
        assert r[clave]["upper"]["max_mm"] == pytest.approx(0.3)
    monkeypatch.setattr(dm, "icp_solo", lambda e, donde: {
        "rotation": GIRO, "translation": np.array([0.3, 0, 0]), "fit": 0.5})
    r = dm.con_los_dos(None, ("contorno",), boca, tmp_path)
    assert r["E"]["lower"]["max_mm"] == pytest.approx(0, abs=1e-12)
    # Sin dentadura en el CBCT no hay ICP, y entonces tampoco hay `E`.
    r = dm.con_los_dos(None, None, boca, tmp_path)
    assert r["E"] == {} and "no se encuentra la dentadura" in r["icp_even"]["upper"]["exception"]


def test_si_el_programa_se_va_a_su_icp_ya_no_son_dos_registros_distintos(boca, tmp_path: Path,
                                                                        monkeypatch) -> None:
    monkeypatch.setattr(dm.rp, "coloca", lambda ingerido, escaneos, carpeta: {
        a: pose(GIRO, np.zeros(3)) | ({} if 16 in e.fdi else {"method": "ICP clásico"})
        for a, e in escaneos.items()})
    monkeypatch.setattr(dm, "icp_solo", lambda e, donde: {
        "rotation": GIRO, "translation": np.zeros(3), "fit": 0.5})
    r = dm.con_los_dos(None, ("contorno",), {"upper": boca["upper"]}, tmp_path)
    assert r["E"] == {} and r["E_used"]["upper"]["max_mm"] == 0


# --- lo que se mira del CBCT ------------------------------------------------- #
def test_del_cbct_se_dice_antes_de_registrar_si_salen_las_dos_arcadas(abierta, tmp_path: Path,
                                                                      monkeypatch) -> None:
    monkeypatch.setattr(dm.rp, "ingiere", lambda serie, carpeta: "ingerido")
    mordida, donde, ingerido = dm.lee_el_cbct(abierta, tmp_path)
    assert mordida["arches"] is True and mordida["closed"] is False and ingerido == "ingerido"
    assert mordida["right_mm"] == pytest.approx(4.0, abs=0.4) and len(donde[0].puntos) > 10_000
    v = abierta.volume.copy()
    v[abierta.z < 0] = 50.0
    mordida, _, _ = dm.lee_el_cbct(replace(abierta, volume=v), tmp_path)
    assert mordida["arches"] is False and mordida["closed"] is None
    mordida, donde, _ = dm.lee_el_cbct(replace(abierta, volume=0 * v), tmp_path)
    assert mordida["arches"] is False and donde is None


@pytest.mark.parametrize("falta", ["cuspides", "raices"])
@pytest.mark.parametrize("arcada", ["upper", "lower"])
def test_un_cbct_que_se_acaba_por_los_dientes_no_trae_las_dos_arcadas(
        boca, abierta, arcada: str, falta: str, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(dm.rp, "ingiere", lambda serie, carpeta: "ingerido")
    z = en_su_sitio(boca[arcada], 4.0 * (arcada == "lower"))[:, 2]
    corto = dm.a_media_corona(abierta, z, arcada, falta)
    corte, sigue = (0, -1) if (arcada, falta) in (("upper", "cuspides"), ("lower", "raices")
                                                  ) else (-1, 0)
    assert abs(corto.z[corte] - np.median(z)) < abierta.spacing[2]
    assert corto.z[sigue] == abierta.z[sigue]
    mordida, _, _ = dm.lee_el_cbct(corto, tmp_path)
    assert mordida["arches"] is False


def test_lo_que_se_hace_aparte_vuelve_y_si_se_corta_no_cuenta() -> None:
    """Si el sistema lo mata por falta de memoria, esa persona no es un fallo del registro."""
    assert dm.aparte(lambda a, b: a + b, 2, 3) == 5
    with pytest.raises(ValueError, match="roto"):
        dm.aparte(lambda: (_ for _ in ()).throw(ValueError("roto")))
    with pytest.raises(dm.Cortado):
        dm.aparte(lambda: os._exit(9))


def test_de_una_persona_queda_todo_escrito_y_no_se_repite(boca, abierta, tmp_path: Path,
                                                          monkeypatch) -> None:
    veces: list[str] = []
    cero = {a: pose(A_LPS, np.array([0, 0, -4.0 * (a == "lower")]), report={}) for a in boca}
    dos = {k: cero for k in ("own", "own_odd", "icp_even")} | {
        "E": {a: dm.rp.desacuerdo(cero[a], cero[a], boca[a].coronas) for a in boca}, "E_used": {}}
    monkeypatch.setattr(dm.rp, "lee_nifti", lambda ruta: dm.rp.a_escala(abierta, dm.ESCALA_CBCT))
    monkeypatch.setattr(dm.rp, "lee_escaneo", lambda datos, etiquetas, quien, a: replace(
        boca[a], stl=Path(f"{quien}-{a}")))
    monkeypatch.setattr(dm.rp, "ingiere", lambda serie, carpeta: round(serie.spacing[2], 4))
    monkeypatch.setattr(dm.rp, "coloca", lambda ingerido, escaneos, carpeta: {
        a: cero[a] | {"vetoed": e.stl.name.startswith("002"), "voxel": ingerido}
        for a, e in escaneos.items()})
    monkeypatch.setattr(dm, "con_los_dos", lambda *q: veces.append("una") or dos)
    for _ in range(2):
        dm.mide_persona("001", "002", tmp_path, tmp_path, tmp_path, "abc")
    x = json.loads((tmp_path / "001.json").read_text())
    assert veces == ["una"] and x["commit"] == "abc" and x["E"]["upper"]["max_mm"] == 0
    assert all(x["other_scan"][a]["vetoed"] for a in boca)
    corregido, tal_cual = (x[q]["upper"]["voxel"] for q in ("other_scan", "own_as_is"))
    assert tal_cual / corregido == pytest.approx(dm.ESCALA_CBCT, abs=0.001)
    for lado in ("right", "left"):  # los escaneos, bien puestos, dejan el hueco que se ve
        ve, queda = x["gap"][lado]
        assert ve == pytest.approx(4.0, abs=0.4) and queda == pytest.approx(ve, abs=0.3)
    assert x["D_own"]["up_mm"] == pytest.approx(4.0)  # y `D`, aquí, mide la boca abierta


def test_un_fichero_roto_cuenta_en_contra_y_un_fallo_de_la_maquina_no(tmp_path: Path, monkeypatch
                                                                      ) -> None:
    dm.mide_persona("001", "002", tmp_path, tmp_path, tmp_path, "abc")
    x = json.loads((tmp_path / "001.json").read_text())
    assert "FileNotFoundError" in x["own"]["upper"]["exception"] and x["mouth"]["arches"] is None
    r = dm.resume([fila(k) for k in range(2, 140)] + [x])
    assert [r["criteria"][c]["count"] for c in ("C4", "C5")] == [276, 276]
    assert [r["criteria"][c]["of"] for c in ("C4", "C5")] == [278, 278] and r["errors"] == ["001"]

    def corta(*resto):
        raise dm.Cortado("sin memoria")

    monkeypatch.setattr(dm, "mira_persona", corta)
    with pytest.raises(dm.Cortado):
        dm.mide_persona("003", "004", tmp_path, tmp_path, tmp_path, "abc")
    assert not (tmp_path / "003.json").exists()


def test_se_mide_segun_llegan_y_se_dice_quien_no_ha_llegado(tmp_path: Path, monkeypatch) -> None:
    """Cada persona necesita sus ficheros y los escaneos de la siguiente del sorteo."""
    def trae(c: str) -> None:
        (tmp_path / "d" / c).mkdir(parents=True)
        (tmp_path / "e" / c).mkdir(parents=True)
        for n in ("cbct.nii.gz", "UpperJawScan.ply", "LowerJawScan.stl"):
            (tmp_path / "d" / c / f"{c}_{n}").touch()
        for a in dm.ARCADAS:
            (tmp_path / "e" / c / f"etiquetas_{a}.npy").touch()

    trae("001")
    trae("002")
    monkeypatch.setattr(dm, "ESPERA_S", 0)
    gente = dm.llegan(["001", "002", "003"], tmp_path / "d", tmp_path / "e", 1.0)
    assert next(gente) == ("001", "002")
    trae("003")
    assert list(gente) == [("002", "003"), ("003", "001")]
    (tmp_path / "e/002/etiquetas_upper.npy").unlink()
    gente = dm.llegan(["001", "002", "003"], tmp_path / "d", tmp_path / "e", 0.0)
    assert next(gente) == ("003", "001")
    with pytest.raises(SystemExit, match="002/etiquetas_upper.npy"):
        next(gente)


# --- los criterios ---------------------------------------------------------- #
def cifras(mediana: float, peor: float) -> dict:
    return {"median_mm": mediana, "p95_mm": peor, "max_mm": peor, "flat_mm": mediana / 2,
            "left_mm": 0.0, "back_mm": 0.0, "up_mm": -mediana / 2}


def fila(caso: int, e: float = 0.08, peor: float = 0.2, propios=(True, True),
         ajenos_vetados=(True, True), arcadas: bool = True, hueco=(3.0, 2.9)) -> dict:
    x = {"person": f"{caso:03d}", "other": f"{caso + 1:03d}", "commit": "abc", "seconds": 100.0,
         "scans_in_bite": True, "mouth": {"closed": False, "arches": arcadas} | (
             {"right_mm": hueco[0], "left_mm": hueco[0]} if arcadas else {"why": "no se ven"}),
         "D_own": cifras(0.2, 0.4)}
    for clave, vale in (("own", propios), ("other_scan", [not v for v in ajenos_vetados])):
        x[clave] = {a: pose(np.eye(3), np.zeros(3), vetoed=not v, confidence=0.8 * v)
                    for a, v in zip(dm.ARCADAS, vale, strict=True)}
    x["E"] = x["E_used"] = {a: cifras(e, peor) for a in dm.ARCADAS}
    return x | ({"gap": {q: list(hueco) for q in ("right", "left")}} if all(propios) else {})


def cumple(filas: list[dict]) -> dict[str, bool | None]:
    return {k: c["met"] for k, c in dm.resume(filas)["criteria"].items()}


def gente(**cambia) -> list[dict]:
    """139 personas; `cambia` da, para cada una, lo que le pasa."""
    return [fila(k, **{q: f(k) for q, f in cambia.items()}) for k in range(dm.PERSONAS)]


def test_si_todo_va_como_en_las_abiertas_se_cumplen_los_cinco() -> None:
    filas = gente()
    r = dm.resume(filas)
    assert cumple(filas) == dict.fromkeys(("C1", "C2", "C3", "C4", "C5"), True)
    assert r["E"]["scans"] == 278 and r["E"]["median_mm"] == pytest.approx(0.08)
    assert r["gap"] == {"sides": 278, "median_mm": pytest.approx(-0.1), "within": 278,
                        "worst_mm": pytest.approx(0.1)}
    texto = dm.informe_md(r, filas)
    assert "139 personas" in texto and "| 278 de 278 |" in texto and "| 000 |" in texto


def test_la_nota_y_el_programa_dicen_los_mismos_limites() -> None:
    nota = (dm.RAIZ / "docs/research/registro-en-personas-2.md").read_text(encoding="utf-8")
    nota = " ".join(nota.split())
    for frase in (f"La mediana de `E` no pasa de **{dm.E_MEDIANA_MM:.2f} mm**",
                  f"En {100 * dm.CASI_TODOS:.0f} de cada 100 escaneos que el programa acepta, "
                  f"`E` no pasa de **{dm.E_PEOR_MM} mm** en ningún punto",
                  f"En {100 * dm.HUECO_PARTE:.0f} de cada 100 lados, el hueco entre las muelas no "
                  f"se aparta más de **{dm.HUECO_MM} mm**",
                  f"El programa acepta {100 * dm.CASI_TODOS:.0f} de cada 100 escaneos suyos",
                  f"Y rechaza {100 * dm.CASI_TODOS:.0f} de cada 100 de otra persona",
                  f"tiene que seguir al menos {dm.SIGUE_MM:.0f} mm hacia arriba y hacia abajo",
                  f"con la misma cifra que la otra vez, {dm.ESCALA_CBCT}",
                  f"Las {dm.PERSONAS} personas, una sola vez"):
        frase = re.sub(r"(?<=\d)\.(?=\d)", ",", frase)
        assert frase in nota, frase


def test_con_otras_personas_que_las_de_la_reserva_no_se_juzga_nada() -> None:
    filas = gente()[:-1]
    assert cumple(filas) == dict.fromkeys(("C1", "C2", "C3", "C4", "C5"))
    assert "no se juzga" in dm.informe_md(dm.resume(filas), filas)


def test_cada_criterio_tiene_su_limite() -> None:
    pasa, no_pasa = dm.E_PEOR_MM, dm.E_PEOR_MM + 0.01
    assert cumple(gente(e=lambda k: dm.E_MEDIANA_MM + 0.01))["C1"] is False
    # De 278 escaneos, 13 se pueden ir (el 95 %, 264,1); con dos por persona, seis personas.
    assert cumple(gente(peor=lambda k: no_pasa if k < 6 else pasa))["C2"] is True
    assert cumple(gente(peor=lambda k: no_pasa if k < 7 else pasa))["C2"] is False
    fuera = round(dm.PERSONAS * (1 - dm.HUECO_PARTE))
    for de_mas, bien in ((-1, True), (1, False)):
        assert cumple(gente(hueco=lambda k, n=fuera + de_mas: (3.0, 3.6) if k < n else (3.0, 3.0))
                      )["C3"] is bien
    assert cumple(gente(propios=lambda k: (k >= 13, True)))["C4"] is True
    assert cumple(gente(propios=lambda k: (k >= 14, True)))["C4"] is False
    assert cumple(gente(ajenos_vetados=lambda k: (k >= 14, True)))["C5"] is False


def test_el_hueco_solo_cuenta_donde_se_ve() -> None:
    filas = gente(hueco=lambda k: (0.5, 3.0) if k < 70 else (3.0, 3.0))
    r = dm.resume(filas)
    assert r["gap"]["sides"] == 2 * 69 and r["criteria"]["C3"]["met"] is True


def test_un_cbct_sin_las_dos_arcadas_se_aparta_y_la_cuenta_con_todos_va_al_lado() -> None:
    """Rechazarlos ahí es lo que toca. Lo decide solo el CBCT: si no salen y aun así se acepta
    alguno, tampoco cuenta a favor."""
    filas = gente(arcadas=lambda k: k >= 8, propios=lambda k: (k >= 8, k >= 8))
    r = dm.resume(filas)
    assert r["criteria"]["C4"] == {"met": True, "count": 262, "of": 262, "all": [262, 278]}
    assert r["without_arches"] == [f"{k:03d}" for k in range(8)]
    assert "C4, 262 de 278" in dm.informe_md(r, filas)
    # Ni a favor ni en contra, tampoco en C2: aquí los ocho se aceptan y `E` no cuadra.
    r = dm.resume(gente(arcadas=lambda k: k >= 8, peor=lambda k: 0.2 if k >= 8 else 9.0))
    assert r["criteria"]["C4"]["count"] == r["criteria"]["C2"]["count"] == 262
    assert r["criteria"]["C2"]["all"] == [262, 278] and len(r["apart"]) == 16


def test_tal_como_viene_se_cuenta_al_lado_y_no_decide() -> None:
    """Ahí el CBCT mide más, y rechazar por eso es lo que tiene que hacer."""
    def dice(k: float | None, vetado: bool) -> dict:
        return pose(np.eye(3), np.zeros(3), vetoed=vetado, confidence=0.8 * (not vetado),
                    report={"scale": None if k is None else {"cbct_over_scan": k}})

    filas = gente()
    for n, x in enumerate(filas):
        x["own_as_is"] = {"upper": dice(1.027, n < 50), "lower": dice(None, True) if n < 10
                          else dice(1.005 if n < 12 else 1.03, False)}
    r = dm.resume(filas)
    assert r["as_is"] == {"accepted": 89 + 129, "of": 278, "says_size": 139 + 127,
                          "says_size_accepted": 89 + 127, "cbct_over_scan": 1.03}
    assert cumple(filas)["C4"] is True and r["says_size"] == 0
    texto = dm.informe_md(r, filas)
    assert "tal como viene acepta 218 de 278" in texto
    assert "en 216 de esos, y en 50 de los que rechaza" in texto


def test_las_que_tienen_coronas_fuera_se_dicen_y_no_se_quitan_de_ninguna_cuenta() -> None:
    """Esa cifra sale de la pose: quitar a alguien por ella sería mirar el resultado."""
    filas = gente()
    filas[0]["own"]["lower"]["report"] = {"crowns_cut_off": 0.4, "scale": None}
    filas[1]["own"]["upper"]["report"] = {"crowns_cut_off": 0.1, "scale": None}
    filas[2]["own_as_is"] = {a: pose(np.eye(3), np.zeros(3), vetoed=False, confidence=0.8,
                                     report={"scale": None}) for a in dm.ARCADAS}
    r = dm.resume(filas)
    assert r["cut_off"] == {"000": 0.4} and "ninguna cuenta: 000." in dm.informe_md(r, filas)
    assert [r["criteria"][c]["of"] for c in ("C2", "C4", "C5")] == [278] * 3
    assert r["as_is"]["accepted"] == 2 and r["as_is"]["cbct_over_scan"] is None


def test_rechazar_es_dar_confianza_cero_y_decirlo() -> None:
    """También si no hay veto y es que casi nada encaja. Lo que no se ha podido mirar, no."""
    filas = gente()
    filas[0]["other_scan"]["upper"] |= {"vetoed": False, "method": "ICP clásico"}
    filas[1]["other_scan"]["upper"] = {"exception": "ValueError: x"}
    filas[2]["other_scan"]["upper"] |= {"vetoed": False, "confidence": 0.6}
    filas[3]["own"]["upper"] |= {"confidence": 0.0}
    r = dm.resume(filas)
    assert r["other_not_refused"] == ["001 upper", "002 upper"] and r["refused"] == ["003 upper"]
    assert [r["criteria"][c]["count"] for c in ("C4", "C5")] == [277, 276]


def test_aceptado_y_sin_e_cuenta_en_contra() -> None:
    """Si el ICP no da nada no se sabe si cuadran: no es un acuerdo."""
    filas = gente()
    for x in filas[:7]:
        x["E"] = {}
    r = dm.resume(filas)
    assert r["criteria"]["C2"] == {"met": False, "count": 264, "of": 278, "all": [264, 278]}
    assert len(r["no_E"]) == 14 and "000 upper" in dm.informe_md(r, filas)


def test_mide_y_resume_de_punta_a_punta(tmp_path: Path, monkeypatch, capsys) -> None:
    """Un fallo de la máquina para la ejecución; al volver a lanzarla se hace solo lo que falta."""
    sorteo = tmp_path / "sorteo.json"
    sorteo.write_text(json.dumps({"reserva": ["001", "002"]}))
    monkeypatch.setattr(dm.rp, "SORTEO", sorteo)
    monkeypatch.setattr(dm.rp, "que_falta", lambda casos, *resto: ([], []))
    monkeypatch.setattr(dm, "ProcessPoolExecutor", lambda n, mp_context: ThreadPoolExecutor(n))
    falla, hechas = ["002"], []

    def mide(caso, otro, datos, etiquetas, destino, commit):
        if caso in falla:
            falla.remove(caso)
            raise dm.Cortado("sin memoria")
        if not (destino / f"{caso}.json").exists():
            hechas.append(caso)
            (destino / f"{caso}.json").write_text(json.dumps(fila(int(caso))))
        return caso

    monkeypatch.setattr(dm, "mide_persona", mide)
    orden = ["mide", "reserva", "--salida", str(tmp_path / "s")]
    with pytest.raises(dm.Cortado):
        dm.main(orden)
    assert dm.main(orden) == 0 and hechas == ["001", "002"]
    assert (tmp_path / "s/run-record.json").is_file()
    escrito = (tmp_path / "s/resumen.md").read_text()
    assert dm.main(["resume", str(tmp_path / "s")]) == 0
    assert (tmp_path / "s/resumen.md").read_text() == escrito and escrito in capsys.readouterr().out


def test_en_un_simulado_se_sabe_cuanto_se_equivoca_cada_uno(boca, abierta, tmp_path: Path,
                                                            monkeypatch) -> None:
    """Entero, con los escaneos de otro al lado. Cortado, cada arcada con su CBCT."""
    carpeta = tmp_path / "grupo" / "0"
    carpeta.mkdir(parents=True)
    np.savez(carpeta / "verdad.npz", **{
        f"{n}_{que}": v for a, n in dm.SIMULADAS.items() for que, v in (
            ("fdi", boca[a].fdi), ("sitio", boca[a].V @ A_LPS.T - [0, 0, 4.0 * (a == "lower")]))})
    monkeypatch.setattr(dm, "simulado", lambda carpeta, nombre: boca[
        "upper" if nombre == "superior" else "lower"])
    monkeypatch.setattr(dm.cbct_agent, "_read_series", lambda ruta: abierta)
    series: list[float] = []
    monkeypatch.setattr(dm, "lee_el_cbct", lambda serie, carpeta: (
        {"arches": True}, None, float(np.ptp(serie.z))))

    def con_los_dos(ingerido, donde, escaneos, carpeta):
        series.append(ingerido)
        bien = {a: pose(A_LPS, np.array([0, 0, -4.0 * (a == "lower")])) for a in escaneos}
        corrido = {a: pose(A_LPS, np.array([0.5, 0, -4.0 * (a == "lower")])) for a in escaneos}
        return {"own": bien, "own_odd": corrido, "icp_even": dict.fromkeys(escaneos, {}), "E": {}}

    monkeypatch.setattr(dm, "con_los_dos", con_los_dos)
    for falta, nombre in (("", "grupo-0.json"), ("raices", "grupo-0-sin-raices.json")):
        assert dm.mide_simulado(carpeta, carpeta, tmp_path, falta) == nombre
        x = json.loads((tmp_path / nombre).read_text())
        assert x["missing"] == falta
        for a in dm.ARCADAS:
            assert x["error"]["own"][a]["max_mm"] == pytest.approx(0, abs=1e-5)
            assert x["error"]["own_odd"][a]["median_mm"] == pytest.approx(0.5, abs=1e-5)
        assert "icp_even" not in x["error"] and bool(x["other_scan"]) is (falta == "")
    entero = float(np.ptp(abierta.z))
    assert series[:2] == [entero, entero] and len(series) == 4 and max(series[2:]) < entero - 5


def test_la_relacion_con_el_error_de_verdad() -> None:
    def paciente(error: float, e: float | None, vale: bool = True, falta: str = "") -> dict:
        x = fila(0, e=e or 0, peor=2 * (e or 0), propios=(vale, vale))
        return {"patient": "x", "missing": falta, "own_scan": x | ({} if e else {"E": {}}),
                "error": {"own": {a: {"median_mm": error, "max_mm": 2 * error}
                                  for a in dm.ARCADAS}},
                "other_scan": {"E": {a: cifras(5.0, 9.0) for a in dm.ARCADAS}}
                if not falta else {}}
    texto = dm.relacion([paciente(0.1, 0.05), paciente(0.2, 0.06), paciente(0.1, None),
                         paciente(0.3, 0.05, vale=False), paciente(7.0, 4.0, falta="cuspides"),
                         paciente(6.0, 0.05, falta="cuspides"),
                         paciente(6.0, None, vale=False, falta="raices"),
                         paciente(5.0, 4.0, vale=False, falta="raices")])
    entero, medio, poco = texto.splitlines()[2:5]
    assert entero == (
        "| Entero | 6 de 8 | 0.10 (0.10-0.20) | 0.20 (0.20-0.40) | 0.11 (0.10-0.12) |")
    assert medio.startswith(
        "| Hasta media corona, sin las cúspides | 4 de 4 | 6.50 (6.00-7.00)")
    assert poco == "| Hasta media corona, sin las raíces | 0 de 4 | — | — | — |"
    # El que cuadra y está mal es lo que `E` no ve, y tiene que salir.
    assert "hay 8. El que más se equivoca, 6.00 mm de mediana y 12.00 en el peor punto" in texto
    assert "de su sitio hay 8, y el programa acepta 4. `E` pasa de 0.5 en 4, y en 2 no hay" in texto
    assert "- Sin `E`, 4." in texto
    assert "Con el escaneo de otro, 8: `E` va de 9.00 a 9.00 mm" in texto
