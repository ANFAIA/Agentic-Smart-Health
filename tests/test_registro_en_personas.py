"""Lo que se mide en personas: que `D` vea lo que dice ver, y que nadie se caiga de la cuenta."""

from __future__ import annotations

import gzip
import json
import re
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import registro_en_personas as rp  # noqa: E402
from fusion_agents.registration import rotacion_de_vector  # noqa: E402

GIRO = rotacion_de_vector(np.array([0.3, -0.2, 0.5]))  # cada escáner escribe en su marco


# Lo ancho que es cada diente, del incisivo central hacia atrás, en mm.
ANCHOS = np.array([8.5, 6.5, 7.5, 7.0, 7.0, 10.0, 10.0])


def arcada(lado: int) -> rp.Escaneo:
    """Catorce dientes y su encía. Los de arriba (`lado` 1) tienen dos cúspides que tocan los de
    abajo, que son planos. Entre cúspide y cúspide quedan 2 mm de hueco."""
    s, t = np.meshgrid(np.linspace(-1.45, 1.45, 280), np.linspace(-11, 11, 56), indexing="ij")
    x, y = 28 * np.sin(s), 45 * np.cos(s)
    andado = np.cumsum(np.r_[0, np.hypot(np.diff(x[:, 0]), np.diff(y[:, 0]))])
    desde_el_medio = np.abs(andado - andado.max() / 2)
    bordes = np.r_[0, np.cumsum(ANCHOS)]
    cual = np.clip(np.searchsorted(bordes, desde_el_medio, side="right") - 1, 0, 6)
    fase = ((desde_el_medio - bordes[cual]) / ANCHOS[cual])[:, None]
    ancho = np.minimum(np.abs(t), 4) * np.sign(t) * (1 + 0.2 * np.sin(np.pi * np.clip(fase, 0, 1)))
    cuspides = 1 - np.cos(4 * np.pi * fase) if lado > 0 else 0 * fase
    V = np.stack([(28 + ancho) * np.sin(s), (45 + ancho) * np.cos(s),
                  lado * (np.maximum(np.abs(t) - 4, 0) + cuspides)], axis=-1)
    cuadrante = np.where(s > 0, *((10, 20) if lado > 0 else (40, 30)))  # s > 0, a la derecha
    fdi = np.where(np.abs(t) > 9, 0, cuadrante + cual[:, None] + 1)
    i = np.arange(s.size).reshape(s.shape)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel()
    return rp.Escaneo(Path("x.stl"), V.reshape(-1, 3) @ GIRO.T,
                      np.r_[np.c_[a, b, c], np.c_[b, d, c]], fdi.ravel())


@pytest.fixture(scope="module")
def boca() -> tuple[rp.Escaneo, rp.Escaneo]:
    return arcada(1), arcada(-1)


def baja(e: rp.Escaneo, mm: float) -> rp.Escaneo:
    return replace(e, V=e.V - mm * GIRO[:, 2])


def test_correr_un_escaneo_no_le_cambia_las_etiquetas(boca, tmp_path: Path) -> None:
    d = np.array([1.0, -2.0, 0.5])
    e = rp.corre(boca[1], d, tmp_path / "x.stl")
    esquinas, antes = e.V[e.F], boca[1].V[boca[1].F]
    assert np.allclose(esquinas, antes + d, atol=1e-4)
    assert np.array_equal(e.fdi[e.F], boca[1].fdi[boca[1].F])


# --- los datos -------------------------------------------------------------- #
def nifti(ruta: Path, gris: np.ndarray, matriz: np.ndarray, por: float = 1, mas: float = 0) -> None:
    """Uno como los del conjunto: `gris` en (i, j, k) y la matriz de índice a mm, en RAS."""
    b = bytearray(352)
    struct.pack_into("<i", b, 0, 348)
    struct.pack_into("<8h", b, 40, 3, *gris.shape, 1, 1, 1, 1)
    struct.pack_into("<2h", b, 70, 4, 16)
    struct.pack_into("<3f", b, 108, 352.0, por, mas)
    struct.pack_into("<2h", b, 252, 0, 2)
    struct.pack_into("<12f", b, 280, *matriz.ravel())
    b[344:348] = b"n+1\0"
    ruta.write_bytes(gzip.compress(bytes(b) + gris.astype("<i2").tobytes(order="F")))


def test_el_volumen_no_queda_en_el_espejo(tmp_path: Path) -> None:
    """El eje i va hacia la izquierda, como en este conjunto: el índice crece y la x de RAS baja."""
    gris = np.zeros((5, 6, 7))
    gris[1, 2, 3] = 1000
    A = np.array([[-0.5, 0, 0, 10.0], [0, 0.4, 0, -20.0], [0, 0, 0.25, -3.0]])
    nifti(tmp_path / "v.nii.gz", gris, A)
    s = rp.lee_nifti(tmp_path / "v.nii.gz")
    z, y, x = rp.ejes_de(s)
    assert all((np.diff(e) > 0).all() for e in (z, y, x))
    (k,), (j,), (i,) = np.nonzero(s.volume)
    en_ras = A @ [1, 2, 3, 1]
    assert [x[i], y[j], z[k]] == pytest.approx([-en_ras[0], -en_ras[1], en_ras[2]])
    assert s.spacing == pytest.approx((0.5, 0.4, 0.25))


def test_un_volumen_girado_no_se_admite(tmp_path: Path) -> None:
    A = np.array([[0.5, 0.1, 0, 0], [0, 0.4, 0, 0], [0, 0, 0.25, 0.0]])
    nifti(tmp_path / "v.nii.gz", np.zeros((3, 3, 3)), A)
    with pytest.raises(ValueError, match="no es un NIfTI como los de este conjunto"):
        rp.lee_nifti(tmp_path / "v.nii.gz")


@pytest.mark.parametrize(("por", "mas", "gris"), [(1, 0, 100), (0, 5, 100), (2, -1000, -800)])
def test_el_gris_es_el_que_dice_la_cabecera(tmp_path: Path, por, mas, gris) -> None:
    nifti(tmp_path / "v.nii.gz", np.full((3, 4, 5), 100), np.eye(3, 4), por, mas)
    v = rp.lee_nifti(tmp_path / "v.nii.gz").volume
    assert v.shape == (5, 4, 3) and v.dtype == np.float32 and (v == gris).all()


def test_corregir_la_escala_cambia_los_milimetros_y_no_el_gris(tmp_path: Path) -> None:
    nifti(tmp_path / "v.nii.gz", np.ones((3, 4, 5)), np.c_[np.eye(3), [4.0, 5.0, 6.0]])
    s = rp.lee_nifti(tmp_path / "v.nii.gz")
    k = rp.a_escala(s, 1 / rp.ESCALA_CBCT)
    for antes, despues in zip(rp.ejes_de(s), rp.ejes_de(k), strict=True):
        assert despues * rp.ESCALA_CBCT == pytest.approx(antes)
    assert k.spacing == pytest.approx([p / rp.ESCALA_CBCT for p in s.spacing])
    assert k.volume is s.volume


def test_un_escaneo_en_ply_tambien_vale(boca, tmp_path: Path) -> None:
    e = boca[1]
    (tmp_path / "001").mkdir()
    cabecera = (f"ply\nformat ascii 1.0\nelement vertex {len(e.V)}\nproperty float x\n"
                f"property float y\nproperty float z\nelement face {len(e.F)}\n"
                "property list uchar int vertex_indices\nend_header\n")
    with (tmp_path / "001/001_LowerJawScan.ply").open("w") as f:
        f.write(cabecera)
        np.savetxt(f, e.V, "%.6f")
        np.savetxt(f, np.c_[np.full(len(e.F), 3), e.F], "%d")
    leido = rp.lee_escaneo(tmp_path, tmp_path, "001", "lower")
    assert leido.stl.suffix == ".ply" and np.ptp(leido.V, axis=0) == pytest.approx(
        np.ptp(e.V, axis=0), abs=1e-4)


def test_un_escaneo_sin_numerar_llega_sin_etiquetas(boca, tmp_path: Path) -> None:
    (tmp_path / "001").mkdir()
    rp.corre(boca[1], np.zeros(3), tmp_path / "001/001_LowerJawScan.stl")
    e = rp.lee_escaneo(tmp_path, tmp_path / "no-hay", "001", "lower")
    assert len(e.fdi) == len(e.V) > 1000 and not e.fdi.any()


# --- ¿mordía? --------------------------------------------------------------- #
@pytest.mark.parametrize(("abierta", "cerrada"), [(0.0, True), (1.0, False), (4.0, False)])
def test_la_regla_ve_la_boca_abierta(boca, abierta: float, cerrada: bool) -> None:
    b = rp.entre_muelas(rp.juguete(*boca, abierta))
    assert b["closed"] is cerrada
    assert [b["right_mm"], b["left_mm"]] == pytest.approx([abierta] * 2, abs=0.25)


def test_con_un_lado_abierto_no_muerde(boca) -> None:
    """La de abajo, ladeada: a la izquierda toca y a la derecha queda a 2 mm."""
    arriba, abajo = boca
    V = abajo.V @ GIRO
    V[:, 2] -= 2 * np.clip(V[:, 0] / 20 + 0.5, 0, 1)
    b = rp.entre_muelas(rp.juguete(arriba, replace(abajo, V=V @ GIRO.T), 0.0))
    assert b["left_mm"] <= rp.HUECO_CERRADA_MM < b["right_mm"] and not b["closed"]


def test_sin_las_dos_arcadas_no_se_sabe(boca) -> None:
    sola = rp.juguete(*boca, 0.0)
    v = sola.volume.copy()
    v[sola.z < -0.5] = 50.0
    with pytest.raises(ValueError):
        rp.entre_muelas(replace(sola, volume=v))


def test_el_plomo_de_un_protector_no_se_toma_por_los_dientes(boca) -> None:
    """Entra por abajo, es más grande que la dentadura y mucho más claro."""
    s = rp.juguete(*boca, 2.0)
    abajo = np.full((80, *s.volume.shape[1:]), 50.0, np.float32)
    abajo[:40] = 6000.0
    z = s.z[0] + np.arange(-80, 0) * 0.25
    b = rp.entre_muelas(replace(s, volume=np.concatenate([abajo, s.volume]), z=np.r_[z, s.z]))
    assert [b["right_mm"], b["left_mm"]] == pytest.approx([2.0, 2.0], abs=0.25)


def test_con_la_boca_muy_abierta_las_dos_arcadas_son_dos_masas(boca) -> None:
    """Con una sola, la superficie iba por dentro de sus dientes y la boca salía cerrada."""
    b = rp.entre_muelas(rp.juguete(*boca, 8.0))
    assert b["closed"] is False
    assert [b["right_mm"], b["left_mm"]] == pytest.approx([8.0] * 2, abs=0.4)


def test_los_escaneos_tienen_que_venir_en_mordida(boca) -> None:
    arriba, abajo = boca
    assert rp.en_mordida(arriba, abajo)
    assert not rp.en_mordida(arriba, baja(abajo, 5.0))  # no se tocan
    assert not rp.en_mordida(arriba, baja(abajo, -4.0))  # una dentro de la otra
    assert not rp.en_mordida(arriba, replace(abajo, fdi=0 * abajo.fdi))


# --- D ---------------------------------------------------------------------- #
def pose(R: np.ndarray, t: np.ndarray, **mas) -> dict:
    return {"rotation": R.tolist(), "translation": list(t), "vetoed": False, "confidence": 0.8,
            "method": "fusion_agents.bordes"} | mas


def test_d_es_lo_que_se_separan_las_dos_poses() -> None:
    X = np.random.default_rng(0).normal(size=(400, 3)) * 20
    t = np.array([5.0, -3.0, 40.0])
    igual = rp.desacuerdo(pose(GIRO, t), pose(GIRO, t), X)
    assert igual["max_mm"] == pytest.approx(0, abs=1e-12)
    # Cada una 0,4 mm hacia su raíz: la de arriba sube y la de abajo baja.
    raiz = np.array([0, 0, 0.4])
    d = rp.desacuerdo(pose(GIRO, t + raiz), pose(GIRO, t - raiz), X)
    assert d["median_mm"] == pytest.approx(0.8) and d["up_mm"] == pytest.approx(0.8)
    assert [d["left_mm"], d["back_mm"], d["flat_mm"]] == pytest.approx([0, 0, 0], abs=1e-9)
    # Y si las dos se van igual, no lo ve.
    d = rp.desacuerdo(pose(GIRO, t + raiz), pose(GIRO, t + raiz), X)
    assert d["median_mm"] == pytest.approx(0, abs=1e-12)


def test_solo_vale_una_pose_del_registro_de_ahora_y_sin_vetar() -> None:
    buena = pose(GIRO, np.zeros(3))
    assert rp.vale(buena)
    assert not rp.vale(buena | {"vetoed": True})
    assert not rp.vale(buena | {"method": "ICP clásico"})
    assert not rp.vale({"exception": "ValueError: x"})


def test_registra_de_verdad_y_d_ve_la_mordida_cambiada(boca, tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """Por el programa entero, con un CBCT de mentira que muerde como los escaneos. Si en el fichero
    la de abajo está 1 mm más abajo, las dos encajan igual de bien y solo `D` lo dice."""
    for nombre, menos in (("CANDIDATAS", 2), ("CABECEOS", (0.0,)), ("VERTICES_BUSQUEDA", 1000)):
        monkeypatch.setattr(rp.bordes, nombre, menos)  # que no tarde
    arriba, abajo = boca
    e = {n: rp.corre(q, d, tmp_path / f"{n}.stl")
         for n, q, d in (("upper", arriba, np.zeros(3)), ("lower", abajo, np.zeros(3)),
                         ("corrida", abajo, -GIRO[:, 2]))}
    r = rp.registra(rp.juguete(arriba, abajo, 0.0), e, tmp_path)
    assert all(rp.vale(r[k]) for k in e), {k: r[k].get("exception") or r[k]["report"] for k in e}
    X = np.vstack([arriba.coronas, abajo.coronas])
    bien, mal = (rp.desacuerdo(r["upper"], r[k], X) for k in ("lower", "corrida"))
    assert bien["max_mm"] < 0.35
    assert mal["up_mm"] - bien["up_mm"] == pytest.approx(-1.0, abs=0.05)
    assert [mal[k] - bien[k] for k in ("left_mm", "back_mm")] == pytest.approx([0, 0], abs=0.05)


@pytest.mark.parametrize("abierta", [1.0, 3.0])
def test_los_escaneos_en_su_sitio_dejan_el_hueco_del_cbct(boca, abierta: float) -> None:
    """Los dos hundidos medio milímetro hacia su raíz dejan uno de más, y se ve."""
    R = np.diag([-1.0, -1.0, 1.0]) @ GIRO.T  # a LPS: la x y la y de la arcada, al revés
    e = dict(zip(rp.ARCADAS, boca, strict=True))
    en_el_cbct = rp.entre_muelas(rp.juguete(*boca, abierta))
    for hundidos in (0.0, 0.5):
        b = rp.hueco_de_los_escaneos(e, {"upper": pose(R, np.array([0, 0, hundidos])),
                                         "lower": pose(R, np.array([0, 0, -abierta - hundidos]))})
        for lado in ("right_mm", "left_mm"):
            assert b[lado] - en_el_cbct[lado] == pytest.approx(2 * hundidos, abs=0.1)


def test_los_huecos_se_cuentan_donde_se_ven(boca, tmp_path: Path, monkeypatch, capsys) -> None:
    for k, hueco in (("001", 2.0), ("002", 0.1), ("003", 3.0)):
        x = fila(int(k), propios=(k != "003", True))
        x["mouth"] |= {"right_mm": hueco, "left_mm": hueco}
        (tmp_path / f"{k}.json").write_text(json.dumps(x))
    monkeypatch.setattr(rp, "lee_escaneo", lambda *q: boca[0])
    monkeypatch.setattr(rp, "hueco_de_los_escaneos",
                        lambda e, dice: {"right_mm": 2.1, "left_mm": 1.4})
    assert rp.main(["huecos", str(tmp_path)]) == 0
    pares = json.loads((tmp_path / "huecos.json").read_text())
    assert pares == {"001": {"right": [2.0, 2.1], "left": [2.0, 1.4]},
                     "002": {"right": [0.1, 2.1], "left": [0.1, 1.4]}}  # la 003 tiene un veto
    texto = capsys.readouterr().out
    assert "2 lados con 0.75 mm" in texto and "-0.25 mm (mediana)" in texto
    assert "0.35 como mucho, y 1, 0,5 como mucho; el que más, 0.60" in texto
    # Con los escaneos que el programa no abre no hay nada que mirar.
    assert rp.main(["huecos", str(tmp_path), "--ilegibles", "002"]) == 0
    assert list(json.loads((tmp_path / "huecos.json").read_text())) == ["001"]


def test_despues_se_ve_cual_de_las_dos_arcadas_se_ha_ido(boca, tmp_path: Path, monkeypatch,
                                                         capsys) -> None:
    """La de arriba está en su sitio y la de abajo, a 0,7 mm del suyo. Donde la otra dice, la de
    arriba se ve peor y la de abajo, mejor."""
    R = np.diag([-1.0, -1.0, 1.0]) @ GIRO.T
    sueltos = {"tooth_shift_mm": {"11": 0.2, "12": None, "13": 1.5}}
    filas = [fila(1, d=0.7), fila(2, cerrada=False), fila(3, propios=(True, False))]
    for x in filas:
        for a, t in (("upper", 0.0), ("lower", 0.7)):
            x["own"][a] |= pose(R, np.array([t, 0, 0]), report=sueltos,
                                vetoed=x["own"][a]["vetoed"])
        (tmp_path / f"{x['person']}.json").write_text(json.dumps(x))
    leidas: list[str] = []
    serie = rp.a_escala(rp.juguete(*boca, 0.0), rp.ESCALA_CBCT)
    monkeypatch.setattr(rp, "lee_nifti", lambda ruta: leidas.append(ruta.name) or serie)
    monkeypatch.setattr(rp, "lee_escaneo", lambda *q: boca[rp.ARCADAS.index(q[-1])])
    assert rp.main(["despues", str(tmp_path)]) == 0
    assert leidas == ["001_cbct.nii.gz"]  # las otras no se juzgan
    texto = capsys.readouterr().out
    arriba, abajo = (int(q) for q in re.findall(r"\(([+-]\d+) %\)", texto))
    assert arriba < -25 and abajo > 25
    assert "15 dientes de 5 escaneos: sueltos se irían 0.85 mm" in texto
    assert "; 10, a más de 1 mm o sin borde" in texto


# --- una persona ------------------------------------------------------------ #
def test_de_una_persona_queda_todo_escrito_y_no_se_repite(boca, tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    llamadas: list[tuple] = []
    cero = pose(np.eye(3), np.zeros(3), report={}, seconds=1.0)

    def registra(serie, escaneos, tmp):
        llamadas.append((serie.spacing[0], sorted(e.stl for e in escaneos.values())))
        return {a: cero | {"vetoed": len(llamadas) == 2} for a in escaneos}

    def escaneo(datos, etiquetas, caso, arcada):
        return replace(boca[rp.ARCADAS.index(arcada)], stl=f"{caso}-{arcada}")

    serie = rp.juguete(*boca, 0.0)
    monkeypatch.setattr(rp, "lee_nifti", lambda ruta: serie)
    monkeypatch.setattr(rp, "lee_escaneo", escaneo)
    monkeypatch.setattr(rp, "registra", registra)
    monkeypatch.setattr(rp, "escala_de", lambda serie, e, dice: 1.03)
    for _ in range(2):
        rp.mide_persona("001", "002", tmp_path, tmp_path, tmp_path, "abc")
    x = json.loads((tmp_path / "001.json").read_text())
    suyos, ajenos = ([f"{q}-lower", f"{q}-upper"] for q in ("001", "002"))
    k = 1 / rp.ESCALA_CBCT
    assert llamadas == [(pytest.approx(0.25 * k), suyos), (pytest.approx(0.25 * k), ajenos),
                        (0.25, suyos)]
    assert x["mouth"]["closed"] and x["scans_in_bite"] and x["other"] == "002"
    assert x["D_own"]["median_mm"] == x["D_own_uncorrected"]["median_mm"] == 0
    assert x["other_scan"]["upper"]["vetoed"] and x["scale"] == {"upper": 1.03, "lower": 1.03}


def test_si_un_fichero_no_se_puede_leer_cuenta_en_contra_y_se_dice(tmp_path: Path) -> None:
    rp.mide_persona("001", "002", tmp_path, tmp_path, tmp_path, "abc")
    x = json.loads((tmp_path / "001.json").read_text())
    assert "FileNotFoundError" in x["own"]["upper"]["exception"]
    filas = [fila(k) for k in range(2, 101)] + [x]
    r = rp.resume(filas)
    assert [r["criteria"][p]["count"] for p in ("P3", "P4")] == [198, 198]
    assert [r["criteria"][p]["of"] for p in ("P3", "P4")] == [200, 200]
    assert r["errors"] == ["001"] and r["mouth"]["unknown"] == 1
    assert "no se ha podido abrir: 001" in rp.informe_md(r, filas)


def test_no_se_empieza_si_falta_algo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Medir con la descarga a medias haría pasar por fallo lo que solo no ha llegado."""
    sorteo = tmp_path / "sorteo.json"
    sorteo.write_text(json.dumps({"examen": ["001", "002"]}))
    monkeypatch.setattr(rp, "SORTEO", sorteo)
    hechas: list[str] = []
    monkeypatch.setattr(rp, "mide_persona", lambda caso, *resto: hechas.append(caso))
    monkeypatch.setattr(rp, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(rp, "resume", lambda filas: {})
    monkeypatch.setattr(rp, "informe_md", lambda r, filas: "")
    orden = ["mide", "examen", "--salida", str(tmp_path / "s"), "--datos", str(tmp_path / "d"),
             "--etiquetas", str(tmp_path / "e")]
    for c in ("001", "002"):
        for donde, nombres in (("d", ("cbct.nii.gz", "UpperJawScan.stl", "LowerJawScan.stl")),
                               ("e", ("etiquetas_upper.npy", "etiquetas_lower.npy"))):
            (tmp_path / donde / c).mkdir(parents=True)
            for n in nombres:
                (tmp_path / donde / c / (f"{c}_{n}" if donde == "d" else n)).touch()
    (tmp_path / "e/002/etiquetas_lower.npy").unlink()
    with pytest.raises(SystemExit, match="002/etiquetas_lower.npy"):
        rp.main(orden)
    assert rp.main([*orden, "--sin-numerar"]) == 0 and hechas == ["001", "002"]
    (tmp_path / "e/002/sin_numerar_lower").touch()  # se ha intentado: es un fallo, no una falta
    assert rp.main(orden) == 0 and hechas == ["001", "002"] * 2
    (tmp_path / "d/001/001_cbct.nii.gz").unlink()
    with pytest.raises(SystemExit, match="001/001_cbct.nii.gz"):
        rp.main([*orden, "--sin-numerar"])


# --- los criterios ---------------------------------------------------------- #
def fila(caso: int, d: float = 0.15, peor: float = 0.4, cerrada: bool | None = True,
         propios=(True, True), ajenos_vetados=(True, True), en_mordida: bool = True) -> dict:
    cifras = {"median_mm": d, "p95_mm": d, "max_mm": peor, "flat_mm": d / 3, "left_mm": 0.0,
              "back_mm": 0.0, "up_mm": d / 2}
    boca = {"closed": cerrada} | ({"why": "no se ve"} if cerrada is None else
                                  {"right_mm": 0.0, "left_mm": 0.1, "columns": [900, 900]})
    return {"person": f"{caso:03d}", "other": f"{caso + 1:03d}", "commit": "abc", "mouth": boca,
            "scans_in_bite": en_mordida,
            "own": {a: pose(np.eye(3), np.zeros(3), vetoed=not v, declared_mm=0.15)
                    for a, v in zip(rp.ARCADAS, propios, strict=True)},
            "other_scan": {a: pose(np.eye(3), np.zeros(3), vetoed=v)
                           for a, v in zip(rp.ARCADAS, ajenos_vetados, strict=True)},
            "own_uncorrected": {a: pose(np.eye(3), np.zeros(3)) for a in rp.ARCADAS},
            "D_own": cifras, "D_own_uncorrected": cifras | {"median_mm": d + 0.1},
            "scale": {"upper": 1.027, "lower": 1.028}, "seconds": 100.0}


def cumple(filas: list[dict]) -> dict[str, bool | None]:
    return {k: c["met"] for k, c in rp.resume(filas)["criteria"].items()}


def test_si_todo_va_como_en_el_simulador_se_cumplen_los_cuatro() -> None:
    filas = [fila(k, d=0.1 + k / 200, cerrada=k < 20) for k in range(100)]
    r = rp.resume(filas)
    assert cumple(filas) == {"P1": True, "P2": True, "P3": True, "P4": True}
    assert r["mouth"] == {"closed": 20, "open": 80, "unknown": 0, "closed_without_bite": 0,
                          "closed_vetoed": []}
    assert r["D"]["people"] == 20 and r["D"]["median_mm"] == pytest.approx(0.1475)
    a, b = r["D"]["median_interval_mm"]
    assert 0.1 < a < 0.1475 < b < 0.2
    assert r["D_uncorrected"]["median_mm"] == pytest.approx(0.2475)
    assert r["D"]["flat_mm"] == pytest.approx(0.1475 / 3)
    assert r["declared_covers"] == 20  # las dos declaran 0,15: juntas, 0,21
    texto = rp.informe_md(r, filas)
    assert "| 20 de 20 |" in texto and "200 de 200" in texto and "| 000 |" in texto


def test_se_dice_de_cuantos_escaneos_aceptados_se_fia_poco() -> None:
    """No cambia P3: aceptar es no vetar. Uno vetado no se cuenta aquí, que ya cuenta en P3."""
    filas = [fila(k) for k in range(100)]
    filas[0]["own"]["upper"]["confidence"] = 0.69
    filas[1]["own"]["upper"] |= {"confidence": 0.0, "vetoed": True}
    for x in filas[:30]:
        x["own_uncorrected"]["lower"]["confidence"] = 0.5
    r = rp.resume(filas)
    assert r["to_review"] == {"own": 1, "own_uncorrected": 30}
    assert r["criteria"]["P3"]["count"] == 199
    assert "pide que alguien mire 1, y sin corregir 30" in rp.informe_md(r, filas)


def test_con_otras_personas_que_las_del_examen_no_se_juzga_nada() -> None:
    filas = [fila(k) for k in range(99)]
    assert cumple(filas) == dict.fromkeys(("P1", "P2", "P3", "P4"))
    assert "no se juzga" in rp.informe_md(rp.resume(filas), filas)


def test_el_resumen_se_escribe_desde_los_ficheros_de_cada_persona(tmp_path: Path, capsys) -> None:
    filas = [fila(k) for k in range(100)]
    for x in filas:
        (tmp_path / f"{x['person']}.json").write_text(json.dumps(x))
    (tmp_path / "run-record.json").write_text("{}")
    assert rp.main(["resume", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "resumen.json").read_text()) == rp.resume(filas)
    assert (tmp_path / "resumen.md").read_text() == rp.informe_md(rp.resume(filas), filas)
    assert "100 personas, 100 con la boca cerrada" in capsys.readouterr().out


def test_la_mediana_y_el_peor_punto_se_juzgan_por_separado() -> None:
    """De veinte que mordían, a una se le deja pasar de 1,5 mm en algún punto."""
    def filas(**de_quien_mordia) -> list[dict]:
        return [fila(k, cerrada=k < 20, **{q: f(k) for q, f in de_quien_mordia.items()})
                for k in range(100)]

    assert cumple(filas(d=lambda k: 0.31))["P1"] is False
    assert cumple(filas(peor=lambda k: 1.6 if k < 1 else 0.4))["P2"] is True
    assert cumple(filas(peor=lambda k: 1.6 if k < 2 else 0.4))["P2"] is False


def test_con_pocas_bocas_cerradas_no_se_juzga_d_pero_los_vetos_si() -> None:
    filas = [fila(k, cerrada=k < 9) for k in range(100)]
    assert cumple(filas) == {"P1": None, "P2": None, "P3": True, "P4": True}


def test_nadie_se_cae_de_la_cuenta() -> None:
    """Un veto suyo quita a esa persona de `D`, pero cuenta en P3 y se dice quién es; los de la boca
    abierta o sin saberse cuentan en P3 y en P4."""
    filas = [fila(k) for k in range(94)] + [
        fila(94, d=5.0, propios=(False, True)), fila(95, d=6.0, propios=(False, False)),
        fila(96, d=7.0, cerrada=False), fila(97, d=8.0, cerrada=None),
        fila(98, d=9.0, en_mordida=False), fila(99, ajenos_vetados=(True, False), cerrada=False)]
    r = rp.resume(filas)
    assert r["D"]["people"] == 94 and r["D"]["range_mm"] == [0.15, 0.15]
    assert r["mouth"]["closed_vetoed"] == ["094", "095"] and r["both_vetoed"] == ["095"]
    assert r["mouth"]["closed_without_bite"] == 1
    assert [r["criteria"][p]["count"] for p in ("P3", "P4")] == [197, 199]
    assert "094, 095" in rp.informe_md(r, filas)


def test_los_vetos_se_juzgan_en_95_de_cada_100_escaneos() -> None:
    for fallan, bien in ((10, True), (11, False)):
        filas = [fila(k, propios=(k >= fallan, True)) for k in range(100)]
        assert cumple(filas)["P3"] is bien and cumple(filas)["P4"] is True
        filas = [fila(k, ajenos_vetados=(k >= fallan, True)) for k in range(100)]
        assert cumple(filas)["P4"] is bien and cumple(filas)["P3"] is True


def test_un_escaneo_sin_registrar_cuenta_en_contra_en_los_dos_vetos() -> None:
    filas = [fila(k) for k in range(100)]
    for x in filas[:3]:
        x["own"]["upper"] = {"exception": "ValueError: x"}
        x["other_scan"]["upper"] = {"exception": "ValueError: x"}
    c = rp.resume(filas)["criteria"]
    assert (c["P3"]["count"], c["P4"]["count"]) == (197, 197)


def test_un_escaneo_que_el_programa_no_abre_es_un_fallo_donde_entre(tmp_path: Path) -> None:
    """Los dos suyos, en P3; y los dos que se le dan a la persona de antes, en P4. Su CBCT sigue
    valiendo para mirar el escaneo de la siguiente."""
    for k in range(100):
        (tmp_path / f"{k:03d}.json").write_text(json.dumps(fila(k)))
    assert rp.main(["resume", str(tmp_path)]) == 0
    assert rp.main(["resume", str(tmp_path), "--ilegibles", "044"]) == 0
    con, sin = (json.loads((tmp_path / f"{n}.json").read_text())
                for n in ("resumen", "resumen-sin-044"))
    assert [con["criteria"][p]["count"] for p in ("P2", "P3", "P4")] == [100, 200, 200]
    assert [sin["criteria"][p]["count"] for p in ("P2", "P3", "P4")] == [99, 198, 198]
    assert sin["mouth"]["closed_vetoed"] == sin["both_vetoed"] == ["044"]
    assert sin["errors"] == ["043", "044"] and sin["D"]["people"] == 99
    assert "| 044 |" in (tmp_path / "resumen-sin-044.md").read_text()


def test_el_sorteo_versionado_no_se_cruza() -> None:
    s = json.loads(rp.SORTEO.read_text(encoding="utf-8"))
    assert {k: len(v) for k, v in s.items()} == {"diseno": 12, "examen": 100, "reserva": 139}
    assert len(set().union(*s.values())) == 251 and "265" in s["diseno"]
