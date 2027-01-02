"""El control del CBCT: qué fallos encuentra, qué cubre, qué lista da y qué deja en el caso.

Los fallos y las series buenas son los del banco (`scripts/benchmark_control_cbct.py`), con otra
semilla. Aquí no se mide nada: se comprueba que sigue funcionando.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import zipfile
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pydicom
import pytest
from agent_orchestrator import PipelineResult
from core_schemas import Modality, ModalityStatus, Provenance, RigidTransform, TwinSnapshot
from ingestion_agents import ArtifactStore, CBCTAgent, synthetic
from ingestion_agents.cbct_agent import _read_series
from scipy.spatial.transform import Rotation
from uos import UOSExportAgent, control, read_manifest, validate
from uos.auditoria import open_for_rewrite, read_fidelity, remove_inference, write_successor
from uos.cobertura import cobertura
from uos.identificadores import EXT_VOLUME_CHECK, EXT_VOLUME_READING
from uos.lectura import (
    ESTADOS,
    GUIA,
    QUIEN,
    REGIONES,
    SIN_MIRAR,
    Marca,
    campo_pequeno,
    de_documento,
    documento,
    hechas,
    junta,
    marca,
)
from uos.manifiesto import AssetKind, Frame
from uos.serie import PARTES, Campo, Problema, Revision, revisa

RAIZ = Path(__file__).resolve().parent.parent


def _script(nombre: str):
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / "scripts" / f"{nombre}.py")
    assert spec and spec.loader
    modulo = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = modulo
    spec.loader.exec_module(modulo)
    return modulo


banco = _script("benchmark_control_cbct")
orden = _script("control_cbct")
cc = _script("caso_completo")
AHORA = datetime(2026, 12, 31, 12, tzinfo=UTC)


@pytest.fixture(scope="module")
def serie(tmp_path_factory) -> Path:
    return banco.escribe(tmp_path_factory.mktemp("cbct") / "serie", banco.EQUIPOS[0], 3)


def _huellas(carpeta: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in carpeta.iterdir()}


def _pon(campo: str, valor):
    """Cambia un campo de la cabecera. Con `...`, lo quita."""
    def cambia(ds) -> None:
        if valor is not ...:
            setattr(ds, campo, valor)
        elif campo in ds:
            delattr(ds, campo)
    return cambia


def _dicho(texto: str) -> str:
    """Lo que se lee en la pantalla, sin los cortes de línea."""
    return " ".join(texto.split())


# ── ¿Sirve la serie? ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("fallo", banco.FALLOS)
def test_cada_fallo_sale_en_su_sitio_solo_y_con_su_consecuencia(serie, fallo, tmp_path):
    fila = banco.puntua(serie, "equipo-a", fallo, 7, tmp_path, con_agente=True)
    assert (fila.encontrado, fila.de_mas, fila.veredicto, fila.consecuencia) == (
        True, [], True, True), fila.dicho


@pytest.mark.parametrize("equipo", banco.EQUIPOS, ids=lambda e: e.nombre)
def test_una_serie_buena_no_da_ningun_aviso(equipo, tmp_path):
    carpeta = banco.escribe(tmp_path / "s", equipo, 11)
    antes = _huellas(carpeta)
    r = revisa(carpeta)
    assert (r.problemas, r.sirve, r.huecos) == ((), "yes", ())
    assert r.cortes == banco.CORTES and r.campo is not None
    assert r.campo.forma == ("cylinder" if equipo.relleno else "box")
    lado = banco.LADO * equipo.pixel
    assert np.allclose([r.campo.ancho_mm, r.campo.fondo_mm, r.campo.alto_mm],
                       [lado, lado, banco.CORTES * equipo.paso], atol=0.5)
    assert _huellas(carpeta) == antes, "el control ha tocado la serie"


# Lo que puede traer estropeado una cabecera: el campo que falta, en blanco, a medias o absurdo.
CABECERAS_RARAS = {
    "ImagePositionPatient": (..., None, [1, 2], [0, 0, 0]),
    "ImageOrientationPatient": (..., None, [1, 0, 0], [0, 1, 0, 1, 0, 0],
                                [0.996, 0.087, 0, -0.087, 0.996, 0]),
    "PixelSpacing": (..., None, [0, 0], [-1, 1], [1]),
    "RescaleSlope": (..., None, 0),
    "RescaleIntercept": (..., None),
    "SliceThickness": (..., None, 0, -1),
    "InstanceNumber": (..., None, 10**9),
    "SeriesInstanceUID": (..., "", "1.2.3"),
    "StudyInstanceUID": (..., "", "1.2.3"),
    "FrameOfReferenceUID": (..., "", "1.2.3"),
    "Modality": (..., "", "MR", "OT", "CT "),
    "NumberOfFrames": (0, 1, 2),
    "SamplesPerPixel": (..., 3),
    "Rows": (0, 39, 41),
    "Columns": (0, 39),
}


def test_dice_que_no_carga_cuando_la_ingesta_no_carga_y_solo_entonces(tmp_path):
    """La verdad la da el `cbct-agent`. Y si la carga mal medida o con cortes vacíos, no es «Sí»."""
    y, x = np.mgrid[:40, :40]
    radio = np.hypot(x - 19.5, y - 19.5)
    plano = np.select([radio < 12, radio < 15, radio < 17], [0.0, 1300.0, 0.0], -1000.0)
    v = np.clip(plano + np.random.default_rng(5).normal(0, 60, (14, 40, 40)), -1000, 3095)
    v[:, radio > 20] = -1000.0
    buena = synthetic.write_dicom_series(tmp_path / "buena", v, (2, 2, 0.5))
    assert revisa(buena).sirve == "yes"
    cortes = [pydicom.dcmread(p) for p in sorted(buena.iterdir())]
    mal = []
    for n, (campo, valor, cuales) in enumerate(
            (campo, valor, cuales) for campo, valores in CABECERAS_RARAS.items()
            for valor in valores for cuales in (range(14), [7], [0])):
        carpeta = tmp_path / str(n)
        carpeta.mkdir()
        for k, corte in enumerate(cortes):
            ds = deepcopy(corte)
            if k in cuales:
                _pon(campo, valor)(ds)
            ds.save_as(carpeta / f"{k:02}.dcm")
        r = revisa(carpeta)
        falla = CBCTAgent(ArtifactStore(tmp_path / "a")).ingest(
            carpeta).ingestion.status is ModalityStatus.FAILED
        dice = "load" in {x for p in r.problemas for x in p.stops}
        if not falla:
            leida = _read_series(carpeta)
            # Un corte vacío en el borde no cuenta: es un campo más corto, y se dice.
            falsa = (np.abs(np.sort(leida.z) - np.arange(14) / 2).max() > 0.5
                     or leida.spacing[0] != 2
                     or np.ptp(leida.volume[1:-1], axis=(1, 2)).min() == 0)
            falla = falsa and r.sirve == "yes"
        if falla != dice:
            mal.append((campo, valor, list(cuales), r.sirve))
    assert mal == []


def test_sin_cortes_lo_dice_y_no_revienta(tmp_path):
    (tmp_path / "otra-cosa.zip").write_bytes(b"x")
    r = revisa(tmp_path)
    assert [p.code for p in r.problemas] == ["no_dicom"] and r.sirve == "no"
    assert r.huella is None, "se ha puesto a leer una carpeta que no es la buena"
    assert "No se puede saber" in control.texto(r, {})


# Un campo que dice medir más de lo que hay. Con esto `pydicom` lanza una excepción suya.
CAMPO_CORTADO = b"\2\0\0\0UL\4\0\0"


def test_un_dicom_sin_imagen_da_un_aviso_y_no_cinco(serie, tmp_path):
    """Una cabecera cortada se lee como vacía, y salía «no dice el píxel», «no dice la altura»…"""
    c = banco.Copia(serie, tmp_path / "s")
    for n, resto in enumerate((b"\xff" * 400, b"", CAMPO_CORTADO)):
        (c.carpeta / f"roto-{n}").write_bytes(b"\0" * 128 + b"DICM" + resto)
    r = revisa(c.carpeta)
    assert [(p.code, p.count) for p in r.problemas] == [("unreadable_files", 3)]


def test_el_fichero_que_sobra_se_nombra_en_la_pantalla_y_en_ningun_otro_sitio(serie, tmp_path):
    """Puede llevar el nombre del paciente. Pero sin decir cuál es, nadie sabe cuál sacar."""
    c = banco.Copia(serie, tmp_path / "s")
    (c.carpeta / "Thumbs.db").write_bytes(b"x" * 300)
    r = revisa(c.carpeta)
    assert "Se llama: Thumbs.db." in control.texto(r, {})
    assert "Thumbs" not in json.dumps(control.informe(r, {}))
    for n in range(6):
        (c.carpeta / f"suelto-{n}").write_bytes(b"x")
    dicho = _dicho(control.texto(revisa(c.carpeta), {}))
    assert "Se llaman: Thumbs.db, " in dicho and "suelto-3, 2 más." in dicho


@pytest.mark.skipif(os.geteuid() == 0, reason="a root no se le niega ningún fichero")
@pytest.mark.parametrize("cual, impide", [
    ("corte", "load"), ("notas.txt", "case"), ("dentro/imagen.dcm", "case")])
def test_un_fichero_sin_permiso_de_lectura_se_dice_y_no_revienta(
        serie, recorre, cual, impide, tmp_path):
    """El caso apunta el hash de todos los ficheros, así que también lo para uno que no es un corte.

    Lo que deja de funcionar lo contestan la ingesta y el exportador de verdad.
    """
    c = banco.Copia(serie, tmp_path / "s")
    ruta = c.rutas[40] if cual == "corte" else c.carpeta / cual
    ruta.parent.mkdir(exist_ok=True)
    ruta.unlink(missing_ok=True)
    ruta.write_bytes(serie.joinpath(c.rutas[40].name).read_bytes())
    ruta.chmod(0)
    r = revisa(c.carpeta)
    assert (r.problemas[0].code, r.problemas[0].stops, r.sirve) == (
        "unreadable_files", (impide,), "no")
    assert f"Se llama: {ruta.relative_to(c.carpeta)}." in _dicho(control.texto(r, {}))
    no_carga = CBCTAgent(ArtifactStore(tmp_path / "a")).ingest(
        c.carpeta).ingestion.status is ModalityStatus.FAILED
    assert no_carga is (impide == "load") and not _exporta(tmp_path / "x", c.carpeta).ok
    # El recorrido se para, como con cualquier otro fichero que no se lee, o sigue si se le pide.
    assert recorre("caso", c.carpeta)[0] == 1
    termina, _, compuerta = recorre("caso", c.carpeta, "--seguir-igual")
    assert termina == 0 and "1 fichero no se puede leer como corte." in compuerta


@pytest.mark.skipif(os.geteuid() == 0, reason="a root no se le niega ningún fichero")
def test_si_no_se_puede_abrir_nada_se_dice_que_puede_ser_el_permiso(serie, tmp_path, request):
    c = banco.Copia(serie, tmp_path / "s")
    c.cambia(lambda ds: None)      # copias de verdad, y no enlaces a la serie de las demás pruebas
    for ruta in c.rutas:
        ruta.chmod(0)
    cerrada = tmp_path / "cerrada"
    cerrada.mkdir(0)
    request.addfinalizer(lambda: cerrada.chmod(0o700))      # si no, pytest no la puede borrar
    for carpeta in (c.carpeta, cerrada):
        r = revisa(carpeta)
        assert [p.code for p in r.problemas] == ["no_dicom"]
        assert "puede que no tengas permiso para abrirlos" in _dicho(control.texto(r, {}))


def _solo_las_primeras(serie: Path, destino: Path, n: int) -> tuple[banco.Copia, list[int]]:
    """Una copia de la que se pueden quitar las últimas imágenes sin que los números lo delaten.

    Casi ningún equipo escribe cuántas tenía la serie. Este las numera de arriba abajo.
    """
    c = banco.Copia(serie, destino)
    c.cambia(_pon("ImagesInAcquisition", ...))
    return c, list(range(len(c) - n))


def test_los_cortes_que_estan_en_una_carpeta_de_dentro_se_dicen(serie, tmp_path):
    """Miraba 60 de 90 y decía «Sí», y la huella era la de las 90 imágenes."""
    c, resto = _solo_las_primeras(serie, tmp_path / "s", 60)
    dentro = c.carpeta / "dentro"
    dentro.mkdir()
    for k in resto:
        c.rutas[k].rename(dentro / c.rutas[k].name)
    r = revisa(c.carpeta)
    assert [(p.code, p.count, p.level) for p in r.problemas] == [
        ("slices_in_subfolder", 30, "limits")]
    assert (r.cortes, r.sirve, r.huella) == (60, "with_limits", revisa(serie).huella)
    assert "En las carpetas de dentro hay 30 cortes más, y no se han mirado." in _dicho(
        control.texto(r, {}))


@pytest.mark.parametrize("mueve", [0.2, 0.9])
def test_un_corte_movido_es_uno_mal_puesto_y_no_uno_que_falta(serie, mueve, tmp_path):
    """Aunque deje al lado un paso casi doble, que solo parece un hueco."""
    c = banco.Copia(serie, tmp_path / "s")
    x, y, z = (float(v) for v in c.lee(40).ImagePositionPatient)
    c.cambia(_pon("ImagePositionPatient", [x, y, z + mueve * c.paso]), [40])
    assert [(p.code, p.count) for p in revisa(c.carpeta).problemas] == [("irregular_spacing", 2)]


@pytest.mark.parametrize("equipo", [banco.EQUIPOS[0], banco.EQUIPOS[3]], ids=lambda e: e.nombre)
@pytest.mark.parametrize("cuales, donde", [
    (range(12), "por debajo del corte más bajo"),
    (range(78, 90), "por encima del corte más alto")])
def test_dice_por_que_extremo_faltan_cortes(equipo, cuales, donde, tmp_path):
    """Unos equipos numeran de arriba abajo y otros al revés."""
    c = banco.Copia(banco.escribe(tmp_path / "o", equipo, 3), tmp_path / "s")
    c.cambia(_pon("ImagesInAcquisition", len(c)))
    c.quita(cuales)
    problema, = revisa(c.carpeta).problemas
    assert donde in problema.message and problema.count == 12
    assert problema.level == "limits", "tiene que llegar a la compuerta"


def test_un_solo_corte_no_es_una_serie(serie, tmp_path):
    c = banco.Copia(serie, tmp_path / "s")
    c.quita([k for k in range(len(c)) if k != 40])
    r = revisa(c.carpeta)
    assert ([p.code for p in r.problemas], r.sirve) == (["single_slice"], "no")


def test_lo_mas_grave_sale_lo_primero(serie, tmp_path):
    c = banco.Copia(serie, tmp_path / "s")
    for campo, valor in (("ImageOrientationPatient", ...), ("ImagePositionPatient", ...),
                         ("PatientName", "Apellido^Nombre")):
        c.cambia(_pon(campo, valor))
    assert [(p.code, p.level) for p in revisa(c.carpeta).problemas] == [
        ("no_position", "unusable"), ("no_orientation", "limits"), ("patient_data", "note")]


def test_ni_la_matriz_ni_el_pixel_tienen_que_ser_cuadrados(tmp_path):
    """Con todo cuadrado y el origen en la diagonal, confundir filas y columnas no se nota."""
    c = banco.Copia(banco.escribe(tmp_path / "o", banco.EQUIPOS[4], 3), tmp_path / "s")

    def recorta(ds) -> None:
        ds.PixelData, ds.Rows = ds.pixel_array[:150].tobytes(), 150
        ds.PixelSpacing = [0.6, 0.5]      # primero el alto y luego el ancho
        ds.ImagePositionPatient = [10.0, -50.0, ds.ImagePositionPatient[2]]
    c.cambia(recorta)
    r = revisa(c.carpeta)
    assert (r.matriz, r.voxel_mm) == ((180, 150), pytest.approx((0.5, 0.6, 0.25)))
    assert r.campo is not None and r.campo.forma == "box"
    assert r.campo.x_mm == pytest.approx((9.75, 99.75))
    assert r.campo.y_mm == pytest.approx((-50.3, 39.7))


def test_los_huecos_son_la_zona_sin_imagen_y_no_los_cortes_que_la_rodean(serie, tmp_path):
    """Con cortes de 0,25 mm, si faltan el 40, 41 y 42 lo que no se ve mide 0,75 mm, no 1."""
    c = banco.Copia(serie, tmp_path / "s")
    c.quita([40, 41, 42])
    c.grises(lambda g: np.full_like(g, -1000), [60, 61])
    r = revisa(c.carpeta)
    assert np.allclose(r.huecos, [
        (c.z[40] - 0.125, c.z[42] + 0.125), (c.z[60] - 0.125, c.z[61] + 0.125)])
    faltan = next(p for p in control.revisado(r)["problems"] if p["code"] == "missing_slices")
    assert np.allclose(faltan["heights_mm"], [[c.altura(39), c.altura(43)]])
    dicho = _dicho(control.texto(r, {}))
    assert ("Faltan 3 cortes entre 9,8 y 10,8 mm de altura. Lo que haya ahí no sale en ninguna "
            "imagen. El tramo más largo sin huecos va de 10,8 a 22,2 mm. Pide la exportación "
            "completa. Irá peor: encajar el escaneo de la boca con el CBCT; separar los dientes en "
            "el CBCT.") in dicho


def test_los_cortes_vacios_del_borde_se_dicen_pero_no_estropean_la_serie(serie, tmp_path):
    """Hay equipos que escriben vacíos los últimos cortes. El campo mide eso menos."""
    c = banco.Copia(serie, tmp_path / "s")
    c.grises(lambda g: np.full_like(g, -1000), range(banco.CORTES - 3, banco.CORTES))
    r = revisa(c.carpeta)
    assert [(p.code, p.count, p.level) for p in r.problemas] == [("blank_ends", 3, "note")]
    assert (r.sirve, r.huecos) == ("yes", ()) and r.campo is not None
    assert r.campo.alto_mm == pytest.approx((banco.CORTES - 3) * 0.25)
    # Unos pocos son normales; media serie en blanco, no.
    c.grises(lambda g: np.full_like(g, -1000), range(45, banco.CORTES))
    r = revisa(c.carpeta)
    assert [(p.code, p.count, p.level) for p in r.problemas] == [("blank_ends", 45, "limits")]
    assert r.campo is not None and r.campo.alto_mm == pytest.approx(45 * 0.25)


def test_un_corte_con_la_escala_de_grises_a_cero_es_un_corte_en_blanco(serie, tmp_path):
    """La ingesta lo carga, y aunque el fichero traiga imagen, ahí no se ve nada."""
    c = banco.Copia(serie, tmp_path / "s")
    c.cambia(_pon("RescaleSlope", 0), [40])
    assert [(p.code, p.count) for p in revisa(c.carpeta).problemas] == [("blank_slices", 1)]


@pytest.mark.parametrize("problema, sirve, responde, consecuencia", [
    ({"stops": ("load",)}, "no", "No", "No funcionará nada: el proyecto no puede cargarla."),
    ({"stops": ("measures",)}, "no", "No", "No funcionará: medir sobre el CBCT."),
    ({"stops": ("segmentation",)}, "with_limits", "Solo en parte",
     "No funcionará: separar los dientes en el CBCT."),
    ({"weakens": ("measures",)}, "with_limits", "Solo en parte", "Irá peor: medir sobre el CBCT."),
    ({"dudoso": True}, "with_limits", "Solo en parte", ""),
    ({"stops": ("case_volume",)}, "yes", "Sí",
     "No funcionará: dejar constancia del CBCT en el fichero del caso (.uos)."),
    ({}, "yes", "Sí", "")])
def test_si_sirve_se_dice_igual_en_la_pantalla_y_en_el_json(
        problema, sirve, responde, consecuencia):
    r = Revision((Problema("x", "Pasa esto.", "Haz esto.", **problema), Problema("y", "", "")))
    assert (r.sirve, control.informe(r, {})["check"]["usable"]) == (sirve, sirve)
    texto = control.texto(r, {})
    assert f"¿SIRVE LA SERIE?  {responde}\n" in texto
    assert f"Pasa esto. Haz esto. {consecuencia}".strip() in _dicho(texto)


def test_cada_parte_que_se_nombra_tiene_su_frase(serie, tmp_path):
    """Lo que un problema dice que falla lo tiene que poder leer un dentista."""
    for n, (nombre, siembra) in enumerate(banco.FALLOS.items()):
        c = banco.Copia(serie, tmp_path / str(n))
        siembra(c, np.random.default_rng(n))
        for p in revisa(c.carpeta).problemas:
            assert {*p.stops, *p.weakens} <= set(PARTES), nombre
            assert p.message.endswith(".") and p.advice.endswith("."), nombre
            assert not re.search(r"\d\.\d", p.message + p.advice), f"{nombre}: decimales con punto"


def test_ni_el_texto_ni_el_json_identifican_a_nadie(serie, tmp_path):
    c = banco.Copia(serie, tmp_path / "Apellido Nombre")

    def firma(ds) -> None:
        ds.PatientName, ds.PatientID, ds.InstitutionName = "Apellido^Nombre", "HC-4471", "Clinica X"
    c.cambia(firma)
    ds = c.lee(0)
    r = revisa(c.carpeta)
    informe = control.informe(r, {})
    todo = control.texto(r, {}) + json.dumps(informe, ensure_ascii=False)
    for dato in ("Apellido", "Nombre", "HC-4471", "Clinica X", str(tmp_path),
                 ds.SeriesInstanceUID, ds.StudyInstanceUID, ds.FrameOfReferenceUID):
        assert dato not in todo
    assert informe["identifying_tags"] == ["InstitutionName", "PatientName"] and r.sirve == "yes"


def test_la_huella_es_de_las_imagenes_y_no_de_los_ficheros(serie, tmp_path):
    entera = revisa(serie).huella
    c = banco.Copia(serie, tmp_path / "otros-nombres")
    c.cambia(_pon("PatientName", "Apellido^Nombre"))
    c.rutas[0].rename(c.carpeta / "zzz.dcm")
    (c.carpeta / "DICOMDIR").write_bytes(b"\0" * 200)
    assert revisa(c.carpeta).huella == entera is not None
    for n, cambia in enumerate((lambda c: c.quita([89]),
                                lambda c: c.grises(lambda g: np.maximum(g, -999), [40]))):
        c = banco.Copia(serie, tmp_path / str(n))
        cambia(c)
        assert revisa(c.carpeta).huella not in (entera, None)


# ── ¿Qué cubre? ───────────────────────────────────────────────────────────────────────────

def _escaneo() -> tuple[np.ndarray, np.ndarray]:
    """La arcada superior del caso sintético, sin girar: coronas hacia abajo y encía encima."""
    puntos, codigos = [], []
    partes = [p for p in synthetic._arch_parts(synthetic.upper_arch_codes()) if p[2]]
    for (centro, radios, _), codigo in zip(partes, synthetic.upper_arch_codes(), strict=True):
        pos, _ = synthetic._ellipsoid(centro, radios)
        corona = pos[pos[:, 2] <= centro[2]]
        puntos += [corona, corona + [0.0, 0.0, 9.0]]
        codigos += [np.full(len(corona), int(codigo)), np.zeros(len(corona), dtype=int)]
    return np.vstack(puntos), np.concatenate(codigos)


V, FDI = _escaneo()
ABAJO = float(V[FDI > 0][:, 2].min())


def _por_diente(campo: Campo, huecos=(), etiquetas=FDI) -> dict:
    return {p.fdi: p for p in cobertura(campo, huecos, V, etiquetas)}


def _caja(abajo: float, arriba: float, medio: float = 80.0) -> Campo:
    return Campo("box", (-medio, medio), (-medio, medio), (abajo, arriba))


def test_dentro_a_medias_y_fuera():
    # La mitad derecha del paciente, que en DICOM es la de las x negativas.
    campo = Campo("box", (-50, 0), (-40, 40), (ABAJO - 2, ABAJO + 60))
    piezas = _por_diente(campo)
    assert piezas[18].corona == "inside" and piezas[28].corona == "outside"
    for fdi in (18, 28):
        corona = V[FDI == fdi]
        lo, hi = np.array([campo.x_mm, campo.y_mm, campo.z_mm]).T
        assert piezas[fdi].borde_mm == pytest.approx(min((corona - lo).min(), (hi - corona).min()))
    assert piezas[28].borde_mm < 0 < piezas[18].borde_mm
    assert {p.corona for p in _por_diente(_caja(ABAJO + 2, ABAJO + 60, 50)).values()} == {"partly"}


@pytest.mark.parametrize("fdi, corto, largo", [
    (11, 16.0, 27.0), (13, 20.0, 32.5), (14, 16.0, 27.0), (16, 14.0, 24.0)])
def test_el_apice_solo_se_dice_cuando_ninguna_posicion_posible_lo_contradice(fdi, corto, largo):
    """Los largos son los de las tablas de Black, y la raíz se puede inclinar hasta 30 grados."""
    punta = float(V[FDI == fdi][:, 2].min())

    def apice(alto: float) -> str:
        return _por_diente(_caja(ABAJO - 5, punta + alto))[fdi].apice
    menos = corto * np.cos(np.radians(30))
    assert apice(menos - 1) == "outside"
    assert apice(menos + 0.5) == apice(largo - 0.5) == "unknown"
    assert apice(largo + 0.5) == "inside"


def test_si_faltan_cortes_donde_puede_estar_el_apice_no_se_sabe_si_se_ve():
    """Pasó en la revisión: 49 cortes de menos, y los 16 ápices salían «dentro»."""
    campo = _caja(ABAJO - 5, ABAJO + 45)

    def apices(*huecos: tuple[float, float], campo: Campo = campo) -> set[str]:
        return {p.apice for p in _por_diente(campo, huecos).values()}
    assert apices((ABAJO + 2, ABAJO + 4), (ABAJO + 40, ABAJO + 42)) == {"inside"}
    assert apices((ABAJO + 20, ABAJO + 20.25)) == {"unknown"}
    assert apices((ABAJO + 2, ABAJO + 4), campo=_caja(ABAJO - 5, ABAJO + 5)) == {"outside"}


def test_la_mandibula_da_lo_mismo_que_el_maxilar_en_el_espejo():
    """Muerde hacia el otro lado: si se confundiera, el ápice se buscaría fuera de la encía."""
    def dicho(z: int, fdi: np.ndarray) -> list[tuple]:
        alturas = sorted((z * (ABAJO - 5), z * (ABAJO + 26)))
        campo = Campo("box", (-28, 60), (-40, 40), (alturas[0], alturas[1]))
        return sorted((p.fdi % 10, p.fdi // 10 in (1, 4), p.corona, p.apice, round(p.borde_mm, 6))
                      for p in cobertura(campo, (), V * [1, 1, z], fdi))
    maxilar = dicho(1, FDI)
    assert dicho(-1, np.where(FDI > 20, FDI + 10, np.where(FDI > 0, FDI + 30, 0))) == maxilar
    assert {(corona, apice) for _, _, corona, apice, _ in maxilar} >= {
        ("inside", "inside"), ("inside", "unknown"), ("partly", "unknown")}


def test_sin_tabla_o_sin_saber_hacia_donde_muerde_el_apice_no_se_sabe():
    """Un diente de leche, un número que no existe o media arcada. Y ninguno revienta."""
    campo = _caja(ABAJO - 5, ABAJO + 40)
    for raro in (54, 19):
        apices = {fdi: p.apice for fdi, p in _por_diente(
            campo, etiquetas=np.where(FDI == 14, raro, FDI)).items()}
        assert apices.pop(raro) == "unknown" and set(apices.values()) == {"inside"}
    derecha = FDI // 10 != 2
    assert {p.apice for p in cobertura(campo, (), V[derecha], FDI[derecha])} == {"unknown"}


def test_cuanta_corona_se_queda_sin_cortes():
    campo = _caja(ABAJO - 5, ABAJO + 40)
    alto = float(np.ptp(V[FDI == 11][:, 2]))
    huecos = [(ABAJO - 4, ABAJO - 3), (ABAJO + 1, ABAJO + 1.75), (ABAJO + 2, ABAJO + 2.5)]
    assert _por_diente(campo, huecos)[11].sin_cortes_mm == pytest.approx(0.75 + 0.5)
    assert _por_diente(campo, [(-1e3, 1e3)])[11].sin_cortes_mm == pytest.approx(alto)


# ── ¿Qué hay que mirar? ───────────────────────────────────────────────────────────────────

# Lo que dice la guía, copiado del PDF (pp. 2 y 3). La lista no puede tener nada que no salga aquí.
PEQUENO = ("the teeth, their supporting structures, the mandible and the maxilla up to the floor "
           "of the nose")
GRANDE = ("intracranial structures, the base of the skull, the temporomandibular joint, the "
          "paranasal sinuses, the cervical spine, the neck and the airway spaces")
# Y cómo se lee cada una, al lado de lo que traduce.
EN_ESPANOL = {
    "the teeth": "Dientes",
    "their supporting structures": "Soporte de los dientes (nivel del hueso y zona de los ápices)",
    "the mandible": "Mandíbula",
    "the maxilla up to the floor of the nose": "Maxilar, hasta el suelo de las fosas nasales",
    "the temporomandibular joint": "Articulación temporomandibular (ATM) *",
    "the paranasal sinuses": "Senos paranasales *",
    "the airway spaces": "Vía aérea *",
    "the base of the skull": "Base del cráneo *",
    "intracranial structures": "Interior del cráneo *",
    "the cervical spine": "Columna cervical *",
    "the neck": "Cuello *",
}


def test_la_lista_es_la_de_la_guia_ni_mas_ni_menos():
    for especialista, frase in ((False, PEQUENO), (True, GRANDE)):
        terminos = [r.en_la_guia for r in REGIONES.values() if r.especialista is especialista]
        assert all(t in frase for t in terminos)
        resto = frase
        for t in sorted(terminos, key=len, reverse=True):
            resto = resto.replace(t, "")
        assert set(re.findall(r"\w+", resto)) <= {"and"}, "la guía nombra algo que falta aquí"
    assert {r.en_la_guia: control.en_pantalla(id_) for id_, r in REGIONES.items()} == EN_ESPANOL
    assert GUIA["url"].startswith("https://") and "entire field of view" in GUIA["rule"]


def test_las_que_piden_un_especialista_lo_dicen_en_la_pantalla_y_en_el_json():
    texto = control.texto(Revision(()), {})
    assert texto.count(" *:") == 7
    assert "* La norma pide formación de especialista para informar de estas regiones." in texto
    assert sum(r["needs_specialist"] for r in documento({}, None)["regions"]) == 7


def test_todas_empiezan_sin_mirar_y_no_hay_donde_escribir_un_hallazgo():
    doc = documento({}, "huella")
    assert {r["state"] for r in doc["regions"]} == {SIN_MIRAR}
    assert {k for r in doc["regions"] for k in r} == {
        "region", "guideline_term", "needs_specialist", "state", "by", "at"}
    assert set(doc["states"]) == set(ESTADOS) and doc["images_sha256"] == "huella"


def test_solo_una_persona_marca_y_solo_lo_que_esta_en_la_lista():
    hecha = marca({}, "airway_spaces", "reviewed", "dentist", AHORA)
    assert hecha == {"airway_spaces": Marca("reviewed", "dentist", AHORA)}
    for region, estado, quien, cuando in (
            ("airway_spaces", "reviewed", "auto:modelo", AHORA),
            ("airway_spaces", SIN_MIRAR, "auto:modelo", AHORA),
            ("airway_spaces", "normal", "dentist", AHORA), ("lesion", "reviewed", "dentist", AHORA),
            ("airway_spaces", "reviewed", "dentist", AHORA.replace(tzinfo=None))):
        with pytest.raises(ValueError):
            marca({}, region, estado, quien, cuando)


def test_una_lista_que_no_se_entiende_no_se_lee_como_vacia():
    bien = documento(marca({}, "teeth", "reviewed", "dentist", AHORA), None)
    sin_firma = [{**r, "by": None} for r in bien["regions"]]
    for mal, dice in (({"schema": "uos-volume-reading/2.0"}, "no conozco"),
                      ({"regions": sin_firma}, "solo una persona"),
                      ({"regions": [{"region": "teeth"}]}, "mal escrita")):
        with pytest.raises(ValueError, match=dice):
            de_documento({**bien, **mal})


def test_manda_lo_ultimo_que_se_dijo_aunque_sea_desmarcar():
    antes = marca({}, "teeth", "reviewed", "dentist", AHORA)
    despues = marca({}, "teeth", "not_assessable", "radiologist", AHORA + timedelta(days=9))
    assert junta(antes, despues) == junta(despues, antes) == despues
    quitada = marca(antes, "teeth", SIN_MIRAR, "dentist", AHORA + timedelta(seconds=1))
    assert junta(quitada, antes) == quitada and hechas(quitada) == 0
    # Y desmarcar sobrevive a guardarse: si no, volvería la de antes.
    assert de_documento(json.loads(json.dumps(documento(quitada, None)))) == quitada


def test_cada_marca_sale_con_su_texto():
    lectura = {"teeth": Marca("reviewed", "dentist", AHORA),
               "neck": Marca("not_in_field", "radiologist", AHORA),
               "airway_spaces": Marca("not_assessable", "dentist", AHORA),
               "mandible": Marca(SIN_MIRAR, "dentist", AHORA)}
    lineas = control.texto(Revision(()), lectura).splitlines()
    assert "3. ¿QUÉ HAY QUE MIRAR?  Hechas 3 de 11" in lineas
    for linea in ("[x] Dientes: mirada (dentista, 31/12/2026)", "[ ] Mandíbula: sin mirar",
                  "[–] Cuello *: fuera del campo (radiólogo, 31/12/2026)",
                  "[!] Vía aérea *: no se puede valorar con esta imagen (dentista, 31/12/2026)"):
        assert f"   {linea}" in lineas


def test_las_marcas_valen_para_las_imagenes_que_se_miraron():
    r = Revision((), clave="abc", huella="imagenes")
    doc = documento(marca({}, "teeth", "reviewed", "dentist", AHORA), "imagenes")
    assert control.retoma(doc, r) == ({"teeth": Marca("reviewed", "dentist", AHORA)}, None)
    for otra, por_que in ((replace(r, huella="otras"), "no son las mismas"),
                          (replace(r, huella=None), "no son las mismas"),
                          (replace(r, clave=None), "no traen identificador")):
        lectura, aviso = control.retoma(doc, otra)
        assert lectura == {} and aviso and "1 región" in aviso and por_que in aviso
        assert control.retoma(documento({}, "imagenes"), otra) == ({}, None), "no se pierde nada"


def test_un_campo_es_pequeno_por_su_altura():
    """Como en la guía. 320 cortes de 0,2515 mm miden 80,5: es un equipo de 8 cm, no uno mayor."""
    assert campo_pequeno(80.5) and not campo_pequeno(90)
    for alto, pequeno in ((60, True), (90, False)):
        r = Revision((), campo=Campo("cylinder", (0, 160), (0, 160), (0, alto)))
        assert control.revisado(r)["field"]["height_8_cm_or_less"] is pequeno
        texto = control.texto(r, {})
        # Las de campo grande pasan al final, pero siguen en la lista y sin darse por hechas.
        assert ("campo de 8 cm de alto o menos" in texto) is pequeno
        assert texto.count(": sin mirar") == len(REGIONES)
    assert texto.index("Articulación") < texto.index("Vía aérea")


def test_la_norma_define_los_dos_ficheros_campo_a_campo():
    """Sus esquemas no están publicados, y otro lector solo tiene las tablas de la §12.1."""
    norma = (RAIZ / "docs/spec/uos-format-spec-v0.4.tex").read_text("utf-8").replace("\\_", "_")
    r = Revision((Problema("blank_ends", "Qué pasa.", "Qué hacer."),),
                 campo=Campo("box", (0, 1), (0, 1), (0, 1)))

    def nombres(tex: str) -> list[str]:
        return re.findall(r"\\code\{(\w+)\}", tex)

    for doc, listas in (
            (control.revisado(r), {"stops": PARTES}),
            (documento({}, None), {"region": REGIONES, "state": ESTADOS, "by": QUIEN})):
        tabla, _, despues = norma.partition(f"\\code{{{doc['schema']}}}:\n")[2].partition(
            r"\end{longtable}")
        filas = re.findall(r"^((?:\\quad)?\\code\{[^&]*) & [^&]* & (.*?)\\\\$", tabla, re.M | re.S)
        lleva: list[str] = []
        for campo, valor in doc.items():
            lleva.append(campo)
            if campo in ("problems", "field", "regions"):
                lleva += valor[0] if isinstance(valor, list) else valor
        assert [x for fila, _ in filas for x in nombres(fila)] == lleva
        dice = {nombres(fila)[0]: nombres(que) for fila, que in filas}
        for campo, valores in listas.items():
            assert dice[campo] == list(valores)
        if "problems" in doc:
            codigo = (RAIZ / "packages/uos/src/uos/serie.py").read_text("utf-8")
            # Los dos de la numeración salen de un bucle, y por eso faltaban en la norma.
            assert nombres(despues.split("is one of these:")[1].split("\n\n")[0]) == sorted(
                set(re.findall(r'(?:Problema\(\s*|^        \()"(\w+)"', codigo, re.M)))


# ── La orden y el caso ────────────────────────────────────────────────────────────────────

# Del escáner al CBCT, para que la arcada caiga sobre los dientes que hay dibujados en la serie.
E = banco.EQUIPOS[0]
MEDIO = (banco.LADO - 1) / 2 * E.pixel
EN_EL_CBCT = V + [E.origen[0] + MEDIO, E.origen[1] + MEDIO - 11,
                  E.corte_mas_bajo + 5 + banco.CORTES * E.paso / 2]
# El escáner no comparte ejes con el CBCT. Sin giro, llevarlo del revés daría lo mismo.
GIRO, MUEVE = Rotation.from_euler("zx", [40, 15], degrees=True), np.array([5.0, -3.0, 20.0])


class _Almacen:
    def load(self, _ref):
        n = len(V) - len(V) % 3
        return {"positions": GIRO.inv().apply(EN_EL_CBCT - MUEVE),
                "faces": np.arange(n, dtype=np.int32).reshape(-1, 3)}


def _snapshot(mueve: float = 0.0) -> TwinSnapshot:
    x, y, z, w = GIRO.as_quat()
    return TwinSnapshot(
        acquisition_id="acq-1", timestamp=AHORA, gaussian_field_ref="sha256:0", n_primitives=1,
        surface_ref="sha256:malla", provenance=Provenance(
            source_file="x", modality=Modality.CBCT, agent="a@0", transform=RigidTransform(
                rotation=(w, x, y, z), translation=tuple(MUEVE + mueve), rms_mm=0.6)))


def _exporta(destino: Path, serie: Path, etiquetas=FDI, mueve: float = 0.0):
    malla = destino.with_suffix(".stl")
    malla.write_bytes(b"\0" * 80 + (0).to_bytes(4, "little"))
    return UOSExportAgent(_Almacen()).export(
        _snapshot(mueve), destino, pseudonimo="P-1", malla=malla, cbct=serie,
        etiquetas_ios=etiquetas, registrador="auto:registro@1.0")


@pytest.fixture(scope="module")
def caso(serie, tmp_path_factory) -> Path:
    salida = _exporta(tmp_path_factory.mktemp("caso") / "caso", serie)
    assert salida.ok and validate(salida.path).valid, salida.detail
    return salida.path


@pytest.fixture(scope="module")
def comprobado(serie, caso, tmp_path_factory) -> Path:
    """El mismo caso, cuando una persona ya ha mirado que el escaneo encaja."""
    nuevo = tmp_path_factory.mktemp("comprobado") / "caso.uos"
    assert orden.main([str(serie), "--caso", str(caso), "--encaja", "si", "--soy", "dentista",
                       "--escribe-caso", str(nuevo)]) == 0
    return nuevo


def _con_registro(caso: Path, destino: Path, **cambia) -> Path:
    """El caso con otros datos en sus registros, como si los hubiera escrito otro programa."""
    manifiesto, contenido = open_for_rewrite(caso)
    for g in manifiesto.registrations:
        for campo, valor in cambia.items():
            setattr(g, campo, valor)
    return write_successor(caso, destino, manifiesto, contenido, note="prueba")


def _marcadas(guardado: Path) -> dict[str, tuple[str, str]]:
    lectura = de_documento(json.loads(guardado.read_text())["reading"])
    return {region: (m.estado, m.quien) for region, m in lectura.items()}


def test_lo_que_dice_del_fichero_del_caso_es_lo_que_hace_el_exportador(serie, tmp_path):
    """`no_frame` y `patient_data` anuncian qué pasa al exportar. Aquí se exporta de verdad."""
    def exporta(n: str, cambia, cuales=None) -> tuple[list[tuple[str, ...]], bool]:
        c = banco.Copia(serie, tmp_path / n)
        c.cambia(cambia, cuales)
        salida = _exporta(tmp_path / f"{n}-caso", c.carpeta)
        assert salida.ok, salida.detail
        return [p.stops for p in revisa(c.carpeta).problemas], any(
            a.kind is AssetKind.VOLUME for a in read_manifest(salida.path).assets)

    se_queda_fuera = ([("case_volume",)], False)
    sin_marco = _pon("FrameOfReferenceUID", ...)
    assert exporta("sin-marco", sin_marco) == se_queda_fuera
    assert exporta("con-nombre", _pon("PatientName", "Apellido^Nombre")) == se_queda_fuera
    # Basta con que un corte lo traiga.
    assert exporta("casi-sin-marco", sin_marco, range(1, banco.CORTES)) == ([], True)


def test_la_orden_sin_caso_dice_solo_lo_que_puede_saber(serie, capsys):
    assert orden.main([str(serie)]) == 0
    dicho = _dicho(capsys.readouterr().out)
    assert "¿SIRVE LA SERIE? Sí" in dicho
    assert "Un cilindro de 9,0 cm de ancho y 2,2 cm de alto" in dicho
    assert "Qué dientes entran no se sabe: hace falta el caso" in dicho
    assert "Hechas 0 de 11" in dicho
    assert "No dice si la imagen basta para diagnosticar ni si hay algo que tratar." in dicho


def test_de_los_dientes_no_dice_nada_hasta_que_alguien_mira_el_encaje(
        serie, caso, comprobado, tmp_path, capsys):
    """El error que guarda el registro es de 0,6 mm también cuando el escaneo está a 33."""
    guardado = tmp_path / "control.json"

    def dice(uos: Path) -> tuple[str, dict]:
        guardado.unlink(missing_ok=True)
        assert orden.main([str(serie), "--caso", str(uos), "--json", str(guardado)]) == 0
        return _dicho(capsys.readouterr().out), json.loads(guardado.read_text())["coverage"]
    dicho, cubre = dice(caso)
    assert "Qué dientes entran no se sabe: no consta que nadie haya comprobado" in dicho
    assert "Corona" not in dicho and cubre["teeth"] is None and cubre["unknown_because"]
    assert cubre["pose"] == {
        "rms_error_mm": 0.6, "target_registration_error_mm": None, "reviewed": False}

    dicho, cubre = dice(comprobado)
    assert "De los 16 dientes del escaneo, todos tienen la corona dentro" in dicho
    assert ("El número de cada diente lo puso un modelo. Que el escaneo está en su sitio lo ha "
            "comprobado una persona. El ápice no se ha medido") in dicho
    # Y el escaneo tiene que caer donde están los dientes de la serie.
    esperado = cobertura(revisa(serie).campo, (), EN_EL_CBCT, FDI)
    assert [(d["fdi"], d["crown"], d["apex_estimate"]) for d in cubre["teeth"]] == [
        (p.fdi, p.corona, p.apice) for p in esperado]
    assert np.allclose([d["edge_mm"] for d in cubre["teeth"]],
                       [p.borde_mm for p in esperado], atol=0.06)

    # Y quien lo dijo puede retirarlo.
    assert {g.verified_by for g in read_manifest(comprobado).registrations} == {"dentist"}
    otro = tmp_path / "otro.uos"
    assert orden.main([str(serie), "--caso", str(comprobado), "--encaja", "no", "--soy",
                       "radiologo", "--escribe-caso", str(otro)]) == 0
    assert "Corona" not in capsys.readouterr().out
    assert {g.verified_by for g in read_manifest(otro).registrations} == {None}


@pytest.mark.parametrize("registro, dice", [
    ({"verified_by": "auto:comprobador@1.0"}, "no consta que nadie haya comprobado"),
    ({"verified_by": " "}, "no consta que nadie haya comprobado"),
    ({"verified_by": "user:pedro"}, "lo ha comprobado una persona"),
    ({"target_registration_error_mm": 1.5}, "medido con puntos, es de 1,5 mm"),
    ({"target_registration_error_mm": 1.6}, "mal encajado en este CBCT, con 1,6 mm"),
    # Un error medido manda sobre lo que a alguien le pareció.
    ({"target_registration_error_mm": 1.6, "verified_by": "user:pedro"}, "mal encajado"),
    ({"target_registration_error_mm": -1.0}, "mal encajado")])
def test_quien_puede_decir_que_un_encaje_vale(serie, caso, registro, dice, tmp_path, capsys):
    otro = _con_registro(caso, tmp_path / "otro.uos", **registro)
    assert orden.main([str(serie), "--caso", str(otro)]) == 0
    dicho = _dicho(capsys.readouterr().out)
    assert dice in dicho and ("no se sabe:" in dicho) is ("Diente Corona" not in dicho)


def test_un_encaje_son_dos_uniones_y_las_de_otro_cbct_no_se_tocan(caso):
    """El campo gaussiano va centrado, así que el exportador escribe otra unión para él."""
    manifiesto, _ = open_for_rewrite(caso)
    union, = manifiesto.registrations
    marco = union.source_frame
    manifiesto.registrations += [
        union.model_copy(update={"id": id_, "source_frame": de})
        for id_, de in (("reg.campo", f"{marco}.centered"), ("reg.otro", f"{marco}2"))]
    control.comprueba_encaje(manifiesto, marco, "dentist")
    assert [g.verified_by for g in manifiesto.registrations] == ["dentist", "dentist", None]
    with pytest.raises(ValueError, match="no hay qué comprobar"):
        control.comprueba_encaje(manifiesto, "frame.ct_009", "dentist")


def test_mirar_la_boca_no_firma_el_escaneo_de_la_cara(serie, caso, tmp_path):
    """Aunque los dos encajen en el mismo CBCT y con la misma matriz: puede ser la identidad."""
    manifiesto, contenido = open_for_rewrite(caso)
    boca, = manifiesto.registrations
    manifiesto.frames.append(Frame(id="frame.face"))
    manifiesto.registrations.append(boca.model_copy(update={
        "id": "reg.cara", "source_frame": "frame.face", "target_frame": boca.source_frame}))
    con_cara = write_successor(caso, tmp_path / "cara.uos", manifiesto, contenido, note="prueba")

    def firmas() -> dict[str, str | None]:
        return {g.id: g.verified_by for g in read_manifest(con_cara).registrations}
    en_el_sitio = [str(serie), "--caso", str(con_cara), "--escribe-caso", str(con_cara)]
    assert orden.main([*en_el_sitio, "--encaja", "si", "--soy", "dentista"]) == 0
    assert firmas() == {boca.id: "dentist", "reg.cara": None}
    # Ni al revés: quitar la de la boca deja la de la cara como estaba.
    _con_registro(con_cara, con_cara, verified_by="user:pedro")
    assert orden.main([*en_el_sitio, "--encaja", "no", "--soy", "dentista"]) == 0
    assert firmas() == {boca.id: None, "reg.cara": "user:pedro"}


def test_sin_dientes_numerados_se_dice_y_se_puede_marcar_igual(serie, tmp_path, capsys):
    """Un caso exportado sin `--fdi` también tiene CBCT, y alguien lo tiene que mirar."""
    sin_numeros, nuevo = _exporta(tmp_path / "x", serie, etiquetas=None).path, tmp_path / "n.uos"
    assert orden.main([str(serie), "--caso", str(sin_numeros), "--encaja", "si", "--marca",
                       "teeth=reviewed", "--soy", "dentista", "--escribe-caso", str(nuevo)]) == 0
    assert "no trae numerados los dientes del escaneo" in _dicho(capsys.readouterr().out)
    assert hechas(control.lo_anterior(nuevo, revisa(serie))[0]) == 1


def _sin_tres_cortes(serie: Path, destino: Path, altura: float) -> Path:
    """La serie sin tres cortes, a `altura` milímetros del borde de los caninos."""
    c = banco.Copia(serie, destino)
    borde = EN_EL_CBCT[FDI > 0][:, 2].min()
    c.quita(np.flatnonzero(np.abs(c.z - (borde + altura)) < 0.4).tolist())
    return c.carpeta


@pytest.mark.parametrize("altura, dice", [
    # Los caninos del caso sintético asoman 1 mm más que los demás.
    (0.6, "Faltan cortes a la altura de estas coronas: 13, 23. Ahí el volumen no se ve."),
    (3.0, "Faltan cortes a la altura de todas las coronas. Ahí el volumen no se ve.")])
def test_los_cortes_que_faltan_se_dicen_por_la_corona_a_la_que_afectan(
        serie, tmp_path, capsys, altura, dice):
    carpeta = _sin_tres_cortes(serie, tmp_path / "s", altura)
    uos = _con_registro(_exporta(tmp_path / "x", carpeta).path, tmp_path / "caso.uos",
                        verified_by="dentist")
    assert orden.main([str(carpeta), "--caso", str(uos)]) == 0
    dicho = capsys.readouterr().out
    assert "Faltan 3 cortes entre" in dicho and dice in dicho


def test_una_corona_que_se_sale_se_dice_sin_numeros_negativos(serie):
    r = revisa(serie)
    assert r.campo is not None
    piezas = cobertura(r.campo, (), EN_EL_CBCT + [15.0, 0.0, 0.0], FDI)
    pose = {"rms_error_mm": 0.6, "target_registration_error_mm": None, "reviewed": True}
    texto = control.texto(r, {}, piezas, pose)
    assert "no tienen la corona entera dentro: 27, 28" in texto
    assert re.search(r"28 +a medias .* mm fuera", texto) and "-" not in texto.split("3. ¿")[0]


def test_marcar_guardar_y_seguir_otro_dia(serie, caso, tmp_path, capsys, monkeypatch):
    guardado, nuevo = tmp_path / "control.json", tmp_path / "nuevo.uos"
    base = [str(serie), "--json", str(guardado), "--soy", "dentista"]
    assert orden.main([*base, "--marca", "teeth=reviewed", "--marca", "neck=not_in_field"]) == 0
    assert "Hechas 2 de 11" in capsys.readouterr().out

    # Otro día y de viva voz: la primera se deja, una tecla rara se repite, la segunda se marca, la
    # tercera se deja sin mirar y a la cuarta lo deja con Ctrl-D. Lo marcado hasta ahí se guarda.
    teclas, preguntas = iter(["", "x", "m", ""]), []

    def teclea(pregunta: str) -> str:
        preguntas.append(pregunta)
        for tecla in teclas:
            return tecla
        raise EOFError
    monkeypatch.setattr("builtins.input", teclea)
    assert orden.main([*base, "--marcar", "--caso", str(caso), "--escribe-caso", str(nuevo)]) == 0
    assert "Hechas 3 de 11" in capsys.readouterr().out
    assert preguntas[0] == "Dientes [mirada]: "
    esperada = {"teeth": ("reviewed", "dentist"), "neck": ("not_in_field", "dentist"),
                "supporting_structures": ("reviewed", "dentist")}
    assert _marcadas(guardado) == esperada
    dentro, aviso, _ = control.lo_anterior(nuevo, revisa(serie))
    assert {k: (m.estado, m.quien) for k, m in dentro.items()} == esperada and aviso is None


def test_al_marcar_de_viva_voz_se_avisa_de_las_que_piden_un_especialista(monkeypatch, capsys):
    preguntas = []
    monkeypatch.setattr("builtins.input", lambda p: preguntas.append(p) or "s")
    lectura = orden.pregunta(marca({}, "neck", "reviewed", "dentist", AHORA), "radiologist")
    assert "* = la norma pide formación de especialista" in capsys.readouterr().out
    assert sum(" * [" in p for p in preguntas) == 7 and preguntas[-1] == "Cuello * [mirada]: "
    assert hechas(lectura) == 0 and lectura["neck"].quien == "radiologist"


def test_lo_que_se_desmarca_no_vuelve_y_manda_lo_ultimo_que_se_dijo(serie, caso, tmp_path):
    guardado, nuevo = tmp_path / "control.json", tmp_path / "nuevo.uos"
    con_json = [str(serie), "--json", str(guardado)]
    assert orden.main([*con_json, "--caso", str(caso), "--escribe-caso", str(nuevo), "--soy",
                       "dentista", "--marca", "neck=reviewed", "--marca", "teeth=reviewed"]) == 0
    # Se quita en el JSON una marca que el caso todavía lleva, y no vuelve desde él.
    assert orden.main([*con_json, "--soy", "dentista", "--marca", "neck=not_reviewed"]) == 0
    assert orden.main([*con_json, "--caso", str(nuevo)]) == 0
    assert _marcadas(guardado)["neck"] == (SIN_MIRAR, "dentist")
    # En el caso, un radiólogo dice después otra cosa, y el JSON viejo no la tapa.
    assert orden.main([str(serie), "--caso", str(nuevo), "--escribe-caso", str(nuevo), "--soy",
                       "radiologo", "--marca", "teeth=not_assessable"]) == 0
    assert orden.main([*con_json, "--caso", str(nuevo)]) == 0
    assert _marcadas(guardado)["teeth"] == ("not_assessable", "radiologist")


@pytest.mark.parametrize("sin_identificador", [False, True])
def test_con_otras_imagenes_se_empieza_de_cero_y_se_dice_por_que(
        serie, sin_identificador, tmp_path, capsys):
    """Llega la exportación completa de una serie recortada: los cortes nuevos no los vio nadie."""
    recortada = banco.Copia(serie, tmp_path / "recortada")
    recortada.quita(range(40, 90))
    entera = banco.Copia(serie, tmp_path / "entera")
    if sin_identificador:      # y si no, un CBCT heredaría las marcas de otro
        for c in (recortada, entera):
            c.cambia(_pon("SeriesInstanceUID", ...), [k for k in range(90) if c.rutas[k].exists()])
    guardado = tmp_path / "control.json"
    assert orden.main([str(recortada.carpeta), "--json", str(guardado), "--soy", "dentista",
                       "--marca", "maxilla=reviewed"]) == 0
    capsys.readouterr()
    assert orden.main([str(entera.carpeta), "--json", str(guardado)]) == 0
    dicho = _dicho(capsys.readouterr().out)
    por_que = "no traen identificador de serie" if sin_identificador else "no son las mismas"
    assert "Hechas 0 de 11" in dicho and "[x]" not in dicho
    assert "⚠ Alguien había marcado 1 región, pero estas imágenes " + por_que in dicho
    assert _marcadas(guardado) == {}
    # Lo que marcó una persona no se tira: queda al lado, y otra vez que pase no lo pisa.
    assert orden.main([str(entera.carpeta), "--json", str(guardado), "--soy", "dentista",
                       "--marca", "neck=not_in_field"]) == 0
    assert orden.main([str(recortada.carpeta), "--json", str(guardado)]) == 0
    assert _marcadas(tmp_path / "control.anterior-1.json") == {"maxilla": ("reviewed", "dentist")}
    assert _marcadas(tmp_path / "control.anterior-2.json") == {"neck": ("not_in_field", "dentist")}


def test_un_cbct_distinto_no_se_mezcla_con_el_caso(serie, caso, tmp_path, capsys):
    otra = banco.escribe(tmp_path / "otra", banco.EQUIPOS[0], 4)
    assert orden.main([str(otra), "--caso", str(caso)]) == 1
    assert "son series distintas" in capsys.readouterr().err
    # Ni la misma serie con menos cortes: el control de una carpeta a medias no es el del caso.
    parcial = banco.Copia(serie, tmp_path / "parcial")
    parcial.quita(range(30, 90))
    assert orden.main([str(parcial.carpeta), "--caso", str(caso)]) == 1
    assert "es de esta misma serie, pero con otras imágenes" in capsys.readouterr().err
    # Y si no hay con qué compararlos, tampoco se dan por el mismo.
    manifiesto, contenido = open_for_rewrite(caso)
    volumen = next(a for a in manifiesto.assets if a.kind is AssetKind.VOLUME)
    volumen.parts, contenido[volumen.sidecar_uri] = None, b"{}"
    with pytest.raises(ValueError, match="no lleva constancia de ningún CBCT"):
        control.volumen_de(manifiesto, contenido, replace(revisa(serie), clave=None))

    guardado = tmp_path / "control.json"
    assert orden.main([str(serie), "--json", str(guardado)]) == 0
    assert orden.main([str(otra), "--json", str(guardado)]) == 1
    assert "es de otra serie" in capsys.readouterr().err

    for ajeno in ('{"otra": "cosa"}', '["una lista"]'):
        guardado.write_text(ajeno)
        assert orden.main([str(serie), "--json", str(guardado)]) == 1
        assert "no lo piso" in capsys.readouterr().err and guardado.read_text() == ajeno


def test_escribir_el_caso_no_pisa_el_de_otro_ni_otro_fichero(
        serie, caso, tmp_path, capsys, monkeypatch):
    """Pisaba lo que hubiera en `--escribe-caso`, con las marcas que alguien había puesto en él."""
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("ha preguntado antes de mirar"))
    otro_caso = _exporta(tmp_path / "otro", serie).path
    manifiesto, contenido = open_for_rewrite(caso)
    manifiesto.subject.pseudonym = "P-2"
    otro_paciente = write_successor(caso, tmp_path / "otro-paciente.uos", manifiesto, contenido,
                                    note="prueba")
    informe = tmp_path / "informe.pdf"
    informe.write_bytes(b"%PDF")
    for destino in (otro_caso, otro_paciente, informe, tmp_path):
        antes = destino.read_bytes() if destino.is_file() else None
        assert orden.main([str(serie), "--caso", str(caso), "--escribe-caso", str(destino),
                           "--marcar", "--soy", "dentista"]) == 1
        assert f"{destino.name} ya existe" in capsys.readouterr().err
        assert antes == (destino.read_bytes() if destino.is_file() else None)


def test_repetir_la_orden_otro_dia_sigue_donde_se_quedo(serie, caso, tmp_path, capsys):
    """El segundo día se escribía otra vez desde `--caso`, y lo del primero se perdía."""
    nuevo = tmp_path / "nuevo.uos"
    base = [str(serie), "--caso", str(caso), "--escribe-caso", str(nuevo), "--soy", "dentista"]
    assert orden.main([*base, "--encaja", "si", "--marca", "teeth=reviewed"]) == 0
    assert "Se sigue desde" not in capsys.readouterr().out
    assert orden.main([*base, "--marca", "neck=not_in_field"]) == 0
    assert "Se sigue desde nuevo.uos, que ya es una versión posterior." in capsys.readouterr().out
    lectura, _, encajes = control.lo_anterior(nuevo, revisa(serie))
    assert set(lectura) == {"teeth", "neck"} and set(encajes.values()) == {"dentist"}
    # Una copia igual no es una versión posterior. Y la de antes no se pisa: se perdería.
    copia = tmp_path / "copia.uos"
    copia.write_bytes(nuevo.read_bytes())
    assert orden.main([str(serie), "--caso", str(nuevo), "--escribe-caso", str(copia)]) == 0
    assert "Se sigue desde" not in capsys.readouterr().out
    assert orden.main([str(serie), "--caso", str(nuevo), "--escribe-caso", str(caso)]) == 1


@pytest.mark.parametrize("dice", ["si", "no"])
def test_no_se_firma_un_encaje_que_no_es_el_que_se_ha_mirado(serie, tmp_path, capsys, dice):
    """La versión posterior puede llevar el escaneo en otro sitio, si el caso se volvió a pasar."""
    caso = _exporta(tmp_path / "A", serie).path
    mio = tmp_path / "mio.uos"
    mio.write_bytes(caso.read_bytes())
    _exporta(tmp_path / "A", serie, mueve=33.0)
    antes = caso.read_bytes()
    orden_ = [str(serie), "--escribe-caso", str(caso), "--encaja", dice, "--soy", "dentista"]
    assert orden.main([*orden_, "--caso", str(mio)]) == 1
    assert "el escaneo está en otro sitio" in capsys.readouterr().err
    assert caso.read_bytes() == antes
    assert orden.main([*orden_, "--caso", str(caso)]) == 0


def test_un_caso_que_no_vale_da_una_frase_y_no_un_volcado(serie, caso, tmp_path, capsys):
    cortado = tmp_path / "cortado.uos"
    cortado.write_bytes(caso.read_bytes()[:5000])
    for uos, dice in ((RAIZ / "fixtures/uos-0.4/valid.uos", "no lleva constancia de ningún CBCT"),
                      (RAIZ / "fixtures/uos-0.4/hash-mismatch.uos", "invalid container"),
                      (cortado, "no es un ZIP"), (tmp_path / "no-existe.uos", "No such file")):
        assert orden.main([str(serie), "--caso", str(uos)]) == 1
        error = capsys.readouterr().err
        assert error.startswith("No se puede hacer el control: ") and dice in error


def test_no_elige_carpeta_por_nadie_y_una_serie_rota_no_da_cero(serie, tmp_path, capsys):
    (tmp_path / "dentro").symlink_to(serie)
    assert orden.main([str(tmp_path)]) == 0            # solo hay una: es esa
    (tmp_path / "segunda").symlink_to(serie)
    assert orden.main([str(tmp_path)]) == 1
    assert f"({banco.CORTES} cortes)" in capsys.readouterr().err
    assert orden.main([str(tmp_path / "no-existe.zip")]) == 1
    (tmp_path / "vacia").mkdir()
    assert orden.main([str(tmp_path / "vacia")]) == 1


@pytest.mark.parametrize("series, dice, cuantas", [
    (("1.2.1", "1.2.1", "1.2.3"),
     "Junta todos sus cortes en una sola, sin duplicar ninguno, y repite con ella", 2),
    (("1.2.1", "1.2.2", "1.2.3"), "Repite con una de ellas", 3),
    ((..., ..., ...), "Repite con una de ellas", 3)], ids=["la misma", "otra", "no consta"])
def test_si_la_serie_esta_repartida_en_carpetas_pide_juntarla(
        serie, series, dice, cuantas, tmp_path, capsys):
    """Aconsejaba repetir con una de ellas, y la media serie que hay en cada una daba «Sí»."""
    for carpeta, cuales, uid in zip("abc", (range(45), range(45, 90), [0]), series, strict=True):
        c = banco.Copia(serie, tmp_path / carpeta)
        c.quita([k for k in range(90) if k not in cuales])
        c.cambia(_pon("SeriesInstanceUID", uid), cuales)
    (tmp_path / "a" / "roto").write_bytes(b"\0" * 128 + b"DICM" + CAMPO_CORTADO)
    assert orden.main([str(tmp_path)]) == 1
    error = capsys.readouterr().err
    assert dice in error and error.count(" cortes)") == cuantas


@pytest.mark.parametrize("args", [
    ["--marcar"], ["--marcar", "--soy", "dentista"], ["--escribe-caso", "x.uos"],
    ["--encaja", "si", "--caso", "x.uos", "--soy", "dentista"],
    ["--encaja", "si", "--caso", "x.uos", "--escribe-caso", "y.uos"]])
def test_una_orden_a_medias_se_rechaza_antes_de_leer_nada(args, tmp_path):
    with pytest.raises(SystemExit):
        orden.main([str(tmp_path), *args])


def test_una_marca_que_no_existe_no_se_guarda(serie, tmp_path, capsys):
    guardado = tmp_path / "control.json"
    assert orden.main([str(serie), "--json", str(guardado), "--soy", "dentista",
                       "--marca", "teeth=normal"]) == 1
    assert "«normal» no es un estado" in capsys.readouterr().err and not guardado.exists()


def test_dentro_del_caso_cada_cosa_en_su_capa_y_sin_obligar_a_nadie(serie, caso, tmp_path):
    antes, nuevo, r = caso.read_bytes(), tmp_path / "nuevo.uos", revisa(serie)
    lectura = marca({}, "teeth", "reviewed", "radiologist", AHORA)
    control.adjunta(caso, nuevo, r, lectura)
    informe, m = validate(nuevo), read_manifest(nuevo)
    assert informe.valid and caso.read_bytes() == antes
    por_id = {a.id: a for a in m.assets}
    estado, lista = por_id["asset.volume_check"], por_id["asset.volume_reading"]
    assert (estado.regulatory.layer, lista.regulatory.layer) == (2, 1)
    volumen = next(a.id for a in m.assets if a.kind is AssetKind.VOLUME)
    assert estado.derived_from == lista.derived_from == [volumen]
    assert {EXT_VOLUME_CHECK, EXT_VOLUME_READING} <= set(m.extensions_used)
    assert m.extensions_required == []
    registro = read_fidelity(nuevo).assets
    assert registro["asset.volume_check"].origin == "computed"
    assert registro["asset.volume_reading"].origin == "transcribed"
    with zipfile.ZipFile(nuevo) as z:
        assert json.loads(z.read(lista.uri))["images_sha256"] == r.huella

    # Sobre sí mismo: otra versión, sin duplicar nada y con los números de los dientes fuera.
    otra = marca(lectura, "neck", "not_in_field", "dentist", AHORA)
    control.adjunta(nuevo, nuevo, r, otra)
    assert validate(nuevo).valid and len(read_manifest(nuevo).assets) == len(m.assets)
    assert control.lo_anterior(nuevo, r)[0] == otra
    sin_ia = remove_inference(nuevo, tmp_path / "sin-ia.uos")
    assert {EXT_VOLUME_CHECK, EXT_VOLUME_READING} <= set(read_manifest(sin_ia).extensions_used)
    with zipfile.ZipFile(sin_ia) as z:
        assert not [n for n in z.namelist() if n.startswith("derived/")]


def test_una_version_nueva_que_no_valida_no_se_escribe(caso, tmp_path):
    manifiesto, contenido = open_for_rewrite(caso)
    contenido["scene/scene.glb"] = b"otra cosa"
    with pytest.raises(ValueError, match="invalid successor"):
        write_successor(caso, tmp_path / "malo.uos", manifiesto, contenido, note="prueba")
    assert list(tmp_path.iterdir()) == []


# ── El recorrido completo ─────────────────────────────────────────────────────────────────

class _Recorrido:
    """`caso_completo.py` de verdad, sin ingesta ni registro: la pose está puesta.

    El `.uos` sí lo escribe el agente de verdad, y lo que se comprueba es lo que queda dentro.
    """

    def __init__(self, raiz: Path, monkeypatch, capsys) -> None:
        self.raiz, self.salida = raiz, raiz / "salida"
        self.monkeypatch, self.capsys, self.mueve = monkeypatch, capsys, 0.0
        self.paciente = "P-1"
        recorrido = self

        class Tuberia:
            def __init__(self, *_: object, **__: object) -> None:
                pass

            def run(self, _caso) -> PipelineResult:
                return PipelineResult(_snapshot(), patient_pseudonym=recorrido.paciente)

            def exportar(self, r, destino, *, nombre, cbct, **_: object) -> PipelineResult:
                destino.mkdir(parents=True, exist_ok=True)
                salida = _exporta(destino / nombre, cbct, mueve=recorrido.mueve)
                return replace(r, exports=[salida],
                               hitl_reasons=[*r.hitl_reasons, *salida.hitl_reasons])

        corre = subprocess.run
        monkeypatch.setattr(cc, "IngestionPipeline", Tuberia)
        monkeypatch.setattr(subprocess, "run", lambda orden, *a, **kw: (
            subprocess.CompletedProcess(orden, 0, "", "") if "malla_mejorada.py" in str(orden)
            else corre(orden, *a, **kw)))

    def __call__(self, nombre: str, serie: Path, *opciones: str) -> tuple[int, str, list[str]]:
        """Cómo termina, qué dice y qué manda del CBCT a la compuerta."""
        carpeta = self.raiz / nombre
        carpeta.mkdir(exist_ok=True)
        (carpeta / "serie_files").unlink(missing_ok=True)
        (carpeta / "serie_files").symlink_to(serie)
        self.monkeypatch.setattr(sys, "argv", [
            "caso_completo.py", "--caso", str(carpeta), "--salida", str(self.salida), *opciones])
        termina, texto = cc.main(), self.capsys.readouterr().out
        _, _, compuerta = texto.partition("GATE DE REVISIÓN HUMANA")
        return termina, texto, re.findall(r"· CBCT: (.*)", compuerta)

    def uos(self, nombre: str) -> Path:
        return self.salida / "export" / f"{nombre}.uos"


@pytest.fixture
def recorre(tmp_path, monkeypatch, capsys) -> _Recorrido:
    return _Recorrido(tmp_path, monkeypatch, capsys)


def test_con_una_serie_que_no_sirve_se_para_salvo_que_se_pida_seguir(serie, recorre, tmp_path):
    c = banco.Copia(serie, tmp_path / "plana")
    c.cambia(_pon("ImagePositionPatient", c.lee(0).ImagePositionPatient))
    termina, dicho, _ = recorre("caso", c.carpeta)
    assert termina == 1 and "INGESTA" not in dicho and "repite con `--seguir-igual`" in dicho
    termina, _, compuerta = recorre("caso", c.carpeta, "--seguir-igual")
    assert termina == 0 and len(compuerta) == 2
    assert "se ha seguido a sabiendas con `--seguir-igual`" in compuerta[0]
    assert "a la misma altura" in compuerta[1]


def test_media_serie_copiada_se_nota_en_la_altura_del_campo(serie, recorre, tmp_path):
    """Con las imágenes 1 a 10 de 90 nada más lo delata, y el recorrido no enseñaba la altura."""
    c, resto = _solo_las_primeras(serie, tmp_path / "s", 10)
    c.quita(resto)
    _, dicho, _ = recorre("caso", c.carpeta)
    assert "¿SIRVE LA SERIE? Sí" in _dicho(dicho)
    assert "Un cilindro de 9,0 cm de ancho y 0,2 cm de alto. Si el que pediste" in _dicho(dicho)


def test_si_hay_cortes_en_otra_carpeta_del_caso_se_dice(serie, recorre, tmp_path):
    """El recorrido coge la primera, y con la serie repartida en dos decía «Sí» sin más."""
    otra = tmp_path / "caso" / "z_files"
    otra.parent.mkdir()
    otra.symlink_to(serie)
    termina, dicho, _ = recorre("caso", serie)
    assert termina == 0 and "Se usa serie_files, y también hay cortes en z_files" in dicho
    assert "también hay cortes" not in recorre("caso", serie, "--cbct", str(serie))[1]


@pytest.mark.parametrize("campo, valor", [("PixelSpacing", ...), ("Modality", "OT")])
def test_no_se_para_por_un_corte_suelto_que_la_ingesta_acepta(
        serie, recorre, campo, valor, tmp_path):
    c = banco.Copia(serie, tmp_path / "s")
    c.cambia(_pon(campo, valor), [50])
    termina, _, compuerta = recorre("caso", c.carpeta)
    assert termina == 0 and len(compuerta) == 1 and compuerta[0].startswith("1 corte ")


# Con un punto en el nombre, el que lee buscaba «A.uos» y el que escribe deja «A.1.uos».
@pytest.mark.parametrize("a, b", [("A", "B"), ("A.1", "A.2")])
def test_cada_caso_conserva_lo_suyo_aunque_compartan_la_salida(serie, recorre, a, b, tmp_path):
    """Con la salida por defecto van todos a la misma carpeta, y B dejaba a A sin sus marcas."""
    otra = banco.escribe(tmp_path / "otra", banco.EQUIPOS[0], 4)
    assert recorre(a, serie)[0] == 0
    assert orden.main([str(serie), "--caso", str(recorre.uos(a)), "--soy", "dentista",
                       "--encaja", "si", "--marca", "teeth=reviewed",
                       "--escribe-caso", str(recorre.uos(a))]) == 0
    recorre.capsys.readouterr()
    assert recorre(b, otra)[::2] == (0, [])
    termina, dicho, compuerta = recorre(a, serie)
    assert (termina, compuerta) == (0, []) and "una persona: no ha cambiado" in dicho
    lectura, aviso, encajes = control.lo_anterior(recorre.uos(a), revisa(serie))
    assert [(k, m.estado) for k, m in lectura.items()] == [("teeth", "reviewed")] and not aviso
    assert set(encajes.values()) == {"dentist"}
    assert control.lo_anterior(recorre.uos(b), revisa(otra)) == ({}, None, {})
    assert EXT_VOLUME_CHECK in read_manifest(recorre.uos(b)).extensions_used

    # Si el escaneo se encaja en otro sitio, que alguien mirara el de antes ya no cuenta.
    recorre.mueve = 0.5
    termina, dicho, _ = recorre(a, serie)
    assert termina == 0 and "ha cambiado, y hay que volver a comprobarlo" in dicho
    assert control.lo_anterior(recorre.uos(a), revisa(serie))[2] == {}


def test_si_ese_nombre_ya_es_de_otro_paciente_se_para_antes_de_trabajar(serie, recorre):
    assert recorre("A", serie)[0] == 0
    antes = recorre.uos("A").read_bytes()
    recorre.paciente = "P-2"
    termina, dicho, _ = recorre("A", serie)
    assert termina == 1 and "es de otro paciente" in dicho and "FUSIÓN" not in dicho
    assert recorre.uos("A").read_bytes() == antes


@pytest.mark.parametrize("desde, caso", [(".", "."), ("fotos", "..")])
def test_un_caso_dado_por_un_punto_tampoco_pierde_lo_suyo(
        serie, recorre, monkeypatch, desde, caso):
    """`--caso .` no tiene nombre: se buscaba lo anterior en otro sitio y no se decía nada."""
    assert recorre("A", serie)[0] == 0
    uos = recorre.uos("A")
    assert orden.main([str(serie), "--caso", str(uos), "--escribe-caso", str(uos), "--soy",
                       "dentista", "--encaja", "si", "--marca", "teeth=reviewed"]) == 0
    (recorre.raiz / "A" / desde).mkdir(exist_ok=True)
    monkeypatch.chdir(recorre.raiz / "A" / desde)
    termina, dicho, _ = recorre("A", serie, "--caso", caso)
    assert termina == 0 and "CASO: A\n" in dicho and "una persona: no ha cambiado" in dicho
    assert set(control.lo_anterior(uos, revisa(serie))[0]) == {"teeth"}


def test_la_compuerta_no_dice_que_falta_la_firma_que_acaba_de_conservar(serie, recorre):
    def sin_firmar(dicho: str) -> int:
        return dicho.partition("GATE DE REVISIÓN HUMANA")[2].count("sin `verified_by`")
    assert sin_firmar(recorre("A", serie)[1]) == 1
    uos = recorre.uos("A")
    assert orden.main([str(serie), "--caso", str(uos), "--escribe-caso", str(uos), "--soy",
                       "dentista", "--encaja", "si"]) == 0
    recorre.capsys.readouterr()
    assert sin_firmar(recorre("A", serie)[1]) == 0
    # Con el escaneo en otro sitio hay que volver a mirarlo, y entonces sí lo dice.
    recorre.mueve = 0.5
    assert sin_firmar(recorre("A", serie)[1]) == 1


def test_lo_que_se_pierde_llega_a_la_compuerta_y_no_para_el_caso(serie, recorre, tmp_path):
    assert recorre("A", serie)[0] == 0
    control.adjunta(recorre.uos("A"), recorre.uos("A"), revisa(serie),
                    marca({}, "teeth", "reviewed", "dentist", AHORA))
    recortada = banco.Copia(serie, tmp_path / "recortada")
    recortada.quita(range(80, 90))
    termina, _, compuerta = recorre("A", recortada.carpeta)
    assert termina == 0 and "había marcado 1 región, pero estas imágenes no son" in compuerta[-1]
    # Un `.uos` anterior cortado reventaba el recorrido nada más empezar.
    recorre.uos("A").write_bytes(recorre.uos("A").read_bytes()[:5000])
    termina, _, compuerta = recorre("A", serie)
    assert termina == 0 and "anterior de este caso no se puede leer" in compuerta[0]
    assert validate(recorre.uos("A")).valid


def test_si_el_control_no_cabe_en_el_caso_lo_marcado_queda_al_lado(serie, recorre, tmp_path):
    assert recorre("A", serie)[0] == 0
    control.adjunta(recorre.uos("A"), recorre.uos("A"), revisa(serie),
                    marca({}, "teeth", "reviewed", "dentist", AHORA))
    # Las mismas imágenes, pero sin el dato que hace falta para que el CBCT entre en el caso.
    c = banco.Copia(serie, tmp_path / "sin-marco")
    c.cambia(_pon("FrameOfReferenceUID", ...))
    termina, dicho, _ = recorre("A", c.carpeta)
    assert termina == 0 and "el control del CBCT no entra en el `.uos`" in dicho
    aparte = recorre.uos("A").with_suffix(".control.json")
    assert aparte.name in dicho and _marcadas(aparte) == {"teeth": ("reviewed", "dentist")}
    assert orden.main([str(c.carpeta), "--json", str(aparte)]) == 0
    assert "Hechas 1 de 11" in recorre.capsys.readouterr().out


# ── El banco ──────────────────────────────────────────────────────────────────────────────

def test_un_fallo_que_no_se_encuentra_o_sale_en_otro_sitio_puntua_como_tal():
    e = banco.Esperado("missing_slices", 3, alturas=((10.0, 11.0),))

    def acierta(code="missing_slices", count=3, donde=((10.1, 11.1),)) -> bool:
        return banco._acierta(e, Problema(code, "", "", count=count, ranges_mm=donde), paso=0.25)
    assert acierta()
    assert not acierta(count=2) and not acierta(code="blank_slices")
    assert not acierta(donde=((14.0, 15.0),)) and not acierta(donde=())


def test_lo_que_se_sortea_para_los_dientes_no_sale_de_la_formula_que_se_prueba():
    """`dentro` decide por definición, sin la distancia al borde que usa `Campo`."""
    rng = np.random.default_rng(5)
    for _ in range(20):
        campo = banco.campo_al_azar(np.zeros(3), rng)
        q = rng.uniform(-120, 120, (500, 3))
        assert np.array_equal(banco.dentro(campo, q), campo.borde_mm(q) > 0)
        limites = [campo.z_mm[0], *np.ravel(banco.huecos_al_azar(campo, rng)), campo.z_mm[1]]
        assert limites == sorted(limites), "los huecos se pisan o se salen del campo"
    puntos = banco.puntua_dientes(15, 3)
    assert puntos["wrong_crowns"] == puntos["wrong_apices"] == 0 < puntos["apices_in_a_gap"]
    assert puntos["max_missing_height_error_mm"] < 0.05


def test_los_criterios_son_los_del_documento():
    texto = (RAIZ / "docs/research/control-cbct.md").read_text(encoding="utf-8")
    for nombre in ("MAXIMO_SIN_ENCONTRAR", "MAXIMO_AVISOS_FALSOS", "MAXIMO_CONSECUENCIAS_FALSAS",
                   "MAXIMO_ERROR_BORDE_MM", "MAXIMO_SEGUNDOS", "MARGEN_CORTES",
                   "MAXIMO_VEREDICTOS_FALSOS"):
        valor = f"{getattr(banco, nombre):g}".replace(".", ",")
        assert f"`{nombre}` = {valor}" in texto, nombre


def test_los_originales_son_enlaces_que_no_se_escriben(serie, tmp_path):
    antes = _huellas(serie)
    c = banco.Copia(serie, tmp_path / "c")
    c.grises(lambda g: np.zeros_like(g), [0, 1])
    assert not c.rutas[0].is_symlink() and c.rutas[5].is_symlink()
    assert _huellas(serie) == antes
    assert pydicom.dcmread(c.rutas[0]).pixel_array.max() == 0
