"""El control del CBCT: qué fallos encuentra, qué cubre, qué lista da y qué deja en el caso.

Los fallos y las series buenas son los del banco (`scripts/benchmark_control_cbct.py`), con otra
semilla. Aquí no se mide nada: se comprueba que sigue funcionando.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pydicom
import pytest
from core_schemas import Modality, Provenance, RigidTransform, TwinSnapshot
from uos import UOSExportAgent, control, read_manifest, validate
from uos.auditoria import read_fidelity, remove_inference
from uos.cobertura import cobertura
from uos.identificadores import EXT_VOLUME_CHECK, EXT_VOLUME_READING
from uos.lectura import (
    ESTADOS,
    GUIA,
    REGIONES,
    SIN_MIRAR,
    Marca,
    campo_pequeno,
    de_documento,
    documento,
    marca,
)
from uos.manifiesto import AssetKind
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
HOY = date(2026, 12, 30)


@pytest.fixture(scope="module")
def serie(tmp_path_factory) -> Path:
    return banco.escribe(tmp_path_factory.mktemp("cbct") / "serie", banco.EQUIPOS[0], 3)


def _huellas(carpeta: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in carpeta.iterdir()}


# ── ¿Sirve la serie? ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("fallo", banco.FALLOS)
def test_cada_fallo_sale_en_su_sitio_solo_y_con_su_consecuencia(serie, fallo, tmp_path):
    fila = banco.puntua(serie, "kavo", fallo, 7, tmp_path, con_agente=True)
    assert (fila.encontrado, fila.de_mas, fila.consecuencia) == (True, [], True), fila.dicho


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


def test_sin_cortes_lo_dice_y_no_revienta(tmp_path):
    r = revisa(tmp_path)
    assert [p.code for p in r.problemas] == ["no_dicom"] and r.sirve == "no"
    assert "No se puede saber" in control.texto(r, {})


def test_un_dicom_sin_imagen_da_un_aviso_y_no_cinco(serie, tmp_path):
    """Una cabecera cortada se lee como vacía, y salía «no dice el píxel», «no dice la altura»…"""
    c = banco.Copia(serie, tmp_path / "s")
    for n, resto in enumerate((b"\xff" * 400, b"")):
        (c.carpeta / f"roto-{n}").write_bytes(b"\0" * 128 + b"DICM" + resto)
    r = revisa(c.carpeta)
    assert [(p.code, p.count) for p in r.problemas] == [("unreadable_files", 2)]


def test_los_huecos_son_la_zona_sin_imagen_y_no_los_cortes_que_la_rodean(serie, tmp_path):
    """Con cortes de 0,25 mm, si faltan el 40, 41 y 42 lo que no se ve mide 0,75 mm, no 1."""
    c = banco.Copia(serie, tmp_path / "s")
    c.quita([40, 41, 42])
    c.grises(lambda g: np.full_like(g, -1000), [60, 61])
    r = revisa(c.carpeta)
    assert np.allclose(r.huecos, [
        (c.z[40] - 0.125, c.z[42] + 0.125), (c.z[60] - 0.125, c.z[61] + 0.125)])


def test_los_cortes_vacios_del_borde_se_dicen_pero_no_estropean_la_serie(serie, tmp_path):
    """Hay equipos que escriben vacíos los últimos cortes. El campo mide eso menos."""
    c = banco.Copia(serie, tmp_path / "s")
    c.grises(lambda g: np.full_like(g, -1000), range(banco.CORTES - 3, banco.CORTES))
    r = revisa(c.carpeta)
    assert [(p.code, p.count, p.level) for p in r.problemas] == [("blank_ends", 3, "note")]
    assert (r.sirve, r.huecos) == ("yes", ()) and r.campo is not None
    assert r.campo.alto_mm == pytest.approx((banco.CORTES - 3) * 0.25)


def test_sirve_segun_lo_peor_que_tenga():
    def r(**kw) -> str:
        return Revision((Problema("x", "", "", **kw), Problema("y", "", ""))).sirve
    assert r(stops=("load",)) == r(stops=("measures",)) == "no"
    assert r(stops=("segmentation",)) == r(weakens=("measures",)) == "with_limits"
    assert r(stops=("case_volume",)) == r() == "yes"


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
    todo = control.texto(r, {}) + json.dumps(control.informe(r, {}), ensure_ascii=False)
    for dato in ("Apellido", "Nombre", "HC-4471", "Clinica X", str(tmp_path),
                 ds.SeriesInstanceUID, ds.StudyInstanceUID, ds.FrameOfReferenceUID):
        assert dato not in todo
    assert r.identificables == ("InstitutionName", "PatientName") and r.sirve == "yes"


# ── ¿Qué cubre? ───────────────────────────────────────────────────────────────────────────

def _escaneo() -> tuple[np.ndarray, np.ndarray]:
    """La arcada superior del caso sintético, sin girar: coronas hacia abajo y encía encima."""
    from ingestion_agents import synthetic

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


def _por_diente(campo: Campo, huecos=()) -> dict:
    return {p.fdi: p for p in cobertura(campo, huecos, V, FDI)}


def test_dentro_a_medias_y_fuera():
    # La mitad derecha del paciente, que en DICOM es la de las x negativas.
    piezas = _por_diente(Campo("box", (-50, 0), (-40, 40), (ABAJO - 2, ABAJO + 60)))
    assert piezas[18].corona == "inside" and piezas[28].corona == "outside"
    assert piezas[28].borde_mm < 0 < piezas[18].borde_mm
    assert {p.corona for p in _por_diente(
        Campo("box", (-50, 50), (-40, 40), (ABAJO + 2, ABAJO + 60))).values()} == {"partly"}


def test_el_apice_solo_se_dice_cuando_ninguna_posicion_posible_lo_contradice():
    """Un molar mide entre 14 y 24 mm. Con 5 mm de imagen por encima no cabe; con 40, sí."""
    def apice(alto: float) -> set[str]:
        campo = Campo("box", (-80, 80), (-80, 80), (ABAJO - 5, ABAJO + alto))
        return {p.apice for p in _por_diente(campo).values()}
    assert apice(5) == {"outside"} and apice(20) == {"unknown"} and apice(40) == {"inside"}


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


def test_un_diente_de_leche_o_media_arcada_no_dan_apice():
    """Sin tabla de largos o sin saber hacia dónde muerde, no se estima: no se sabe."""
    campo = Campo("box", (-80, 80), (-80, 80), (ABAJO - 5, ABAJO + 40))
    leche = np.where(FDI == 14, 54, FDI)
    assert {p.fdi: p.apice for p in cobertura(campo, (), V, leche)}[54] == "unknown"
    derecha = FDI // 10 != 2
    assert {p.apice for p in cobertura(campo, (), V[derecha], FDI[derecha])} == {"unknown"}


def test_cuanta_corona_se_queda_sin_cortes():
    campo = Campo("box", (-80, 80), (-80, 80), (ABAJO - 5, ABAJO + 40))
    alto = float(np.ptp(V[FDI == 11][:, 2]))
    pieza = _por_diente(campo, [(ABAJO + 1, ABAJO + 1.75), (ABAJO - 4, ABAJO - 3)])[11]
    assert pieza.sin_cortes_mm == pytest.approx(0.75)
    assert _por_diente(campo, [(-1e3, 1e3)])[11].sin_cortes_mm == pytest.approx(alto)


# ── ¿Qué hay que mirar? ───────────────────────────────────────────────────────────────────

# Lo que dice la guía, copiado del PDF (pp. 2 y 3). La lista no puede tener nada que no salga aquí.
PEQUENO = ("the teeth, their supporting structures, the mandible and the maxilla up to the floor "
           "of the nose")
GRANDE = ("intracranial structures, the base of the skull, the temporomandibular joint, the "
          "paranasal sinuses, the cervical spine, the neck and the airway spaces")


def test_la_lista_es_la_de_la_guia_ni_mas_ni_menos():
    for pequeno, frase in ((True, PEQUENO), (False, GRANDE)):
        terminos = [r.en_la_guia for r in REGIONES.values() if r.campo_pequeno is pequeno]
        assert all(t in frase for t in terminos)
        resto = frase
        for t in sorted(terminos, key=len, reverse=True):
            resto = resto.replace(t, "")
        assert set(re.findall(r"\w+", resto)) <= {"and"}, "la guía nombra algo que falta aquí"
    assert GUIA["url"].startswith("https://") and "entire field of view" in GUIA["rule"]


def test_todas_empiezan_sin_mirar_y_no_hay_donde_escribir_un_hallazgo():
    doc = documento({})
    assert {r["state"] for r in doc["regions"]} == {SIN_MIRAR}
    assert {k for r in doc["regions"] for k in r} == {
        "region", "guideline_term", "state", "by", "date"}
    assert set(doc["states"]) == set(ESTADOS)


def test_solo_una_persona_marca_y_solo_lo_que_esta_en_la_lista():
    hecha = marca({}, "airway_spaces", "reviewed", "dentist", HOY)
    assert hecha == {"airway_spaces": Marca("reviewed", "dentist", HOY)}
    assert de_documento(json.loads(json.dumps(documento(hecha)))) == hecha
    assert marca(hecha, "airway_spaces", SIN_MIRAR, "dentist", HOY) == {}
    for region, estado, quien in (("airway_spaces", "reviewed", "auto:modelo"),
                                  ("airway_spaces", "normal", "dentist"),
                                  ("lesion", "reviewed", "dentist")):
        with pytest.raises(ValueError):
            marca({}, region, estado, quien, HOY)


def test_una_lista_de_otra_version_no_se_lee_como_vacia():
    with pytest.raises(ValueError, match="no conozco"):
        de_documento({**documento({}), "schema": "uos-volume-reading/2.0"})


def test_ocho_centimetros_nominales_son_un_campo_pequeno():
    """320 cortes de 0,2515 mm miden 80,5: es un equipo de 8 cm, no uno mayor."""
    assert campo_pequeno(80, 80, 80.5) and not campo_pequeno(80, 80, 90)


def test_en_un_campo_pequeno_las_demas_regiones_siguen_en_la_lista(serie):
    """Un campo de 9 cm no aparta ninguna; uno de 8 las pone al final, sin darlas por hechas."""
    r = revisa(serie)
    assert "8 cm o menos" not in control.texto(r, {})
    r = Revision((), campo=Campo("cylinder", (0, 80), (0, 80), (0, 60)))
    texto = control.texto(r, {})
    assert texto.index("8 cm o menos") < texto.index("Vía aérea")
    assert texto.count("sin mirar") == len(REGIONES)


# ── La orden y el caso ────────────────────────────────────────────────────────────────────

class _Almacen:
    def load(self, _ref):
        n = len(V) - len(V) % 3
        return {"positions": V, "faces": np.arange(n, dtype=np.int32).reshape(-1, 3)}


# Del escáner al CBCT, para que la arcada caiga sobre los dientes que hay dibujados en la serie.
E = banco.EQUIPOS[0]
MEDIO = (banco.LADO - 1) / 2 * E.pixel
AL_CBCT = (E.origen[0] + MEDIO, E.origen[1] + MEDIO - 11,
           E.corte_mas_bajo + 5 + banco.CORTES * E.paso / 2)


def _snapshot(rms: float = 0.6) -> TwinSnapshot:
    return TwinSnapshot(
        acquisition_id="acq-1", timestamp=datetime.now(UTC), gaussian_field_ref="sha256:0",
        surface_ref="sha256:malla", provenance=Provenance(
            source_file="x", modality=Modality.CBCT, agent="a@0", transform=RigidTransform(
                rotation=(1.0, 0.0, 0.0, 0.0), translation=AL_CBCT, rms_mm=rms)))


def _exporta(destino: Path, serie: Path, rms: float = 0.6):
    malla = destino.with_suffix(".stl")
    malla.write_bytes(b"\0" * 80 + (0).to_bytes(4, "little"))
    return UOSExportAgent(_Almacen()).export(
        _snapshot(rms), destino, pseudonimo="P-1", malla=malla, cbct=serie, etiquetas_ios=FDI)


@pytest.fixture(scope="module")
def caso(serie, tmp_path_factory) -> Path:
    salida = _exporta(tmp_path_factory.mktemp("caso") / "caso", serie)
    assert salida.ok and validate(salida.path).valid, salida.detail
    return salida.path


def test_lo_que_dice_del_fichero_del_caso_es_lo_que_hace_el_exportador(serie, tmp_path):
    """`no_frame` y `patient_data` anuncian qué pasa al exportar. Aquí se exporta de verdad."""
    def exporta(n: str, cambia, cuales=None) -> tuple[list[tuple[str, ...]], bool]:
        c = banco.Copia(serie, tmp_path / n)
        c.cambia(cambia, cuales)
        salida = _exporta(tmp_path / f"{n}-caso", c.carpeta)
        assert salida.ok, salida.detail
        return [p.stops for p in revisa(c.carpeta).problemas], any(
            a.kind is AssetKind.VOLUME for a in read_manifest(salida.path).assets)

    def sin_marco(ds) -> None:
        del ds.FrameOfReferenceUID
    se_queda_fuera = ([("case_volume",)], False)
    assert exporta("sin-marco", sin_marco) == se_queda_fuera
    assert exporta("con-nombre", lambda ds: setattr(
        ds, "PatientName", "Apellido^Nombre")) == se_queda_fuera
    # Basta con que un corte lo traiga.
    assert exporta("casi-sin-marco", sin_marco, range(1, banco.CORTES)) == ([], True)


def test_la_orden_sin_caso_dice_solo_lo_que_puede_saber(serie, capsys):
    assert orden.main([str(serie)]) == 0
    dicho = capsys.readouterr().out
    assert "¿SIRVE LA SERIE?  Sí" in dicho
    assert "Un cilindro de 9,0 cm de ancho y 2,2 cm de alto" in dicho
    assert "Qué dientes entran no se sabe todavía" in dicho and "Hechas 0 de 11" in dicho


def test_con_el_caso_dice_que_dientes_caben(serie, caso, tmp_path, capsys):
    """Y el escaneo tiene que caer donde están los dientes de la serie, no en el origen."""
    salida = tmp_path / "control.json"
    assert orden.main([str(serie), "--caso", str(caso), "--json", str(salida)]) == 0
    assert "De los 16 dientes del escaneo, todos tienen la corona dentro" in capsys.readouterr().out
    doc = json.loads(salida.read_text())
    esperado = cobertura(revisa(serie).campo, (), V + AL_CBCT, FDI)
    assert [(d["fdi"], d["crown"], d["apex_estimate"]) for d in doc["coverage"]["teeth"]] == [
        (p.fdi, p.corona, p.apice) for p in esperado]
    assert doc["coverage"]["pose"] == {"rms_error_mm": 0.6, "reviewed": False, "usable": True}


def test_con_un_encaje_que_no_sirve_no_dice_nada_de_los_dientes(serie, tmp_path, capsys):
    """Pasó con un caso real: el escaneo estaba a 16,8 mm y la tabla salía igual."""
    mal = _exporta(tmp_path / "mal", serie, rms=16.8).path
    salida = tmp_path / "control.json"
    assert orden.main([str(serie), "--caso", str(mal), "--json", str(salida)]) == 0
    dicho = " ".join(capsys.readouterr().out.split())
    assert "mal encajado en este CBCT, con 16,8 mm de error" in dicho and "Corona" not in dicho
    cobertura_ = json.loads(salida.read_text())["coverage"]
    assert cobertura_["teeth"] is None and cobertura_["pose"]["usable"] is False


@pytest.mark.parametrize("rms, revisado, sirve", [
    (1.5, False, True), (1.51, False, False), (16.8, True, False),
    (None, True, True), (None, False, False)])
def test_un_encaje_sirve_hasta_el_limite_del_registro(rms, revisado, sirve):
    """Sin error anotado, solo vale si lo ha comprobado una persona."""
    pose = {"rms_error_mm": rms, "reviewed": revisado}
    assert control.encaje_sirve(pose) is sirve
    r = Revision((), campo=Campo("box", (0, 90), (0, 90), (0, 90)))
    dicho = " ".join(control.texto(r, {}, None, pose).split())
    assert ("no consta con cuánto error" in dicho) is (rms is None)


def _sin_tres_cortes(serie: Path, destino: Path, altura: float) -> Path:
    """La serie sin tres cortes, a `altura` milímetros del borde de los caninos."""
    c = banco.Copia(serie, destino)
    c.quita(np.flatnonzero(np.abs(c.z - (AL_CBCT[2] + ABAJO + altura)) < 0.4).tolist())
    return c.carpeta


@pytest.mark.parametrize("altura, dice", [
    # Los caninos del caso sintético asoman 1 mm más que los demás.
    (0.6, "Faltan cortes a la altura de estas coronas: 13, 23. Ahí el volumen no se ve."),
    (3.0, "Faltan cortes a la altura de todas las coronas. Ahí el volumen no se ve.")])
def test_los_cortes_que_faltan_se_dicen_por_la_corona_a_la_que_afectan(
        serie, caso, tmp_path, capsys, altura, dice):
    assert orden.main([str(_sin_tres_cortes(serie, tmp_path / "s", altura)),
                       "--caso", str(caso)]) == 0
    dicho = capsys.readouterr().out
    assert "Faltan 3 cortes entre" in dicho and dice in dicho


def test_una_corona_que_se_sale_se_dice_sin_numeros_negativos(serie):
    r = revisa(serie)
    assert r.campo is not None
    piezas = cobertura(r.campo, (), V + AL_CBCT + [15.0, 0.0, 0.0], FDI)
    texto = control.texto(r, {}, piezas, {"rms_error_mm": 0.6, "reviewed": True})
    assert "lo ha comprobado una persona" in texto
    assert "no tienen la corona entera dentro: 27, 28" in texto
    assert re.search(r"28 +a medias .* mm fuera", texto) and "-" not in texto.split("3. ¿")[0]


def test_marcar_guardar_y_seguir_otro_dia(serie, caso, tmp_path, capsys, monkeypatch):
    guardado, nuevo = tmp_path / "control.json", tmp_path / "nuevo.uos"
    base = [str(serie), "--json", str(guardado), "--soy", "dentista", "--fecha", "2026-12-30"]
    assert orden.main([*base, "--marca", "teeth=reviewed", "--marca", "neck=not_in_field"]) == 0
    assert "Hechas 2 de 11" in capsys.readouterr().out

    # Otro día y de viva voz: la primera se deja, una tecla rara se repite, la segunda se marca y a
    # la tercera lo deja con Ctrl-D. Lo marcado hasta ahí se guarda.
    teclas = iter(["", "x", "m"])

    def teclea(_: str) -> str:
        for tecla in teclas:
            return tecla
        raise EOFError
    monkeypatch.setattr("builtins.input", teclea)
    assert orden.main([*base, "--marcar", "--caso", str(caso), "--escribe-caso", str(nuevo)]) == 0
    assert "Hechas 3 de 11" in capsys.readouterr().out
    esperada = {"teeth": Marca("reviewed", "dentist", HOY),
                "neck": Marca("not_in_field", "dentist", HOY),
                "supporting_structures": Marca("reviewed", "dentist", HOY)}
    assert de_documento(json.loads(guardado.read_text())["reading"]) == esperada
    assert control.lectura_previa(nuevo, revisa(serie).clave) == esperada


def test_dentro_del_caso_cada_cosa_en_su_capa_y_sin_obligar_a_nadie(serie, caso, tmp_path):
    antes, nuevo = caso.read_bytes(), tmp_path / "nuevo.uos"
    lectura = marca({}, "teeth", "reviewed", "radiologist", HOY)
    control.adjunta(caso, nuevo, revisa(serie), lectura)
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

    # Sobre sí mismo: otra versión, sin duplicar nada y con los números de los dientes fuera.
    otra = marca(lectura, "neck", "not_in_field", "dentist", HOY)
    control.adjunta(nuevo, nuevo, revisa(serie), otra)
    assert validate(nuevo).valid and len(read_manifest(nuevo).assets) == len(m.assets)
    assert control.lectura_previa(nuevo, revisa(serie).clave) == otra
    sin_ia = remove_inference(nuevo, tmp_path / "sin-ia.uos")
    assert {EXT_VOLUME_CHECK, EXT_VOLUME_READING} <= set(read_manifest(sin_ia).extensions_used)


def test_un_cbct_distinto_no_se_mezcla_con_el_caso(serie, caso, tmp_path, capsys):
    otra = banco.escribe(tmp_path / "otra", banco.EQUIPOS[0], 4)
    assert orden.main([str(otra), "--caso", str(caso)]) == 1
    assert "son series distintas" in capsys.readouterr().err
    assert control.lectura_previa(caso, revisa(otra).clave) == {}
    # Lo que marcó una persona no se pierde sin decirlo.
    with pytest.raises(ValueError, match="invalid container"):
        control.lectura_previa(RAIZ / "fixtures/uos-0.4/hash-mismatch.uos", None)

    guardado = tmp_path / "control.json"
    assert orden.main([str(serie), "--json", str(guardado)]) == 0
    assert orden.main([str(otra), "--json", str(guardado)]) == 1
    assert "es de otra serie" in capsys.readouterr().err

    guardado.write_text('{"otra": "cosa"}')
    assert orden.main([str(serie), "--json", str(guardado)]) == 1
    assert "no lo piso" in capsys.readouterr().err
    assert guardado.read_text() == '{"otra": "cosa"}'


def test_un_caso_sin_cbct_lo_dice(serie, capsys):
    assert orden.main([str(serie), "--caso", str(RAIZ / "fixtures/uos-0.4/valid.uos")]) == 1
    assert "no lleva constancia de ningún CBCT" in capsys.readouterr().err


def test_no_elige_carpeta_por_nadie_y_una_serie_rota_no_da_cero(serie, tmp_path, capsys):
    (tmp_path / "dentro").symlink_to(serie)
    assert orden.main([str(tmp_path)]) == 0            # solo hay una: es esa
    (tmp_path / "segunda").symlink_to(serie)
    assert orden.main([str(tmp_path)]) == 1
    assert f"({banco.CORTES} cortes)" in capsys.readouterr().err
    assert orden.main([str(tmp_path / "no-existe.zip")]) == 1
    (tmp_path / "vacia").mkdir()
    assert orden.main([str(tmp_path / "vacia")]) == 1


@pytest.mark.parametrize("args", [
    ["--marcar"], ["--marcar", "--soy", "dentista"], ["--escribe-caso", "x.uos"]])
def test_una_orden_a_medias_se_rechaza_antes_de_leer_nada(args, tmp_path):
    with pytest.raises(SystemExit):
        orden.main([str(tmp_path), *args])


def test_una_marca_que_no_existe_no_se_guarda(serie, tmp_path, capsys):
    guardado = tmp_path / "control.json"
    assert orden.main([str(serie), "--json", str(guardado), "--soy", "dentista",
                       "--marca", "teeth=normal"]) == 1
    assert "el estado tiene que ser" in capsys.readouterr().err and not guardado.exists()


def test_el_recorrido_completo_pasa_a_la_compuerta_lo_que_hay_que_revisar(serie, tmp_path):
    """`caso_completo.py` ya tiene la pose en la mano: no espera a que exista el caso."""
    from ingestion_agents.mesh_agent import parse_stl
    from scipy.spatial import cKDTree

    cc = _script("caso_completo")
    tri = V[:len(V) - len(V) % 3].reshape(-1, 3, 3)
    registros = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    registros["v"] = tri
    malla = tmp_path / "scan.stl"
    malla.write_bytes(b"\0" * 80 + len(tri).to_bytes(4, "little") + registros.tobytes())
    etiquetas = FDI[cKDTree(V).query(parse_stl(malla)["positions"])[1]]

    r = revisa(_sin_tres_cortes(serie, tmp_path / "s", 0.6))
    motivos = cc.control_del_cbct(r, {}, _snapshot(), malla, etiquetas, tmp_path)
    assert [m.split(":")[0] for m in motivos] == ["CBCT"] * 2
    assert "Faltan 3 cortes" in motivos[0] and motivos[1].endswith("la corona en 13, 23")
    doc = json.loads((tmp_path / "control-cbct.json").read_text())["coverage"]
    assert len(doc["teeth"]) == 16 and doc["pose"]["rms_error_mm"] == 0.6

    # Sin pose, o con una que no sirve, solo lo que se sabe de la serie.
    for snapshot in (_snapshot(16.8), None):
        assert cc.control_del_cbct(r, {}, snapshot, malla, etiquetas, tmp_path) == motivos[:1]
    assert json.loads((tmp_path / "control-cbct.json").read_text())["coverage"] is None


# ── El banco ──────────────────────────────────────────────────────────────────────────────

def test_un_fallo_que_no_se_encuentra_o_sale_en_otro_sitio_puntua_como_tal():
    e = banco.Esperado("missing_slices", 3, alturas=((10.0, 11.0),))

    def acierta(code="missing_slices", count=3, donde=((10.1, 11.1),)) -> bool:
        return banco._acierta(e, Problema(code, "", "", count=count, ranges_mm=donde), paso=0.25)
    assert acierta()
    assert not acierta(count=2) and not acierta(code="blank_slices")
    assert not acierta(donde=((14.0, 15.0),)) and not acierta(donde=())


def test_los_apices_sorteados_no_salen_de_la_formula_que_se_prueba():
    """`dentro` decide por definición, sin la distancia al borde que usa `Campo`."""
    rng = np.random.default_rng(5)
    for _ in range(20):
        campo = banco.campo_al_azar(np.zeros(3), rng)
        q = rng.uniform(-120, 120, (500, 3))
        assert np.array_equal(banco.dentro(campo, q), campo.borde_mm(q) > 0)
    assert banco.puntua_dientes(3, 5)["wrong_crowns"] == 0


def test_los_criterios_son_los_del_documento():
    texto = (RAIZ / "docs/research/control-cbct.md").read_text(encoding="utf-8")
    for nombre in ("MAXIMO_SIN_ENCONTRAR", "MAXIMO_AVISOS_FALSOS", "MAXIMO_CONSECUENCIAS_FALSAS",
                   "MAXIMO_ERROR_BORDE_MM", "MAXIMO_SEGUNDOS", "MARGEN_CORTES"):
        valor = f"{getattr(banco, nombre):g}".replace(".", ",")
        assert f"`{nombre}` = {valor}" in texto, nombre


def test_los_originales_son_enlaces_que_no_se_escriben(serie, tmp_path):
    antes = _huellas(serie)
    c = banco.Copia(serie, tmp_path / "c")
    c.grises(lambda g: np.zeros_like(g), [0, 1])
    assert not c.rutas[0].is_symlink() and c.rutas[5].is_symlink()
    assert _huellas(serie) == antes
    assert pydicom.dcmread(c.rutas[0]).pixel_array.max() == 0
