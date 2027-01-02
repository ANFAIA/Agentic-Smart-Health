"""El color medido, desde que se mide hasta que entra en el snapshot.

Esto existe por un fallo concreto: `_con_color` usaba `dataclasses.replace` sobre un
`TwinSnapshot`, que es un modelo **pydantic**. La excepción caía dentro del `except` de la
apariencia, se anunciaba como «Error entrenando apariencia» y el contenedor salía completo
—con su PSNR, su cabecera y sus 13 coronas medidas en el PLY— y sin una sola pieza con
color en `clinical/observations.json`.

⚠️ **La prueba de `clinical_layer` no lo cogía y no podía cogerlo**: se le pasa a mano un
snapshot que ya trae el color. Lo que faltaba probar es el paso ANTERIOR, el que mete el
color en el snapshot.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from analysis_agents.denticion import area_normal, compara, registro
from core_schemas import (
    ClinicalAttributes,
    Denticion,
    Derivation,
    Hallazgo,
    Modality,
    Provenance,
    RegionalObservation,
    TwinSnapshot,
)
from ingestion_agents import ReportAgent, lector_local, synthetic

_RUTA = Path(__file__).resolve().parents[1] / "scripts" / "caso_completo.py"
_spec = importlib.util.spec_from_file_location("caso_completo", _RUTA)
assert _spec and _spec.loader
cc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cc)


@dataclass
class _Tono:
    """Lo que `tono_foto` devuelve por corona, con lo justo para esta prueba."""

    fdi: int
    lab: tuple
    n_pixeles: int
    foto_sha256: str
    correccion: tuple | None = None
    """La pendiente con la que se descontó la caída del flash. Ver
    `gaussian_engine.tono_foto.ajuste_de_iluminacion`."""


def _tono(fdi: int) -> _Tono:
    return _Tono(
        fdi=fdi,
        lab=((55.4, 9.6, 22.0), (58.1, 8.9, 21.0), (57.2, 9.0, 26.1)),
        n_pixeles=10205,
        foto_sha256="a" * 64,
        correccion=(0.65, 0.58, 0.68),
    )


def _snapshot(*observaciones: RegionalObservation) -> TwinSnapshot:
    return TwinSnapshot(
        acquisition_id="acq-1",
        timestamp=datetime.now(UTC),
        gaussian_field_ref="sha256:0",
        provenance=Provenance(source_file="x", modality=Modality.MESH, agent="a@0"),
        regional=list(observaciones),
    )


def _del_informe(fdi: str) -> RegionalObservation:
    return RegionalObservation(
        region_id=fdi,
        attributes=ClinicalAttributes(hallazgos=[Hallazgo.RESTAURACION]),
        timestamp=datetime.now(UTC),
        provenance=Provenance(
            source_file="informe.pdf", modality=Modality.REPORT,
            agent="report-agent@0.1.0", confidence=0.9,
            derivation=Derivation.DETERMINISTIC,
        ),
    )


def test_el_color_llega_al_snapshot() -> None:
    """⚠️ **La que faltaba.** Un snapshot pydantic no se copia con `dataclasses.replace`."""
    fus = cc._con_color(_snapshot(), [_tono(26), _tono(11)])
    con_color = {o.region_id for o in fus.regional if o.attributes.color is not None}
    assert con_color == {"26", "11"}


def test_el_color_se_anade_a_la_observacion_del_informe_en_vez_de_duplicarla() -> None:
    """Son dos afirmaciones sobre el mismo diente; `clinical_layer` agrupa por `region_id`.

    Si se creara una entrada aparte, la segunda pisaría a la primera y el contenedor
    perdería o el hallazgo o el color, según el orden.
    """
    fus = cc._con_color(_snapshot(_del_informe("26")), [_tono(26)])
    assert len(fus.regional) == 1
    obs = fus.regional[0]
    assert obs.attributes.hallazgos == [Hallazgo.RESTAURACION]
    assert obs.attributes.color.n_pixeles == 10205
    # La procedencia sigue siendo la del informe: el color no la reescribe.
    assert obs.provenance.modality is Modality.REPORT


def test_una_pieza_que_el_informe_no_menciona_estrena_observacion() -> None:
    """Con lo único que se sabe de ella, y declarando de qué foto salió."""
    fus = cc._con_color(_snapshot(_del_informe("26")), [_tono(17)])
    nueva = next(o for o in fus.regional if o.region_id == "17")
    assert nueva.provenance.modality is Modality.IMAGE
    assert nueva.provenance.source_file == "sha256:" + "a" * 64
    assert nueva.provenance.derivation is Derivation.DETERMINISTIC


def test_sin_tonos_el_snapshot_sale_intacto() -> None:
    """No medir color no es medirlo vacío: el snapshot es el mismo objeto."""
    antes = _snapshot(_del_informe("26"))
    assert cc._con_color(antes, []) is antes
    assert cc._con_color(None, [_tono(26)]) is None


def test_la_correccion_de_iluminacion_viaja_con_el_color() -> None:
    """⚠️ **Sin este campo, dos tonos que no son comparables lo parecen.**

    Una pieza corregida y una cruda llevan escalas distintas: la cruda tiene dentro lo
    lejos que le llegó el flash. En el caso real eso valía 22,7 puntos de `L*` — el 21
    salía blanco y el 27 marrón siendo la misma boca. Si el campo no viajase, quien lea el
    contenedor no podría saber cuál de las dos cosas está mirando.
    """
    tono = _tono(11)
    snap = cc._con_color(_snapshot(), [tono])
    color = snap.regional[0].attributes.color
    assert color.correccion_iluminacion == tono.correccion

    crudo = _Tono(fdi=21, lab=tono.lab, n_pixeles=99, foto_sha256="b" * 64)
    snap2 = cc._con_color(_snapshot(), [crudo])
    # Ausente, NO cero: «no se corrigió» y «se corrigió con pendiente 0» son cosas
    # distintas, y sólo la primera hace el dato incomparable con el resto.
    assert snap2.regional[0].attributes.color.correccion_iluminacion is None


def test_los_pesos_de_las_etiquetas_salen_de_su_sidecar(tmp_path: Path) -> None:
    """`seg_teeth` declara los pesos que `segmentar_fdi.py` dejó junto a las etiquetas.

    Sin sidecar, o con uno sin `checkpoint`, no se adivina: `None`, que sale como null.
    """
    import json

    etq = tmp_path / "etiquetas_upper.npy"
    etq.write_bytes(b"")
    assert cc.pesos_de_etiquetas(etq) is None

    (tmp_path / "fdi_upper.json").write_text(json.dumps({"modelo": "x"}), encoding="utf-8")
    assert cc.pesos_de_etiquetas(etq) is None

    sha = "cd" * 32
    (tmp_path / "fdi_upper.json").write_text(
        json.dumps({"checkpoint": {"file": "c3.pt", "sha256": sha}}), encoding="utf-8")
    assert cc.pesos_de_etiquetas(etq) == sha and cc.version_de_etiquetas(etq) is None

    (tmp_path / "fdi_upper.json").write_text(
        json.dumps({"checkpoint": {"sha256": sha, "version": "abierto-1"}}), encoding="utf-8")
    assert cc.version_de_etiquetas(etq) == "abierto-1"


def test_la_apariencia_se_queda_solo_con_la_huella_de_las_etiquetas_que_lleva(
        tmp_path: Path) -> None:
    """Si se renumera con unas etiquetas que no dicen de quién son, la huella vieja sobra."""
    def dice(**modelo: str) -> None:
        (tmp_path / "fdi_upper.json").write_text(json.dumps({"checkpoint": modelo}))

    etiquetas = tmp_path / "etiquetas_upper.npy"
    dice(sha256="a" * 64, version="abierto-1")
    nueva = cc.con_pesos_de_etiquetas({"means": 1}, etiquetas)
    assert bytes(nueva["labels_weights_sha256"]).decode() == "a" * 64 and nueva["means"] == 1
    assert bytes(nueva["labels_version"]).decode() == "abierto-1"
    for sin_dato in (tmp_path / "otras.npy", None):
        assert cc.con_pesos_de_etiquetas(nueva, sin_dato) == {"means": 1}
    dice(sha256="b" * 64)  # el de siempre no dice su versión
    assert "labels_version" not in cc.con_pesos_de_etiquetas(nueva, etiquetas)


def test_la_lista_de_piezas_se_lee_del_mismo_sidecar(tmp_path: Path) -> None:
    import json

    etq = tmp_path / "etiquetas_upper.npy"
    etq.write_bytes(b"")
    assert cc.denticion_de_etiquetas(etq) is None
    (tmp_path / "fdi_upper.json").write_text(json.dumps({"modelo": "x"}), encoding="utf-8")
    assert cc.denticion_de_etiquetas(etq) is None

    bloque = {"source": "persona", "applied": False, "conflicts": []}
    (tmp_path / "fdi_upper.json").write_text(json.dumps({"dentition": bloque}), encoding="utf-8")
    assert cc.denticion_de_etiquetas(etq) == bloque


def test_avisa_si_el_informe_da_ausentes_y_se_numero_sin_lista() -> None:
    puestas = [17, 16, 15, 13, 12, 11, 21, 22, 23]
    aviso = cc.aviso_sin_lista(["14"], puestas)
    assert aviso is not None and "14" in aviso and "--denticion" in aviso
    # Detrás del 25 ausente no hay nada: ahí el modelo no tiene qué correr.
    assert cc.aviso_sin_lista(["25"], puestas) is None
    # De otra arcada, o un tercer molar, no dice nada de esta numeración.
    assert cc.aviso_sin_lista(["36", "18"], puestas) is None
    assert cc.aviso_sin_lista([], puestas) is None


def _pareja(a: int, b: int, accion: str = "cut", **mas: Any) -> dict[str, Any]:
    return {"pair": [a, b], "action": accion, "narrow": False, "review": False} | mas


def test_los_dientes_que_hay_que_mirar_van_en_un_renglon_por_motivo() -> None:
    avisos = cc.avisos_de_piezas([
        _pareja(11, 21),
        _pareja(36, 37, "joined", kept_code=37, review=True),
        _pareja(46, 47, "joined", kept_code=46, review=True),
        _pareja(14, 15, "kept", narrow=True, review=True),
        _pareja(25, 26, review=True),
    ])

    assert [a.split(":")[0] for a in avisos] == [
        "FDI 36 y 37 (queda el 37) · 46 y 47 (queda el 46)", "FDI 14 y 15", "FDI 25 y 26"]
    assert "solo cabe un diente" in avisos[0] and "no hay sitio" in avisos[1]
    assert "demasiado larga" in avisos[2]
    assert cc.avisos_de_piezas([_pareja(11, 21)]) == []


def test_dos_coronas_de_ancho_muy_distinto_se_avisan_una_sola_vez() -> None:
    """Si la pareja ya lleva otro aviso, con ese basta."""
    avisos = cc.avisos_de_piezas([_pareja(14, 15, "kept", narrow=True, review=True),
                                  _pareja(45, 46)], [(15, 14), (46, 45), (23, 24)])

    assert [a.split(":")[0] for a in avisos] == ["FDI 14 y 15", "FDI 46 y 45 · 23 y 24"]
    assert "mucho más ancha" in avisos[1]


# --- de qué colores se guarda el número -------------------------------------------------------- #
PUESTAS = [17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27]
IZQUIERDA = {21, 22, 23, 24, 25, 26, 27}


def _lista(estados: dict[str, str], **mas: Any) -> dict[str, Any]:
    """Una lista de dientes con todos los del escaneo, menos lo que cambie `estados`."""
    return {"states": {str(c): "present" for c in PUESTAS} | estados, **mas}


def test_donde_el_escaner_y_la_lista_no_cuadran_el_numero_no_es_seguro() -> None:
    """Los números de ese lado están corridos o la lista está mal."""
    assert cc.piezas_en_duda(PUESTAS, _lista({})) == set()
    assert cc.piezas_en_duda(PUESTAS, _lista({"18": "absent", "26": "implant"})) == set()
    # El escáner trae una que la lista da por ausente, o le falta una con otras detrás.
    assert cc.piezas_en_duda(PUESTAS, _lista({"26": "absent"})) == IZQUIERDA
    assert cc.piezas_en_duda([c for c in PUESTAS if c != 24], _lista({})) == IZQUIERDA - {24}
    # Le falta la última: detrás no hay números que correr.
    assert cc.piezas_en_duda(PUESTAS, _lista({"28": "present"})) == set()
    # Si de una no se dice nada, puede ser justo la que falta. De un 8 no hace falta saberlo.
    assert cc.piezas_en_duda(PUESTAS, _lista({"25": "not_examined"})) == IZQUIERDA
    assert cc.piezas_en_duda(PUESTAS, _lista({"28": "not_examined"})) == set()
    assert cc.piezas_en_duda(PUESTAS, {"states": {"11": "present"}}) == set(PUESTAS)
    # Un diente de leche lleva el código del que le sucede. Los demás de su lado, no.
    assert cc.piezas_en_duda(PUESTAS, _lista({"15": "absent"}, primary_teeth={"55": 15})) == {15}
    # Y un 8 que no existe es encía de detrás de la última muela: solo se duda de él.
    assert cc.piezas_en_duda([*PUESTAS, 28], _lista({"28": "absent"})) == {28}


def test_donde_el_modelo_dudaba_el_numero_no_es_seguro_aunque_cuadre(tmp_path: Path) -> None:
    (tmp_path / "fdi_upper.json").write_text(
        '{"doubts": [{"fdi": 25, "kind": "uncertain_number", "value": 0.4}]}')
    dudas = cc.dudas_de_etiquetas(tmp_path / "etiquetas_upper.npy")
    assert cc.piezas_en_duda(PUESTAS, _lista({}), dudas) == IZQUIERDA
    valen, motivos = cc.colores_con_numero([SimpleNamespace(fdi=f) for f in (11, 21)], PUESTAS,
                                           _lista({}), dudas)
    assert [t.fdi for t in valen] == [11] and "el modelo duda" in motivos[0]
    # Con C3, que no dice de qué duda, todo sigue como estaba.
    (tmp_path / "fdi_upper.json").write_text('{"modelo": "c3"}')
    assert cc.dudas_de_etiquetas(tmp_path / "etiquetas_upper.npy") == []


@pytest.mark.parametrize("aplicada", [True, False])
def test_que_el_escaner_siga_la_lista_no_comprueba_los_numeros(aplicada: bool) -> None:
    """⚠️ La 22 se sacó y la lista aún la da por presente. Al numerar con ella, la 23 pasa a ser la
    22, la 24 la 23, y así hasta el final: el escáner dice lo mismo que la lista y cinco dientes
    llevan el número de otro. Lo que veía el modelo sin ella no cuadraba, y la compuerta lo dice.

    Con `--solo-avisa` el escáner lleva los números del modelo, y basta un resto de la 22 para que
    las piezas sean las mismas."""
    vieja = Denticion(origen="persona", revisada=True, piezas={str(c): "presente" for c in PUESTAS})
    areas = {c: area_normal(c) for c in PUESTAS} | {22: 3.0}
    bloque = registro(vieja, "upper", areas, compara(areas, vieja, "upper"), aplicada=aplicada)
    assert cc.piezas_en_duda(PUESTAS, bloque) == IZQUIERDA
    # Si lo que veía el modelo ya era lo que dice la lista, sí están comprobados.
    areas[22] = area_normal(22)
    bloque = registro(vieja, "upper", areas, compara(areas, vieja, "upper"), aplicada=aplicada)
    assert cc.piezas_en_duda(PUESTAS, bloque) == set()


def test_un_color_solo_se_guarda_con_un_numero_comprobado() -> None:
    """⚠️ El modelo que numera el escaneo corre a veces un lado entero, y sin la lista de dientes no
    lo nota nadie: el color del 16 quedaba guardado en el 15."""
    tonos = [SimpleNamespace(fdi=f) for f in (12, 11, 21, 22)]
    assert cc.colores_con_numero(tonos, PUESTAS, _lista({})) == (tonos, [])
    # Donde no cuadran, no. El otro lado sí.
    valen, motivos = cc.colores_con_numero(tonos, PUESTAS, _lista({"26": "absent"}))
    assert [t.fdi for t in valen] == [12, 11]
    assert len(motivos) == 1 and "21, 22" in motivos[0] and "11" not in motivos[0]
    # Sin lista, ninguno, y se dice cómo se arregla.
    valen, motivos = cc.colores_con_numero(tonos, PUESTAS, None)
    assert valen == [] and len(motivos) == 1 and "--denticion" in motivos[0]
    # Si no hay colores, no hay nada que decir.
    assert cc.colores_con_numero([], PUESTAS, None) == ([], [])


# --- quién lee los informes ------------------------------------------------------------------- #
def _arranca(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *extra: str) -> dict[str, Any]:
    """Lanza el recorrido con una ingesta de mentira y devuelve cómo se la pidió.

    La ingesta lee el informe de verdad y dice que no hay CBCT, así que el recorrido para ahí.
    """
    pedido: dict[str, Any] = {}

    class Ingesta:
        def __init__(self, *_: object, **como: object) -> None:
            pedido.update(como)

        def run(self, caso: Any) -> SimpleNamespace:
            return SimpleNamespace(outcomes=[ReportAgent().ingest(caso.reports[0])],
                                   snapshot=None, latency_s=0.0, hitl_reasons=[])

    synthetic.write_case(tmp_path / "caso", with_dicom=False)
    (tmp_path / "caso/informe.txt").unlink()
    (tmp_path / "caso/informe.pdf").write_bytes(b"%PDF")
    monkeypatch.setattr("ingestion_agents.report_agent.extract_text",
                        lambda _: "Ana Ejemplo. El diente 14 no tiene un pH de 5,2.")
    monkeypatch.setattr(cc, "IngestionPipeline", Ingesta)
    monkeypatch.setattr(sys, "argv", ["caso_completo.py", "--caso", str(tmp_path / "caso"),
                                      "--salida", str(tmp_path / "salida"), *extra])
    assert cc.main() == 1
    return pedido


def test_un_modelo_solo_lee_los_informes_si_se_pide(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    pedido = _arranca(monkeypatch, tmp_path)
    assert (pedido["report_backend"], pedido["report_model"]) == ("rules", None)
    assert "report_model" not in json.loads((tmp_path / "salida/run-record.json").read_text())
    # Lo que hay que mirar, con su frase, se ve en la terminal.
    assert "✎ 14: pH 5.2" in (dicho := capsys.readouterr().out) and "no tiene un pH" in dicho


def test_el_modelo_que_lee_queda_en_el_registro_con_la_huella_de_sus_pesos(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(lector_local, "version", lambda m: f"{m}@0123")
    pedido = _arranca(monkeypatch, tmp_path, "--informes-en-prosa", "--modelo-informes", "m:9b")
    assert (pedido["report_backend"], pedido["report_model"]) == ("local", "m:9b")
    registro = json.loads((tmp_path / "salida/run-record.json").read_text())
    assert registro["report_model"] == "m:9b@0123"


def test_sin_servidor_el_recorrido_no_empieza(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """Se sabría veinte minutos después, con todo lo demás hecho."""
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:1")
    with pytest.raises(SystemExit) as fin:
        _arranca(monkeypatch, tmp_path, "--informes-en-prosa")
    assert fin.value.code == 2 and not (tmp_path / "salida").exists()
    assert "No hay un servidor" in capsys.readouterr().err


def test_la_malla_mejorada_no_sale_del_contenedor_de_OTRA_vuelta(tmp_path: Path) -> None:
    """⚠️ Se cogía el primer `.uos` de la carpeta. Si esta vuelta no escribía ninguno, la malla
    salía del de la anterior y se daba por nueva, con código 0."""
    from agent_orchestrator import PipelineResult
    from core_schemas import ModalityStatus
    from export_agents import ExportOutput

    (tmp_path / "export").mkdir()
    (viejo := tmp_path / "export" / "caso.uos").write_bytes(b"el de ayer")

    def vuelta(estado: ModalityStatus, ruta: Path | None) -> PipelineResult:
        return PipelineResult(snapshot=None, exports=[
            ExportOutput(agent="uos-export-agent@0", status=estado, path=ruta)])

    assert cc.contenedor_escrito(vuelta(ModalityStatus.MISSING, None)) is None
    assert cc.contenedor_escrito(vuelta(ModalityStatus.FAILED, None)) is None
    assert cc.contenedor_escrito(PipelineResult(snapshot=None)) is None
    assert cc.contenedor_escrito(vuelta(ModalityStatus.OK, viejo)) == viejo


def test_un_canal_que_falta_dice_por_que_en_la_consola() -> None:
    """Un canal que falta no llega a la compuerta: o se dice aquí, o no se dice."""
    from core_schemas import ModalityStatus
    from export_agents import ExportOutput

    def linea(estado: ModalityStatus, **mas) -> str:
        return cc.linea_de_canal(ExportOutput(agent="uos-export-agent@0", status=estado, **mas))

    falta = linea(ModalityStatus.MISSING, detail="no hay registro")
    assert falta.split() == ["uos-export-agent", "missing", "no", "hay", "registro"]
    assert linea(ModalityStatus.OK, max_deviation_mm=0.0, detail="x").endswith("0.000000 mm")
    # El que falla ya lo cuenta la compuerta: aquí se repetiría.
    assert "se rompió" not in linea(ModalityStatus.FAILED, detail="se rompió")


def test_si_la_malla_mejorada_no_se_escribe_se_ve_el_error() -> None:
    import subprocess

    def dicho(codigo: int, sale: str, error: str) -> str:
        return cc.di_malla_mejorada(subprocess.CompletedProcess([], codigo, sale, error))

    mal = dicho(1, "leyendo\n", "Traceback\n  …\nValueError: no hay campo\n")
    assert mal.endswith("no se ha escrito: ValueError: no hay campo") and "Traceback" not in mal
    assert "no se ha escrito" not in dicho(0, "hecho\n", "un aviso cualquiera\n")


@pytest.mark.parametrize(("entrada", "porque"), [
    ({"field": "mobility", "value": "2", "target": {"tooth": "16"}}, "sin su escala"),
    ({"field": "lesion_photo", "value": "otra.jpg", "target": {"lesion": 1}},
     "no están en el caso, en `lesion_photo` (lesion 1)"),
])
def test_una_ficha_que_no_encaja_se_dice_antes_de_empezar(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
        entrada: dict, porque: str) -> None:
    """La exportación es lo último: enterarse allí tira todo lo anterior."""
    import json

    ficha = tmp_path / "ficha.json"
    ficha.write_text(json.dumps({"schema": "uos-record/1.0", "entries": [entrada]}),
                     encoding="utf-8")
    (tmp_path / "caso").mkdir()
    monkeypatch.setattr(sys, "argv", [
        "caso_completo.py", "--caso", str(tmp_path / "caso"), "--ficha", str(ficha),
        "--salida", str(tmp_path / "salida")])
    with pytest.raises(SystemExit) as fallo:
        cc.main()
    assert fallo.value.code == 2
    dicho = capsys.readouterr().err
    assert porque in dicho and "otra.jpg" not in dicho  # el nombre suele ser el del paciente


@pytest.mark.parametrize("registro, dice", [
    ("cortes", "0146eba08b5c95d280fb585d42d2269d148c507c"),
    ("anatomico", "0146eba08b5c95d280fb585d42d2269d148c507c"),
    ("bordes", "se espera auto o clasico"),
])
def test_un_registro_que_no_existe_se_dice_antes_de_empezar(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
        registro: str, dice: str) -> None:
    """`cortes` y `anatomico` se quitaron: se dice en qué commit está su código."""
    monkeypatch.setattr(sys, "argv", ["caso_completo.py", "--caso", str(tmp_path), "--registro",
                                      registro, "--salida", str(tmp_path / "salida")])
    with pytest.raises(SystemExit) as fin:
        cc.main()
    assert fin.value.code == 2 and not (tmp_path / "salida").exists()
    assert dice in capsys.readouterr().err


def test_la_mordida_solo_entra_si_salio_del_escaneo_de_este_caso(tmp_path: Path) -> None:
    import hashlib
    import json

    from core_schemas import Medida

    malla = tmp_path / "arcada.stl"
    malla.write_bytes(b"solid")
    medida = Medida(nombre="resalte (overjet)", valor=2.5, unidad="mm",
                    provenance=Provenance(source_file="x", modality=Modality.MESH, agent="a@0"))
    # Un fichero de cuando el solapamiento aún se daba: hoy está desactivado y no entra.
    apagada = medida.model_copy(update={"nombre": "solapamiento (overbite)"})
    datos = {"escaneos": [hashlib.sha256(b"solid").hexdigest(), "otra arcada"],
             "medidas": [m.model_dump(mode="json") for m in (medida, apagada)],
             "motivos": ["revisar"]}
    fichero = tmp_path / "mordida.json"
    fichero.write_text(json.dumps(datos), encoding="utf-8")
    assert cc.lee_mordida(fichero, malla) == ([medida], ["revisar"])

    malla.write_bytes(b"de otra persona")
    for ajena in (malla, None):
        with pytest.raises(SystemExit, match="de este caso"):
            cc.lee_mordida(fichero, ajena)


MODELO = "Visualization_DigitalModelUnsectioned_18-28.stl"


@pytest.mark.parametrize(("nombres", "elegido", "otros"), [
    # Dos de arriba. El modelo cerrado se apartaba sin decirlo.
    (["7 UpperJawScan.stl", MODELO], "7 UpperJawScan.stl", [MODELO]),
    ([MODELO], MODELO, []),
    # «Visualization» va antes que «Zapata», y el modelo cerrado no se prefiere al escaneo.
    (["Zapata UpperJawScan.stl", MODELO], "Zapata UpperJawScan.stl", [MODELO]),
    (["a UpperJawScan.stl", "b UpperJawScan.STL", "._a UpperJawScan.stl"], "a UpperJawScan.stl",
     ["b UpperJawScan.STL"]),
    # Un apellido no es la mordida, y la mordida sola no es el escaneo de una arcada.
    (["Bitencourt BiteScan1.stl", "Bitencourt UpperJawScan 2.stl", "Bitencourt UpperJawScan.stl"],
     "Bitencourt UpperJawScan 2.stl", ["Bitencourt UpperJawScan.stl"]),
    (["bite.stl", "registro de mordida.stl"], None, []),
    (["Mandíbula.stl", "Maxilar.stl"], "Mandíbula.stl", []),
    # Una exportación completa del escáner: ni la otra arcada ni la mordida son una duda.
    (["A BiteScan1.stl", "A BiteScan2.stl", "A LowerJawScan.stl", "A UpperJawScan.stl"],
     "A LowerJawScan.stl", []),
    # Si el nombre no dice de qué arcada es, podría ser.
    (["escaneo.stl", "otro.stl", "A LowerJawScan.stl"], "A LowerJawScan.stl",
     ["escaneo.stl", "otro.stl"]),
    ([], None, []),
    (["A UpperJawScan.PLY"], "A UpperJawScan.PLY", []),
    # El mismo escaneo en los dos formatos es uno, y sigue siendo el STL.
    (["A UpperJawScan.ply", "A UpperJawScan.stl"], "A UpperJawScan.stl", []),
    (["A UpperJawScan.ply", "B UpperJawScan.stl", MODELO], "B UpperJawScan.stl",
     ["A UpperJawScan.ply", MODELO]),
    # El modelo cerrado no se prefiere al escaneo, venga en lo que venga.
    (["A UpperJawScan.ply", MODELO], "A UpperJawScan.ply", [MODELO]),
    (["BiteScan1.ply", "notas.txt"], None, []),
])
def test_si_hay_varios_escaneos_se_sabe_cuales_podrian_ser(
        tmp_path: Path, nombres: list[str], elegido: str | None, otros: list[str]) -> None:
    for n in nombres:
        (tmp_path / n).touch()
    malla = cc.descubre(tmp_path).mesh
    assert (malla.name if malla else None) == elegido
    if malla:
        assert [p.name for p in cc.otros_escaneos(malla, tmp_path)] == otros


def test_se_puede_elegir_el_escaneo_y_si_nadie_lo_elige_lo_sabe_quien_revisa(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Se usaba el primero por orden de nombre, y nada decía que había otro. Y la visita salía
    siempre con la fecha del día en que se exporta."""
    import hashlib
    import struct
    import zipfile

    import numpy as np
    import pydicom
    from ingestion_agents.mesh_agent import read_mesh

    caso = tmp_path / "caso"
    synthetic.write_case(caso, spacing=1.2)
    (caso / "cbct").rename(caso / "cbct_files")
    for corte in (caso / "cbct_files").iterdir():  # como los deja quien borra los datos
        ds = pydicom.dcmread(corte)
        ds.StudyDate = ""
        ds.save_as(corte)
    malla = read_mesh(next(caso.rglob("*.obj")))
    t = np.zeros(len(malla["faces"]), dtype=[("n", "<3f4"), ("v", "<3,3f4"), ("a", "<u2")])
    for nombre, escala in (("Pérez UpperJawScan.stl", 1.1), (MODELO, 1.0)):
        t["v"] = malla["positions"][malla["faces"]] * escala
        (caso / nombre).write_bytes(bytes(80) + struct.pack("<I", len(t)) + t.tobytes())

    def corre(*extra: str) -> tuple[str, str, bool, str]:
        salida = tmp_path / f"salida{len(extra)}"
        monkeypatch.setattr(sys, "argv", ["caso_completo.py", "--caso", str(caso), "--salida",
                                          str(salida), *extra])
        assert cc.main() == 0
        with zipfile.ZipFile(next((salida / "export").glob("*.uos"))) as z:
            manifiesto = json.loads(z.read("manifest.json"))
            escaner = next(a for a in manifiesto["assets"] if a["id"] == "asset.ios")
            dentro = b"".join(z.read(n) for n in z.namelist() if n.endswith(".json"))
        return (capsys.readouterr().out, escaner["sha256"], "Pérez".encode() in dentro,
                manifiesto["visits"][0]["date"])

    def huella(nombre: str) -> str:
        return hashlib.sha256((caso / nombre).read_bytes()).hexdigest()

    dicho, usado, lleva_el_nombre, _ = corre()
    assert usado == huella("Pérez UpperJawScan.stl")
    assert f"⚠ Se usa Pérez UpperJawScan.stl, y también podría ser {MODELO}" in dicho
    assert "· Escáner: en la carpeta hay 2 escaneos que podrían ser el del caso" in dicho
    assert not lleva_el_nombre
    assert "· Fecha: nadie ha dicho cuándo fue la visita" in dicho

    dicho, usado, _, dia = corre("--escaneo", str(caso / MODELO), "--fecha-visita", "2025-03-04")
    assert usado == huella(MODELO) and "Escáner:" not in dicho and "podría ser" not in dicho
    assert dia == "2025-03-04" and "Fecha:" not in dicho

    for no_vale in (("--escaneo", str(caso / "no.stl")), ("--fecha-visita", "2999-06-15"),
                    ("--escaneo", str(next(caso.glob("*.obj"))))):
        monkeypatch.setattr(sys, "argv", ["caso_completo.py", "--caso", str(caso), "--salida",
                                          str(tmp_path / "x"), *no_vale])
        with pytest.raises(SystemExit) as fallo:
            cc.main()
        assert fallo.value.code == 2


def test_un_escaneo_en_ply_hace_el_recorrido_entero(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Y en el `.uos`, el original dice que es un PLY. Los números de sus dientes valen: el PLY
    ordena los vértices como el STL."""
    import hashlib
    import zipfile

    import numpy as np
    from ingestion_agents.mesh_agent import read_mesh
    from uos import validate

    caso = tmp_path / "caso"
    synthetic.write_case(caso, spacing=1.2)
    (caso / "cbct").rename(caso / "cbct_files")
    malla = read_mesh(obj := next(caso.rglob("*.obj")))
    obj.unlink()
    V, F = malla["positions"].astype("<f4"), malla["faces"]
    caras = np.zeros(len(F), [("n", "u1"), ("i", "<i4", 3)])
    caras["n"], caras["i"] = 3, F
    (ply := caso / "Pérez UpperJawScan.ply").write_bytes(
        (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\nproperty float x\n"
         f"property float y\nproperty float z\nelement face {len(F)}\n"
         "property list uchar int vertex_indices\nend_header\n").encode()
        + V.tobytes() + caras.tobytes())
    leida = read_mesh(ply)["positions"]
    np.save(tmp_path / "etiquetas_upper.npy",
            np.where(leida[:, 2] > np.median(leida[:, 2]), 11, 0))

    monkeypatch.setattr(sys, "argv", ["caso_completo.py", "--caso", str(caso), "--salida",
                                      str(tmp_path / "s"), "--paciente", "P-1",
                                      "--fdi", str(tmp_path / "etiquetas_upper.npy")])
    assert cc.main() == 0
    assert "malla    sí" in capsys.readouterr().out
    uos = next((tmp_path / "s/export").glob("*.uos"))
    assert validate(uos).errors == []
    with zipfile.ZipFile(uos) as z:
        assets = {a["id"]: a for a in json.loads(z.read("manifest.json"))["assets"]}
        assert "Pérez".encode() not in b"".join(z.read(n) for n in z.namelist())
        numeros = json.loads(z.read(assets["asset.seg_teeth"]["sidecar_uri"]))
    assert assets["asset.ios"]["media_type"] == "model/ply"
    assert assets["asset.ios"]["sha256"] == hashlib.sha256(ply.read_bytes()).hexdigest()
    assert numeros["encoding"]["count"] == len(leida)


def test_con_un_cbct_que_no_se_puede_cargar_y_sin_escaneo_no_se_promete_nada(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Decía que el caso saldría sin el CBCT, y no había nada más que sacar."""
    import pydicom

    synthetic.write_case(tmp_path, spacing=1.2)
    (tmp_path / "cbct").rename(tmp_path / "cbct_files")
    for malla in tmp_path.glob("*.obj"):
        malla.unlink()
    for corte in (tmp_path / "cbct_files").iterdir():
        ds = pydicom.dcmread(corte)
        del ds.PixelSpacing
        ds.save_as(corte)

    for extra in ([], ["--seguir-igual"]):
        monkeypatch.setattr(sys, "argv", ["caso_completo.py", "--caso", str(tmp_path),
                                          "--salida", str(tmp_path / "s"), *extra])
        assert cc.main() == 1
        dicho = " ".join(capsys.readouterr().out.split())
        assert "sin escaneo no queda caso que sacar" in dicho and "saldrá sin él" not in dicho


@pytest.mark.parametrize("falta", ["ImagePositionPatient", "PixelSpacing", None])
def test_un_cbct_que_no_se_puede_cargar_se_queda_fuera_y_el_caso_sale(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
        falta: str | None
) -> None:
    """Con `--seguir-igual` se cargaba igual y todo salía deformado. Ahora la ingesta no lo carga, y
    sin él no salía nada. Con `None`, el caso no trae ningún CBCT."""
    import struct
    import zipfile

    import numpy as np
    import pydicom
    from ingestion_agents.mesh_agent import read_mesh
    from uos import validate

    caso = tmp_path / "caso"
    synthetic.write_case(caso, spacing=1.2, with_dicom=falta is not None)
    if falta:
        (caso / "cbct").rename(caso / "cbct_files")
        for corte in (caso / "cbct_files").iterdir():
            ds = pydicom.dcmread(corte)
            delattr(ds, falta)
            ds.save_as(corte)
    obj = read_mesh(next(caso.glob("*.obj")))
    t = np.zeros(len(obj["faces"]), dtype=[("n", "<3f4"), ("v", "<3,3f4"), ("a", "<u2")])
    t["v"] = obj["positions"][obj["faces"]]
    (stl := caso / "Pérez UpperJawScan.stl").write_bytes(
        bytes(80) + struct.pack("<I", len(t)) + t.tobytes())
    V = read_mesh(stl)["positions"]
    np.save(tmp_path / "fdi.npy", np.where(V[:, 2] > np.median(V[:, 2]), 11, 0))

    def corre(*extra: str) -> tuple[int, str]:
        monkeypatch.setattr(sys, "argv", [
            "caso_completo.py", "--caso", str(caso), "--salida", str(tmp_path / "s"), "--fdi",
            str(tmp_path / "fdi.npy"), "--modelo", "no-hay.pt", "--ajusta-campo", *extra])
        return cc.main(), " ".join(capsys.readouterr().out.split())

    # Se para, y dice de una vez todo lo que hace falta para seguir.
    termina, dicho = corre()
    assert termina == 1 and "repite con `--seguir-igual`" in dicho
    if falta:
        assert "el caso saldrá sin él. Di también de qué paciente es" in dicho
    termina, dicho = corre("--seguir-igual")
    assert termina == 1 and "Repetir con `--paciente ID`" in dicho
    assert not (tmp_path / "s/export").exists()

    termina, dicho = corre("--seguir-igual", "--paciente", "P-1")
    _, _, compuerta = dicho.partition("GATE DE REVISIÓN HUMANA")
    porque = "no se ha podido cargar" if falta else "no lo trae"
    assert termina == 0 and f"· El caso sale sin CBCT, porque {porque}:" in compuerta
    uos = next((tmp_path / "s/export").glob("*.uos"))
    informe = validate(uos)
    assert informe.valid and [n.value for n in informe.levels] == ["UOS-Core"]
    with zipfile.ZipFile(uos) as z:
        dentro = {a["id"] for a in json.loads(z.read("manifest.json"))["assets"]}
        motivos = json.loads(z.read("clinical/observations.json"))["review"]["reasons"]
        nota = json.loads(z.read("provenance/chain.json"))["links"][-1]["note"]
    assert {"asset.scene", "asset.seg_teeth"} <= dentro
    assert not dentro & {"asset.ct_001", "asset.field"}
    assert any("El caso sale sin CBCT" in m for m in motivos)
    assert (f"the DICOM series (no `{falta}`)" in nota) is bool(falta)


def test_el_segmentador_lee_cada_punto_en_su_corte(tmp_path, monkeypatch):
    """La probabilidad se leía en el corte de arriba la mitad de las veces: los puntos se guardan
    con 32 bits y el redondeo los deja a un lado o al otro de su corte."""
    import struct

    import numpy as np
    from fusion_agents.registration import matrix_to_quaternion
    from ingestion_agents import ArtifactStore, CBCTAgent
    from ingestion_agents.mesh_agent import read_mesh

    synthetic.write_case(tmp_path / "caso", spacing=1.2)
    obj = read_mesh(next((tmp_path / "caso").rglob("*.obj")))
    t = np.zeros(len(obj["faces"]), dtype=[("n", "<3f4"), ("v", "<3,3f4"), ("a", "<u2")])
    t["v"] = obj["positions"][obj["faces"]]
    (stl := tmp_path / "escaneo.stl").write_bytes(
        bytes(80) + struct.pack("<I", len(t)) + t.tobytes())
    almacen = ArtifactStore(tmp_path / "a")
    ref = CBCTAgent(almacen).ingest(tmp_path / "caso/cbct").artifact_ref
    campo = almacen.load(ref)
    alturas = np.unique((campo["centers"][:, 2] + campo["origin"][2]).round(3))

    monkeypatch.syspath_prepend(_RUTA.parent)
    import composicion_cbct_ios

    monkeypatch.setattr(  # la probabilidad de cada corte es su número
        composicion_cbct_ios, "probabilidad_por_modelo",
        lambda v, *_, **__: np.broadcast_to(np.arange(len(v))[:, None, None] / 1000, v.shape))
    V = read_mesh(stl)["positions"]
    etiquetas = np.where(V[:, 2] > np.median(V[:, 2]), 11, 0)
    fabrica = cc._fabrica_segmentador(
        SimpleNamespace(mesh=stl, cbct=tmp_path / "caso/cbct"),
        SimpleNamespace(modelo=Path("m.pt"), sin_recorte_apical=True), almacen, etiquetas, [])
    segmentador = fabrica(SimpleNamespace(
        gaussian_field_ref=ref, provenance=SimpleNamespace(transform=SimpleNamespace(
            rotation=matrix_to_quaternion(np.eye(3)), translation=(0.0, 0.0, 0.0)))))

    corte = segmentador.probabilidad_en(campo["centers"]) * 1000
    paso = np.diff(alturas).min()
    suyo = (campo["centers"][:, 2] + campo["origin"][2] - alturas[0]) / paso
    assert np.ptp(corte - suyo) < 0.01  # el mismo corte para todos, contando desde el primero
    assert segmentador.escaneo is not None, "y mira el escaneo, encía incluida"


@pytest.mark.parametrize("etiquetas, dice", [
    (None, "--fdi"), ([0, 0], "--fdi"), ([11], "--red-fotos")])
def test_sin_numeros_o_sin_la_red_las_fotos_no_se_ponen_y_se_dice(
        tmp_path: Path, etiquetas: Any, dice: str) -> None:
    salida = cc.fotos_sobre_el_escaneo(tmp_path / "no-esta.pt", None, ([], []), etiquetas, [],
                                       tmp_path)
    assert salida[:2] == (None, None) and dice in salida[2]


def test_las_fotos_se_situan_con_la_otra_arcada_si_se_da(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    (red := tmp_path / "red.pt").write_bytes(b"pesos")
    np.savez(otra := tmp_path / "segmentacion_lower.npz", V=np.zeros((3, 3)), F=np.eye(3),
             limpias=np.array([31, 31, 0]))
    visto: dict[str, Any] = {}
    monkeypatch.setattr("gaussian_engine.dientes_foto.carga", lambda ruta: ruta.read_bytes())
    monkeypatch.setattr("gaussian_engine.apariencia_foto.proyecta_apariencia",
                        lambda *que, **como: visto.update(como, que=que) or (None, "nada"))
    salida = cc.fotos_sobre_el_escaneo(red, otra, ("v", "f"), [11], ["una.jpg"], tmp_path)
    assert visto["que"] == ("v", "f", [11], ["una.jpg"], b"pesos")
    assert visto["otra"][2].tolist() == [31, 31, 0] and visto["destino"] == tmp_path
    # Si ninguna foto vale, lo que se sabe de ellas llega igual.
    assert salida == (None, "nada", "ninguna foto encaja en el escaneo")
    cc.fotos_sobre_el_escaneo(red, None, ("v", "f"), [11], ["una.jpg"], tmp_path)
    assert visto["otra"] is None


def _con_las_fotos(tmp_path: Path, un_tono: Any) -> tuple[Any, Any, list[str]]:
    (red := tmp_path / "red.pt").write_bytes(b"pesos")
    return cc.color_de_las_fotos(red, None, ("v", "f"), [11], ["una.jpg"], tmp_path, un_tono)


def _un_tono() -> tuple[dict, Any]:
    return {"means": 1}, SimpleNamespace(motivos=["tono sin corregir"])


def _falla(texto: str) -> Any:
    def hace(*_: Any, **__: Any) -> Any:
        raise RuntimeError(texto)
    return hace


def test_si_falla_la_red_cada_diente_lleva_un_tono_y_se_dice(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("gaussian_engine.dientes_foto.carga",
                        _falla("CUDA out of memory: /casos/ana-perez/red.pt"))
    params, color, avisos = _con_las_fotos(tmp_path, _un_tono)
    assert params == {"means": 1} and len(avisos) == 2 and avisos[1] == "tono sin corregir"
    assert "ha fallado el programa (RuntimeError)" in avisos[0]
    assert "Cada diente lleva un tono" in avisos[0] and "ana-perez" not in avisos[0]
    # Y si tampoco se puede sacar un tono, que el caso va sin color.
    params, color, avisos = _con_las_fotos(tmp_path, _falla("sin Blender"))
    assert params is None and color is None
    assert len(avisos) == 1 and "El caso va sin el color de las fotos" in avisos[0]


def test_el_tono_de_unas_fotos_que_no_encajan_puede_ser_de_otro_y_se_dice(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("gaussian_engine.dientes_foto.carga", lambda ruta: ruta)
    salida: list[Any] = [None, SimpleNamespace(motivos=["foto sha256:ab: no da color"])]
    monkeypatch.setattr("gaussian_engine.apariencia_foto.proyecta_apariencia",
                        lambda *_, **__: tuple(salida))
    _, _, avisos = _con_las_fotos(tmp_path, _un_tono)
    assert avisos[0] == "foto sha256:ab: no da color"
    assert "si no son de este paciente, ese tono tampoco es el suyo" in avisos[1]
    # Si alguna encaja, no se saca ningún tono.
    salida[0] = {"fotos_proyectadas": 1}
    params, _, avisos = _con_las_fotos(tmp_path, _falla("no se llama"))
    assert params == salida[0] and avisos == ["foto sha256:ab: no da color"]


def test_una_antagonista_que_no_es_se_dice_antes_de_empezar(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    (mala := tmp_path / "lower.npz").write_bytes(b"no es un npz")
    (tmp_path / "caso").mkdir()
    monkeypatch.setattr(sys, "argv", [
        "caso_completo.py", "--caso", str(tmp_path / "caso"), "--antagonista", str(mala),
        "--salida", str(tmp_path / "salida")])
    with pytest.raises(SystemExit) as fin:
        cc.main()
    assert fin.value.code == 2 and "--antagonista" in capsys.readouterr().err
