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
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pytest
from core_schemas import (
    ClinicalAttributes,
    Derivation,
    Hallazgo,
    Modality,
    Provenance,
    RegionalObservation,
    TwinSnapshot,
)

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
    assert cc.pesos_de_etiquetas(etq) == sha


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
