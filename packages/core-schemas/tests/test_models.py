"""Tests del contrato de datos (`core-schemas`).

Cubren las garantías que ahora tienen lógica clínica, no solo tipos:
  · versión de contrato serializada  (schema_version)
  · manejo explícito de fallos de ingesta  (ModalityIngestion / status)
  · retrocompatibilidad con la forma que usan los notebooks
  · validación de formato ISO-FDI
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime

import pytest
from core_schemas import (
    SCHEMA_VERSION,
    ClinicalAttributes,
    Denticion,
    Derivation,
    EntryStatus,
    EstadoPieza,
    MeasurementError,
    Medida,
    Modality,
    ModalityIngestion,
    ModalityStatus,
    PatientDigitalTwin,
    Provenance,
    RecordEntry,
    RecordTarget,
    RegionalObservation,
    RigidTransform,
    TwinSnapshot,
)
from core_schemas.models import _rotar
from pydantic import ValidationError


def _prov(**kw) -> Provenance:
    base = dict(source_file="scan.obj", modality=Modality.MESH, agent="mesh-agent")
    base.update(kw)
    return Provenance(**base)


def _snap(**kw) -> TwinSnapshot:
    base = dict(
        acquisition_id="A1",
        timestamp=datetime.now(UTC),
        gaussian_field_ref="sha256:abc",
        provenance=_prov(),
    )
    base.update(kw)
    return TwinSnapshot(**base)


# --- #8 schema_version ------------------------------------------------------ #
def test_schema_version_default_y_en_dump():
    snap = _snap()
    assert snap.schema_version == SCHEMA_VERSION
    assert f'"schema_version":"{SCHEMA_VERSION}"' in snap.model_dump_json()


def test_round_trip_json_identico():
    snap = _snap(
        ingestion=[ModalityIngestion(modality=Modality.MESH, status=ModalityStatus.OK)]
    )
    assert TwinSnapshot.model_validate_json(snap.model_dump_json()) == snap


# --- #4 manejo explícito de fallos de ingesta ------------------------------- #
def test_snapshot_parcial_se_declara():
    snap = _snap(
        modalities=[Modality.MESH],
        ingestion=[
            ModalityIngestion(modality=Modality.MESH, status=ModalityStatus.OK),
            ModalityIngestion(
                modality=Modality.CBCT, status=ModalityStatus.FAILED, detail="DICOM corrupto"
            ),
            ModalityIngestion(modality=Modality.REPORT, status=ModalityStatus.MISSING),
        ],
    )
    estados = {r.modality: r.status for r in snap.ingestion}
    assert estados[Modality.CBCT] is ModalityStatus.FAILED
    assert estados[Modality.REPORT] is ModalityStatus.MISSING


def test_retrocompatibilidad_forma_notebook():
    """`TwinSnapshot(modalities=[...])` sin campos nuevos → defaults, sin romper."""
    snap = _snap(modalities=[Modality.MESH])
    assert snap.ingestion == []
    assert snap.schema_version == SCHEMA_VERSION


def test_un_caso_puede_ir_sin_campo_pero_hay_que_decirlo():
    """Sin un CBCT que se pueda cargar se pone `None`. Callarlo es un error."""
    sin = _snap().model_copy(update={"gaussian_field_ref": None})
    assert TwinSnapshot.model_validate_json(sin.model_dump_json()) == sin
    callado = sin.model_dump(exclude={"gaussian_field_ref"})
    with pytest.raises(ValidationError, match="gaussian_field_ref"):
        TwinSnapshot.model_validate(callado)


# --- validación de formato ISO-FDI (regresión) ------------------------------ #
@pytest.mark.parametrize("code", ["16", "48", "51", "85"])
def test_fdi_valido(code):
    obs = RegionalObservation(
        region_id=code,
        attributes=ClinicalAttributes(ph=7.0),
        timestamp=datetime.now(UTC),
        provenance=_prov(modality=Modality.REPORT, agent="report-agent"),
    )
    assert obs.region_id == code


@pytest.mark.parametrize("code", ["00", "49", "86", "9", "160"])
def test_fdi_invalido_se_rechaza(code):
    with pytest.raises(ValidationError):
        RegionalObservation(
            region_id=code,
            attributes=ClinicalAttributes(ph=7.0),
            timestamp=datetime.now(UTC),
            provenance=_prov(modality=Modality.REPORT, agent="report-agent"),
        )


def test_una_observacion_puede_no_tener_fecha_pero_hay_que_decirlo():
    """Quien no la sabe pone `None`. Ni se inventa otra, ni se calla."""
    def obs(**cuando):
        return RegionalObservation(
            region_id="16", attributes=ClinicalAttributes(ph=5.2),
            provenance=_prov(modality=Modality.REPORT, agent="report-agent"), **cuando)

    with pytest.raises(ValidationError):
        obs()
    marzo, abril = datetime(2024, 3, 11, tzinfo=UTC), datetime(2024, 4, 9, tzinfo=UTC)
    snap = _snap().model_copy(update={
        "regional": [obs(timestamp=abril), obs(timestamp=None), obs(timestamp=marzo)]})
    assert TwinSnapshot.model_validate_json(snap.model_dump_json()) == snap
    # En la serie no entra la que no tiene: no se sabe dónde va.
    gemelo = PatientDigitalTwin(patient_id="PAC-001", snapshots=[snap])
    assert gemelo.series("16") == [(marzo, 5.2), (abril, 5.2)]


# --- ADR 004 · transformación rígida en Provenance -------------------------- #
def _rot_z(grados: float) -> tuple[float, float, float, float]:
    """Cuaternión (w, x, y, z) de una rotación de `grados` sobre el eje Z."""
    mitad = math.radians(grados) / 2
    return (math.cos(mitad), 0.0, 0.0, math.sin(mitad))


def test_provenance_sin_transform_por_defecto():
    """Los agentes de ingesta no transforman: el campo es opcional y no estorba."""
    assert _prov().transform is None


def test_json_sin_transform_sigue_validando():
    """Garantía aditiva: un JSON escrito antes de 1.3.0 no queda huérfano."""
    sin_campo = json.loads(_snap().model_dump_json())
    del sin_campo["provenance"]["transform"]
    assert TwinSnapshot.model_validate(sin_campo).provenance.transform is None


def test_cuaternion_sin_normalizar_se_rechaza():
    """Un cuaternión no unitario codifica una escala encubierta: rompe reversibilidad."""
    with pytest.raises(ValidationError, match="normalizado"):
        RigidTransform(rotation=(1.0, 1.0, 1.0, 1.0), translation=(0.0, 0.0, 0.0))


def test_inversa_deshace_la_traslacion():
    t = RigidTransform(rotation=_rot_z(90), translation=(10.0, 0.0, 5.0))
    # R⁻¹ lleva (10,0,5) a (0,-10,5); la traslación inversa es su opuesta.
    assert t.inverse().translation == pytest.approx((0.0, 10.0, -5.0), abs=1e-9)


def test_doble_inversa_es_la_identidad():
    t = RigidTransform(rotation=_rot_z(37), translation=(1.5, -2.0, 0.25), rms_mm=0.08)
    ida_vuelta = t.inverse().inverse()
    assert ida_vuelta.rotation == pytest.approx(t.rotation, abs=1e-12)
    assert ida_vuelta.translation == pytest.approx(t.translation, abs=1e-12)


@pytest.mark.parametrize("punto", [(0.0, 0.0, 0.0), (3.0, -1.0, 2.5), (-7.25, 0.5, 11.0)])
def test_aplicar_y_deshacer_devuelve_el_punto(punto):
    """La garantía que sostiene la reversibilidad del ADR 004: T⁻¹(T(p)) == p."""
    t = RigidTransform(rotation=_rot_z(115), translation=(4.0, -3.0, 8.0))
    inv = t.inverse()

    def aplicar(tr: RigidTransform, p):
        rx, ry, rz = _rotar(tr.rotation, p)
        return (rx + tr.translation[0], ry + tr.translation[1], rz + tr.translation[2])

    assert aplicar(inv, aplicar(t, punto)) == pytest.approx(punto, abs=1e-9)


def test_transform_sobrevive_al_round_trip_json():
    t = RigidTransform(rotation=_rot_z(45), translation=(1.0, 2.0, 3.0), rms_mm=0.17)
    snap = _snap(provenance=_prov(transform=t, agent="geometric-fusion-agent"))
    revivido = TwinSnapshot.model_validate_json(snap.model_dump_json())
    assert revivido.provenance.transform == t
    assert revivido.provenance.transform.rms_mm == 0.17


def test_rms_negativo_se_rechaza():
    with pytest.raises(ValidationError):
        RigidTransform(rotation=_rot_z(0), translation=(0.0, 0.0, 0.0), rms_mm=-0.1)


# --- `Derivation`: leído vs inferido --------------------------------------- #
# El hueco que estos tests tapan: `Provenance` decía qué agente produjo un valor,
# pero no si lo había *leído* o *inferido*. Con un `report-agent` que tiene un
# backend por reglas y dos por modelo, «lo produjo report-agent@0.1.0» dejó de ser
# una respuesta: el mismo agente y la misma versión dan las dos cosas.
def test_sin_declarar_no_es_lo_mismo_que_determinista() -> None:
    """`None` significa «nadie lo dijo», no «es reproducible».

    Es la misma distinción que `ModalityStatus` hace entre `MISSING` y `FAILED`. Si
    el defecto afirmase determinismo, un agente que infiere y olvida declararlo
    produciría un valor que **miente** en vez de uno que calla.
    """
    assert _prov().derivation is None
    assert _prov().derivation is not Derivation.DETERMINISTIC


def test_una_inferencia_declara_su_modelo() -> None:
    prov = _prov(derivation=Derivation.INFERRED, model="llm:claude-sonnet-5")
    assert prov.derivation is Derivation.INFERRED
    assert prov.model == "llm:claude-sonnet-5"


def test_una_inferencia_sin_modelo_no_se_construye() -> None:
    """«Inferido por no se sabe quién» no es auditable ni reproducible."""
    with pytest.raises(ValidationError, match="exige declarar `model`"):
        _prov(derivation=Derivation.INFERRED)


@pytest.mark.parametrize("derivation", [None, Derivation.DETERMINISTIC])
def test_un_modelo_sin_inferencia_es_una_contradiccion(derivation: object) -> None:
    """Declarar modelo y a la vez determinismo es una afirmación que no puede ser cierta."""
    with pytest.raises(ValidationError, match="solo tiene sentido"):
        _prov(derivation=derivation, model="llm:claude-sonnet-5")


def test_el_determinismo_no_arrastra_modelo() -> None:
    prov = _prov(derivation=Derivation.DETERMINISTIC)
    assert prov.model is None


def test_la_derivacion_sobrevive_al_contrato_serializado() -> None:
    """Si no viajase en el JSON, el twin persistido perdería la distinción."""
    prov = _prov(derivation=Derivation.INFERRED, model="llm:claude-sonnet-5")
    assert Provenance.model_validate_json(prov.model_dump_json()) == prov


# --- Denticion (1.7.0) ------------------------------------------------------ #
def test_lo_que_la_lista_no_nombra_es_no_examinado_y_no_presente():
    d = Denticion(origen="persona", piezas={"14": "ausente", "36": "implante"})
    assert d.estado(14) is EstadoPieza.AUSENTE
    assert d.estado("36") is EstadoPieza.IMPLANTE
    assert d.estado(15) is EstadoPieza.NO_EXAMINADA


def test_la_lista_admite_dientes_de_leche_y_rechaza_codigos_que_no_existen():
    assert Denticion(origen="odontograma", piezas={"55": "presente"}).estado(55) is (
        EstadoPieza.PRESENTE)
    for malo in ("19", "56", "00", "1"):
        with pytest.raises(ValidationError):
            Denticion(origen="odontograma", piezas={malo: "ausente"})
    with pytest.raises(ValidationError):
        Denticion(origen="odontograma", piezas={"14": "falta"})


def test_una_lista_nace_sin_revisar():
    assert Denticion(origen="informe", piezas={}).revisada is False


# --- La ficha (1.8.0) ------------------------------------------------------- #
def test_una_entrada_lleva_valor_solo_si_se_conoce():
    """«No tiene alergias» y «nadie se lo preguntó» no se pueden escribir igual."""
    assert RecordEntry(field="allergy", status="known", value="Látex").value == "Látex"
    for estado in (EntryStatus.ABSENT, EntryStatus.UNKNOWN, EntryStatus.NOT_ASKED):
        assert RecordEntry(field="allergy", status=estado).value is None
        with pytest.raises(ValidationError):
            RecordEntry(field="allergy", status=estado, value="Látex")
    with pytest.raises(ValidationError):
        RecordEntry(field="allergy", status="known")


def test_el_valor_llega_como_se_escribio():
    """Sin conversiones: un `"5"` no es un 5 ni un 1 es un sí."""
    for valor in (True, 1, 1.5, "1", ["16"]):
        e = RecordEntry(field="x", status="known", value=valor)
        vuelta = RecordEntry.model_validate_json(e.model_dump_json()).value
        assert (type(vuelta), vuelta) == (type(valor), valor)
    for malo in (math.nan, math.inf, {"a": 1}, [16]):
        with pytest.raises(ValidationError):
            RecordEntry(field="x", status="known", value=malo)


def test_una_cara_o_un_punto_son_de_una_pieza():
    assert RecordTarget(tooth="16", surface="M").tooth == "16"
    for suelto in ({"surface": "M"}, {"site": "MB"}, {"root": "mesial"}, {"supernumerary": True},
                   {"tooth": "19"}, {"tooth": "16", "surface": "1"}, {"order": 0}):
        with pytest.raises(ValidationError):
            RecordTarget(**suelto)


# --- El error de una medida (1.10.0) ---------------------------------------- #
def _medida(**kw) -> Medida:
    return Medida(nombre="resalte", valor=2.5, unidad="mm", provenance=_prov(), **kw)


def test_el_error_de_una_medida_son_tres_casos_y_ninguno_se_confunde():
    """Vale tanto, se intentó y no se conoce, y nadie lo declaró."""
    conocido = MeasurementError(kind="precision", value=0.42, method="Se midió dos veces")
    sin_saber = MeasurementError(kind="precision", value=None, method="Solo se pudo medir una vez")
    for error in (conocido, sin_saber, None):
        snap = _snap(medidas=[_medida(error=error)])
        [vuelta] = TwinSnapshot.model_validate_json(snap.model_dump_json()).medidas
        assert vuelta.error == error
    assert _medida().error is None


def test_un_json_de_antes_del_error_sigue_validando():
    medida = _medida()
    crudo = medida.model_dump(mode="json")
    del crudo["error"]
    assert Medida.model_validate(crudo) == medida


@pytest.mark.parametrize("cambio", [
    {"value": -0.1}, {"value": "0.4"}, {"value": True}, {"value": math.nan},
    {"value": math.inf}, {"kind": "trueness"}, {"kind": None}, {"method": ""}, {"method": "  "},
    {"unit": "mm"}])
def test_un_error_que_no_dice_lo_que_tiene_que_decir_se_rechaza(cambio):
    with pytest.raises(ValidationError):
        MeasurementError(**{"kind": "precision", "value": 0.4, "method": "Se midió dos veces",
                            **cambio})


@pytest.mark.parametrize("falta", ["kind", "value", "method"])
def test_las_tres_partes_del_error_son_obligatorias(falta):
    """Sin `value` no se sabría si no se conoce o si alguien se lo dejó."""
    partes = {"kind": "accuracy", "value": None, "method": "Nadie lo ha comprobado"}
    del partes[falta]
    with pytest.raises(ValidationError):
        MeasurementError(**partes)
