"""Esquemas Pydantic compartidos del Digital Twin dental (contrato de datos).

Punto único de importación para el resto del monorepo. Los agentes se comunican
exclusivamente a través de estos modelos (ver AGENTS.md y ADR 001).
"""

from core_schemas.etapas import (
    ContratoEtapa,
    revisa_conservacion,
    revisa_requisitos,
)
from core_schemas.ficha import (
    AuthorRole,
    EntryStatus,
    RecordEntry,
    RecordTarget,
)
from core_schemas.models import (
    SCHEMA_VERSION,
    ClinicalAttributes,
    Color,
    ColorCorona,
    ColumnaCampo,
    Denticion,
    Derivation,
    EstadoPieza,
    FDICode,
    GaussianPrimitive,
    Hallazgo,
    MeasurementError,
    Medida,
    Modality,
    ModalityIngestion,
    ModalityStatus,
    PatientDigitalTwin,
    Provenance,
    RegionalObservation,
    RigidTransform,
    Support,
    TwinSnapshot,
)

__all__ = [
    "SCHEMA_VERSION",
    "AuthorRole",
    "EntryStatus",
    "RecordEntry",
    "RecordTarget",
    "ClinicalAttributes",
    "ColorCorona",
    "ContratoEtapa",
    "Denticion",
    "EstadoPieza",
    "Hallazgo",
    "Color",
    "FDICode",
    "GaussianPrimitive",
    "Modality",
    "ModalityIngestion",
    "ModalityStatus",
    "PatientDigitalTwin",
    "Derivation",
    "Provenance",
    "RigidTransform",
    "ColumnaCampo",
    "MeasurementError",
    "Medida",
    "RegionalObservation",
    "Support",
    "TwinSnapshot",
    "revisa_conservacion",
    "revisa_requisitos",
]
