"""Pydantic contracts for synthetic VIMA GynCare AI report drafts."""

from datetime import date
from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class TipoEstudio(str, Enum):
    """Study types supported by the report-drafting contract."""

    OBSTETRICO = "obstétrico"
    PELVICO = "pélvico"


class EstadoValidacion(str, Enum):
    """Validation states for a generated report draft."""

    COMPLETO = "completo"
    INCOMPLETO = "incompleto"
    REQUIERE_ACLARACION = "requiere_aclaracion"


TextoEntrada = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10_000)
]
Observaciones = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=3_000)
]
TextoInforme = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=12_000)
]
MedicionTranscrita = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=250)
]
CampoPendiente = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
]


class Entrada(BaseModel):
    """Validated study information supplied by a medical professional."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "tipo_estudio": "pélvico",
                    "fecha_estudio": "2026-01-15",
                    "datos_suministrados": (
                        "CASO SINTÉTICO: datos de ejemplo para validar el contrato."
                    ),
                    "observaciones": "Ejemplo sintético; no corresponde a una paciente.",
                }
            ]
        },
    )

    tipo_estudio: TipoEstudio
    fecha_estudio: date
    datos_suministrados: TextoEntrada
    observaciones: Observaciones | None = None


class Salida(BaseModel):
    """Structured draft returned for medical review."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "tipo_informe": "pélvico",
                    "texto_informe": (
                        "CASO SINTÉTICO: borrador de ejemplo. "
                        "No se proporcionaron hallazgos ni mediciones."
                    ),
                    "mediciones_transcritas": [],
                    "campos_pendientes": [
                        "Hallazgos no proporcionados en este ejemplo sintético."
                    ],
                    "estado_validacion": "incompleto",
                    "requiere_aprobacion_medica": True,
                }
            ]
        },
    )

    tipo_informe: TipoEstudio
    texto_informe: TextoInforme
    mediciones_transcritas: list[MedicionTranscrita] = Field(max_length=100)
    campos_pendientes: list[CampoPendiente] = Field(max_length=100)
    estado_validacion: EstadoValidacion
    requiere_aprobacion_medica: Literal[True] = True
