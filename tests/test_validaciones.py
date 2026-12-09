"""Tests for the VIMA GynCare AI Pydantic contracts."""

from datetime import date

import pytest
from pydantic import ValidationError

from src.schemas import EstadoValidacion, Entrada, Salida, TipoEstudio


def entrada_valida() -> dict[str, object]:
    """Return synthetic input data accepted by the contract."""
    return {
        "tipo_estudio": "obstétrico",
        "fecha_estudio": "2026-01-15",
        "datos_suministrados": "CASO SINTÉTICO: información de ejemplo.",
    }


def salida_valida() -> dict[str, object]:
    """Return a synthetic report draft accepted by the contract."""
    return {
        "tipo_informe": "obstétrico",
        "texto_informe": "CASO SINTÉTICO: borrador de ejemplo para revisión.",
        "mediciones_transcritas": [],
        "campos_pendientes": ["Datos no proporcionados en este ejemplo."],
        "estado_validacion": "incompleto",
    }


def test_entrada_con_fecha_y_enum_validos() -> None:
    entrada = Entrada.model_validate(entrada_valida())

    assert entrada.tipo_estudio is TipoEstudio.OBSTETRICO
    assert entrada.fecha_estudio == date(2026, 1, 15)
    assert entrada.observaciones is None


@pytest.mark.parametrize("tipo_estudio", ["mamario", "", "OBSTÉTRICO"])
def test_entrada_rechaza_tipos_de_estudio_no_admitidos(tipo_estudio: str) -> None:
    datos = {**entrada_valida(), "tipo_estudio": tipo_estudio}

    with pytest.raises(ValidationError):
        Entrada.model_validate(datos)


@pytest.mark.parametrize("fecha_estudio", ["no-es-fecha", "2026-02-30"])
def test_entrada_rechaza_fechas_invalidas(fecha_estudio: str) -> None:
    datos = {**entrada_valida(), "fecha_estudio": fecha_estudio}

    with pytest.raises(ValidationError):
        Entrada.model_validate(datos)


@pytest.mark.parametrize("datos_suministrados", ["", "   "])
def test_entrada_rechaza_datos_obligatorios_vacios(
    datos_suministrados: str,
) -> None:
    datos = {**entrada_valida(), "datos_suministrados": datos_suministrados}

    with pytest.raises(ValidationError):
        Entrada.model_validate(datos)


def test_entrada_rechaza_campos_adicionales() -> None:
    datos = {**entrada_valida(), "diagnostico": "no permitido"}

    with pytest.raises(ValidationError):
        Entrada.model_validate(datos)


def test_entrada_rechaza_texto_sobre_el_limite() -> None:
    datos = {**entrada_valida(), "datos_suministrados": "x" * 10_001}

    with pytest.raises(ValidationError):
        Entrada.model_validate(datos)


def test_salida_valida_listas_estado_y_aprobacion_por_defecto() -> None:
    salida = Salida.model_validate(salida_valida())

    assert salida.tipo_informe is TipoEstudio.OBSTETRICO
    assert salida.estado_validacion is EstadoValidacion.INCOMPLETO
    assert salida.requiere_aprobacion_medica is True
    assert salida.mediciones_transcritas == []


def test_salida_no_permite_desactivar_aprobacion_medica() -> None:
    datos = {**salida_valida(), "requiere_aprobacion_medica": False}

    with pytest.raises(ValidationError):
        Salida.model_validate(datos)


def test_salida_rechaza_estado_y_campos_adicionales_invalidos() -> None:
    datos = {
        **salida_valida(),
        "estado_validacion": "aprobado",
        "campo_extra": "no permitido",
    }

    with pytest.raises(ValidationError):
        Salida.model_validate(datos)


def test_salida_rechaza_medicion_vacia_o_sobre_el_limite() -> None:
    for medicion in ("   ", "x" * 251):
        datos = {**salida_valida(), "mediciones_transcritas": [medicion]}

        with pytest.raises(ValidationError):
            Salida.model_validate(datos)
