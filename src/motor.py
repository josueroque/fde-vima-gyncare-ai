"""LLM report-drafting engine using the OpenAI Responses API."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from time import perf_counter
from typing import TypeAlias

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, ValidationError

from src.schemas import Entrada, Salida

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_PROMPT_PATH = _PROJECT_ROOT / "prompts" / "informe_ultrasonido.txt"
_MILLION = Decimal("1000000")
_MAX_INTENTOS = 2


class PreciosModelo(BaseModel):
    """Verified per-million-token prices for one selected model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    modelo: str = Field(min_length=1)
    usd_entrada_por_millon_tokens: Decimal = Field(ge=0, allow_inf_nan=False)
    usd_salida_por_millon_tokens: Decimal = Field(ge=0, allow_inf_nan=False)
    fuente_url: HttpUrl
    verificado_el: date


@dataclass(frozen=True, slots=True)
class MetadatosEjecucion:
    """Operational metrics kept separate from generated clinical content."""

    modelo: str | None
    intentos: int
    tokens_entrada: int | None
    tokens_salida: int | None
    latencia_ms: float
    costo_usd: Decimal | None
    fuente_precios_url: str | None
    precios_verificados_el: date | None


@dataclass(frozen=True, slots=True)
class ResultadoMotor:
    """Validated clinical draft and its separate execution metadata."""

    salida: Salida
    metadatos: MetadatosEjecucion


@dataclass(frozen=True, slots=True)
class ErrorMotor:
    """Structured, non-clinical failure returned by the engine."""

    codigo: str
    mensaje: str
    metadatos: MetadatosEjecucion
    estado_http: int | None = None


RespuestaMotor: TypeAlias = ResultadoMotor | ErrorMotor


@dataclass(slots=True)
class _MetricasAcumuladas:
    """Mutable metrics collected across the API attempts."""

    modelo: str | None
    intentos: int = 0
    tokens_entrada: int = 0
    tokens_salida: int = 0
    uso_completo: bool = True
    latencia_ms: float = 0.0

    def registrar_uso(self, respuesta: object) -> None:
        """Accumulate token counts, hiding totals if this response has no usage."""
        uso = getattr(respuesta, "usage", None)
        if uso is None:
            self.uso_completo = False
            return

        self.tokens_entrada += uso.input_tokens
        self.tokens_salida += uso.output_tokens

    def marcar_uso_incompleto(self) -> None:
        """Mark totals incomplete when an attempt's usage cannot be recovered."""
        self.uso_completo = False

    def metadatos(self, precios: PreciosModelo | None) -> MetadatosEjecucion:
        """Build immutable metadata, pricing only when usage is complete."""
        tokens_entrada = self.tokens_entrada if self.uso_completo else None
        tokens_salida = self.tokens_salida if self.uso_completo else None
        costo = None
        fuente_url = None
        verificado_el = None

        if precios is not None:
            fuente_url = str(precios.fuente_url)
            verificado_el = precios.verificado_el
            if tokens_entrada is not None and tokens_salida is not None:
                costo = calcular_costo_usd(tokens_entrada, tokens_salida, precios)

        return MetadatosEjecucion(
            modelo=self.modelo,
            intentos=self.intentos,
            tokens_entrada=tokens_entrada,
            tokens_salida=tokens_salida,
            latencia_ms=round(self.latencia_ms, 3),
            costo_usd=costo,
            fuente_precios_url=fuente_url,
            precios_verificados_el=verificado_el,
        )


class _RespuestaNoEstructurada(Exception):
    """Raised when the SDK returns no Pydantic output for a response."""


def _respuesta_contiene_rechazo(respuesta: object) -> bool:
    """Return whether a Responses API result contains a refusal item."""
    for elemento in getattr(respuesta, "output", ()):
        if getattr(elemento, "type", None) != "message":
            continue
        if any(
            getattr(contenido, "type", None) == "refusal"
            for contenido in getattr(elemento, "content", ())
        ):
            return True
    return False


def calcular_costo_usd(
    tokens_entrada: int,
    tokens_salida: int,
    precios: PreciosModelo,
) -> Decimal:
    """Calculate USD cost from caller-supplied, sourced per-million-token prices."""
    for nombre, cantidad in (
        ("tokens_entrada", tokens_entrada),
        ("tokens_salida", tokens_salida),
    ):
        if isinstance(cantidad, bool) or not isinstance(cantidad, int) or cantidad < 0:
            raise ValueError(f"{nombre} debe ser un entero no negativo.")

    return (
        Decimal(tokens_entrada) * precios.usd_entrada_por_millon_tokens
        + Decimal(tokens_salida) * precios.usd_salida_por_millon_tokens
    ) / _MILLION


def generar_informe(
    entrada: Entrada,
    precios: PreciosModelo | None = None,
) -> RespuestaMotor:
    """Generate and validate a report draft; retry once only on contract failure."""
    entrada_validada: Entrada
    try:
        entrada_validada = Entrada.model_validate(entrada.model_dump())
    except ValidationError:
        metricas = _MetricasAcumuladas(modelo=None)
        logger.warning("Se rechazó una entrada que no cumple el contrato.")
        return ErrorMotor(
            codigo="entrada_invalida",
            mensaje="La entrada no cumple el contrato de datos.",
            metadatos=metricas.metadatos(precios=None),
        )

    load_dotenv(_PROJECT_ROOT / ".env")
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    modelo = os.getenv("OPENAI_MODEL", "").strip() or None
    metricas = _MetricasAcumuladas(modelo=modelo)

    if not api_key or not modelo:
        logger.error("Falta OPENAI_API_KEY u OPENAI_MODEL en la configuración.")
        return ErrorMotor(
            codigo="configuracion_incompleta",
            mensaje="Configura OPENAI_API_KEY y OPENAI_MODEL en el entorno o en .env.",
            metadatos=metricas.metadatos(precios=None),
        )

    if precios is not None and precios.modelo != modelo:
        logger.error("La configuración de precios no coincide con OPENAI_MODEL.")
        return ErrorMotor(
            codigo="precios_modelo_incorrecto",
            mensaje="Los precios configurados no corresponden al modelo seleccionado.",
            metadatos=metricas.metadatos(precios=None),
        )

    try:
        instrucciones = _PROMPT_PATH.read_text(encoding="utf-8").strip()
    except OSError:
        logger.error("No se pudo leer el prompt desde %s.", _PROMPT_PATH)
        return ErrorMotor(
            codigo="prompt_no_disponible",
            mensaje="No se pudo cargar el prompt de generación.",
            metadatos=metricas.metadatos(precios=precios),
        )

    if not instrucciones:
        logger.error("El archivo de prompt está vacío.")
        return ErrorMotor(
            codigo="prompt_vacio",
            mensaje="El prompt de generación está vacío.",
            metadatos=metricas.metadatos(precios=precios),
        )

    try:
        cliente = OpenAI(api_key=api_key, max_retries=0)
    except (OpenAIError, ValueError):
        logger.error("No se pudo inicializar el cliente OpenAI.")
        return ErrorMotor(
            codigo="configuracion_invalida",
            mensaje="No se pudo inicializar el cliente de OpenAI.",
            metadatos=metricas.metadatos(precios=precios),
        )

    datos_json = entrada_validada.model_dump_json(ensure_ascii=False)
    for intento in range(1, _MAX_INTENTOS + 1):
        metricas.intentos = intento
        respuesta = None
        fallo_validacion: str | None = None
        error_api: ErrorMotor | None = None
        inicio = perf_counter()

        try:
            contenido_usuario = f"Datos del estudio (JSON):\n{datos_json}"
            if intento > 1:
                contenido_usuario += (
                    "\n\nCorrige únicamente el formato de la respuesta anterior. "
                    "Respeta todos los datos originales y no agregues hallazgos."
                )

            respuesta = cliente.responses.parse(
                model=modelo,
                instructions=instrucciones,
                input=contenido_usuario,
                text_format=Salida,
            )
            metricas.registrar_uso(respuesta)
            estado_respuesta = getattr(respuesta, "status", None)
            if estado_respuesta != "completed":
                if estado_respuesta == "incomplete":
                    detalles = getattr(respuesta, "incomplete_details", None)
                    if getattr(detalles, "reason", None) == "content_filter":
                        error_api = ErrorMotor(
                            codigo="respuesta_rechazada",
                            mensaje="La respuesta fue rechazada y no puede convertirse en un borrador.",
                            metadatos=metricas.metadatos(precios),
                        )
                    else:
                        error_api = ErrorMotor(
                            codigo="respuesta_incompleta",
                            mensaje="La respuesta de OpenAI quedó incompleta.",
                            metadatos=metricas.metadatos(precios),
                        )
                elif estado_respuesta == "failed":
                    error_api = ErrorMotor(
                        codigo="respuesta_fallida",
                        mensaje="OpenAI no pudo completar la respuesta.",
                        metadatos=metricas.metadatos(precios),
                    )
                else:
                    error_api = ErrorMotor(
                        codigo="respuesta_no_completada",
                        mensaje="La respuesta de OpenAI no está completa.",
                        metadatos=metricas.metadatos(precios),
                    )
            elif _respuesta_contiene_rechazo(respuesta):
                error_api = ErrorMotor(
                    codigo="respuesta_rechazada",
                    mensaje="La respuesta fue rechazada y no puede convertirse en un borrador.",
                    metadatos=metricas.metadatos(precios),
                )
            else:
                salida_parseada = respuesta.output_parsed
                if not isinstance(salida_parseada, Salida):
                    raise _RespuestaNoEstructurada

                salida = Salida.model_validate(salida_parseada.model_dump())
        except ValidationError:
            if respuesta is None:
                # The SDK may fail while parsing the HTTP response, before it
                # returns an object from which usage can be read.
                metricas.marcar_uso_incompleto()
            fallo_validacion = "La respuesta del modelo no cumple el contrato Salida."
        except _RespuestaNoEstructurada:
            fallo_validacion = "El modelo no devolvió una salida estructurada."
        except AuthenticationError:
            error_api = ErrorMotor(
                codigo="autenticacion",
                mensaje="OpenAI rechazó la autenticación de la solicitud.",
                metadatos=metricas.metadatos(precios),
            )
        except RateLimitError:
            error_api = ErrorMotor(
                codigo="limite_solicitudes",
                mensaje="OpenAI rechazó la solicitud por límite de uso.",
                metadatos=metricas.metadatos(precios),
            )
        except APIConnectionError:
            error_api = ErrorMotor(
                codigo="conexion",
                mensaje="No fue posible establecer conexión con OpenAI.",
                metadatos=metricas.metadatos(precios),
            )
        except APIStatusError as exc:
            error_api = ErrorMotor(
                codigo="error_api",
                mensaje="OpenAI devolvió un error al procesar la solicitud.",
                metadatos=metricas.metadatos(precios),
                estado_http=exc.status_code,
            )
        except OpenAIError:
            error_api = ErrorMotor(
                codigo="error_sdk",
                mensaje="El SDK de OpenAI no pudo completar la solicitud.",
                metadatos=metricas.metadatos(precios),
            )
        finally:
            metricas.latencia_ms += (perf_counter() - inicio) * 1000

        if error_api is not None:
            if respuesta is None:
                # Responses.parse does not expose a parsed response or usage
                # when the request raises before returning.
                metricas.marcar_uso_incompleto()
            logger.error(
                "Fallo OpenAI: codigo=%s modelo=%s intento=%d",
                error_api.codigo,
                modelo,
                intento,
            )
            return ErrorMotor(
                codigo=error_api.codigo,
                mensaje=error_api.mensaje,
                metadatos=metricas.metadatos(precios),
                estado_http=error_api.estado_http,
            )

        if fallo_validacion is not None:
            logger.warning(
                "Respuesta estructurada inválida: modelo=%s intento=%d",
                modelo,
                intento,
            )
            if intento < _MAX_INTENTOS:
                continue
            return ErrorMotor(
                codigo="respuesta_no_valida",
                mensaje=(
                    "La respuesta no cumplió el contrato Salida después de "
                    f"{_MAX_INTENTOS} intentos."
                ),
                metadatos=metricas.metadatos(precios),
            )

        logger.info(
            "Borrador validado: modelo=%s intentos=%d tokens_entrada=%s "
            "tokens_salida=%s latencia_ms=%.3f",
            modelo,
            metricas.intentos,
            metricas.tokens_entrada if metricas.uso_completo else None,
            metricas.tokens_salida if metricas.uso_completo else None,
            metricas.latencia_ms,
        )
        return ResultadoMotor(
            salida=salida,
            metadatos=metricas.metadatos(precios),
        )

    raise RuntimeError("Estado inalcanzable en el ciclo de generación.")
