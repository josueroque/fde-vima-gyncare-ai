"""Offline tests for Responses API handling and execution metrics."""

from datetime import date
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

import src.motor as motor
from src.schemas import Entrada, EstadoValidacion, Salida, TipoEstudio


def _salida_valida() -> Salida:
    return Salida(
        tipo_informe=TipoEstudio.OBSTETRICO,
        texto_informe="Borrador sintético para pruebas.",
        mediciones_transcritas=[],
        campos_pendientes=["Revisión médica requerida."],
        estado_validacion=EstadoValidacion.INCOMPLETO,
    )


def _respuesta(
    *,
    salida: object = None,
    tokens_entrada: int | None = 1,
    tokens_salida: int | None = 2,
    estado: str = "completed",
    motivo_incompleto: str | None = None,
    contenido: tuple[object, ...] = (),
) -> SimpleNamespace:
    uso = None
    if tokens_entrada is not None and tokens_salida is not None:
        uso = SimpleNamespace(
            input_tokens=tokens_entrada,
            output_tokens=tokens_salida,
        )
    detalles = (
        SimpleNamespace(reason=motivo_incompleto)
        if motivo_incompleto is not None
        else None
    )
    return SimpleNamespace(
        status=estado,
        usage=uso,
        incomplete_details=detalles,
        output_parsed=salida,
        output=list(contenido),
    )


class _RespuestasSimuladas:
    def __init__(self, resultados: list[object]) -> None:
        self._resultados = iter(resultados)
        self.llamadas = 0

    def parse(self, **_kwargs: object) -> object:
        self.llamadas += 1
        resultado = next(self._resultados)
        if isinstance(resultado, BaseException):
            raise resultado
        return resultado


def _ejecutar(
    monkeypatch: pytest.MonkeyPatch,
    resultados: list[object],
) -> tuple[motor.RespuestaMotor, _RespuestasSimuladas, dict[str, object]]:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-only-not-a-real-key")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    respuestas = _RespuestasSimuladas(resultados)
    cliente = SimpleNamespace(responses=respuestas)
    opciones_cliente: dict[str, object] = {}

    def crear_cliente(**kwargs: object) -> SimpleNamespace:
        opciones_cliente.update(kwargs)
        return cliente

    monkeypatch.setattr(motor, "OpenAI", crear_cliente)
    entrada = Entrada(
        tipo_estudio=TipoEstudio.OBSTETRICO,
        fecha_estudio=date(2026, 1, 15),
        datos_suministrados="Datos sintéticos de prueba.",
    )
    resultado = motor.generar_informe(entrada)
    return resultado, respuestas, opciones_cliente


def test_acepta_respuesta_completed_valida(monkeypatch: pytest.MonkeyPatch) -> None:
    resultado, respuestas, opciones = _ejecutar(
        monkeypatch,
        [_respuesta(salida=_salida_valida())],
    )

    assert isinstance(resultado, motor.ResultadoMotor)
    assert resultado.salida.requiere_aprobacion_medica is True
    assert resultado.metadatos.intentos == 1
    assert respuestas.llamadas == 1
    assert opciones["max_retries"] == 0


def test_rechaza_respuesta_incompleta(monkeypatch: pytest.MonkeyPatch) -> None:
    resultado, respuestas, _ = _ejecutar(
        monkeypatch,
        [
            _respuesta(
                salida=_salida_valida(),
                estado="incomplete",
                motivo_incompleto="max_output_tokens",
            )
        ],
    )

    assert isinstance(resultado, motor.ErrorMotor)
    assert resultado.codigo == "respuesta_incompleta"
    assert resultado.metadatos.tokens_entrada == 1
    assert respuestas.llamadas == 1


def test_rechaza_estado_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    resultado, respuestas, _ = _ejecutar(
        monkeypatch,
        [_respuesta(salida=_salida_valida(), estado="failed")],
    )

    assert isinstance(resultado, motor.ErrorMotor)
    assert resultado.codigo == "respuesta_fallida"
    assert respuestas.llamadas == 1


def test_rechaza_respuesta_bloqueada_por_content_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resultado, respuestas, _ = _ejecutar(
        monkeypatch,
        [
            _respuesta(
                estado="incomplete",
                motivo_incompleto="content_filter",
            )
        ],
    )

    assert isinstance(resultado, motor.ErrorMotor)
    assert resultado.codigo == "respuesta_rechazada"
    assert respuestas.llamadas == 1


def test_rechaza_elemento_de_refusal_en_respuesta_completed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refusal = SimpleNamespace(type="refusal", refusal="Contenido omitido.")
    message = SimpleNamespace(type="message", content=[refusal])
    resultado, respuestas, _ = _ejecutar(
        monkeypatch,
        [_respuesta(contenido=(message,))],
    )

    assert isinstance(resultado, motor.ErrorMotor)
    assert resultado.codigo == "respuesta_rechazada"
    assert respuestas.llamadas == 1


def test_sin_salida_estructurada_devuelve_error_tras_dos_intentos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resultado, respuestas, _ = _ejecutar(
        monkeypatch,
        [_respuesta(), _respuesta()],
    )

    assert isinstance(resultado, motor.ErrorMotor)
    assert resultado.codigo == "respuesta_no_valida"
    assert resultado.metadatos.intentos == 2
    assert respuestas.llamadas == 2


def test_reintenta_una_vez_y_acepta_segunda_respuesta_valida(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resultado, respuestas, opciones = _ejecutar(
        monkeypatch,
        [_respuesta(), _respuesta(salida=_salida_valida())],
    )

    assert isinstance(resultado, motor.ResultadoMotor)
    assert resultado.metadatos.intentos == 2
    assert respuestas.llamadas == 2
    assert opciones["max_retries"] == 0


def test_error_api_en_segundo_intento_no_se_reintenta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error_rate_limit = motor.RateLimitError.__new__(motor.RateLimitError)
    Exception.__init__(error_rate_limit, "simulated rate limit")
    resultado, respuestas, _ = _ejecutar(
        monkeypatch,
        [_respuesta(), error_rate_limit],
    )

    assert isinstance(resultado, motor.ErrorMotor)
    assert resultado.codigo == "limite_solicitudes"
    assert resultado.metadatos.intentos == 2
    assert resultado.metadatos.tokens_entrada is None
    assert resultado.metadatos.tokens_salida is None
    assert respuestas.llamadas == 2


def test_uso_es_incompleto_si_un_intento_no_incluye_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resultado, _, _ = _ejecutar(
        monkeypatch,
        [
            _respuesta(tokens_entrada=None, tokens_salida=None),
            _respuesta(salida=_salida_valida(), tokens_entrada=10, tokens_salida=5),
        ],
    )

    assert isinstance(resultado, motor.ResultadoMotor)
    assert resultado.metadatos.tokens_entrada is None
    assert resultado.metadatos.tokens_salida is None
    assert resultado.metadatos.costo_usd is None


def test_acumula_usage_de_ambos_intentos(monkeypatch: pytest.MonkeyPatch) -> None:
    resultado, _, _ = _ejecutar(
        monkeypatch,
        [
            _respuesta(tokens_entrada=7, tokens_salida=3),
            _respuesta(salida=_salida_valida(), tokens_entrada=11, tokens_salida=5),
        ],
    )

    assert isinstance(resultado, motor.ResultadoMotor)
    assert resultado.metadatos.tokens_entrada == 18
    assert resultado.metadatos.tokens_salida == 8


def test_conserva_usage_si_falla_validacion_tras_respuesta_recibida(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    salida = _salida_valida()
    with pytest.raises(ValidationError) as error_validacion:
        Salida.model_validate({})

    validar_salida = Salida.model_validate
    llamadas_validacion = 0

    def validar_con_fallo_unico(
        cls: type[Salida],
        datos: object,
    ) -> Salida:
        nonlocal llamadas_validacion
        llamadas_validacion += 1
        if llamadas_validacion == 1:
            raise error_validacion.value
        return validar_salida(datos)

    monkeypatch.setattr(
        Salida,
        "model_validate",
        classmethod(validar_con_fallo_unico),
    )
    resultado, _, _ = _ejecutar(
        monkeypatch,
        [
            _respuesta(salida=salida, tokens_entrada=7, tokens_salida=3),
            _respuesta(salida=_salida_valida(), tokens_entrada=11, tokens_salida=5),
        ],
    )

    assert isinstance(resultado, motor.ResultadoMotor)
    assert resultado.metadatos.tokens_entrada == 18
    assert resultado.metadatos.tokens_salida == 8
