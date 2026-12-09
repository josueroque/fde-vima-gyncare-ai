"""Prueba temporal de integracion real con la API de OpenAI."""

from __future__ import annotations

import json
import os
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.motor import (
    ErrorMotor,
    PreciosModelo,
    ResultadoMotor,
    generar_informe,
)
from src.schemas import Entrada, TipoEstudio


print(
    "ADVERTENCIA: esta prueba realiza una llamada real a OpenAI "
    "y puede generar un pequeno costo."
)

load_dotenv(PROJECT_ROOT / ".env")

api_key = os.getenv("OPENAI_API_KEY", "").strip()
modelo = os.getenv("OPENAI_MODEL", "").strip()

if not api_key:
    raise SystemExit(
        "Error de configuracion: OPENAI_API_KEY no esta definida en .env."
    )
if not modelo:
    raise SystemExit(
        "Error de configuracion: OPENAI_MODEL no esta definida en .env."
    )

# Caso sintético utilizado exclusivamente para la prueba local.
entrada = Entrada(
    tipo_estudio=TipoEstudio.OBSTETRICO,
    fecha_estudio=date(2026, 1, 15),
    datos_suministrados=(
        "Edad gestacional consignada como 20 semanas 0 dias; frecuencia cardiaca fetal consignada como "
        "140 latidos por minuto; posicion placentaria consignada como pared "
        "posterior; indice de liquido amniotico consignado como 14 cm."
    ),
)

precios = PreciosModelo(
    modelo=modelo,
    usd_entrada_por_millon_tokens=Decimal("0.15"),
    usd_salida_por_millon_tokens=Decimal("0.60"),
    fuente_url="https://developers.openai.com/api/docs/pricing",
    verificado_el=date(2026, 12, 9),
)

try:
    resultado = generar_informe(entrada=entrada, precios=precios)
except Exception as exc:
    print(f"Tipo de error: {type(exc).__name__}")
    print(
        "Mensaje: la llamada no pudo completarse debido a un error "
        "inesperado del proceso local o del SDK."
    )
else:
    if isinstance(resultado, ResultadoMotor):
        informe = resultado.salida.model_dump(mode="json")
        metadatos = resultado.metadatos

        print("Informe estructurado:")
        print(json.dumps(informe, ensure_ascii=False, indent=2))

        print("Metricas:")
        print(f"  modelo: {metadatos.modelo or modelo}")
        print(f"  intentos: {metadatos.intentos}")
        print(
            "  tokens de entrada: "
            f"{metadatos.tokens_entrada if metadatos.tokens_entrada is not None else 'no disponible'}"
        )
        print(
            "  tokens de salida: "
            f"{metadatos.tokens_salida if metadatos.tokens_salida is not None else 'no disponible'}"
        )
        print(f"  latencia: {metadatos.latencia_ms:.3f} ms")
        print(
            "  costo: "
            f"{metadatos.costo_usd:.8f} USD"
            if metadatos.costo_usd is not None
            else "  costo: no disponible"
        )
    elif isinstance(resultado, ErrorMotor):
        print(f"Tipo de error: {type(resultado).__name__}")
        print(f"Codigo: {resultado.codigo}")
        print(f"Mensaje: {resultado.mensaje}")
        if resultado.estado_http is not None:
            print(f"Estado HTTP: {resultado.estado_http}")

        metadatos = resultado.metadatos
        print("Metricas:")
        print(f"  modelo: {metadatos.modelo or modelo}")
        print(f"  intentos: {metadatos.intentos}")
        print(
            "  tokens de entrada: "
            f"{metadatos.tokens_entrada if metadatos.tokens_entrada is not None else 'no disponible'}"
        )
        print(
            "  tokens de salida: "
            f"{metadatos.tokens_salida if metadatos.tokens_salida is not None else 'no disponible'}"
        )
        print(f"  latencia: {metadatos.latencia_ms:.3f} ms")
        print(
            "  costo: "
            f"{metadatos.costo_usd:.8f} USD"
            if metadatos.costo_usd is not None
            else "  costo: no disponible"
        )
    else:
        print("Tipo de error: resultado_desconocido")
        print(
            "Mensaje: generar_informe devolvio un tipo inesperado "
            "que no coincide con ResultadoMotor ni ErrorMotor."
        )
