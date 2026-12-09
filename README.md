# VIMA GynCare AI

VIMA GynCare AI es un motor experimental que organiza información clínica
suministrada por un profesional en un borrador estructurado de informe de
ultrasonido obstétrico o pélvico.

## Objetivo y alcance

El motor valida los datos de entrada y solicita a un modelo de OpenAI una salida
estructurada conforme a los esquemas Pydantic del proyecto. La respuesta se
valida antes de devolverse e incluye un estado de validación, campos pendientes
y la indicación obligatoria de aprobación médica.

El sistema solo organiza información proporcionada: no diagnostica, prescribe,
interpreta imágenes ni completa hallazgos o mediciones ausentes. No es un sistema
de diagnóstico ni sustituye el criterio profesional.

## Arquitectura y estructura

```text
prompts/
  informe_ultrasonido.txt   Instrucciones del modelo
src/
  motor.py                  Integración con OpenAI Responses API y validación
  schemas.py                Contratos Pydantic de entrada y salida
tests/
  test_motor.py             Pruebas offline del motor usando respuestas simuladas
  test_validaciones.py      Pruebas de los contratos Pydantic
  prueba_api_real.py        Prueba de integración con llamada real a OpenAI
  evaluacion_pe2.py         Evaluación secuencial de cinco casos PE2
.env.example               Plantilla local de variables de entorno
requirements.txt            Dependencias fijadas del entorno del proyecto
```

`generar_informe()` recibe una instancia de `Entrada` y opcionalmente los
precios del modelo. Devuelve un `ResultadoMotor` con la salida y metadatos de
ejecución, o un `ErrorMotor` estructurado.

## Requisitos e instalación

El entorno inspeccionado usa Python 3.14.10. En PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Variables de entorno

Haz una copia de la plantilla y edita el archivo local `.env`:

```powershell
Copy-Item .env.example .env
```

Configura las variables requeridas por el motor:

- `OPENAI_API_KEY`: clave de API privada. No la añadas al repositorio ni la
  compartas.
- `OPENAI_MODEL`: identificador del modelo que se utilizará.

El motor carga `.env` desde la raíz del proyecto. La clave no debe incluirse en
capturas, informes ni registros compartidos.

## Pruebas locales

Ejecuta las pruebas unitarias y de validación:

```powershell
python -m pytest -q
```

Las pruebas de `test_motor.py` simulan las respuestas de la API. No requieren
llamadas reales a OpenAI.

`tests/prueba_api_real.py` sí realiza una llamada real y puede generar costos;
no es necesaria para ejecutar las pruebas offline.

## Evaluación PE2

Con `OPENAI_API_KEY` y `OPENAI_MODEL` configurados en `.env`, ejecuta:

```powershell
python tests\evaluacion_pe2.py
```

La evaluación envía secuencialmente cinco casos sintéticos a `generar_informe()`.
Realiza llamadas reales a OpenAI y puede generar costos. Informa los resultados,
los estados, las métricas disponibles y los promedios calculados a partir de
esas métricas. No uses datos de pacientes reales.

## Seguridad y aprobación médica

- Usa únicamente datos sintéticos para pruebas y evaluación.
- Trata `OPENAI_API_KEY` y cualquier dato clínico como información sensible.
- El resultado es un borrador sujeto a revisión; `requiere_aprobacion_medica`
  debe ser `true`.
- Una profesional médica debe revisar y aprobar el borrador antes de cualquier
  uso clínico.
- El motor no debe utilizarse para diagnosticar, prescribir ni interpretar
  imágenes.
