"""Read manifest-authorized Markdown documents and identify their sections."""

from __future__ import annotations

import json
import re
from pathlib import Path, PureWindowsPath
from typing import Any

from pydantic import ValidationError

from src.rag.schemas import Documento, SeccionDocumento

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_MANIFEST = _PROJECT_ROOT / "data" / "prepared" / "manifest.json"
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def _identificar_secciones(contenido: str) -> list[SeccionDocumento]:
    """Split Markdown at headings while retaining heading hierarchy as context."""
    secciones: list[SeccionDocumento] = []
    jerarquia: list[tuple[int, str]] = []
    titulo_actual = "Sin sección"
    nivel_actual = 0
    lineas_actuales: list[str] = []

    def guardar_seccion() -> None:
        texto = "\n".join(lineas_actuales).strip()
        if texto:
            secciones.append(
                SeccionDocumento(
                    titulo=titulo_actual,
                    nivel=nivel_actual,
                    texto=texto,
                )
            )

    for linea in contenido.splitlines():
        coincidencia = _HEADING.match(linea.strip())
        if coincidencia is None:
            lineas_actuales.append(linea)
            continue

        guardar_seccion()
        lineas_actuales.clear()

        nivel = len(coincidencia.group(1))
        titulo = coincidencia.group(2).strip()
        while jerarquia and jerarquia[-1][0] >= nivel:
            jerarquia.pop()
        jerarquia.append((nivel, titulo))
        titulo_actual = " > ".join(item[1] for item in jerarquia)
        nivel_actual = nivel

    guardar_seccion()
    return secciones


def _ruta_archivo_preparado(
    directorio_preparado: Path, archivo_preparado: str
) -> Path:
    """Resolve a manifest path while preventing traversal outside prepared data."""
    ruta_relativa = Path(archivo_preparado)
    ruta_windows = PureWindowsPath(archivo_preparado)
    if (
        ruta_relativa.is_absolute()
        or ruta_windows.is_absolute()
        or ruta_windows.drive
        or ".." in ruta_relativa.parts
        or ".." in ruta_windows.parts
    ):
        raise ValueError("archivo_preparado debe ser una ruta relativa segura.")

    raiz = directorio_preparado.resolve()
    ruta = (raiz / ruta_relativa).resolve()
    if not ruta.is_relative_to(raiz):
        raise ValueError("archivo_preparado debe permanecer dentro de data/prepared.")
    if ruta.suffix.lower() != ".md":
        raise ValueError("Solo se admiten documentos Markdown en el manifiesto.")
    return ruta


def leer_documentos(
    ruta_manifest: str | Path | None = None,
) -> list[Documento]:
    """Read and validate only the Markdown files explicitly listed in a manifest."""
    manifiesto = Path(ruta_manifest) if ruta_manifest is not None else _DEFAULT_MANIFEST
    manifiesto = manifiesto.resolve()
    try:
        datos: Any = json.loads(manifiesto.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("El manifiesto no contiene JSON válido.") from exc

    if not isinstance(datos, list):
        raise ValueError("El manifiesto debe ser una lista de documentos.")

    documentos: list[Documento] = []
    ids_vistos: set[str] = set()
    archivos_vistos: set[str] = set()

    for indice, elemento in enumerate(datos):
        if not isinstance(elemento, dict):
            raise ValueError(f"La entrada {indice} del manifiesto debe ser un objeto.")
        try:
            documento = Documento.model_validate({**elemento, "secciones": []})
        except ValidationError as exc:
            raise ValueError(
                f"La entrada {indice} del manifiesto no cumple el esquema Documento."
            ) from exc

        if documento.documento_id in ids_vistos:
            raise ValueError(f"documento_id duplicado en el manifiesto: {documento.documento_id}")
        ids_vistos.add(documento.documento_id)

        ruta = _ruta_archivo_preparado(manifiesto.parent, documento.archivo_preparado)
        clave_archivo = str(ruta).casefold()
        if clave_archivo in archivos_vistos:
            raise ValueError("Un archivo preparado aparece más de una vez en el manifiesto.")
        archivos_vistos.add(clave_archivo)
        if not ruta.is_file():
            raise FileNotFoundError(
                f"No existe el archivo preparado para {documento.documento_id}: {ruta}"
            )

        contenido = ruta.read_text(encoding="utf-8")
        secciones = _identificar_secciones(contenido)
        documentos.append(documento.model_copy(update={"secciones": secciones}))

    return documentos
