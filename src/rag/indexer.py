"""Chunk manifest-authorized Markdown documents without indexing or embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from src.rag.documents import leer_documentos
from src.rag.schemas import Documento, Fragmento


@dataclass(frozen=True, slots=True)
class ConfiguracionChunking:
    """Character-based chunk size and overlap."""

    identificador: str
    tamano_caracteres: int
    solapamiento: int

    def __post_init__(self) -> None:
        if self.tamano_caracteres <= 0:
            raise ValueError("tamano_caracteres debe ser mayor que cero.")
        if self.solapamiento < 0 or self.solapamiento >= self.tamano_caracteres:
            raise ValueError("solapamiento debe estar entre cero y el tamaño del chunk.")


CONFIGURACIONES_CHUNKING = {
    "A": ConfiguracionChunking(
        identificador="A",
        tamano_caracteres=150,
        solapamiento=25,
    ),
    "B": ConfiguracionChunking(
        identificador="B",
        tamano_caracteres=300,
        solapamiento=50,
    ),
}


def _dividir_texto(
    texto: str, configuracion: ConfiguracionChunking
) -> Iterator[str]:
    """Yield non-empty, overlapping character windows from one section."""
    texto = texto.strip()
    inicio = 0
    while inicio < len(texto):
        fin = min(inicio + configuracion.tamano_caracteres, len(texto))
        fragmento = texto[inicio:fin].strip()
        if fragmento:
            yield fragmento
        if fin == len(texto):
            break
        siguiente_inicio = fin - configuracion.solapamiento
        if siguiente_inicio <= inicio:
            raise ValueError("La configuración de chunking no permite avanzar.")
        inicio = siguiente_inicio


def _fragmentar_documento(
    documento: Documento,
    configuracion: ConfiguracionChunking,
) -> Iterator[Fragmento]:
    for indice_seccion, seccion in enumerate(documento.secciones, start=1):
        for indice_fragmento, texto in enumerate(
            _dividir_texto(seccion.texto, configuracion),
            start=1,
        ):
            yield Fragmento(
                documento_id=documento.documento_id,
                nombre_documento=documento.nombre_documento,
                categoria=documento.categoria,
                tipo_documento=documento.tipo_documento,
                version=documento.version,
                fragmento_id=(
                    f"{documento.documento_id}:{configuracion.identificador}:"
                    f"{indice_seccion:03d}:{indice_fragmento:03d}"
                ),
                texto=texto,
                roles_autorizados=documento.roles_autorizados,
                seccion=seccion.titulo,
            )


def ingestar(
    configuracion: str = "A",
    ruta_manifest: str | Path | None = None,
) -> list[Fragmento]:
    """Read manifest-listed documents and return section-aware text chunks."""
    clave = configuracion.upper()
    try:
        config = CONFIGURACIONES_CHUNKING[clave]
    except KeyError as exc:
        opciones = ", ".join(CONFIGURACIONES_CHUNKING)
        raise ValueError(
            f"Configuración de chunking desconocida; opciones: {opciones}."
        ) from exc

    documentos = leer_documentos(ruta_manifest)
    return [
        fragmento
        for documento in documentos
        for fragmento in _fragmentar_documento(documento, config)
    ]
