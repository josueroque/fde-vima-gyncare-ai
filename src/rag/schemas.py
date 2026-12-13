"""Pydantic contracts for prepared RAG documents and their chunks."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class SeccionDocumento(BaseModel):
    """Markdown section and its source text."""

    model_config = ConfigDict(extra="forbid")

    titulo: str = Field(min_length=1)
    nivel: int = Field(ge=0, le=6)
    texto: str


class Documento(BaseModel):
    """Prepared Markdown document described by a manifest entry."""

    model_config = ConfigDict(extra="forbid")

    documento_id: str = Field(min_length=1)
    nombre_documento: str = Field(min_length=1)
    categoria: str = Field(min_length=1)
    tipo_documento: str = Field(min_length=1)
    version: str = Field(min_length=1)
    roles_autorizados: list[str] = Field(min_length=1)
    archivo_preparado: str = Field(min_length=1)
    origen: str = Field(min_length=1)
    secciones: list[SeccionDocumento] = Field(default_factory=list)


class MetadatosFragmento(BaseModel):
    """Metadata retained with every ingested text chunk."""

    model_config = ConfigDict(extra="forbid")

    documento_id: str = Field(min_length=1)
    nombre_documento: str = Field(min_length=1)
    categoria: str = Field(min_length=1)
    tipo_documento: str = Field(min_length=1)
    version: str = Field(min_length=1)
    fragmento_id: str = Field(min_length=1)
    roles_autorizados: list[str] = Field(min_length=1)
    seccion: str = Field(min_length=1)


class Fragmento(MetadatosFragmento):
    """Non-empty text chunk with its complete metadata available directly."""

    texto: str = Field(min_length=1)
