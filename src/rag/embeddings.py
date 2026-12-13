"""Local text embeddings using the multilingual E5 model."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Final, Sequence

import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass(frozen=True, slots=True)
class ConfiguracionEmbeddings:
    """Fixed local embedding model and encoding configuration."""

    modelo: str = "intfloat/multilingual-e5-small"
    dispositivo: str = "cpu"
    dimensiones: int = 384
    prefijo_documento: str = "passage: "
    prefijo_consulta: str = "query: "
    normalizar: bool = True


CONFIGURACION_EMBEDDINGS: Final = ConfiguracionEmbeddings()


@lru_cache(maxsize=1)
def _cargar_modelo() -> SentenceTransformer:
    """Load the configured model once per process."""
    return SentenceTransformer(
        CONFIGURACION_EMBEDDINGS.modelo,
        device=CONFIGURACION_EMBEDDINGS.dispositivo,
    )


def _validar_textos(textos: Sequence[str]) -> None:
    if any(not isinstance(texto, str) or not texto.strip() for texto in textos):
        raise ValueError("Cada texto debe ser una cadena no vacía.")


def _codificar(textos: Sequence[str], prefijo: str) -> np.ndarray:
    _validar_textos(textos)
    if not textos:
        return np.empty(
            (0, CONFIGURACION_EMBEDDINGS.dimensiones),
            dtype=np.float32,
        )

    entradas = [f"{prefijo}{texto.strip()}" for texto in textos]
    vectores = _cargar_modelo().encode(
        entradas,
        convert_to_numpy=True,
        normalize_embeddings=CONFIGURACION_EMBEDDINGS.normalizar,
        show_progress_bar=False,
    )
    resultado = np.asarray(vectores)
    forma_esperada = (len(entradas), CONFIGURACION_EMBEDDINGS.dimensiones)
    if resultado.shape != forma_esperada:
        raise ValueError(
            f"Dimensiones de embeddings inesperadas: {resultado.shape}; "
            f"se esperaban {forma_esperada}."
        )
    if not np.issubdtype(resultado.dtype, np.number):
        raise ValueError("Los embeddings deben contener valores numéricos.")
    if not np.isfinite(resultado).all():
        raise ValueError("Los embeddings contienen valores NaN o infinitos.")
    return resultado


def generar_embeddings_documentos(textos: Sequence[str]) -> np.ndarray:
    """Generate one 384-dimensional passage embedding per document text."""
    return _codificar(textos, CONFIGURACION_EMBEDDINGS.prefijo_documento)


def generar_embedding_consulta(texto: str) -> np.ndarray:
    """Generate one 384-dimensional query embedding."""
    vectores = _codificar([texto], CONFIGURACION_EMBEDDINGS.prefijo_consulta)
    return vectores[0]
