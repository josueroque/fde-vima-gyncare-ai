"""Tests for local multilingual E5 embeddings."""

import numpy as np

from src.rag import embeddings


TEXTOS_OBSTETRICOS = (
    "El ultrasonido obstétrico evalúa el crecimiento y la frecuencia cardíaca fetal.",
    "La ecografía obstétrica revisa biometrías fetales, placenta y líquido amniótico.",
)


def test_carga_el_modelo_en_cpu_y_reutiliza_la_instancia() -> None:
    modelo = embeddings._cargar_modelo()

    assert modelo.device.type == "cpu"
    assert modelo.get_embedding_dimension() == 384
    assert embeddings._cargar_modelo() is modelo


def test_genera_embeddings_reales_para_textos_en_espanol() -> None:
    vectores = embeddings.generar_embeddings_documentos(TEXTOS_OBSTETRICOS)

    assert vectores.shape == (2, 384)
    assert np.issubdtype(vectores.dtype, np.number)
    assert np.isfinite(vectores).all()


def test_genera_embedding_real_de_consulta_en_espanol() -> None:
    vector = embeddings.generar_embedding_consulta(
        "¿Qué evalúa el ultrasonido obstétrico?"
    )

    assert vector.shape == (384,)
    assert np.issubdtype(vector.dtype, np.number)
    assert np.isfinite(vector).all()


def test_aplica_prefijos_distintos_a_documentos_y_consultas(monkeypatch) -> None:
    class ModeloFalso:
        entradas: list[str]

        def encode(self, textos, **kwargs):
            self.entradas = list(textos)
            return np.ones((len(textos), 384), dtype=np.float32)

    modelo = ModeloFalso()
    monkeypatch.setattr(embeddings, "_cargar_modelo", lambda: modelo)

    embeddings.generar_embeddings_documentos(["Texto clínico sintético"])
    assert modelo.entradas == ["passage: Texto clínico sintético"]

    embeddings.generar_embedding_consulta("Consulta sintética")
    assert modelo.entradas == ["query: Consulta sintética"]
