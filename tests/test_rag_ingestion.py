"""Offline tests for manifest-backed Markdown ingestion and chunking."""

import json

import pytest

from src.rag.documents import leer_documentos
from src.rag.indexer import CONFIGURACIONES_CHUNKING, ingestar


def _entrada_manifest(
    documento_id: str,
    archivo: str,
) -> dict[str, object]:
    return {
        "documento_id": documento_id,
        "nombre_documento": f"Documento {documento_id}",
        "categoria": "formato_clinico",
        "tipo_documento": "formulario",
        "version": "vigente",
        "roles_autorizados": ["doctora"],
        "archivo_preparado": archivo,
        "origen": f"origen/{archivo}",
    }


def _escribir_manifest(tmp_path, entradas: list[dict[str, object]]) -> str:
    ruta = tmp_path / "manifest.json"
    ruta.write_text(json.dumps(entradas), encoding="utf-8")
    return str(ruta)


def test_lee_manifest_y_documentos_preparados_del_proyecto() -> None:
    documentos = leer_documentos()

    assert len(documentos) == 5
    assert {
        documento.documento_id for documento in documentos
    } == {
        "ultrasonido_obstetrico_vigente",
        "ultrasonido_pelvico_gestacional",
        "ultrasonido_pelvico_anatomico",
        "referencia_clinica",
        "diario_presion_arterial",
    }
    assert all(documento.secciones for documento in documentos)


def test_solo_lee_archivos_enumerados_en_el_manifest(tmp_path) -> None:
    (tmp_path / "incluido.md").write_text(
        "# Documento incluido\n\nContenido permitido.", encoding="utf-8"
    )
    (tmp_path / "no_listado.md").write_text(
        "# No listado\n\nNo debe leerse.", encoding="utf-8"
    )
    manifest = _escribir_manifest(
        tmp_path,
        [_entrada_manifest("incluido", "incluido.md")],
    )

    documentos = leer_documentos(manifest)

    assert [documento.documento_id for documento in documentos] == ["incluido"]
    assert "No debe leerse" not in " ".join(
        seccion.texto for seccion in documentos[0].secciones
    )


def test_falla_si_un_archivo_del_manifest_no_existe(tmp_path) -> None:
    manifest = _escribir_manifest(
        tmp_path,
        [_entrada_manifest("faltante", "faltante.md")],
    )

    with pytest.raises(FileNotFoundError, match="faltante"):
        leer_documentos(manifest)


def test_rechaza_rutas_que_salen_del_directorio_preparado(tmp_path) -> None:
    outside = tmp_path.parent / "outside.md"
    outside.write_text("No leer.", encoding="utf-8")
    manifest = _escribir_manifest(
        tmp_path,
        [_entrada_manifest("traversal", "../outside.md")],
    )

    with pytest.raises(ValueError, match="ruta relativa segura"):
        leer_documentos(manifest)


def test_fragmenta_por_seccion_y_conserva_metadata_y_permisos(tmp_path) -> None:
    contenido = (
        "# Documento\n\n"
        "## Sección vacía\n\n"
        "## Sección clínica\n\n"
        + ("x" * 1300)
    )
    (tmp_path / "formulario.md").write_text(contenido, encoding="utf-8")
    manifest = _escribir_manifest(
        tmp_path,
        [_entrada_manifest("formulario", "formulario.md")],
    )

    fragmentos = ingestar("A", manifest)

    assert fragmentos
    assert all(fragmento.texto.strip() for fragmento in fragmentos)
    assert all(fragmento.documento_id == "formulario" for fragmento in fragmentos)
    assert all(fragmento.nombre_documento == "Documento formulario" for fragmento in fragmentos)
    assert all(fragmento.categoria == "formato_clinico" for fragmento in fragmentos)
    assert all(fragmento.tipo_documento == "formulario" for fragmento in fragmentos)
    assert all(fragmento.version == "vigente" for fragmento in fragmentos)
    assert all(fragmento.roles_autorizados == ["doctora"] for fragmento in fragmentos)
    assert all(
        fragmento.seccion == "Documento > Sección clínica"
        for fragmento in fragmentos
    )
    assert len({fragmento.fragmento_id for fragmento in fragmentos}) == len(fragmentos)


def test_no_mezcla_documentos_distintos_en_un_fragmento(tmp_path) -> None:
    (tmp_path / "uno.md").write_text("# Uno\n\nTexto del uno.", encoding="utf-8")
    (tmp_path / "dos.md").write_text("# Dos\n\nTexto del dos.", encoding="utf-8")
    manifest = _escribir_manifest(
        tmp_path,
        [
            _entrada_manifest("uno", "uno.md"),
            _entrada_manifest("dos", "dos.md"),
        ],
    )

    fragmentos = ingestar("A", manifest)

    assert {fragmento.documento_id for fragmento in fragmentos} == {"uno", "dos"}
    assert all(
        not ("Texto del uno." in fragmento.texto and "Texto del dos." in fragmento.texto)
        for fragmento in fragmentos
    )


def test_configuraciones_a_y_b_respetan_tamano_y_solapamiento(tmp_path) -> None:
    contenido = "# Formulario\n\n## Sección\n\n" + ("x" * 1300)
    (tmp_path / "largo.md").write_text(contenido, encoding="utf-8")
    manifest = _escribir_manifest(
        tmp_path,
        [_entrada_manifest("largo", "largo.md")],
    )

    fragmentos_a = ingestar("A", manifest)
    fragmentos_b = ingestar("B", manifest)

    config_a = CONFIGURACIONES_CHUNKING["A"]
    config_b = CONFIGURACIONES_CHUNKING["B"]
    assert (config_a.tamano_caracteres, config_a.solapamiento) == (150, 25)
    assert (config_b.tamano_caracteres, config_b.solapamiento) == (300, 50)
    assert len(fragmentos_a) == 11
    assert len(fragmentos_b) == 5
    assert all(len(fragmento.texto) <= config_a.tamano_caracteres for fragmento in fragmentos_a)
    assert all(len(fragmento.texto) <= config_b.tamano_caracteres for fragmento in fragmentos_b)
    for fragmentos, overlap in (
        (fragmentos_a, config_a.solapamiento),
        (fragmentos_b, config_b.solapamiento),
    ):
        for anterior, siguiente in zip(fragmentos, fragmentos[1:]):
            assert anterior.texto[-overlap:] == siguiente.texto[:overlap]


def test_coleccion_actual_tiene_segmentaciones_distintas_y_metadata_completa() -> None:
    documentos = leer_documentos()
    documentos_por_id = {
        documento.documento_id: documento for documento in documentos
    }
    fragmentos_a = ingestar("A")
    fragmentos_b = ingestar("B")

    def firma(fragmento):
        return (
            fragmento.documento_id,
            fragmento.nombre_documento,
            fragmento.categoria,
            fragmento.tipo_documento,
            fragmento.version,
            fragmento.roles_autorizados,
            fragmento.seccion,
            fragmento.texto,
        )

    assert len(documentos) == 5
    assert len(fragmentos_a) == 22
    assert len(fragmentos_b) == 18
    assert [firma(fragmento) for fragmento in fragmentos_a] != [
        firma(fragmento) for fragmento in fragmentos_b
    ]

    for fragmento in fragmentos_a + fragmentos_b:
        documento = documentos_por_id[fragmento.documento_id]
        assert fragmento.nombre_documento == documento.nombre_documento
        assert fragmento.categoria == documento.categoria
        assert fragmento.tipo_documento == documento.tipo_documento
        assert fragmento.version == documento.version
        assert fragmento.roles_autorizados == documento.roles_autorizados
        assert fragmento.seccion in {
            seccion.titulo for seccion in documento.secciones
        }
        assert fragmento.fragmento_id
        assert fragmento.texto.strip()


def test_no_genera_fragmentos_para_secciones_vacias(tmp_path) -> None:
    (tmp_path / "vacio.md").write_text(
        "# Documento\n\n## Sección sin contenido\n\n", encoding="utf-8"
    )
    manifest = _escribir_manifest(
        tmp_path,
        [_entrada_manifest("vacio", "vacio.md")],
    )

    assert ingestar("A", manifest) == []


def test_rechaza_configuracion_desconocida(tmp_path) -> None:
    manifest = _escribir_manifest(tmp_path, [])

    with pytest.raises(ValueError, match="Configuración de chunking desconocida"):
        ingestar("C", manifest)
