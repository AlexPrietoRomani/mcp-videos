"""Simulación de usuario de la Fase 8 SF8.1: casting multivoz y catálogo de figuras.

Flujo simulado (sin red ni modelos): un creador abre una base nueva, siembra el
catálogo de voces, consulta voces femeninas/masculinas por idioma/acento como
haría el resolvedor de casting, persiste un brief JSON en el proyecto y pide al
catálogo declarativo qué figuras existen (incluida ``custom_figure``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mcp_videos import cli as cli_module
from mcp_videos.audio.voice_registry import VoiceRegistryService
from mcp_videos.core.models import Project, VoiceGender
from mcp_videos.core.workspace import WorkspaceManager
from mcp_videos.db.connection import DatabaseManager
from mcp_videos.db.repositories import ProjectRepository, VoiceRepository
from mcp_videos.mcp_server import list_figure_catalog as mcp_list_figure_catalog
from mcp_videos.scenes.figure_catalog import (
    describe_catalog_for_prompt,
    get_figure,
    list_figures,
)


@pytest.fixture
def environment(tmp_path: Path) -> tuple[DatabaseManager, VoiceRegistryService, ProjectRepository]:
    db = DatabaseManager(tmp_path / "data" / "mcp_videos.sqlite")
    db.apply_migrations()
    workspace = WorkspaceManager(
        workspaces_root=tmp_path / "workspaces",
        voices_root=tmp_path / "data" / "voices",
    )
    registry = VoiceRegistryService(VoiceRepository(db), workspace)
    return db, registry, ProjectRepository(db)


class TestCastingSimulation:
    def test_user_filters_female_and_male_spanish_voices_by_accent(
        self,
        environment: tuple[DatabaseManager, VoiceRegistryService, ProjectRepository],
    ) -> None:
        _, registry, _ = environment
        registry.seed_defaults()

        female_mx = registry.list_voices(language="es", gender="female", accent="es-MX")
        assert [voice.config["voice_code"] for voice in female_mx] == ["es-MX-DaliaNeural"]

        male_es = registry.list_voices(language="es", gender="male", accent="es-ES")
        assert [voice.config["voice_code"] for voice in male_es] == ["es-ES-AlvaroNeural"]

        any_female_es = registry.list_voices(language="es", gender=VoiceGender.FEMALE)
        assert {voice.accent for voice in any_female_es} >= {"es-MX", "es-CO", "es-ES"}
        assert all(voice.gender is VoiceGender.FEMALE for voice in any_female_es)

    def test_user_registers_a_casted_voice_and_recovers_it_filtered(
        self,
        environment: tuple[DatabaseManager, VoiceRegistryService, ProjectRepository],
    ) -> None:
        _, registry, _ = environment
        registry.register_preset(
            "edge-es-co-presentadora",
            "Presentadora CO",
            engine="edge_tts",
            language="es",
            config={"voice_code": "es-CO-SalomeNeural"},
            gender="female",
            accent="es-CO",
            style_tags=["energetica", "narrativa"],
        )

        found = registry.list_voices(language="es", gender="female", accent="es-CO", mode="preset")
        assert [voice.id for voice in found] == ["edge-es-co-presentadora"]
        assert found[0].style_tags == ["energetica", "narrativa"]


class TestBriefAndFigureCatalogSimulation:
    def test_user_persists_brief_json_on_project(
        self,
        environment: tuple[DatabaseManager, VoiceRegistryService, ProjectRepository],
    ) -> None:
        _, registry, projects = environment
        registry.seed_defaults()
        projects.create(Project(id="short-brief-sim", title="Short del brief"))

        brief = {
            "voice_mode": "dialogue",
            "figure_ids": ["bar_comparison", "custom_figure"],
            "custom_figure_spec": {"description": "Diagrama libre de la antena"},
        }
        projects.update_brief("short-brief-sim", brief)

        stored = projects.get_or_raise("short-brief-sim")
        assert stored.brief_json is not None
        assert json.loads(stored.brief_json) == brief
        assert projects.get_brief("short-brief-sim") == brief

    def test_user_asks_catalog_and_chooses_custom_figure(self) -> None:
        # Lo que ve el LLM/agente al pedir el catálogo para mostrar al usuario.
        prompt = describe_catalog_for_prompt()
        assert "bar_comparison" in prompt
        assert "custom_figure" in prompt

        chosen = [spec.figure_id for spec in list_figures(search="incertidumbre")]
        assert chosen == ["uncertainty_cone"]

        custom = get_figure("custom_figure")
        assert custom is not None
        assert custom.supports_custom is True
        # La especificación libre se modela como parámetros declarativos.
        assert set(custom.parameters) >= {"description", "parameters"}

    def test_old_constructions_without_casting_metadata_still_work(
        self,
        environment: tuple[DatabaseManager, VoiceRegistryService, ProjectRepository],
    ) -> None:
        _, registry, projects = environment
        legacy = registry.register_preset("preset-legado-sim", "Legado")
        assert legacy.gender is VoiceGender.NEUTRAL
        assert legacy.accent == ""
        assert legacy.style_tags == []

        project = projects.create(Project(id="short-legado-sim", title="Legado"))
        assert project.brief_json is None

    def test_user_lists_catalog_via_cli_and_mcp(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli_module.app, ["figures", "--search", "custom", "--json"])
        assert result.exit_code == 0, result.output
        payload = json.loads(result.output)
        assert [item["figure_id"] for item in payload] == ["custom_figure"]
        assert payload[0]["supports_custom"] is True

        human = runner.invoke(cli_module.app, ["figures", "--category", "chart"])
        assert human.exit_code == 0, human.output
        assert "bar_comparison" in human.output
        assert "scatter_regression" in human.output

        mcp_payload = mcp_list_figure_catalog()
        assert {item["figure_id"] for item in mcp_payload} >= {"kpi_counter", "custom_figure"}
        mcp_custom = mcp_list_figure_catalog(category="custom")
        assert [item["figure_id"] for item in mcp_custom] == ["custom_figure"]
