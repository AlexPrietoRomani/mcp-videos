"""Unit tests for Fase 8 SF8.1: migración 0004, casting de voces y catálogo de figuras."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError

from mcp_videos.audio.voice_registry import VoiceRegistryService
from mcp_videos.core.models import (
    LanguageCode,
    Project,
    VoiceEngine,
    VoiceGender,
    VoiceMode,
    VoiceProfile,
)
from mcp_videos.core.workspace import WorkspaceManager
from mcp_videos.db.connection import DatabaseManager
from mcp_videos.db.repositories import ProjectNotFoundError, ProjectRepository, VoiceRepository
from mcp_videos.scenes.figure_catalog import (
    FIGURE_CATALOG,
    FigureCategory,
    FigureSpec,
    describe_catalog_for_prompt,
    get_figure,
    get_figure_or_raise,
    list_figures,
)

EXPECTED_FIGURE_IDS = [
    "bar_comparison",
    "uncertainty_cone",
    "distribution_curve",
    "scatter_regression",
    "isometric_rig",
    "flow_architecture",
    "timeline_beats",
    "kpi_counter",
    "split_comparison",
    "custom_figure",
]


@pytest.fixture
def db(tmp_path: Path) -> DatabaseManager:
    manager = DatabaseManager(tmp_path / "data" / "mcp_videos.sqlite")
    manager.apply_migrations()
    return manager


@pytest.fixture
def workspace(tmp_path: Path) -> WorkspaceManager:
    return WorkspaceManager(
        workspaces_root=tmp_path / "workspaces",
        voices_root=tmp_path / "data" / "voices",
    )


@pytest.fixture
def registry(db: DatabaseManager, workspace: WorkspaceManager) -> VoiceRegistryService:
    return VoiceRegistryService(VoiceRepository(db), workspace)


class TestMigration0004:
    def test_columns_and_defaults_exist(self, db: DatabaseManager) -> None:
        with db.connection() as conn:
            voice_info = {row["name"]: row for row in conn.execute("PRAGMA table_info(voices)")}
            project_info = {row["name"]: row for row in conn.execute("PRAGMA table_info(projects)")}
            conn.execute(
                "INSERT INTO voices (id, name, engine, mode, language) "
                "VALUES ('voz-minima', 'Mínima', 'kokoro', 'preset', 'es')"
            )
            conn.execute(
                "INSERT INTO projects (id, title, created_at, updated_at) "
                "VALUES ('proy-minimo', 'Mínimo', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
            )
            voice = conn.execute("SELECT gender, accent, style_tags FROM voices").fetchone()
            project = conn.execute("SELECT brief_json FROM projects").fetchone()

        assert {"gender", "accent", "style_tags"} <= voice_info.keys()
        assert "brief_json" in project_info
        assert tuple(voice) == ("neutral", "", "[]")
        assert project["brief_json"] is None

    def test_gender_check_constraint_rejects_unknown_values(self, db: DatabaseManager) -> None:
        with pytest.raises(sqlite3.IntegrityError), db.transaction() as conn:
            conn.execute(
                "INSERT INTO voices (id, name, engine, mode, language, gender) "
                "VALUES ('voz-mala', 'Mala', 'kokoro', 'preset', 'es', 'robot')"
            )

    def test_apply_migrations_twice_is_idempotent(self, db: DatabaseManager) -> None:
        assert db.apply_migrations() == []
        assert db.migrate() == []
        with db.connection() as conn:
            versions = [
                row["version"] for row in conn.execute("SELECT version FROM _schema_migrations")
            ]
        assert "0004_voice_metadata_and_brief.sql" in versions
        assert versions.count("0004_voice_metadata_and_brief.sql") == 1


class TestVoiceProfileCastingMetadata:
    def test_defaults_are_backwards_compatible(self) -> None:
        voice = VoiceProfile(
            id="voz-legacy",
            name="Legacy",
            engine=VoiceEngine.KOKORO,
            mode=VoiceMode.PRESET,
        )

        assert voice.gender is VoiceGender.NEUTRAL
        assert voice.gender == "neutral"
        assert voice.accent == ""
        assert voice.style_tags == []

    def test_style_tags_parse_json_string_from_db(self) -> None:
        voice = VoiceProfile.model_validate(
            {
                "id": "voz-db",
                "name": "DB",
                "engine": "edge_tts",
                "mode": "preset",
                "language": "es",
                "gender": "FEMALE",
                "accent": "es-MX",
                "style_tags": '["narrativa", "claridad"]',
            }
        )

        assert voice.gender is VoiceGender.FEMALE
        assert voice.accent == "es-MX"
        assert voice.style_tags == ["narrativa", "claridad"]
        assert json.loads(voice.style_tags_json) == ["narrativa", "claridad"]

    def test_invalid_gender_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            VoiceProfile(
                id="voz-invalida",
                name="Inválida",
                engine="kokoro",
                mode="preset",
                gender="robot",  # type: ignore[arg-type]
            )


class TestVoiceRepositoryFilters:
    def test_upsert_persists_and_filters_by_gender_accent_mode_language(
        self,
        db: DatabaseManager,
        registry: VoiceRegistryService,
    ) -> None:
        registry.seed_defaults()
        repository = VoiceRepository(db)

        females = repository.list_all(gender="female")
        assert females
        assert all(voice.gender is VoiceGender.FEMALE for voice in females)

        males_mx = repository.list_all(language="es", gender=VoiceGender.MALE, accent="es-MX")
        assert [voice.id for voice in males_mx] == ["edge-es-mx-jorge"]

        females_co = repository.list_all(gender="female", accent="es-CO", mode="preset")
        assert [voice.config["voice_code"] for voice in females_co] == ["es-CO-SalomeNeural"]

        english = repository.list_all(language=LanguageCode.EN, gender="male")
        assert english
        assert all(voice.language is LanguageCode.EN for voice in english)

    def test_registry_list_voices_filters_and_register_overrides(
        self, registry: VoiceRegistryService
    ) -> None:
        registry.seed_defaults()

        dalia = registry.list_voices(language="es", gender="female", accent="es-MX")
        assert [voice.id for voice in dalia] == ["edge-es-mx-dalia"]
        assert dalia[0].style_tags == ["narrativa", "claridad"]

        custom = registry.register_preset(
            "preset-custom-fem-co",
            "Custom CO",
            engine="edge_tts",
            config={"voice_code": "es-CO-SalomeNeural"},
            gender="female",
            accent="es-CO",
            style_tags=["energetica"],
        )
        assert custom.gender is VoiceGender.FEMALE
        assert registry.get_voice("preset-custom-fem-co") == custom
        assert custom in registry.list_voices(mode="preset", gender="female", accent="es-CO")

        overridden = registry.register_voice(
            custom.model_copy(update={"gender": VoiceGender.MALE}),
            gender="female",
            accent="es-MX",
        )
        assert overridden.gender is VoiceGender.FEMALE
        assert overridden.accent == "es-MX"

    def test_seed_defaults_include_edge_tts_female_and_male_voices(
        self, registry: VoiceRegistryService
    ) -> None:
        seeded = registry.seed_defaults()
        by_code = {voice.config.get("voice_code"): voice for voice in seeded}

        for code, gender, accent in [
            ("es-MX-DaliaNeural", VoiceGender.FEMALE, "es-MX"),
            ("es-CO-SalomeNeural", VoiceGender.FEMALE, "es-CO"),
            ("es-ES-ElviraNeural", VoiceGender.FEMALE, "es-ES"),
            ("es-CO-GonzaloNeural", VoiceGender.MALE, "es-CO"),
            ("es-MX-JorgeNeural", VoiceGender.MALE, "es-MX"),
            ("es-ES-AlvaroNeural", VoiceGender.MALE, "es-ES"),
        ]:
            voice = by_code[code]
            assert voice.engine is VoiceEngine.EDGE_TTS
            assert voice.gender is gender
            assert voice.accent == accent
            assert voice.style_tags

        # Las semillas históricas siguen presentes (retrocompatibilidad).
        assert {"preset-narrador-es", "preset-ingeniero-es"} <= {voice.id for voice in seeded}

    def test_register_preset_infers_gender_from_legacy_config(
        self, registry: VoiceRegistryService
    ) -> None:
        voice = registry.register_preset(
            "preset-legado",
            "Legado",
            config={"voice_code": "ef_dora", "gender": "female"},
        )

        assert voice.gender is VoiceGender.FEMALE


class TestProjectBriefJson:
    def test_project_defaults_brief_to_none_and_serializes_mappings(self) -> None:
        project = Project(id="proy-brief", title="Brief")
        assert project.brief_json is None
        assert project.brief is None

        with_mapping = Project(
            id="proy-brief",
            title="Brief",
            brief_json={"voice_mode": "dialogue"},  # type: ignore[arg-type]
        )
        assert json.loads(with_mapping.brief_json or "{}") == {"voice_mode": "dialogue"}
        assert with_mapping.brief == {"voice_mode": "dialogue"}

    def test_repository_reads_and_updates_brief_json(self, db: DatabaseManager) -> None:
        repository = ProjectRepository(db)
        repository.create(Project(id="proy-brief", title="Brief"))
        assert repository.get_brief_json("proy-brief") is None
        assert repository.get("proy-brief").brief_json is None  # type: ignore[union-attr]

        payload = {"voice_mode": "monologue", "figure_ids": ["kpi_counter"]}
        updated = repository.update_brief_json("proy-brief", payload)
        assert json.loads(updated.brief_json or "{}") == payload
        assert repository.get_brief("proy-brief") == payload
        assert repository.get_brief_json("proy-brief") == updated.brief_json

        repository.update_brief("proy-brief", '{"voice_mode": "dialogue"}')
        assert repository.get_brief("proy-brief") == {"voice_mode": "dialogue"}

        with pytest.raises(ProjectNotFoundError):
            repository.update_brief_json("proy-inexistente", payload)


class TestFigureCatalog:
    def test_catalog_has_unique_ids_and_expected_figures(self) -> None:
        ids = [spec.figure_id for spec in FIGURE_CATALOG]

        assert ids == EXPECTED_FIGURE_IDS
        assert len(ids) == len(set(ids)) >= 10
        assert all(isinstance(spec, FigureSpec) for spec in FIGURE_CATALOG)
        assert all(spec.description.strip() for spec in FIGURE_CATALOG)

    def test_custom_figure_supports_free_specification(self) -> None:
        custom = get_figure("custom_figure")

        assert custom is not None
        assert custom.category is FigureCategory.CUSTOM
        assert custom.supports_custom is True
        assert "parameters" in custom.parameters
        assert custom.custom_instructions
        assert "9:16" in custom.aspect_ratios

    def test_get_figure_missing_returns_none_and_or_raise_raises(self) -> None:
        assert get_figure("bar_comparison").name  # type: ignore[union-attr]
        assert get_figure("no-existe") is None
        with pytest.raises(KeyError):
            get_figure_or_raise("no-existe")

    def test_list_figures_filters_by_category_aspect_and_search(self) -> None:
        charts = list_figures(category="chart")
        assert {spec.figure_id for spec in charts} == {"bar_comparison", "scatter_regression"}

        custom_only = list_figures(category=FigureCategory.CUSTOM, search="personalizada")
        assert [spec.figure_id for spec in custom_only] == ["custom_figure"]

        square = list_figures(aspect_ratio="1:1")
        assert [spec.figure_id for spec in square] == ["custom_figure"]

        vertical = list_figures(aspect_ratio="9:16")
        assert len(vertical) == len(EXPECTED_FIGURE_IDS)

        regression = list_figures(search="regresión")
        assert [spec.figure_id for spec in regression] == ["scatter_regression"]

        assert list_figures(category="categoria-inventada") == []

    def test_describe_catalog_for_prompt_mentions_every_figure_and_custom(self) -> None:
        prompt = describe_catalog_for_prompt()

        for figure_id in EXPECTED_FIGURE_IDS:
            assert figure_id in prompt
        assert "custom_figure" in prompt
        assert "Parámetros recomendados" in prompt
