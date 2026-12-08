"""Tests unitarios SF8.2: contrato VideoBrief, casting automático y persistencia."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from mcp_videos import cli as cli_module
from mcp_videos import mcp_server as server
from mcp_videos.config import AppSettings
from mcp_videos.core.brief import (
    BriefVoiceMode,
    ScriptTone,
    SpeakerCastSpec,
    VideoBrief,
    VisualPalette,
    VisualStyle,
)
from mcp_videos.core.orchestrator import OrchestratorError, ProjectOrchestrator
from mcp_videos.db.repositories import ProjectNotFoundError


@pytest.fixture
def orchestrator(tmp_path: Path) -> ProjectOrchestrator:
    settings = AppSettings(
        _env_file=None,
        mcp_videos_db_path=tmp_path / "data" / "mcp_videos.sqlite",
        mcp_videos_workspaces_dir=tmp_path / "workspaces",
        mcp_videos_voices_dir=tmp_path / "data" / "voices",
    )
    service = ProjectOrchestrator(settings)
    service.voice_registry.seed_defaults()
    service.create_project("short-brief-unit", "Short del brief")
    return service


def _brief(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "voice_mode": "monologue",
        "speaker_count": 1,
        "script_tone": "divulgativo_dinamico",
        "visual_style": "motion_graphics_2d",
        "figure_ids": ["kpi_counter"],
    }
    payload.update(overrides)
    return payload


class TestVideoBriefContract:
    def test_defaults_and_enum_values(self) -> None:
        brief = VideoBrief.model_validate(_brief())
        dumped = brief.model_dump(mode="json")

        assert brief.voice_mode is BriefVoiceMode.MONOLOGUE
        assert dumped["language"] == "es"
        assert dumped["aspect_ratio"] == "9:16"
        assert dumped["target_duration_s"] == 35
        assert dumped["palette"] == "dark_neon"
        assert dumped["burn_subtitles"] is True
        assert dumped["notes"] == ""
        assert ScriptTone.HUMOR_SARCASTICO.value == "humor_sarcastico"
        assert VisualStyle.ISOMETRICO_3D.value == "isometrico_3d"
        assert VisualPalette.CIENTIFICO_3B1B.value == "cientifico_3b1b"

    def test_monologue_requires_exactly_one_speaker(self) -> None:
        with pytest.raises(ValidationError, match="monologue"):
            VideoBrief.model_validate(_brief(speaker_count=2))

    def test_dialogue_requires_at_least_two_speakers(self) -> None:
        with pytest.raises(ValidationError, match="dialogue"):
            VideoBrief.model_validate(_brief(voice_mode="dialogue", speaker_count=1))

    def test_speaker_count_must_be_positive(self) -> None:
        with pytest.raises(ValidationError):
            VideoBrief.model_validate(_brief(speaker_count=0))

    def test_unknown_figure_id_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="catálogo"):
            VideoBrief.model_validate(_brief(figure_ids=["figura_inventada"]))

    def test_custom_figure_requires_non_empty_spec(self) -> None:
        with pytest.raises(ValidationError, match="custom_figure_spec"):
            VideoBrief.model_validate(_brief(figure_ids=["custom_figure"]))
        with pytest.raises(ValidationError, match="custom_figure_spec"):
            VideoBrief.model_validate(
                _brief(figure_ids=["custom_figure"], custom_figure_spec="   ")
            )

        ok = VideoBrief.model_validate(
            _brief(
                figure_ids=["custom_figure"],
                custom_figure_spec="Diagrama libre de la antena con parámetros X/Y",
            )
        )
        assert ok.custom_figure_spec

    def test_voice_cast_length_must_match_speaker_count(self) -> None:
        with pytest.raises(ValidationError, match="voice_cast"):
            VideoBrief.model_validate(
                _brief(
                    voice_cast=[{"role": "Narrador", "gender": "female"}],
                    speaker_count=3,
                    voice_mode="dialogue",
                )
            )

    def test_invalid_tone_style_palette_and_aspect_are_rejected(self) -> None:
        for overrides in (
            {"script_tone": "gracioso"},
            {"visual_style": "acuarela"},
            {"palette": "neon_rojo"},
            {"aspect_ratio": "3:2"},
        ):
            with pytest.raises(ValidationError):
                VideoBrief.model_validate(_brief(**overrides))

    def test_extra_fields_are_rejected_and_cast_defaults_apply(self) -> None:
        with pytest.raises(ValidationError):
            VideoBrief.model_validate(_brief(campo_inventado="x"))

        spec = SpeakerCastSpec(role="Narrador")
        assert spec.gender == "any"
        assert spec.mode == "any"
        assert spec.accent == ""
        assert spec.voice_id is None
        assert spec.reference_audio_path is None


class TestAutomaticCasting:
    def test_single_female_voice_is_resolved(self, orchestrator: ProjectOrchestrator) -> None:
        result = orchestrator.configure_video_brief(
            "short-brief-unit",
            _brief(voice_cast=[{"role": "Narradora", "gender": "female"}]),
        )

        assert result["project_id"] == "short-brief-unit"
        [member] = result["resolved_cast"]
        assert member["role"] == "Narradora"
        assert member["voice_id"]
        assert member["gender"] == "female"
        assert member["voice"]["language"] == "es"
        assert result["brief"]["voice_cast"][0]["voice_id"] == member["voice_id"]

    def test_two_female_voices_are_distinct(self, orchestrator: ProjectOrchestrator) -> None:
        result = orchestrator.configure_video_brief(
            "short-brief-unit",
            _brief(
                voice_mode="dialogue",
                speaker_count=2,
                voice_cast=[
                    {"role": "Narradora", "gender": "female"},
                    {"role": "Copresentadora", "gender": "female"},
                ],
            ),
        )

        voice_ids = [member["voice_id"] for member in result["resolved_cast"]]
        assert len(set(voice_ids)) == 2
        assert all(member["gender"] == "female" for member in result["resolved_cast"])

    def test_two_male_voices_are_distinct(self, orchestrator: ProjectOrchestrator) -> None:
        result = orchestrator.configure_video_brief(
            "short-brief-unit",
            _brief(
                voice_mode="dialogue",
                speaker_count=2,
                voice_cast=[
                    {"role": "Narrador", "gender": "male"},
                    {"role": "Ingeniero", "gender": "male"},
                ],
            ),
        )

        voice_ids = [member["voice_id"] for member in result["resolved_cast"]]
        assert len(set(voice_ids)) == 2
        assert all(member["gender"] == "male" for member in result["resolved_cast"])

    def test_three_mixed_voices_respect_gender_per_role(
        self, orchestrator: ProjectOrchestrator
    ) -> None:
        result = orchestrator.configure_video_brief(
            "short-brief-unit",
            _brief(
                voice_mode="dialogue",
                speaker_count=3,
                voice_cast=[
                    {"role": "Narradora", "gender": "female"},
                    {"role": "Ingeniero", "gender": "male"},
                    {"role": "Presentadora", "gender": "female"},
                ],
            ),
        )

        assert [m["requested_gender"] for m in result["resolved_cast"]] == [
            "female",
            "male",
            "female",
        ]
        assert [m["gender"] for m in result["resolved_cast"]] == ["female", "male", "female"]
        assert len({m["voice_id"] for m in result["resolved_cast"]}) == 3

    def test_explicit_voice_id_is_honored_and_not_repeated(
        self, orchestrator: ProjectOrchestrator
    ) -> None:
        result = orchestrator.configure_video_brief(
            "short-brief-unit",
            _brief(
                voice_mode="dialogue",
                speaker_count=2,
                voice_cast=[
                    {"role": "Principal", "voice_id": "edge-es-mx-dalia"},
                    {"role": "Repetida", "voice_id": "edge-es-mx-dalia"},
                ],
            ),
        )

        assert result["resolved_cast"][0]["voice_id"] == "edge-es-mx-dalia"
        assert result["resolved_cast"][1]["voice_id"] != "edge-es-mx-dalia"

    def test_accent_preference_is_honored(self, orchestrator: ProjectOrchestrator) -> None:
        result = orchestrator.configure_video_brief(
            "short-brief-unit",
            _brief(voice_cast=[{"role": "Narradora MX", "gender": "female", "accent": "es-MX"}]),
        )

        assert result["resolved_cast"][0]["voice_id"] == "edge-es-mx-dalia"

    def test_unknown_explicit_voice_raises(self, orchestrator: ProjectOrchestrator) -> None:
        with pytest.raises(OrchestratorError, match="no está registrada"):
            orchestrator.configure_video_brief(
                "short-brief-unit",
                _brief(voice_cast=[{"role": "Narrador", "voice_id": "voz-inexistente"}]),
            )

    def test_clone_spec_without_catalog_voice_stays_pending(
        self, orchestrator: ProjectOrchestrator
    ) -> None:
        result = orchestrator.configure_video_brief(
            "short-brief-unit",
            _brief(
                voice_cast=[
                    {
                        "role": "Clon del autor",
                        "gender": "male",
                        "mode": "clone",
                        "reference_audio_path": "data/voices/clon-autor.wav",
                    }
                ]
            ),
        )

        [member] = result["resolved_cast"]
        assert member["voice_id"] is None
        assert member["mode"] == "clone"
        assert member["reference_audio_path"] == "data/voices/clon-autor.wav"

    def test_empty_voice_cast_is_generated_from_speaker_count(
        self, orchestrator: ProjectOrchestrator
    ) -> None:
        result = orchestrator.configure_video_brief(
            "short-brief-unit",
            _brief(voice_mode="dialogue", speaker_count=2),
        )

        assert len(result["resolved_cast"]) == 2
        assert all(member["voice_id"] for member in result["resolved_cast"])
        assert result["resolved_cast"][0]["voice_id"] != result["resolved_cast"][1]["voice_id"]


class TestBriefPersistence:
    def test_get_project_brief_is_none_before_configuration(
        self, orchestrator: ProjectOrchestrator
    ) -> None:
        assert orchestrator.get_project_brief("short-brief-unit") is None

    def test_configure_persists_brief_json_and_reads_it_back(
        self, orchestrator: ProjectOrchestrator
    ) -> None:
        result = orchestrator.configure_video_brief(
            "short-brief-unit",
            _brief(
                voice_mode="dialogue",
                speaker_count=2,
                voice_cast=[
                    {"role": "Narradora", "gender": "female"},
                    {"role": "Ingeniero", "gender": "male"},
                ],
                figure_ids=["kpi_counter", "bar_comparison"],
                script_tone="academico_riguroso",
            ),
        )

        stored = orchestrator.projects.get_or_raise("short-brief-unit")
        assert stored.brief_json is not None
        assert json.loads(stored.brief_json) == result["brief"]
        assert orchestrator.get_project_brief("short-brief-unit") == result["brief"]
        assert [f["figure_id"] for f in result["selected_figures"]] == [
            "kpi_counter",
            "bar_comparison",
        ]
        # El brief persistido vuelve a validar como VideoBrief estricto.
        assert VideoBrief.model_validate(result["brief"]).speaker_count == 2

    def test_configure_unknown_project_raises(self, orchestrator: ProjectOrchestrator) -> None:
        with pytest.raises(ProjectNotFoundError):
            orchestrator.configure_video_brief("short-inexistente", _brief())

    def test_accepts_video_brief_instance(self, orchestrator: ProjectOrchestrator) -> None:
        brief = VideoBrief(
            voice_mode="monologue",
            speaker_count=1,
            script_tone="storytelling",
            visual_style="mixto",
            figure_ids=["timeline_beats"],
            voice_cast=[SpeakerCastSpec(role="Narrador", gender="female")],
        )

        result = orchestrator.configure_video_brief("short-brief-unit", brief)

        assert result["brief"]["script_tone"] == "storytelling"
        assert result["resolved_cast"][0]["gender"] == "female"


class TestMcpAndCliSurface:
    @pytest.fixture(autouse=True)
    def _wire_orchestrator(self, orchestrator: ProjectOrchestrator) -> None:
        server.set_orchestrator(orchestrator)  # type: ignore[arg-type]
        yield
        server.set_orchestrator(None)

    def test_mcp_tools_and_prompt_are_registered(self) -> None:
        tool_names = {tool.name for tool in asyncio.run(server.mcp.list_tools())}
        prompt_names = {prompt.name for prompt in asyncio.run(server.mcp.list_prompts())}

        assert {"configure_video_brief", "get_project_brief"} <= tool_names
        assert "video_production_intake" in prompt_names

    def test_mcp_configure_and_get_brief_roundtrip(self) -> None:
        result = server.configure_video_brief(
            "short-brief-unit",
            voice_mode="dialogue",
            speaker_count=2,
            script_tone="ejecutivo_conciso",
            visual_style="graficos_estadisticos",
            figure_ids=["distribution_curve"],
            voice_cast=[{"role": "A", "gender": "female"}, {"role": "B", "gender": "male"}],
        )

        assert result.get("status") != "error"
        assert len(result["resolved_cast"]) == 2
        assert server.get_project_brief("short-brief-unit") == result["brief"]

    def test_intake_prompt_lists_mandatory_questions(self) -> None:
        prompt = server.video_production_intake(topic="antena evolutiva")

        for needle in (
            "antena evolutiva",
            "monologue",
            "dialogue",
            "speaker_count",
            "female",
            "male",
            "clone",
            "preset",
            "script_tone",
            "list_figure_catalog",
            "custom_figure",
            "custom_figure_spec",
            "target_duration_s",
            "aspect_ratio",
            "configure_video_brief",
        ):
            assert needle in prompt

    def test_cli_brief_configures_and_shows(
        self,
        orchestrator: ProjectOrchestrator,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(cli_module, "get_orchestrator", lambda: orchestrator)
        runner = CliRunner()

        configured = runner.invoke(
            cli_module.app,
            [
                "brief",
                "--project-id",
                "short-brief-unit",
                "--voice-mode",
                "dialogue",
                "--speakers",
                "2",
                "--gender",
                "female,male",
                "--tone",
                "storytelling",
                "--style",
                "mixto",
                "--figures",
                "kpi_counter",
                "--json",
            ],
        )
        assert configured.exit_code == 0, configured.output
        payload = json.loads(configured.output)
        assert [m["gender"] for m in payload["resolved_cast"]] == ["female", "male"]

        shown = runner.invoke(
            cli_module.app,
            ["brief", "--project-id", "short-brief-unit", "--show", "--json"],
        )
        assert shown.exit_code == 0, shown.output
        assert json.loads(shown.output) == payload["brief"]
