"""Tests unitarios SF9.2: puerta de aprobación en orquestador, MCP y CLI."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from mcp_videos import cli as cli_module
from mcp_videos import mcp_server as server
from mcp_videos.config import AppSettings
from mcp_videos.core.orchestrator import OrchestratorError, ProjectOrchestrator
from mcp_videos.core.script_planner import audit_script_clarity

PROJECT_ID = "short-guion-unit"

CLEAR_BEATS = [
    {
        "role": "hook",
        "speaker_role": "Host",
        "spoken_text": "¿Puede algo parecer peor y aun así funcionar mejor?",
        "visual_summary": "Dos medicinas frente a frente",
        "viewer_takeaway": "La paradoja en una frase",
    },
    {
        "role": "setup",
        "speaker_role": "Experto",
        "spoken_text": "Mira los casos fáciles: aquí la medicina A gana.",
    },
    {
        "role": "why",
        "speaker_role": "Experto",
        "spoken_text": "El truco está en el tamaño de cada grupo, porque cada grupo pesa distinto.",
    },
    {
        "role": "takeaway",
        "speaker_role": "Host",
        "spoken_text": "Por eso comparamos dentro de cada grupo antes de concluir nada.",
    },
]

BAD_BEATS = [
    {
        "role": "custom",
        "speaker_role": "Narrador",
        "spoken_text": "Subió 10 %, bajó 20 %, luego 30 %, después 40 %, más 50 % y cerró en 60 %.",
    },
    {
        "role": "custom",
        "speaker_role": "Narrador",
        "spoken_text": "Al estratificar por la variable oculta aparece heterocedasticidad.",
    },
    {
        "role": "custom",
        "speaker_role": "Narrador",
        "spoken_text": "El resultado fue totalmente distinto al mirar todo junto.",
    },
]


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
    service.create_project(PROJECT_ID, "Short del guion")
    service.configure_video_brief(
        PROJECT_ID,
        {
            "voice_mode": "dialogue",
            "speaker_count": 2,
            "script_tone": "divulgativo_dinamico",
            "visual_style": "graficos_estadisticos",
            "figure_ids": ["kpi_counter"],
            "voice_cast": [
                {"role": "Host", "gender": "female"},
                {"role": "Experto", "gender": "male"},
            ],
        },
    )
    return service


def _payload(result: Any) -> Any:
    payload = result.structured_content
    if payload is None:
        return json.loads(result.content[0].text)
    if isinstance(payload, dict) and set(payload) == {"result"}:
        return payload["result"]
    return payload


def _call_tool(name: str, arguments: dict[str, Any]) -> Any:
    return asyncio.run(server.mcp.call_tool(name, arguments))


class TestPrepareScriptPlan:
    def test_from_structured_beats_persists_unapproved(
        self, orchestrator: ProjectOrchestrator
    ) -> None:
        result = orchestrator.prepare_script_plan(
            PROJECT_ID, beats=CLEAR_BEATS, script_source="topic"
        )
        assert result["approved"] is False
        assert result["clarity_report"]["passed"] is True
        assert result["script_plan"]["approved"] is False
        assert "Qué se dice" in result["review_markdown"]
        assert [b["beat_index"] for b in result["script_plan"]["beats"]] == [0, 1, 2, 3]

        stored = orchestrator.projects.get_or_raise(PROJECT_ID)
        assert stored.script_approved is False
        assert stored.script is not None

    def test_from_raw_text_uses_brief_cast(self, orchestrator: ProjectOrchestrator) -> None:
        raw = "Host: Hola a todos.\nExperto: Buenas, porque el truco está en los grupos."
        result = orchestrator.prepare_script_plan(
            PROJECT_ID, raw_text=raw, script_source="user_exact"
        )
        speakers = [b["speaker_role"] for b in result["script_plan"]["beats"]]
        assert speakers == ["Host", "Experto"]
        assert result["script_plan"]["beats"][0]["voice_id"]

    def test_from_brief_user_script(self, orchestrator: ProjectOrchestrator) -> None:
        orchestrator.configure_video_brief(
            PROJECT_ID,
            {
                "voice_mode": "dialogue",
                "speaker_count": 2,
                "script_tone": "divulgativo_dinamico",
                "visual_style": "graficos_estadisticos",
                "figure_ids": ["kpi_counter"],
                "voice_cast": [
                    {"role": "Host", "gender": "female"},
                    {"role": "Experto", "gender": "male"},
                ],
                "script_source": "user_exact",
                "user_script": "Host: Mi guion literal.\nExperto: Claro, porque encaja.",
            },
        )
        result = orchestrator.prepare_script_plan(PROJECT_ID)
        assert result["script_plan"]["script_source"] == "user_exact"
        assert result["script_plan"]["beats"][0]["spoken_text"] == "Mi guion literal."

    def test_without_any_script_source_raises(self, orchestrator: ProjectOrchestrator) -> None:
        with pytest.raises(OrchestratorError, match="no hay guion"):
            orchestrator.prepare_script_plan(PROJECT_ID)


class TestApproveScriptPlan:
    def test_approve_marks_db_and_json(self, orchestrator: ProjectOrchestrator) -> None:
        orchestrator.prepare_script_plan(PROJECT_ID, beats=CLEAR_BEATS, script_source="topic")
        result = orchestrator.approve_script_plan(PROJECT_ID)
        assert result["approved"] is True
        assert result["script_plan"]["approved"] is True
        assert orchestrator.projects.get_or_raise(PROJECT_ID).script_approved is True

        got = orchestrator.get_script_plan(PROJECT_ID)
        assert got is not None
        assert got["approved"] is True
        assert "Guion para revisión" in got["review_markdown"]

    def test_approve_without_plan_raises(self, orchestrator: ProjectOrchestrator) -> None:
        with pytest.raises(OrchestratorError, match="prepare_script_plan"):
            orchestrator.approve_script_plan(PROJECT_ID)

    def test_bad_clarity_blocked_unless_force(self, orchestrator: ProjectOrchestrator) -> None:
        prepared = orchestrator.prepare_script_plan(
            PROJECT_ID, beats=BAD_BEATS, script_source="topic"
        )
        assert prepared["clarity_report"]["passed"] is False
        with pytest.raises(OrchestratorError, match="claridad"):
            orchestrator.approve_script_plan(PROJECT_ID)
        assert orchestrator.projects.get_or_raise(PROJECT_ID).script_approved is False

        forced = orchestrator.approve_script_plan(PROJECT_ID, force=True)
        assert forced["approved"] is True

    def test_get_script_plan_none_without_plan(self, orchestrator: ProjectOrchestrator) -> None:
        assert orchestrator.get_script_plan(PROJECT_ID) is None
        assert orchestrator.get_script_plan("short-inexistente") is None

    def test_synthesis_blocked_while_script_unapproved(
        self, orchestrator: ProjectOrchestrator
    ) -> None:
        orchestrator.prepare_script_plan(PROJECT_ID, beats=CLEAR_BEATS, script_source="topic")
        with pytest.raises(OrchestratorError, match="approve_script"):
            orchestrator.synthesize_and_align(PROJECT_ID, [{"voice_id": "x"}])


class TestMcpToolsAndPrompt:
    def test_tools_roundtrip_and_prompt_question(
        self, orchestrator: ProjectOrchestrator, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        server.set_orchestrator(orchestrator)
        try:
            prepared = _payload(
                _call_tool(
                    "prepare_and_review_script",
                    {"project_id": PROJECT_ID, "beats": CLEAR_BEATS, "script_source": "topic"},
                )
            )
            assert prepared["clarity_report"]["passed"] is True
            assert prepared["approved"] is False

            approved = _payload(_call_tool("approve_script", {"project_id": PROJECT_ID}))
            assert approved["approved"] is True

            got = _payload(_call_tool("get_project_script", {"project_id": PROJECT_ID}))
            assert got["approved"] is True
            assert "review_markdown" in got
        finally:
            server.set_orchestrator(None)

        prompt = server.video_production_intake(topic="paradoja de Simpson")
        assert "¿El usuario trae su propio guion" in prompt
        assert "user_exact" in prompt and "user_polish" in prompt
        assert "prepare_and_review_script" in prompt
        assert "approve_script" in prompt
        assert "ANTES de sintetizar audio" in prompt


class TestCliScript:
    def test_prepare_show_approve_and_from_file(
        self,
        orchestrator: ProjectOrchestrator,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(cli_module, "get_orchestrator", lambda: orchestrator)
        runner = CliRunner()

        script_file = tmp_path / "guion.txt"
        script_file.write_text(
            "Host: Hola a todos.\nExperto: Buenas, porque el truco está en los grupos.",
            encoding="utf-8",
        )
        prepared = runner.invoke(
            cli_module.app,
            [
                "script",
                PROJECT_ID,
                "--from-file",
                str(script_file),
                "--source",
                "user_exact",
                "--json",
            ],
        )
        assert prepared.exit_code == 0, prepared.output
        payload = json.loads(prepared.output)
        assert payload["approved"] is False
        assert payload["script_plan"]["beats"][0]["spoken_text"] == "Hola a todos."

        shown = runner.invoke(cli_module.app, ["script", PROJECT_ID, "--show"])
        assert shown.exit_code == 0, shown.output
        assert "Guion para revisión" in shown.output

        approved = runner.invoke(
            cli_module.app,
            ["script", "--project-id", PROJECT_ID, "--approve", "--json"],
        )
        assert approved.exit_code == 0, approved.output
        assert json.loads(approved.output)["approved"] is True
        assert orchestrator.projects.get_or_raise(PROJECT_ID).script_approved is True

    def test_bad_clarity_approve_fails_without_force(
        self, orchestrator: ProjectOrchestrator, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cli_module, "get_orchestrator", lambda: orchestrator)
        runner = CliRunner()
        raw = (
            "Subió 10 %, bajó 20 %, luego 30 %, después 40 %. "
            "Al estratificar aparece la variable oculta. Todo junto no explica nada."
        )
        result = runner.invoke(
            cli_module.app,
            ["script", PROJECT_ID, "--text", raw, "--source", "topic", "--approve"],
        )
        assert result.exit_code == 1


def test_bad_beats_fixture_matches_audit() -> None:
    from mcp_videos.core.script_planner import ScriptBeat

    beats = [ScriptBeat.model_validate({**b, "beat_index": i}) for i, b in enumerate(BAD_BEATS)]
    assert audit_script_clarity(beats).passed is False


def _load_simpson_module() -> Any:
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "scripts" / "generar_video_paradoja_simpson.py"
    spec = importlib.util.spec_from_file_location("simpson_sf92", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestSimpsonScriptContract:
    def test_five_beat_clear_script_audits_clean(self) -> None:
        from mcp_videos.core.script_planner import ScriptBeat, ScriptSource

        simpson = _load_simpson_module()
        simpson.assert_exact_math()
        beats = [ScriptBeat.model_validate(b) for b in simpson.build_script_beats()]
        assert [b.role.value for b in beats] == ["hook", "setup", "twist", "why", "takeaway"]
        assert [b.speaker_role for b in beats] == ["Host", "Experto", "Host", "Experto", "Host"]
        report = audit_script_clarity(beats, script_source=ScriptSource.TOPIC)
        assert report.passed is True
        assert report.score >= 90
        assert report.unexplained_jargon == []
        assert report.issues == []
        assert report.has_why_beat is True
        assert report.max_numbers_in_beat <= 3

    def test_manifests_validate_against_html(self) -> None:
        from mcp_videos.scenes.manifest import validate_manifest

        simpson = _load_simpson_module()
        manifests = simpson.build_scene_manifests()
        assert len(manifests) == 5
        for index, manifest in enumerate(manifests):
            assert validate_manifest(manifest) == []
            document = simpson.build_scene_html(
                scene_index=index,
                meta=simpson.SCENE_META[index],
                duration_ms=8000,
                manifest=manifest,
                anchors=dict.fromkeys(manifest.declared_values(), 0),
            )
            assert validate_manifest(manifest, html=document) == []
