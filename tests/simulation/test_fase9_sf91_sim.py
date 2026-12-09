"""Simulación de usuario SF9.1: brief con guion propio -> plan -> SQLite -> storyboard."""

from __future__ import annotations

from pathlib import Path

import pytest

from mcp_videos.config import AppSettings
from mcp_videos.core.orchestrator import ProjectOrchestrator
from mcp_videos.core.script_planner import (
    ScriptPlan,
    ScriptSource,
    audit_script_clarity,
    format_script_for_review,
    parse_user_script,
)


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
    service.create_project("short-guion-sim", "Short con guion propio")
    return service


def _brief(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "voice_mode": "dialogue",
        "speaker_count": 2,
        "script_tone": "divulgativo_dinamico",
        "visual_style": "graficos_estadisticos",
        "figure_ids": ["kpi_counter"],
        "voice_cast": [
            {"role": "Host", "gender": "female"},
            {"role": "Experto", "gender": "male"},
        ],
    }
    payload.update(overrides)
    return payload


USER_SCRIPT = (
    "Host: ¿Puede algo parecer peor y aun así funcionar mejor?\n"
    "Experto: Sí, porque importa el tamaño de cada grupo.\n"
    "Host: Por eso comparamos dentro de cada grupo antes de concluir."
)


def test_user_exact_flow_persists_and_approves_script_plan(
    orchestrator: ProjectOrchestrator,
) -> None:
    # El usuario entrega su guion ya en el brief (configure_video_brief).
    result = orchestrator.configure_video_brief(
        "short-guion-sim",
        _brief(script_source="user_exact"),
        user_script=USER_SCRIPT,
    )
    assert result["brief"]["script_source"] == "user_exact"
    assert result["brief"]["user_script"] == USER_SCRIPT

    persisted_brief = orchestrator.get_project_brief("short-guion-sim")
    assert persisted_brief is not None
    assert persisted_brief["user_script"] == USER_SCRIPT

    # Se parsea el guion del usuario, se audita y se persiste como ScriptPlan.
    beats = parse_user_script(
        persisted_brief["user_script"],
        voice_cast=persisted_brief["voice_cast"],
        mode=ScriptSource(persisted_brief["script_source"]),
    )
    assert [beat.speaker_role for beat in beats] == ["Host", "Experto", "Host"]
    assert beats[0].spoken_text.startswith("¿Puede algo parecer peor")

    report = audit_script_clarity(beats, script_source=ScriptSource.USER_EXACT)
    assert report.passed is True

    plan = ScriptPlan(
        project_id="short-guion-sim",
        script_source=ScriptSource.USER_EXACT,
        beats=beats,
        clarity_report=report,
    )
    project = orchestrator.projects.update_script_plan("short-guion-sim", plan)
    assert project.script_approved is False
    assert project.script is not None
    assert project.script["project_id"] == "short-guion-sim"

    # Storyboard legible para revisión humana antes de sintetizar audio.
    storyboard = format_script_for_review(plan)
    assert "Guion para revisión — short-guion-sim" in storyboard
    assert "Qué se dice" in storyboard
    assert "porque importa el tamaño de cada grupo" in storyboard

    # La puerta de aprobación flips script_approved 0 -> 1 en SQLite.
    approved = orchestrator.projects.set_script_approved("short-guion-sim")
    assert approved.script_approved is True
    reloaded = orchestrator.projects.get_or_raise("short-guion-sim")
    assert reloaded.script_approved is True
    assert orchestrator.projects.get_script_json("short-guion-sim") is not None


def test_user_polish_via_brief_dict_flow(orchestrator: ProjectOrchestrator) -> None:
    raw = (
        "Eh, bueno, mira... el truco está en los grupos, "
        "porque cada grupo pesa distinto en el total."
    )
    orchestrator.configure_video_brief(
        "short-guion-sim",
        _brief(script_source="user_polish", user_script=raw),
    )
    brief = orchestrator.get_project_brief("short-guion-sim")
    assert brief is not None
    assert brief["script_source"] == "user_polish"

    beats = parse_user_script(raw, mode=ScriptSource.USER_POLISH)
    assert "Eh" not in beats[0].spoken_text
    report = audit_script_clarity(beats, script_source=ScriptSource.USER_POLISH)
    plan = ScriptPlan(
        project_id="short-guion-sim",
        script_source=ScriptSource.USER_POLISH,
        beats=beats,
        clarity_report=report,
    )
    orchestrator.projects.update_script_plan("short-guion-sim", plan)
    stored = orchestrator.projects.get_script("short-guion-sim")
    assert stored is not None
    assert stored["script_source"] == "user_polish"
    assert "Eh" not in str(stored["beats"][0]["spoken_text"])
