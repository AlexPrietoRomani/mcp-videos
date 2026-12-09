"""Simulación de usuario SF9.2: intake -> MCP prepare -> revisión -> approve -> CLI show.

Recorre la puerta de aprobación completa vía MCP (prepare_and_review_script /
approve_script / get_project_script) y CLI (`script --show/--approve`) sobre
una SQLite real (tmp_path), verificando que script_approved solo pasa a 1
con la aprobación explícita y que el storyboard llega a ambas interfaces.
"""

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
from mcp_videos.core.orchestrator import ProjectOrchestrator

PROJECT_ID = "short-guion-sim92"
TOPIC = "La paradoja de Simpson en dos medicinas"

USER_SCRIPT = (
    "Host: ¿Puede algo parecer peor y aun así funcionar mejor?\n"
    "Experto: Sí, porque importa el tamaño de cada grupo al mezclar.\n"
    "Host: Por eso comparamos dentro de cada grupo antes de concluir."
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
    service.create_project(PROJECT_ID, TOPIC)
    return service


@pytest.fixture(autouse=True)
def _wire(
    orchestrator: ProjectOrchestrator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli_module, "get_orchestrator", lambda: orchestrator)
    server.set_orchestrator(orchestrator)  # type: ignore[arg-type]
    yield
    server.set_orchestrator(None)


def _mcp_payload(result: Any) -> Any:
    payload = result.structured_content
    if payload is None:
        return json.loads(result.content[0].text)
    if isinstance(payload, dict) and set(payload) == {"result"}:
        return payload["result"]
    return payload


def _prompt_text(result: Any) -> str:
    parts: list[str] = []
    for message in result.messages:
        content = message.content
        parts.append(getattr(content, "text", None) or str(content))
    return "\n".join(parts)


class TestScriptApprovalSimulation:
    def test_mcp_prepare_review_approve_flow(self, orchestrator: ProjectOrchestrator) -> None:
        runner = CliRunner()

        # 0) El prompt de intake obliga a preguntar la fuente del guion.
        rendered = asyncio.run(server.mcp.get_prompt("video_production_intake", {"topic": TOPIC}))
        prompt_text = _prompt_text(rendered)
        assert "¿El usuario trae su propio guion" in prompt_text
        assert "ANTES de sintetizar audio" in prompt_text

        # 1) Brief con el guion literal del usuario (user_exact).
        brief_result = asyncio.run(
            server.mcp.call_tool(
                "configure_video_brief",
                {
                    "project_id": PROJECT_ID,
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
                    "user_script": USER_SCRIPT,
                },
            )
        )
        assert _mcp_payload(brief_result)["brief"]["user_script"] == USER_SCRIPT

        # 2) MCP prepara el plan desde el brief (sin raw_text) y lo audita.
        prepared = _mcp_payload(
            asyncio.run(
                server.mcp.call_tool("prepare_and_review_script", {"project_id": PROJECT_ID})
            )
        )
        assert prepared["approved"] is False
        assert prepared["clarity_report"]["passed"] is True
        assert "Qué se dice" in prepared["review_markdown"]
        assert prepared["script_plan"]["beats"][1]["spoken_text"].startswith("Sí, porque")
        assert orchestrator.projects.get_or_raise(PROJECT_ID).script_approved is False

        # 3) La CLI muestra el mismo storyboard persistido (--show).
        shown = runner.invoke(cli_module.app, ["script", PROJECT_ID, "--show", "--json"])
        assert shown.exit_code == 0, shown.output
        shown_payload = json.loads(shown.output)
        assert shown_payload["script_plan"]["project_id"] == PROJECT_ID
        assert shown_payload["approved"] is False

        # 4) MCP aprueba: la puerta pasa a 1 en SQLite y en el JSON.
        approved = _mcp_payload(
            asyncio.run(server.mcp.call_tool("approve_script", {"project_id": PROJECT_ID}))
        )
        assert approved["approved"] is True
        assert approved["script_plan"]["approved"] is True
        assert orchestrator.projects.get_or_raise(PROJECT_ID).script_approved is True

        # 5) get_project_script devuelve el plan aprobado en ambas interfaces.
        got = _mcp_payload(
            asyncio.run(server.mcp.call_tool("get_project_script", {"project_id": PROJECT_ID}))
        )
        assert got["approved"] is True
        assert got["review_markdown"] == approved["review_markdown"]

        shown_after = runner.invoke(cli_module.app, ["script", PROJECT_ID, "--show"])
        assert shown_after.exit_code == 0, shown_after.output
        assert "Aprobación del usuario:** Sí" in shown_after.output

    def test_cli_text_prepare_and_approve_in_one_shot(
        self, orchestrator: ProjectOrchestrator
    ) -> None:
        orchestrator.configure_video_brief(
            PROJECT_ID,
            {
                "voice_mode": "monologue",
                "speaker_count": 1,
                "script_tone": "divulgativo_dinamico",
                "visual_style": "motion_graphics_2d",
                "figure_ids": ["kpi_counter"],
            },
        )
        runner = CliRunner()
        result = runner.invoke(
            cli_module.app,
            [
                "script",
                PROJECT_ID,
                "--text",
                "Todo encaja porque el truco está en los grupos.",
                "--source",
                "user_polish",
                "--approve",
                "--json",
            ],
        )
        assert result.exit_code == 0, result.output
        payload = json.loads(result.output)
        assert payload["approved"] is True
        assert payload["script_plan"]["script_source"] == "user_polish"
        assert orchestrator.projects.get_or_raise(PROJECT_ID).script_approved is True
