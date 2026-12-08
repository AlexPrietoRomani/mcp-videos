"""Simulación de usuario SF8.2: flujo E2E figures -> intake -> brief MCP/CLI.

Un creador/agente MCP prepara un proyecto real en SQLite (tmp_path), consulta
el catálogo de figuras, sigue el prompt ``video_production_intake``, configura
un brief dialogado mixto vía CLI y vía MCP, y verifica que el casting resuelto
y el ``brief_json`` persisten de forma consistente en ambos canales.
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

PROJECT_ID = "short-brief-sim"
TOPIC = "La antena evolutiva de la NASA"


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


class TestBriefUserSimulation:
    def test_full_intake_to_brief_flow_via_cli_and_mcp(
        self, orchestrator: ProjectOrchestrator
    ) -> None:
        runner = CliRunner()

        # 1. El usuario consulta el catálogo de figuras antes de elegir.
        figures = runner.invoke(cli_module.app, ["figures", "--search", "custom", "--json"])
        assert figures.exit_code == 0, figures.output
        assert [item["figure_id"] for item in json.loads(figures.output)] == ["custom_figure"]

        # 2. El agente sigue la guía de intake del prompt MCP.
        rendered = asyncio.run(server.mcp.get_prompt("video_production_intake", {"topic": TOPIC}))
        prompt_text = _prompt_text(rendered)
        assert TOPIC in prompt_text
        for needle in ("monologue", "dialogue", "list_figure_catalog", "custom_figure_spec"):
            assert needle in prompt_text

        # 3. Configura un diálogo mixto por CLI (con figura personalizada).
        configured = runner.invoke(
            cli_module.app,
            [
                "brief",
                "--project-id",
                PROJECT_ID,
                "--voice-mode",
                "dialogue",
                "--speakers",
                "2",
                "--gender",
                "female,male",
                "--tone",
                "humor_sarcastico",
                "--style",
                "motion_graphics_2d",
                "--figures",
                "kpi_counter,bar_comparison",
                "--custom-figure",
                "Diagrama libre de la antena desplegándose en órbita",
                "--json",
            ],
        )
        assert configured.exit_code == 0, configured.output
        payload = json.loads(configured.output)
        assert [m["gender"] for m in payload["resolved_cast"]] == ["female", "male"]
        assert payload["resolved_cast"][0]["voice_id"] != payload["resolved_cast"][1]["voice_id"]
        assert [f["figure_id"] for f in payload["selected_figures"]] == [
            "kpi_counter",
            "bar_comparison",
            "custom_figure",
        ]

        # 4. El CLI --show y el orquestador leen el mismo brief persistido.
        shown = runner.invoke(
            cli_module.app, ["brief", "--project-id", PROJECT_ID, "--show", "--json"]
        )
        assert shown.exit_code == 0, shown.output
        assert json.loads(shown.output) == payload["brief"]
        assert orchestrator.get_project_brief(PROJECT_ID) == payload["brief"]
        stored = orchestrator.projects.get_or_raise(PROJECT_ID)
        assert json.loads(stored.brief_json or "{}")["figure_ids"] == [
            "kpi_counter",
            "bar_comparison",
            "custom_figure",
        ]

        # 5. El cliente MCP lee el brief configurado por CLI.
        mcp_result = asyncio.run(
            server.mcp.call_tool("get_project_brief", {"project_id": PROJECT_ID})
        )
        assert _mcp_payload(mcp_result) == payload["brief"]

    def test_mcp_configure_monologue_then_cli_shows_it(
        self, orchestrator: ProjectOrchestrator
    ) -> None:
        result = asyncio.run(
            server.mcp.call_tool(
                "configure_video_brief",
                {
                    "project_id": PROJECT_ID,
                    "voice_mode": "monologue",
                    "speaker_count": 1,
                    "script_tone": "academico_riguroso",
                    "visual_style": "isometrico_3d",
                    "figure_ids": ["isometric_rig"],
                    "voice_cast": [{"role": "Narradora", "gender": "female", "accent": "es-ES"}],
                },
            )
        )
        payload = _mcp_payload(result)
        assert result.is_error is False
        assert payload["resolved_cast"][0]["voice_id"] == "edge-es-es-elvira"

        shown = CliRunner().invoke(cli_module.app, ["brief", PROJECT_ID, "--show", "--json"])
        assert shown.exit_code == 0, shown.output
        assert json.loads(shown.output) == payload["brief"]

    def test_cli_rejects_invalid_figure_without_persisting(
        self, orchestrator: ProjectOrchestrator
    ) -> None:
        result = CliRunner().invoke(
            cli_module.app,
            [
                "brief",
                "--project-id",
                PROJECT_ID,
                "--voice-mode",
                "monologue",
                "--speakers",
                "1",
                "--figures",
                "figura_que_no_existe",
                "--json",
            ],
        )

        assert result.exit_code == 1
        assert orchestrator.get_project_brief(PROJECT_ID) is None
