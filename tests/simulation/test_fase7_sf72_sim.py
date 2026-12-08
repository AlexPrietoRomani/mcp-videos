"""User-simulation tests for Fase 7 SF7.2 in real Chromium.

Ejercita el flujo completo: escena valida con manifiesto en Chromium
(timing por ancla ``t-50ms``/``t+150ms``), rollback atomico ante una
contradiccion de cifras, ocultamiento de cues en modo render MP4 frente
al Preview, y la puerta ``html_sha256`` del motor de render.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

from mcp_videos.config import AppSettings
from mcp_videos.core.models import Project, WordTimestamp
from mcp_videos.core.workspace import WorkspaceManager
from mcp_videos.db.connection import DatabaseManager
from mcp_videos.db.repositories import ProjectRepository, SceneRepository
from mcp_videos.render.engine import DeterministicRenderEngine, RenderEngineError
from mcp_videos.scenes.generator import build_technical_explainer_scene_html
from mcp_videos.scenes.manifest import parse_manifest
from mcp_videos.scenes.validator import (
    ManifestValidationError,
    SceneValidator,
    find_chromium_executable,
)

PROJECT_ID = "short-sf72-sim"
TOTAL_DURATION_MS = 1000

WORDS = [
    WordTimestamp(word_index=0, word="A", start_ms=0, end_ms=80),
    WordTimestamp(word_index=1, word="las", start_ms=80, end_ms=140),
    WordTimestamp(word_index=2, word="quince", start_ms=140, end_ms=220),
    WordTimestamp(word_index=3, word="treinta", start_ms=220, end_ms=300),
    WordTimestamp(word_index=4, word="hace", start_ms=300, end_ms=360),
    WordTimestamp(word_index=5, word="treinta", start_ms=360, end_ms=430),
    WordTimestamp(word_index=6, word="y", start_ms=430, end_ms=470),
    WordTimestamp(word_index=7, word="uno", start_ms=470, end_ms=530),
    WordTimestamp(word_index=8, word="coma", start_ms=530, end_ms=570),
    WordTimestamp(word_index=9, word="cuatro", start_ms=570, end_ms=630),
    WordTimestamp(word_index=10, word="grados", start_ms=630, end_ms=700),
    WordTimestamp(word_index=11, word="puntual", start_ms=700, end_ms=800),
]

MANIFEST = parse_manifest(
    {
        "say": ["A las quince treinta hace treinta y uno coma cuatro grados puntual"],
        "claims": {"reloj": "15:30"},
        "steps": [{"until_word": "puntual", "show": {"temp": "31.4 °C"}}],
    }
)

CLAIM_SCENE_HTML = """<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <style>body { margin: 0; background: #05070d; color: #eaf6ff; }</style>
</head>
<body>
  <p>Hora <span data-claim="reloj">15:30</span></p>
  <p>Temperatura <span data-claim="temp" id="temp">--</span></p>
  <div id="stage">Escena con contrato</div>
  <script>
    window.onFrameTime = function (timeMs) {
      var el = document.getElementById("temp");
      el.textContent = timeMs >= 700 ? "31.4 °C" : "--";
    };
  </script>
</body>
</html>
"""


@dataclass
class SimEnvironment:
    db: DatabaseManager
    workspace: WorkspaceManager
    scene_repo: SceneRepository
    validator: SceneValidator


@pytest.fixture
def environment(tmp_path: Path) -> SimEnvironment:
    db = DatabaseManager(tmp_path / "mcp_videos.sqlite")
    db.initialize()
    ProjectRepository(db).create(
        Project(
            id=PROJECT_ID,
            title="SF7.2 sim",
            width=1080,
            height=1920,
            fps=60,
            total_duration_ms=TOTAL_DURATION_MS,
            master_audio_path="audio/dialogue_master.wav",
            status="audio_ready",
        )
    )
    workspace = WorkspaceManager(
        workspaces_root=tmp_path / "workspaces",
        voices_root=tmp_path / "data" / "voices",
    )
    scene_repo = SceneRepository(db)
    validator = SceneValidator(scene_repo, workspace, width=1080, height=1920)
    return SimEnvironment(db=db, workspace=workspace, scene_repo=scene_repo, validator=validator)


def launch_chromium(playwright):  # type: ignore[no-untyped-def]
    try:
        return playwright.chromium.launch(headless=True, args=["--hide-scrollbars"])
    except Exception:
        fallback = find_chromium_executable()
        if fallback is None:
            raise
        return playwright.chromium.launch(
            headless=True, executable_path=fallback, args=["--hide-scrollbars"]
        )


def test_manifest_scene_validates_in_chromium_and_stamps_hash(
    environment: SimEnvironment,
) -> None:
    scene = environment.validator.validate_and_save(
        PROJECT_ID,
        0,
        CLAIM_SCENE_HTML,
        0,
        TOTAL_DURATION_MS,
        title="Con contrato",
        manifest=MANIFEST,
        words=WORDS,
    )
    assert scene.validation_status.value == "valid"
    assert scene.validation_errors == []
    path = environment.workspace.scene_html_path(PROJECT_ID, 0)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert scene.html_sha256 == digest
    assert environment.scene_repo.get_or_raise(PROJECT_ID, 0).html_sha256 == digest


def test_contradiction_rolls_back_previous_valid_scene(
    environment: SimEnvironment,
) -> None:
    environment.validator.validate_and_save(
        PROJECT_ID,
        0,
        CLAIM_SCENE_HTML,
        0,
        TOTAL_DURATION_MS,
        title="Con contrato",
        manifest=MANIFEST,
        words=WORDS,
    )
    path = environment.workspace.scene_html_path(PROJECT_ID, 0)
    before_bytes = path.read_bytes()
    before_row = environment.scene_repo.get_or_raise(PROJECT_ID, 0)

    broken = CLAIM_SCENE_HTML.replace("31.4 °C", "99.9 °C")
    with pytest.raises(ManifestValidationError):
        environment.validator.validate_and_save(
            PROJECT_ID,
            0,
            broken,
            0,
            TOTAL_DURATION_MS,
            title="Inventada",
            manifest=MANIFEST,
            words=WORDS,
        )

    assert path.read_bytes() == before_bytes
    assert environment.scene_repo.get_or_raise(PROJECT_ID, 0) == before_row


def test_render_mode_hides_caption_and_chips_but_preview_shows_them(
    tmp_path: Path,
) -> None:
    template_html = build_technical_explainer_scene_html(
        "Antena",
        [
            {"word": "La", "start_ms": 0, "end_ms": 300},
            {"word": "antena", "start_ms": 300, "end_ms": 700},
        ],
        0,
        TOTAL_DURATION_MS,
        subtitle="Subtitulo de apoyo",
    )
    scene_path = tmp_path / "scene_00.html"
    scene_path.write_text(template_html, encoding="utf-8")

    with sync_playwright() as playwright:
        browser = launch_chromium(playwright)
        try:
            context = browser.new_context(
                viewport={"width": 1080, "height": 1920}, device_scale_factor=1
            )
            # Preview: la tarjeta de cues se ve (interactiva).
            preview = context.new_page()
            preview.goto(scene_path.resolve().as_uri(), wait_until="load")
            preview.evaluate("window.__setFrameTime(400)")
            assert preview.locator(".caption-card").is_visible()
            assert preview.locator("[data-preview-only='timecode']").is_visible()

            # Render MP4: el engine aplica render-mode y los cues desaparecen;
            # solo queda la banda ASS quemada fuera del DOM.
            render = context.new_page()
            render.goto(scene_path.resolve().as_uri(), wait_until="load")
            DeterministicRenderEngine._apply_render_mode(render)
            render.evaluate("window.__setFrameTime(400)")
            assert render.evaluate("document.body.getAttribute('data-render-mode')") == "mp4"
            assert not render.locator(".caption-card").is_visible()
            assert not render.locator("[data-preview-only='timecode']").is_visible()
        finally:
            browser.close()


def test_engine_rejects_tampered_html_after_approved_save(
    environment: SimEnvironment,
) -> None:
    environment.validator.validate_and_save(
        PROJECT_ID,
        0,
        CLAIM_SCENE_HTML,
        0,
        TOTAL_DURATION_MS,
        title="Con contrato",
        manifest=MANIFEST,
        words=WORDS,
    )
    engine = DeterministicRenderEngine(
        environment.db,
        environment.workspace,
        AppSettings(_env_file=None),
        fallback_chromium_path=None,
    )
    project = ProjectRepository(environment.db).get_or_raise(PROJECT_ID)
    scene = environment.scene_repo.get_or_raise(PROJECT_ID, 0)
    assert engine.validate_scene_preconditions(project, [scene]) == (scene,)

    path = environment.workspace.scene_html_path(PROJECT_ID, 0)
    original = path.read_bytes()
    path.write_bytes(original + b"<!-- manipulado -->")
    with pytest.raises(RenderEngineError, match="html_sha256"):
        engine.validate_scene_preconditions(project, [scene])
    path.write_bytes(original)
    assert engine.validate_scene_preconditions(project, [scene]) == (scene,)
