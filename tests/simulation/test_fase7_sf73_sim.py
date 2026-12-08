"""User-simulation tests for Fase 7 SF7.3 in real Chromium/FFmpeg.

Render E2E pequeno (360x640, 30 FPS) en las dos vias de captura SF7.3
—PNG secuencial y JPEG con 2 workers paralelos— verificando ``nb_frames``
exacto con ffprobe, orden determinista y estadisticas de captura; mas la
validacion Chromium del contrato de la charla (Turno 0) y su pacing.
"""

from __future__ import annotations

import importlib.util
import shutil
import wave
from pathlib import Path
from types import ModuleType

import pytest

from mcp_videos.config import AppSettings
from mcp_videos.core.models import Project, Scene
from mcp_videos.core.workspace import WorkspaceManager
from mcp_videos.db.connection import DatabaseManager
from mcp_videos.db.repositories import ProjectRepository, SceneRepository
from mcp_videos.render.engine import DeterministicRenderEngine
from mcp_videos.render.qa import probe_video, qa_rendered_video, summarize_probe
from mcp_videos.scenes.pacing import validate_pacing
from mcp_videos.scenes.validator import SceneValidator

PROJECT_ID = "short-sf73-sim"
ROOT = Path(__file__).resolve().parents[2]
_CHARLA: ModuleType | None = None

SCENE_HTML = """<!DOCTYPE html>
<html lang="es">
<head><meta charset="utf-8"><style>
body { margin: 0; background: #05070d; color: #eaf6ff; font-family: sans-serif; }
#box { font-size: 48px; padding: 40px; }
</style></head>
<body><div id="box">t=0</div>
<script>
window.__setFrameTime = function (t) {
  document.getElementById("box").textContent = "t=" + Math.round(t);
};
</script>
</body>
</html>
"""


def load_charla_module() -> ModuleType:
    global _CHARLA
    if _CHARLA is None:
        path = ROOT / "scripts" / "generar_video_charla_forecasting.py"
        spec = importlib.util.spec_from_file_location("charla_forecasting_sf73_sim", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _CHARLA = module
    return _CHARLA


def write_silence_wav(path: Path, duration_ms: int = 1000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(24000)
        handle.writeframes(b"\x00\x00" * (24000 * duration_ms // 1000))
    return path


@pytest.fixture
def environment(
    tmp_path: Path,
) -> tuple[DatabaseManager, WorkspaceManager, DeterministicRenderEngine]:
    db = DatabaseManager(tmp_path / "mcp_videos.sqlite")
    db.initialize()
    workspace = WorkspaceManager(
        workspaces_root=tmp_path / "workspaces",
        voices_root=tmp_path / "data" / "voices",
    )
    project = Project(
        id=PROJECT_ID,
        title="SF7.3 sim",
        width=360,
        height=640,
        fps=30,
        total_duration_ms=1000,
        master_audio_path="audio/dialogue_master.wav",
        status="scenes_ready",
    )
    ProjectRepository(db).create(project)
    write_silence_wav(workspace.dialogue_master_path(PROJECT_ID))
    for index in (0, 1):
        workspace.write_scene_html(PROJECT_ID, index, SCENE_HTML)
        SceneRepository(db).upsert(
            Scene(
                project_id=PROJECT_ID,
                scene_index=index,
                title=f"Escena {index}",
                start_ms=index * 500,
                end_ms=(index + 1) * 500,
                html_path=f"scenes/scene_{index:02d}.html",
                validation_status="valid",
            )
        )
    engine = DeterministicRenderEngine(
        db, workspace, AppSettings(_env_file=None), fallback_chromium_path=None
    )
    return db, workspace, engine


def project_and_scenes(db: DatabaseManager) -> tuple[Project, list[Scene]]:
    project = ProjectRepository(db).get_or_raise(PROJECT_ID)
    scenes = SceneRepository(db).list_by_project(PROJECT_ID)
    return project, scenes


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg no disponible")
def test_jpeg_parallel_render_keeps_exact_frame_count(
    environment: tuple[DatabaseManager, WorkspaceManager, DeterministicRenderEngine],
) -> None:
    db, _workspace, engine = environment
    project, scenes = project_and_scenes(db)

    result = engine.render_project(
        project,
        scenes,
        burn_subtitles=False,
        image_format="jpeg",
        jpeg_quality=92,
        parallel_workers=2,
    )
    assert result.image_format == "jpeg"
    assert result.parallel_workers == 2
    assert result.total_frames == 30
    assert result.output_path.is_file()
    assert engine.last_capture_stats is not None
    assert engine.last_capture_stats["frames"] == 30.0

    if shutil.which("ffprobe") is not None:
        summary = summarize_probe(probe_video(result.output_path))
        assert summary["nb_frames"] == 30
        report = qa_rendered_video(result.output_path, scenes, expected_frames=30)
        assert report.valid, report.errors


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg no disponible")
def test_sequential_png_render_matches_parallel_frame_count(
    environment: tuple[DatabaseManager, WorkspaceManager, DeterministicRenderEngine],
) -> None:
    db, _workspace, engine = environment
    project, scenes = project_and_scenes(db)

    parallel = engine.render_project(
        project,
        scenes,
        burn_subtitles=False,
        image_format="jpeg",
        jpeg_quality=92,
        parallel_workers=2,
    )
    sequential = engine.render_project(
        project,
        scenes,
        burn_subtitles=False,
        image_format="png",
        parallel_workers=1,
    )
    assert sequential.image_format == "png"
    assert sequential.total_frames == parallel.total_frames == 30
    if shutil.which("ffprobe") is not None:
        assert summarize_probe(probe_video(sequential.output_path))["nb_frames"] == 30


def test_charla_turn_zero_scene_validates_in_chromium(tmp_path: Path) -> None:
    charla = load_charla_module()
    manifests = charla.build_scene_manifests()
    cues = charla._cues_for_scene([], 0, 8000, charla.DIALOGUE[0]["text_content"])
    document = charla.build_scene_html(
        scene_index=0,
        meta=charla.SCENE_META[0],
        duration_ms=8000,
        cues=cues,
    )
    validator = SceneValidator(width=1080, height=1920)
    result = validator.validate_html(
        document,
        duration_ms=8000,
        manifest=manifests[0],
    )
    assert result.valid, result.errors


def test_charla_pacing_with_long_beat_scene() -> None:
    charla = load_charla_module()
    manifests = charla.build_scene_manifests()
    scenes = [
        {"scene_index": 0, "start_ms": 0, "end_ms": 7000},
        {"scene_index": 1, "start_ms": 7000, "end_ms": 15000},
        {"scene_index": 2, "start_ms": 15000, "end_ms": 23000},
        {"scene_index": 3, "start_ms": 23000, "end_ms": 34770},
    ]
    report = validate_pacing(scenes, manifests)
    assert report.valid, report.as_dict()
