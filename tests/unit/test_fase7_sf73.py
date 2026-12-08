"""Unit tests for Fase 7 SF7.3: capture optimization and semantic pacing."""

from __future__ import annotations

import importlib.util
import io
import wave
from pathlib import Path
from types import ModuleType

import pytest

from mcp_videos.config import AppSettings
from mcp_videos.core.models import Project, Scene
from mcp_videos.core.workspace import WorkspaceManager
from mcp_videos.db.connection import DatabaseManager
from mcp_videos.db.repositories import ProjectRepository, SceneRepository
from mcp_videos.render.engine import (
    RENDER_MODE_CSS,
    DeterministicRenderEngine,
    ProgressThrottler,
    RenderOptions,
    partition_scene_indexes,
    scene_frame_ranges,
)
from mcp_videos.render.qa import qa_rendered_video, summarize_probe
from mcp_videos.scenes.manifest import parse_manifest, validate_manifest
from mcp_videos.scenes.pacing import (
    check_scene_durations,
    detect_frozen_segments,
    split_into_beats,
    validate_pacing,
)

PROJECT_ID = "short-sf73-unit"
ROOT = Path(__file__).resolve().parents[2]
_CHARLA: ModuleType | None = None


def load_charla_module() -> ModuleType:
    global _CHARLA
    if _CHARLA is None:
        path = ROOT / "scripts" / "generar_video_charla_forecasting.py"
        spec = importlib.util.spec_from_file_location("charla_forecasting_sf73", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _CHARLA = module
    return _CHARLA


def make_project(**overrides: object) -> Project:
    data: dict[str, object] = {
        "id": PROJECT_ID,
        "title": "SF7.3 unit",
        "width": 360,
        "height": 640,
        "fps": 30,
        "total_duration_ms": 2000,
        "master_audio_path": "audio/dialogue_master.wav",
        "status": "scenes_ready",
    }
    data.update(overrides)
    return Project.model_validate(data)


def make_scene(index: int, start_ms: int, end_ms: int) -> Scene:
    return Scene(
        project_id=PROJECT_ID,
        scene_index=index,
        title=f"Escena {index}",
        start_ms=start_ms,
        end_ms=end_ms,
        html_path=f"scenes/scene_{index:02d}.html",
        validation_status="valid",
    )


def write_silence_wav(path: Path, duration_ms: int = 2000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(24000)
        handle.writeframes(b"\x00\x00" * (24000 * duration_ms // 1000))
    return path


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


def make_engine(
    db: DatabaseManager,
    workspace: WorkspaceManager,
    settings: AppSettings | None = None,
    **kwargs: object,
) -> DeterministicRenderEngine:
    return DeterministicRenderEngine(
        db,
        workspace,
        settings or AppSettings(_env_file=None),
        fallback_chromium_path=None,
        **kwargs,  # type: ignore[arg-type]
    )


class TestRenderOptionsResolution:
    def test_default_keeps_png_compatibility(
        self, db: DatabaseManager, workspace: WorkspaceManager
    ) -> None:
        engine = make_engine(db, workspace)
        assert engine.image_format == "png"
        assert engine.screenshot_format == "png"
        assert engine.jpeg_quality == 92
        assert engine.parallel_workers == 1

    def test_jpeg_via_image_format_alias(self, db: DatabaseManager, workspace: WorkspaceManager):
        engine = make_engine(db, workspace, image_format="jpeg")
        assert engine.image_format == "jpeg"
        assert engine.screenshot_format == "jpeg"
        assert engine.jpeg_quality == 92

    def test_legacy_screenshot_format_still_works(
        self, db: DatabaseManager, workspace: WorkspaceManager
    ) -> None:
        engine = make_engine(db, workspace, screenshot_format="jpeg", jpeg_quality=80)
        assert engine.image_format == "jpeg"
        assert engine.jpeg_quality == 80

    def test_conflicting_formats_are_rejected(
        self, db: DatabaseManager, workspace: WorkspaceManager
    ) -> None:
        with pytest.raises(ValueError, match="no pueden diferir"):
            make_engine(db, workspace, screenshot_format="png", image_format="jpeg")

    def test_settings_drive_defaults(self, db: DatabaseManager, workspace: WorkspaceManager):
        settings = AppSettings(
            _env_file=None,
            render_image_format="jpeg",
            render_jpeg_quality=85,
            render_parallel_workers=2,
        )
        engine = make_engine(db, workspace, settings)
        assert engine.image_format == "jpeg"
        assert engine.jpeg_quality == 85
        assert engine.parallel_workers == 2

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"image_format": "webp"},
            {"jpeg_quality": 0},
            {"jpeg_quality": 101},
            {"parallel_workers": 0},
            {"parallel_workers": 5},
        ],
    )
    def test_invalid_options_are_rejected(
        self, db: DatabaseManager, workspace: WorkspaceManager, kwargs: dict[str, object]
    ) -> None:
        with pytest.raises(ValueError):
            make_engine(db, workspace, **kwargs)

    def test_render_options_dataclass_validates(self) -> None:
        options = RenderOptions(image_format="jpeg", parallel_workers=2)
        assert options.screenshot_format == "jpeg"
        with pytest.raises(ValueError):
            RenderOptions(parallel_workers=99)


class TestFfmpegJpegPipe:
    def test_jpeg_uses_mjpeg_vcodec_before_stdin(
        self, db: DatabaseManager, workspace: WorkspaceManager, tmp_path: Path
    ) -> None:
        engine = make_engine(db, workspace, image_format="jpeg")
        command = engine.build_ffmpeg_command(
            make_project(),
            tmp_path / "master.wav",
            tmp_path / "final.mp4",
            burn_subtitles=False,
            total_frames=60,
        )
        assert command[command.index("-vcodec") + 1] == "mjpeg"
        assert command.index("-vcodec") < command.index("-i", command.index("image2pipe"))
        assert command[command.index("-f") + 1] == "image2pipe"

    def test_png_has_no_mjpeg(
        self, db: DatabaseManager, workspace: WorkspaceManager, tmp_path: Path
    ) -> None:
        engine = make_engine(db, workspace)
        command = engine.build_ffmpeg_command(
            make_project(),
            tmp_path / "master.wav",
            tmp_path / "final.mp4",
            burn_subtitles=False,
            total_frames=60,
            image_format="png",
        )
        assert "mjpeg" not in command

    def test_per_call_jpeg_override(
        self, db: DatabaseManager, workspace: WorkspaceManager, tmp_path: Path
    ) -> None:
        engine = make_engine(db, workspace)
        command = engine.build_ffmpeg_command(
            make_project(),
            tmp_path / "master.wav",
            tmp_path / "final.mp4",
            burn_subtitles=False,
            total_frames=60,
            image_format="jpeg",
        )
        assert "mjpeg" in command


class FakePage:
    def __init__(self) -> None:
        self.evaluations: list[str] = []
        self.screenshot_kwargs: dict[str, object] | None = None

    def evaluate(self, script: str, arg: object = None) -> None:
        self.evaluations.append(script)

    def screenshot(self, **kwargs: object) -> bytes:
        self.screenshot_kwargs = kwargs
        return b"\xff\xd8fake-jpeg" if kwargs.get("type") == "jpeg" else b"\x89PNGfake"


class TestScreenshotAndFonts:
    def test_jpeg_screenshot_passes_quality(self) -> None:
        page = FakePage()
        image = DeterministicRenderEngine._screenshot(page, image_format="jpeg", jpeg_quality=92)
        assert image.startswith(b"\xff\xd8")
        assert page.screenshot_kwargs == {"type": "jpeg", "quality": 92}

    def test_png_screenshot_has_no_quality(self) -> None:
        page = FakePage()
        DeterministicRenderEngine._screenshot(page, image_format="png", jpeg_quality=92)
        assert page.screenshot_kwargs == {"type": "png"}

    def test_fonts_ready_is_awaited(self) -> None:
        page = FakePage()
        DeterministicRenderEngine._wait_for_fonts(page)
        assert page.evaluations == ["() => document.fonts.ready"]

    def test_render_mode_css_hides_script_cue_chips(self) -> None:
        assert ".cue" in RENDER_MODE_CSS
        assert ".cues" in RENDER_MODE_CSS
        assert ".word-cue" in RENDER_MODE_CSS


class TestPartitioning:
    def test_contiguous_balanced_groups_cover_every_scene_once(self) -> None:
        groups = partition_scene_indexes([10, 10, 10, 10], 2)
        flat = [pos for group in groups for pos in group]
        assert flat == [0, 1, 2, 3]
        assert len(groups) == 2
        for group in groups:
            assert group == list(range(group[0], group[-1] + 1))

    def test_single_worker_and_cap(self) -> None:
        assert partition_scene_indexes([5, 7], 1) == [[0, 1]]
        assert partition_scene_indexes([5], 4) == [[0]]
        groups = partition_scene_indexes([30, 30, 30], 2)
        assert [pos for group in groups for pos in group] == [0, 1, 2]

    def test_invalid_workers(self) -> None:
        with pytest.raises(ValueError):
            partition_scene_indexes([1, 2], 0)

    def test_scene_frame_ranges_are_exact(self) -> None:
        project = make_project()
        scenes = [make_scene(0, 0, 1000), make_scene(1, 1000, 2000)]
        ranges = scene_frame_ranges(project, scenes, 60)
        assert [(s.scene_index, a, b) for s, a, b in ranges] == [(0, 0, 30), (1, 30, 60)]


class TestProgressThrottler:
    def test_one_per_second_and_final_always(self) -> None:
        emitted: list[int] = []
        now = [100.0]
        throttler = ProgressThrottler(
            emitted.append, total_frames=100, interval_s=1.0, clock=lambda: now[0]
        )
        assert throttler(1) is True
        now[0] = 100.5
        assert throttler(40) is False
        now[0] = 101.0
        assert throttler(41) is True
        now[0] = 101.2
        assert throttler(100) is True  # 100% siempre
        assert throttler.flush(100) is False  # sin duplicar el mismo valor
        assert emitted == [1, 41, 100]
        assert throttler.flush_count == 3

    def test_invalid_arguments(self) -> None:
        with pytest.raises(ValueError):
            ProgressThrottler(lambda n: None, total_frames=0)
        with pytest.raises(ValueError):
            ProgressThrottler(lambda n: None, total_frames=10, interval_s=-1.0)

    def test_render_project_throttles_sqlite_writes(
        self, db: DatabaseManager, workspace: WorkspaceManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        engine = make_engine(db, workspace)
        project = ProjectRepository(db).create(make_project())
        write_silence_wav(workspace.dialogue_master_path(project.id))
        scenes = [make_scene(0, 0, 1000), make_scene(1, 1000, 2000)]
        for scene in scenes:
            workspace.write_scene_html(project.id, scene.scene_index, "<html></html>")
            SceneRepository(db).upsert(scene)

        calls: list[int] = []
        original = engine.jobs.update_progress

        def counting(job_id: str, frames: int, **kwargs: object) -> object:
            calls.append(frames)
            return original(job_id, frames, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(engine.jobs, "update_progress", counting)

        class FakeProcess:
            def __init__(self, output: str) -> None:
                self.stdin = io.BytesIO()
                self.stderr = io.BytesIO(b"")
                self._output = output

            def wait(self, timeout: float | None = None) -> int:
                Path(self._output).write_bytes(b"fake-mp4")
                return 0

            def poll(self) -> int:
                return 0

        monkeypatch.setattr(engine, "_start_ffmpeg", lambda command: FakeProcess(command[-1]))

        def fake_capture(
            project_arg: object,
            scenes_arg: object,
            stdin: object,
            total: int,
            progress: object,
            **kwargs: object,
        ) -> None:
            for index in range(1, total + 1):
                progress(index)  # type: ignore[operator]

        monkeypatch.setattr(engine, "_capture_frames", fake_capture)
        result = engine.render_project(project, scenes, burn_subtitles=False)
        assert result.rendered_frames == 60
        # 0 (RUNNING) + primer frame + 100%: el resto se estrangula a 1/s.
        assert calls == [0, 1, 60]


class TestPacing:
    def test_long_scene_without_beats_is_error(self) -> None:
        scenes = [{"scene_index": 0, "start_ms": 0, "end_ms": 12000}]
        issues = check_scene_durations(scenes)
        assert len(issues) == 1
        assert issues[0].kind == "duration"
        assert issues[0].severity == "error"

    def test_long_scene_with_two_steps_passes(self) -> None:
        scenes = [{"scene_index": 0, "start_ms": 0, "end_ms": 12000}]
        manifest = parse_manifest(
            {
                "say": ["uno dos tres cuatro"],
                "steps": [
                    {"until_word": "dos", "show": {}},
                    {"until_word": "cuatro", "show": {}},
                ],
            }
        )
        assert check_scene_durations(scenes, [manifest]) == []
        assert validate_pacing(scenes, [manifest]).valid is True

    def test_severity_is_configurable(self) -> None:
        scenes = [make_scene(0, 0, 12000)]
        report = validate_pacing(scenes, duration_severity="warning")
        assert report.valid is True
        assert len(report.warnings) == 1
        assert report.errors == []

    def test_split_into_beats(self) -> None:
        beats = split_into_beats(11770)
        assert sum(beats) == 11770
        assert all(beat <= 9000 for beat in beats)
        assert split_into_beats(5000) == [5000]
        with pytest.raises(ValueError):
            split_into_beats(0)

    def test_freeze_with_voice_is_detected(self) -> None:
        frames = [b"a"] * 30 + [b"b"] * 30  # 1 s identicos a 30 fps
        segments = detect_frozen_segments(
            frames, fps=30, voice_active=[True] * 60, min_freeze_ms=1000
        )
        assert [(s.start_frame, s.end_frame) for s in segments] == [(0, 30), (30, 60)]

    def test_freeze_without_voice_is_not_reported(self) -> None:
        frames = [b"a"] * 60
        assert detect_frozen_segments(frames, fps=30, voice_active=[False] * 60) == []
        segments = detect_frozen_segments(
            frames, fps=30, voice_intervals_ms=[(500, 1500)], min_freeze_ms=1000
        )
        assert len(segments) == 1

    def test_short_freeze_below_threshold_passes(self) -> None:
        frames = [b"a"] * 15 + [b"b", b"c"] * 10
        assert detect_frozen_segments(frames, fps=30, voice_active=[True] * 35) == []

    def test_validate_pacing_reports_freeze_issue(self) -> None:
        scenes = [{"scene_index": 2, "start_ms": 0, "end_ms": 2000}]
        report = validate_pacing(
            scenes,
            frame_signatures_by_scene={2: [b"x"] * 60},
            fps=30,
            voice_active_by_scene={2: [True] * 60},
        )
        assert report.valid is False
        assert any(issue.kind == "freeze" for issue in report.issues)


class TestCharlaContract:
    def test_turn_zero_audio_and_screen_match(self) -> None:
        charla = load_charla_module()
        first = charla.DIALOGUE[0]["text_content"]
        assert "quince treinta" in first
        assert "treinta y uno coma cuatro" in first
        assert "a las tres con" not in first
        manifest = charla.build_scene_manifests()[0]
        assert manifest.declared_values()["reloj"] == "15:30"
        assert manifest.declared_values()["temp"] == "31.4 °C"
        assert validate_manifest(manifest) == []

    def test_all_manifests_validate_against_their_html(self) -> None:
        charla = load_charla_module()
        manifests = charla.build_scene_manifests()
        bounds = [(0, 8000), (8000, 16000), (16000, 24000), (24000, 36000)]
        for index, manifest in enumerate(manifests):
            assert validate_manifest(manifest) == []
            cues = charla._cues_for_scene(
                [], bounds[index][0], bounds[index][1], charla.DIALOGUE[index]["text_content"]
            )
            document = charla.build_scene_html(
                scene_index=index,
                meta=charla.SCENE_META[index],
                duration_ms=bounds[index][1] - bounds[index][0],
                cues=cues,
            )
            assert validate_manifest(manifest, html=document) == []

    def test_long_scene_splits_into_dynamic_beats(self) -> None:
        charla = load_charla_module()
        manifests = charla.build_scene_manifests()
        assert len(manifests[3].steps) >= 2
        scenes = [
            {"scene_index": 3, "start_ms": 0, "end_ms": 11770},
        ]
        assert validate_pacing(scenes, [manifests[3]]).valid is True
        assert "beat1" in charla.SCENE_3_SCRIPT
        assert "beat2" in charla.SCENE_3_SCRIPT
        beats = split_into_beats(11770)
        assert len(beats) == 2 and all(beat <= 9000 for beat in beats)

    def test_script_render_constants_and_no_preview_chips(self) -> None:
        charla = load_charla_module()
        assert charla.RENDER_IMAGE_FORMAT == "jpeg"
        assert charla.RENDER_JPEG_QUALITY == 92
        assert charla.RENDER_PARALLEL_WORKERS == 2
        assert 'data-preview-only="caption"' in charla.HTML_TEMPLATE


class TestRenderQA:
    def test_summarize_probe_parses_streams(self) -> None:
        probe = {
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "width": 360,
                    "height": 640,
                    "avg_frame_rate": "30/1",
                    "nb_frames": "60",
                },
                {"codec_type": "audio", "codec_name": "aac"},
            ],
            "format": {"duration": "2.0"},
        }
        summary = summarize_probe(probe)
        assert summary["nb_frames"] == 60
        assert summary["has_video"] is True and summary["has_audio"] is True

    def test_qa_rejects_unreadable_file(self, tmp_path: Path) -> None:
        target = tmp_path / "not-a-video.mp4"
        target.write_bytes(b"esto no es un mp4")
        report = qa_rendered_video(target)
        assert report.valid is False
        assert report.errors
