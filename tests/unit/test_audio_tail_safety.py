"""Unit tests for audio-tail safety: trimming, synth drift, render frames, QA.

Regresiones del bug "el MP4 corta el final de la narracion": el recorte de
silencio no debe comerse palabras finales debiles, la sintesis debe fallar
si el master no cuadra con las lineas, el render debe derivar frames del
master real en disco y QA debe detectar desajustes audio/video.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from mcp_videos.audio.dialogue_synth import DialogueSynthesisError, DialogueSynthesizer
from mcp_videos.audio.ffmpeg_utils import get_wav_duration_ms, trim_silence
from mcp_videos.config import AppSettings
from mcp_videos.core.models import Project, Scene, VoiceProfile
from mcp_videos.core.workspace import WorkspaceManager
from mcp_videos.db.connection import DatabaseManager
from mcp_videos.db.repositories import (
    DialogueRepository,
    ProjectRepository,
    SceneRepository,
    VoiceRepository,
)
from mcp_videos.render.engine import (
    DeterministicRenderEngine,
    RenderEngineError,
    scene_frame_ranges,
)
from mcp_videos.render.qa import qa_rendered_video

SAMPLE_RATE = 24000
PROJECT_ID = "short-tail-safety"


def write_wav(path: Path, samples: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(samples.astype("<i2").tobytes())
    return path


def tone_ms(ms: int, amplitude: float) -> np.ndarray:
    count = round(SAMPLE_RATE * ms / 1000)
    axis = np.arange(count) / SAMPLE_RATE
    return np.round(amplitude * 32767 * np.sin(2 * np.pi * 220.0 * axis))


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


class TestTrimSilenceTailSafety:
    def test_quiet_final_word_survives_trim(self, tmp_path: Path) -> None:
        # Silencio digital + tono fuerte + palabra final debil (-54 dBFS)
        # + silencio digital: con umbral absoluto -50 dB la debil se perdia.
        samples = np.concatenate(
            [
                np.zeros(SAMPLE_RATE // 2),
                tone_ms(1000, 0.5),
                tone_ms(400, 0.002),
                np.zeros(SAMPLE_RATE // 2),
            ]
        )
        source = write_wav(tmp_path / "quiet.wav", samples)
        target = tmp_path / "trimmed.wav"
        trim_silence(source, target)
        duration = get_wav_duration_ms(target)
        assert duration >= 1350  # conserva los ~400 ms debiles finales

    def test_digital_silence_edges_still_trimmed(self, tmp_path: Path) -> None:
        samples = np.concatenate(
            [np.zeros(SAMPLE_RATE // 2), tone_ms(1000, 0.3), np.zeros(SAMPLE_RATE // 2)]
        )
        source = write_wav(tmp_path / "edges.wav", samples)
        target = tmp_path / "edges_trimmed.wav"
        trim_silence(source, target)
        assert 900 <= get_wav_duration_ms(target) <= 1150


class FixedToneProvider:
    def synthesize_to_wav(self, text: str, voice: object, output_path: Path | str) -> Path:
        return write_wav(Path(output_path), tone_ms(600, 0.08))


class TestSynthMasterConsistency:
    def test_truncated_master_aborts_without_publishing(
        self,
        db: DatabaseManager,
        workspace: WorkspaceManager,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ProjectRepository(db).create(Project(id=PROJECT_ID, title="Tail safety"))
        VoiceRepository(db).upsert(
            VoiceProfile(
                id="voz-tail",
                name="Tail",
                engine="kokoro",
                mode="preset",
                language="es",
                config={"voice_code": "ef_dora"},
            )
        )
        synth = DialogueSynthesizer(
            db,
            workspace,
            AppSettings(_env_file=None),
            provider_factory=lambda voice, app: FixedToneProvider(),
        )
        synth.synthesize_project(
            PROJECT_ID,
            [{"voice_id": "voz-tail", "text": "Uno dos tres."}],
        )
        before_lines = DialogueRepository(db).list_by_project(PROJECT_ID)
        before_master = workspace.dialogue_master_path(PROJECT_ID).read_bytes()

        def truncated_concat(segments, output_path, pauses=None, **kwargs):  # type: ignore[no-untyped-def]
            # Simula un concat que pierde la cola: master a la mitad.
            return write_wav(Path(output_path), tone_ms(150, 0.08))

        monkeypatch.setattr(
            "mcp_videos.audio.dialogue_synth.concat_audio_segments_with_pauses",
            truncated_concat,
        )
        with pytest.raises(DialogueSynthesisError, match="no cuadra"):
            synth.synthesize_project(
                PROJECT_ID,
                [{"voice_id": "voz-tail", "text": "Uno dos tres cuatro cinco seis."}],
            )
        assert DialogueRepository(db).list_by_project(PROJECT_ID) == before_lines
        assert workspace.dialogue_master_path(PROJECT_ID).read_bytes() == before_master


def make_project(total_ms: int = 1000) -> Project:
    return Project(
        id=PROJECT_ID,
        title="Tail safety",
        width=360,
        height=640,
        fps=60,
        total_duration_ms=total_ms,
        master_audio_path="audio/dialogue_master.wav",
        status="scenes_ready",
    )


def make_scene(end_ms: int = 1000) -> Scene:
    return Scene(
        project_id=PROJECT_ID,
        scene_index=0,
        title="Escena",
        start_ms=0,
        end_ms=end_ms,
        html_path="scenes/scene_00.html",
        validation_status="valid",
    )


class TestRenderFramesCoverRealMaster:
    def test_measure_wav_duration(self, tmp_path: Path) -> None:
        path = write_wav(tmp_path / "master.wav", tone_ms(2000, 0.1))
        assert DeterministicRenderEngine._measure_audio_duration_ms(path) == 2000

    def test_scene_ranges_extend_over_last_scene(self) -> None:
        ranges = scene_frame_ranges(make_project(1000), [make_scene(1000)], 120)
        assert len(ranges) == 1
        scene, first, end = ranges[0]
        assert (scene.scene_index, first, end) == (0, 0, 120)

    def test_render_extends_frames_to_master_duration(
        self,
        db: DatabaseManager,
        workspace: WorkspaceManager,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        project = ProjectRepository(db).create(make_project(1000))
        write_wav(workspace.dialogue_master_path(PROJECT_ID), tone_ms(2000, 0.08))
        workspace.write_scene_html(PROJECT_ID, 0, "<html></html>")
        SceneRepository(db).upsert(make_scene(1000))
        engine = DeterministicRenderEngine(
            db,
            workspace,
            AppSettings(_env_file=None),
            fallback_chromium_path=None,
        )
        captured: dict[str, int] = {}

        def fake_capture(project_arg, scenes_arg, stdin_arg, total_frames, progress, **kwargs):  # type: ignore[no-untyped-def]
            captured["total_frames"] = total_frames
            raise RenderEngineError("fallo simulado tras medir frames")

        monkeypatch.setattr(engine, "_capture_frames", fake_capture)
        with pytest.raises(RenderEngineError, match="fallo simulado"):
            engine.render_project(project, burn_subtitles=False)
        # 2000 ms a 60 fps = 120 frames, no los 60 de la DB (1000 ms).
        assert captured["total_frames"] == 120


class TestQaAvDurationDrift:
    def _probe(self, video_s: float, audio_s: float) -> dict:
        return {
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "width": 1080,
                    "height": 1920,
                    "avg_frame_rate": "30/1",
                    "nb_frames": "60",
                    "duration": str(video_s),
                },
                {
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "duration": str(audio_s),
                },
            ],
            "format": {"duration": str(video_s)},
        }

    def test_audio_shorter_than_video_is_flagged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "fake.mp4"
        target.write_bytes(b"fake")
        monkeypatch.setattr(
            "mcp_videos.render.qa.probe_video",
            lambda path, **kwargs: self._probe(10.0, 5.0),
        )
        report = qa_rendered_video(target)
        assert not report.valid
        assert any("cortada" in error for error in report.errors)

    def test_matched_durations_pass(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        target = tmp_path / "fake.mp4"
        target.write_bytes(b"fake")
        monkeypatch.setattr(
            "mcp_videos.render.qa.probe_video",
            lambda path, **kwargs: self._probe(10.0, 10.2),
        )
        report = qa_rendered_video(target)
        assert report.valid
        assert report.summary["audio_duration_s"] == 10.2


class TestWhisperWarmup:
    def test_warmup_downloads_with_controlled_settings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import mcp_videos.audio.aligner as aligner_module

        calls: dict[str, object] = {}

        class FakeModel:
            def __init__(self, model: str, **kwargs: object) -> None:
                calls["model"] = model
                calls.update(kwargs)

        import faster_whisper

        monkeypatch.setattr(faster_whisper, "WhisperModel", FakeModel)
        result = aligner_module.warmup_whisper_model(settings=AppSettings(_env_file=None))
        assert result["model"] == "small"
        assert result["compute_type"] == "int8"
        assert calls["local_files_only"] is False

    def test_cli_warmup_whisper_command(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from typer.testing import CliRunner

        import mcp_videos.audio.aligner as aligner_module
        from mcp_videos.cli import app

        monkeypatch.setattr(
            aligner_module,
            "warmup_whisper_model",
            lambda **kwargs: {
                "model": "small",
                "compute_type": "int8",
                "device": "cpu",
                "loaded": True,
            },
        )
        runner = CliRunner()
        result = runner.invoke(app, ["warmup-whisper", "--json"])
        assert result.exit_code == 0, result.output
        assert '"model": "small"' in result.output
