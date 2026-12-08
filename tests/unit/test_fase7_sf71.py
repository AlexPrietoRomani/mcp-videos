"""Unit tests for Fase 7 SF7.1: provenance, atomic synth, trimming, stderr thread."""

from __future__ import annotations

import base64
import io
import shutil
import sqlite3
import subprocess
import sys
import wave
from pathlib import Path

import httpx
import numpy as np
import pytest

from mcp_videos.audio.aligner import (
    AlignmentError,
    TranscribedWord,
    WordAligner,
    real_word_ratio,
)
from mcp_videos.audio.dialogue_synth import DialogueSynthesizer
from mcp_videos.audio.ffmpeg_utils import get_wav_duration_ms, trim_silence
from mcp_videos.audio.providers import (
    CloudAPITTSProvider,
    PresetLocalProvider,
    WordTiming,
    parse_elevenlabs_alignment,
)
from mcp_videos.audio.voice_registry import VoiceRegistryError, VoiceRegistryService
from mcp_videos.config import AppSettings
from mcp_videos.core.models import (
    DialogueLine,
    Project,
    Scene,
    VoiceProfile,
    WordTimestamp,
)
from mcp_videos.core.workspace import WorkspaceManager
from mcp_videos.db.connection import DatabaseManager
from mcp_videos.db.repositories import (
    DialogueRepository,
    ProjectRepository,
    SceneRepository,
    VoiceRepository,
)
from mcp_videos.render.engine import DeterministicRenderEngine

SAMPLE_RATE = 24000
PROJECT_ID = "short-sf71-unit"


def write_tone(
    path: Path,
    duration_ms: int,
    *,
    frequency_hz: float = 180.0,
    amplitude: float = 0.3,
    leading_silence_ms: int = 0,
    trailing_silence_ms: int = 0,
) -> Path:
    total_ms = leading_silence_ms + duration_ms + trailing_silence_ms
    frames = round(SAMPLE_RATE * total_ms / 1000)
    signal = np.zeros(frames, dtype=np.float64)
    start = round(SAMPLE_RATE * leading_silence_ms / 1000)
    tone_frames = round(SAMPLE_RATE * duration_ms / 1000)
    time_axis = np.arange(tone_frames, dtype=np.float64) / SAMPLE_RATE
    tone = np.zeros(tone_frames, dtype=np.float64)
    for harmonic in range(1, 6):
        tone += (amplitude / harmonic) * np.sin(2.0 * np.pi * frequency_hz * harmonic * time_axis)
    signal[start : start + tone_frames] = tone
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = np.round(np.clip(signal, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(payload)
    return path


def wav_bytes(duration_ms: int = 1000, frequency_hz: float = 220.0) -> bytes:
    buffer = io.BytesIO()
    frames = round(SAMPLE_RATE * duration_ms / 1000)
    time_axis = np.arange(frames, dtype=np.float64) / SAMPLE_RATE
    signal = 0.3 * np.sin(2.0 * np.pi * frequency_hz * time_axis)
    payload = np.round(np.clip(signal, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(payload)
    return buffer.getvalue()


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
def settings() -> AppSettings:
    return AppSettings(_env_file=None)


def seed_project_and_voice(db: DatabaseManager) -> None:
    ProjectRepository(db).create(Project(id=PROJECT_ID, title="SF7.1 unit"))
    VoiceRepository(db).upsert(
        VoiceProfile(
            id="preset-narrador-es",
            name="Narrador",
            engine="kokoro",
            mode="preset",
            language="es",
            config={"voice_code": "ef_dora", "speed": 1.0},
        )
    )


class TestMigration0003:
    def test_columns_defaults_and_check(self, db: DatabaseManager) -> None:
        seed_project_and_voice(db)
        line = DialogueRepository(db).insert_line(
            DialogueLine(
                project_id=PROJECT_ID,
                line_index=0,
                voice_id="preset-narrador-es",
                speaker_label="Narrador",
                text_content="Hola mundo",
                start_ms=0,
                end_ms=1000,
                audio_path="audio/line_00.wav",
                engine_actual="edge_tts",
                fallback_reason=None,
            )
        )
        assert line.engine_actual == "edge_tts"
        assert line.fallback_reason is None
        words = DialogueRepository(db).insert_word_timestamps(
            line.id or 0,
            [
                WordTimestamp(
                    word_index=0,
                    word="Hola",
                    start_ms=0,
                    end_ms=400,
                    confidence=0.9,
                    source="whisper",
                ),
                WordTimestamp(
                    word_index=1,
                    word="mundo",
                    start_ms=400,
                    end_ms=900,
                    confidence=0.5,
                    source="interpolated",
                ),
            ],
        )
        assert [w.source.value for w in words] == ["whisper", "interpolated"]

        with db.connection() as conn:
            # inserts without explicit source use the DB default
            conn.execute(
                "INSERT INTO word_timestamps (line_id, word_index, word, start_ms, end_ms) "
                "VALUES (?, 2, 'extra', 900, 1000)",
                (line.id,),
            )
            default_source = conn.execute(
                "SELECT source FROM word_timestamps WHERE word_index = 2"
            ).fetchone()[0]
            assert default_source == "interpolated"
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(
                    "INSERT INTO word_timestamps "
                    "(line_id, word_index, word, start_ms, end_ms, source) "
                    "VALUES (?, 3, 'bad', 900, 1000, 'magia')",
                    (line.id,),
                )

        scene = SceneRepository(db).upsert(
            Scene(
                project_id=PROJECT_ID,
                scene_index=0,
                title="Escena",
                start_ms=0,
                end_ms=1000,
                html_path="scenes/scene_00.html",
                html_sha256="abc123",
            )
        )
        assert scene.html_sha256 == "abc123"
        assert SceneRepository(db).get_or_raise(PROJECT_ID, 0).html_sha256 == "abc123"

    def test_incremental_migration_0003_preserves_rows_and_is_idempotent(
        self, tmp_path: Path
    ) -> None:
        source_dir = (
            Path(__file__).resolve().parents[2] / "src" / "mcp_videos" / "db" / "migrations"
        )
        migrations_dir = tmp_path / "migrations"
        migrations_dir.mkdir()
        for name in ("0001_initial_schema.sql", "0002_add_edge_tts_engine.sql"):
            shutil.copy(source_dir / name, migrations_dir)
        manager = DatabaseManager(tmp_path / "legacy.sqlite", migrations_dir=migrations_dir)
        manager.initialize()
        with manager.transaction() as conn:
            conn.execute(
                "INSERT INTO voices (id, name, engine, mode, language) "
                "VALUES ('voz-1', 'Voz', 'kokoro', 'preset', 'es')"
            )
            conn.execute(
                "INSERT INTO projects (id, title, created_at, updated_at) "
                "VALUES ('proj-1', 'P', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
            )
            conn.execute(
                "INSERT INTO dialogue_lines (project_id, line_index, voice_id, speaker_label, "
                "text_content, start_ms, end_ms, audio_path) VALUES "
                "('proj-1', 0, 'voz-1', 'N', 'Hola', 0, 1000, 'audio/line_00.wav')"
            )
            conn.execute(
                "INSERT INTO word_timestamps "
                "(line_id, word_index, word, start_ms, end_ms, confidence) "
                "VALUES (1, 0, 'Hola', 0, 500, 0.5)"
            )

        shutil.copy(source_dir / "0003_provenance_and_scene_hash.sql", migrations_dir)
        assert manager.apply_migrations() == ["0003_provenance_and_scene_hash.sql"]
        assert manager.apply_migrations() == []

        with manager.connection() as conn:
            row = conn.execute("SELECT source FROM word_timestamps WHERE word_index = 0").fetchone()
            assert row[0] == "interpolated"
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(dialogue_lines)")}
            assert {"engine_actual", "fallback_reason"} <= cols
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(scenes)")}
            assert "html_sha256" in cols


class TestSecretRejection:
    def test_voice_profile_rejects_credentials(self) -> None:
        with pytest.raises(ValueError, match="credenciales"):
            VoiceProfile(
                id="voz-secreta",
                name="Secreta",
                engine="elevenlabs",
                mode="preset",
                config={"voice_id": "v1", "api_key": "xi-secreto"},
            )

    def test_registry_rejects_credentials(
        self, db: DatabaseManager, workspace: WorkspaceManager
    ) -> None:
        registry = VoiceRegistryService(VoiceRepository(db), workspace)
        with pytest.raises(VoiceRegistryError, match="credenciales"):
            registry.register_preset(
                "voz-secreta-2",
                "Secreta",
                engine="elevenlabs",
                config={"voice_id": "v1", "token": "abc"},
            )
        assert registry.get_voice("voz-secreta-2") is None


class TestTrimSilence:
    def test_trim_removes_leading_and_trailing_silence(self, tmp_path: Path) -> None:
        source = write_tone(
            tmp_path / "source.wav", 1000, leading_silence_ms=500, trailing_silence_ms=500
        )
        target = tmp_path / "trimmed.wav"
        trim_silence(source, target)
        duration = get_wav_duration_ms(target)
        assert 900 <= duration <= 1100
        assert duration < get_wav_duration_ms(source)


class TestAlignerProvenance:
    def _line(self) -> DialogueLine:
        return DialogueLine(
            id=1,
            project_id=PROJECT_ID,
            line_index=0,
            voice_id="preset-narrador-es",
            speaker_label="Narrador",
            text_content="Hola mundo desde la antena",
            start_ms=0,
            end_ms=2000,
        )

    def test_whisper_and_interpolated_sources(
        self, db: DatabaseManager, workspace: WorkspaceManager, settings: AppSettings
    ) -> None:
        aligner = WordAligner(db, workspace, settings, enable_whisper=False)
        words = aligner.align_line(
            self._line(),
            transcribed=[
                TranscribedWord("Hola", 0, 150, 0.95, source="whisper"),
                TranscribedWord("antena", 1000, 1300, 0.8, source="whisper"),
            ],
            persist=False,
        )
        assert words[0].source.value == "whisper"
        assert words[-1].source.value == "whisper"
        assert all(w.source.value == "interpolated" for w in words[1:-1])
        assert real_word_ratio(words) == pytest.approx(2 / 5)

    def test_provider_source_propagates(
        self, db: DatabaseManager, workspace: WorkspaceManager, settings: AppSettings
    ) -> None:
        aligner = WordAligner(db, workspace, settings, enable_whisper=False)
        words = aligner.align_line(
            self._line(),
            transcribed=[
                TranscribedWord("Hola", 0, 200, 1.0, source="provider"),
                TranscribedWord("mundo", 200, 400, 1.0, source="tts_boundary"),
                TranscribedWord("desde", 400, 600, 1.0, source="provider"),
                TranscribedWord("la", 600, 800, 1.0, source="provider"),
                TranscribedWord("antena", 800, 1000, 1.0, source="provider"),
            ],
            persist=False,
        )
        assert words[0].source.value == "provider"
        assert words[1].source.value == "tts_boundary"
        assert real_word_ratio(words) == 1.0

    def test_strict_gate_rejects_low_real_ratio(
        self, db: DatabaseManager, workspace: WorkspaceManager, settings: AppSettings
    ) -> None:
        aligner = WordAligner(
            db,
            workspace,
            settings,
            enable_whisper=False,
            strict_alignment=True,
            min_real_word_ratio=0.90,
        )
        with pytest.raises(AlignmentError, match="real_word_ratio"):
            aligner.align_line(
                self._line(),
                transcribed=[TranscribedWord("Hola", 0, 150, 0.95)],
                persist=False,
            )

    def test_strict_gate_accepts_full_whisper(
        self, db: DatabaseManager, workspace: WorkspaceManager, settings: AppSettings
    ) -> None:
        aligner = WordAligner(
            db,
            workspace,
            settings,
            enable_whisper=False,
            strict_alignment=True,
            min_real_word_ratio=0.90,
        )
        tokens = ["Hola", "mundo", "desde", "la", "antena"]
        words = aligner.align_line(
            self._line(),
            transcribed=[
                TranscribedWord(tok, i * 300, i * 300 + 200, 0.9, source="whisper")
                for i, tok in enumerate(tokens)
            ],
            persist=False,
        )
        assert real_word_ratio(words) == 1.0

    def test_trimming_before_transcription_offsets_leading_silence(
        self,
        db: DatabaseManager,
        workspace: WorkspaceManager,
        settings: AppSettings,
        tmp_path: Path,
    ) -> None:
        seed_project_and_voice(db)
        workspace.ensure_project_dirs(PROJECT_ID)
        audio_path = workspace.line_audio_path(PROJECT_ID, 0)
        write_tone(audio_path, 1000, leading_silence_ms=500, trailing_silence_ms=500)
        line = DialogueRepository(db).insert_line(
            DialogueLine(
                project_id=PROJECT_ID,
                line_index=0,
                voice_id="preset-narrador-es",
                speaker_label="Narrador",
                text_content="Hola mundo",
                start_ms=0,
                end_ms=2000,
                audio_path="audio/line_00.wav",
            )
        )
        captured: dict[str, int] = {}

        def fake_transcriber(path: Path, language: str | None) -> list[TranscribedWord]:
            captured["duration"] = get_wav_duration_ms(path)
            return [
                TranscribedWord("Hola", 0, 400, 0.9, source="whisper"),
                TranscribedWord("mundo", 400, 900, 0.9, source="whisper"),
            ]

        aligner = WordAligner(db, workspace, settings, transcriber=fake_transcriber)
        words = aligner.align_line(line, persist=False)
        assert captured["duration"] < 1400
        assert words[0].source.value == "whisper"
        assert words[0].start_ms >= 400  # leading silence offset preserved


class FixedProvider:
    def __init__(self, durations: dict[str, int] | None = None) -> None:
        self.durations = durations or {}
        self.engine_actual: str | None = None
        self.fallback_reason: str | None = None
        self.word_timings: list[WordTiming] | None = None
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def synthesize_to_wav(self, text: str, voice: object, output_path: Path | str) -> Path:
        target = Path(output_path)
        write_tone(target, self.durations.get(text, 800), frequency_hz=200.0, amplitude=0.08)
        return target


class TestAtomicSynthesis:
    def test_failure_on_second_line_leaves_no_orphans_and_db_unchanged(
        self, db: DatabaseManager, workspace: WorkspaceManager, settings: AppSettings
    ) -> None:
        seed_project_and_voice(db)
        provider = FixedProvider({"Uno.": 600, "Dos.": 600})
        synth = DialogueSynthesizer(
            db,
            workspace,
            settings,
            provider_factory=lambda voice, app: provider,
        )
        synth.synthesize_project(
            PROJECT_ID,
            [
                {"voice_id": "preset-narrador-es", "text": "Uno."},
                {"voice_id": "preset-narrador-es", "text": "Dos."},
            ],
        )
        before_lines = DialogueRepository(db).list_by_project(PROJECT_ID)
        audio_dir = workspace.audio_dir(PROJECT_ID)
        before_bytes = {p.name: p.read_bytes() for p in sorted(audio_dir.glob("line_*.wav"))}

        class FailingProvider(FixedProvider):
            def synthesize_to_wav(self, text: str, voice: object, output_path: Path | str) -> Path:
                if text == "Falla.":
                    raise RuntimeError("red caida simulada")
                return super().synthesize_to_wav(text, voice, output_path)

        failing = FailingProvider()
        synth2 = DialogueSynthesizer(
            db,
            workspace,
            settings,
            provider_factory=lambda voice, app: failing,
        )
        with pytest.raises(RuntimeError, match="red caida"):
            synth2.synthesize_project(
                PROJECT_ID,
                [
                    {"voice_id": "preset-narrador-es", "text": "Uno nuevo."},
                    {"voice_id": "preset-narrador-es", "text": "Falla."},
                    {"voice_id": "preset-narrador-es", "text": "Dos."},
                ],
            )

        assert DialogueRepository(db).list_by_project(PROJECT_ID) == before_lines
        after_bytes = {p.name: p.read_bytes() for p in sorted(audio_dir.glob("line_*.wav"))}
        assert after_bytes == before_bytes
        assert not list(audio_dir.glob(".dialogue-synth-*"))

    def test_provenance_persisted_per_line(
        self, db: DatabaseManager, workspace: WorkspaceManager, settings: AppSettings
    ) -> None:
        seed_project_and_voice(db)

        class ProvenanceProvider(FixedProvider):
            def synthesize_to_wav(self, text: str, voice: object, output_path: Path | str) -> Path:
                if text == "Con fallback.":
                    self.engine_actual = "local_formant_fallback"
                    self.fallback_reason = "edge_tts no disponible; fallback local"
                else:
                    self.engine_actual = "kokoro"
                    self.fallback_reason = None
                result = super().synthesize_to_wav(text, voice, output_path)
                return result

        provider = ProvenanceProvider()
        synth = DialogueSynthesizer(
            db,
            workspace,
            settings,
            provider_factory=lambda voice, app: provider,
        )
        result = synth.synthesize_project(
            PROJECT_ID,
            [
                {"voice_id": "preset-narrador-es", "text": "Normal."},
                {"voice_id": "preset-narrador-es", "text": "Con fallback."},
            ],
        )
        persisted = DialogueRepository(db).list_by_project(PROJECT_ID)
        assert persisted[0].engine_actual == "kokoro"
        assert persisted[0].fallback_reason is None
        assert persisted[1].engine_actual == "local_formant_fallback"
        assert persisted[1].fallback_reason
        assert [line.engine_actual for line in result.lines] == ["kokoro", "local_formant_fallback"]

    def test_preset_kokoro_fallback_records_provenance(
        self,
        db: DatabaseManager,
        workspace: WorkspaceManager,
        settings: AppSettings,
        tmp_path: Path,
    ) -> None:
        seed_project_and_voice(db)
        provider = PresetLocalProvider(settings)
        out = tmp_path / "out.wav"
        provider.synthesize_to_wav(
            "Hola mundo.", VoiceRepository(db).get_or_raise("preset-narrador-es"), out
        )
        assert provider.engine_actual == "local_formant_fallback"
        assert provider.fallback_reason


class TestElevenLabsWithTimestamps:
    def _alignment_document(self) -> dict[str, object]:
        text = "Hola mundo"
        characters = list(text)
        starts = [i * 0.1 for i in range(len(characters))]
        ends = [s + 0.09 for s in starts]
        return {
            "audio_base64": base64.b64encode(wav_bytes(1200)).decode(),
            "alignment": {
                "characters": characters,
                "character_start_times_seconds": starts,
                "character_end_times_seconds": ends,
            },
        }

    def test_parse_alignment_groups_words(self) -> None:
        doc = self._alignment_document()
        timings = parse_elevenlabs_alignment(doc["alignment"])
        assert [t.word for t in timings] == ["Hola", "mundo"]
        assert timings[0].source == "provider"
        assert timings[0]["start_ms"] == 0

    def test_with_timestamps_endpoint_returns_word_timings(
        self, settings: AppSettings, tmp_path: Path
    ) -> None:
        captured: dict[str, object] = {}
        document = self._alignment_document()

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            return httpx.Response(200, json=document)

        voice = VoiceProfile(
            id="voz-eleven",
            name="Eleven",
            engine="elevenlabs",
            mode="preset",
            config={"voice_id": "voice-123", "with_timestamps": True},
        )
        client = httpx.Client(
            transport=httpx.MockTransport(handler),
            base_url="https://api.elevenlabs.io",
        )
        provider = CloudAPITTSProvider(
            AppSettings(_env_file=None, elevenlabs_api_key="xi-test"), client=client
        )
        target = tmp_path / "out.wav"
        result = provider.synthesize_to_wav("Hola mundo", voice, target)
        assert result.is_file()
        assert str(captured["url"]).endswith("/with-timestamps")
        assert provider.engine_actual == "elevenlabs"
        assert provider.word_timings is not None
        assert [t.word for t in provider.word_timings] == ["Hola", "mundo"]
        assert all(t.source == "provider" for t in provider.word_timings)

    def test_synthesize_with_details_forces_timestamps(self, tmp_path: Path) -> None:
        document = self._alignment_document()

        def handler(request: httpx.Request) -> httpx.Response:
            assert str(request.url).endswith("/with-timestamps")
            return httpx.Response(200, json=document)

        voice = VoiceProfile(
            id="voz-eleven-2",
            name="Eleven",
            engine="elevenlabs",
            mode="preset",
            config={"voice_id": "voice-999"},
        )
        client = httpx.Client(transport=httpx.MockTransport(handler))
        provider = CloudAPITTSProvider(
            AppSettings(_env_file=None, elevenlabs_api_key="xi-test"), client=client
        )
        details = provider.synthesize_with_timestamps("Hola mundo", voice, tmp_path / "o.wav")
        assert details.path.is_file()
        assert details.word_timings and len(details.word_timings) == 2


class TestStderrThread:
    def test_large_stderr_does_not_deadlock(self) -> None:
        script = (
            "import sys; data=b'x'*200000; sys.stderr.buffer.write(data);"
            "sys.stderr.buffer.flush(); sys.stdin.buffer.read();"
            "sys.stderr.buffer.write(b'done')"
        )
        process = subprocess.Popen(
            [sys.executable, "-c", script],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        chunks, reader = DeterministicRenderEngine._start_stderr_thread(process)
        assert process.stdin is not None
        process.stdin.write(b"hola")
        process.stdin.close()
        returncode = process.wait(timeout=10)
        reader.join(timeout=5)
        text = DeterministicRenderEngine._join_stderr_chunks(chunks, process)
        assert returncode == 0
        assert len(text) >= 200_000

    def test_run_with_stderr_thread_helper(self) -> None:
        script = "import sys; sys.stderr.write('y'*150000); print('ok')"
        process = subprocess.Popen(
            [sys.executable, "-c", script],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        returncode, stderr = DeterministicRenderEngine._run_process_with_stderr_thread(
            process, timeout_s=10
        )
        if returncode != 0:
            raise AssertionError(f"returncode {returncode}: {stderr[:200]}")
        assert len(stderr) >= 150_000
