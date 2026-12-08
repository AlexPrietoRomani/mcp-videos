"""User-simulation tests for Fase 7 SF7.1 (atomic synth + provenance alignment)."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from mcp_videos.audio.aligner import TranscribedWord, WordAligner, tokenize_words
from mcp_videos.audio.dialogue_synth import DialogueSynthesizer
from mcp_videos.audio.voice_registry import VoiceRegistryService
from mcp_videos.config import AppSettings
from mcp_videos.core.models import Project
from mcp_videos.core.workspace import WorkspaceManager
from mcp_videos.db.connection import DatabaseManager
from mcp_videos.db.repositories import DialogueRepository, ProjectRepository, VoiceRepository

SAMPLE_RATE = 24000
PROJECT_ID = "short-sf71-sim"


def write_tone(path: Path, duration_ms: int, frequency_hz: float = 190.0) -> Path:
    frames = round(SAMPLE_RATE * duration_ms / 1000)
    time_axis = np.arange(frames, dtype=np.float64) / SAMPLE_RATE
    signal = np.zeros(frames, dtype=np.float64)
    for harmonic in range(1, 5):
        signal += (0.2 / harmonic) * np.sin(2.0 * np.pi * frequency_hz * harmonic * time_axis)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = np.round(np.clip(signal, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(payload)
    return path


class SimProvider:
    """Deterministic provider recording provenance; can fail on demand."""

    def __init__(self, fail_text: str | None = None) -> None:
        self.fail_text = fail_text
        self.engine_actual: str | None = None
        self.fallback_reason: str | None = None
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def synthesize_to_wav(self, text: str, voice: object, output_path: Path | str) -> Path:
        if self.fail_text is not None and text == self.fail_text:
            raise RuntimeError("caida de red simulada")
        self.engine_actual = "edge_tts"
        self.fallback_reason = None
        return write_tone(Path(output_path), 900)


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


def fake_transcriber(path: Path, language: str | None) -> list[TranscribedWord]:
    # Evenly spaced whisper words over the (trimmed) line audio.
    return [
        TranscribedWord("Hola", 0, 300, 0.95, source="whisper"),
        TranscribedWord("mundo", 300, 600, 0.95, source="whisper"),
        TranscribedWord("cruel", 600, 900, 0.95, source="whisper"),
    ]


def test_user_synthesizes_aligns_with_whisper_provenance(
    db: DatabaseManager, workspace: WorkspaceManager, settings: AppSettings
) -> None:
    registry = VoiceRegistryService(VoiceRepository(db), workspace)
    registry.seed_defaults()
    ProjectRepository(db).create(Project(id=PROJECT_ID, title="SF7.1 sim"))

    provider = SimProvider()
    synth = DialogueSynthesizer(
        db, workspace, settings, provider_factory=lambda voice, app: provider
    )
    result = synth.synthesize_project(
        PROJECT_ID,
        [
            {
                "voice_id": "preset-narrador-es",
                "speaker_label": "Narrador",
                "text": "Hola mundo cruel",
            },
            {
                "voice_id": "preset-narrador-es",
                "speaker_label": "Narrador",
                "text": "Hola mundo cruel",
            },
        ],
    )
    assert all(line.engine_actual == "edge_tts" for line in result.lines)
    persisted = DialogueRepository(db).list_by_project(PROJECT_ID)
    assert all(line.engine_actual == "edge_tts" for line in persisted)
    assert all(line.fallback_reason is None for line in persisted)

    aligner = WordAligner(
        db,
        workspace,
        settings,
        transcriber=fake_transcriber,
        strict_alignment=True,
        min_real_word_ratio=0.90,
    )
    alignment = aligner.align_project(PROJECT_ID)
    repo = DialogueRepository(db)
    all_words = []
    for line in persisted:
        words = repo.list_word_timestamps(line.id or 0)
        assert [w.word for w in words] == tokenize_words(line.text_content)
        assert all(w.source.value == "whisper" for w in words)
        all_words.extend(words)
    assert len(all_words) == len(alignment)

    cues = json.loads(alignment.cues_path.read_text(encoding="utf-8"))
    assert cues["real_word_ratio"] == 1.0
    assert all(w["source"] == "whisper" for w in cues["words"])


def test_user_failed_synthesis_rollbacks_workspace_and_db(
    db: DatabaseManager, workspace: WorkspaceManager, settings: AppSettings
) -> None:
    registry = VoiceRegistryService(VoiceRepository(db), workspace)
    registry.seed_defaults()
    ProjectRepository(db).create(Project(id=PROJECT_ID, title="SF7.1 rollback"))

    good = SimProvider()
    DialogueSynthesizer(
        db, workspace, settings, provider_factory=lambda voice, app: good
    ).synthesize_project(
        PROJECT_ID,
        [{"voice_id": "preset-narrador-es", "text": "Hola mundo cruel"}],
    )
    before_lines = DialogueRepository(db).list_by_project(PROJECT_ID)
    audio_dir = workspace.audio_dir(PROJECT_ID)
    before = {p.name: p.read_bytes() for p in audio_dir.glob("*.wav")}

    failing = SimProvider(fail_text="Falla en linea dos.")
    with pytest.raises(RuntimeError, match="caida de red"):
        DialogueSynthesizer(
            db, workspace, settings, provider_factory=lambda voice, app: failing
        ).synthesize_project(
            PROJECT_ID,
            [
                {"voice_id": "preset-narrador-es", "text": "Linea uno nueva."},
                {"voice_id": "preset-narrador-es", "text": "Falla en linea dos."},
                {"voice_id": "preset-narrador-es", "text": "Linea tres."},
            ],
        )

    assert DialogueRepository(db).list_by_project(PROJECT_ID) == before_lines
    after = {p.name: p.read_bytes() for p in audio_dir.glob("*.wav")}
    assert after == before
    assert not list(audio_dir.glob(".dialogue-synth-*"))
    assert not (audio_dir / "line_01.wav").exists()
