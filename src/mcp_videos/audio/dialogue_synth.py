"""Multi-voice dialogue synthesis, loudness normalization and master assembly."""

from __future__ import annotations

import contextlib
import os
import tempfile
import unicodedata
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from mcp_videos.audio.ffmpeg_utils import (
    TARGET_LUFS,
    concat_audio_segments_with_pauses,
    get_wav_duration_ms,
    normalize_audio_lufs,
)
from mcp_videos.audio.providers import TTSProvider, get_tts_provider
from mcp_videos.config import AppSettings
from mcp_videos.core.models import (
    PAUSE_AFTER_MAX_MS,
    SLUG_RE,
    DialogueLine,
    ProjectStatus,
    VoiceProfile,
    WordTimestamp,
)
from mcp_videos.core.workspace import WorkspaceManager
from mcp_videos.db.connection import DatabaseManager
from mcp_videos.db.repositories import DialogueRepository, VoiceRepository, replace_project_dialogue

ProviderFactory = Callable[[VoiceProfile, AppSettings], TTSProvider]
MASTER_CONCAT_TOLERANCE_MS = 100


class DialogueSynthesisError(ValueError):
    """Raised when a dialogue script cannot be synthesized into a master track."""


class DialogueTurnInput(BaseModel):
    """A dialogue turn provided by an MCP tool, CLI or orchestrator."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        populate_by_name=True,
    )

    voice_id: str = Field(pattern=SLUG_RE.pattern)
    speaker_label: str | None = None
    text_content: str = Field(
        min_length=1,
        validation_alias=AliasChoices("text_content", "text"),
    )
    pause_after_ms: int = Field(
        default=150,
        ge=0,
        le=PAUSE_AFTER_MAX_MS,
        validation_alias=AliasChoices("pause_after_ms", "pause_ms"),
    )

    @field_validator("speaker_label")
    @classmethod
    def _validate_speaker_label(cls, value: str | None) -> str | None:
        if value is None:
            return None
        label = value.strip()
        if not label:
            raise ValueError("speaker_label no puede estar vacío")
        return label


@dataclass(frozen=True)
class DialogueSynthesisResult(Sequence[DialogueLine]):
    """Summary of a synthesized project dialogue and its master audio file."""

    project_id: str
    lines: tuple[DialogueLine, ...]
    total_duration_ms: int
    master_audio_relative_path: str
    master_path: Path
    word_timings_by_line: Mapping[int, object] = field(default_factory=dict)

    @property
    def master_audio_path(self) -> str:
        """Relative master audio path as persisted in ``projects.master_audio_path``."""

        return self.master_audio_relative_path

    def __getitem__(self, index: int | slice) -> DialogueLine | tuple[DialogueLine, ...]:
        return self.lines[index]

    def __len__(self) -> int:
        return len(self.lines)

    def __iter__(self) -> Iterator[DialogueLine]:
        return iter(self.lines)


def _coerce_turn(raw: object, index: int) -> DialogueTurnInput:
    if isinstance(raw, DialogueTurnInput):
        return raw
    if isinstance(raw, DialogueLine):
        return DialogueTurnInput(
            voice_id=raw.voice_id,
            speaker_label=raw.speaker_label,
            text_content=raw.text_content,
            pause_after_ms=max(0, raw.pause_after_ms),
        )
    if isinstance(raw, Mapping):
        try:
            return DialogueTurnInput.model_validate(dict(raw))
        except ValueError as exc:
            raise DialogueSynthesisError(f"turno {index} inválido: {exc}") from exc
    raise DialogueSynthesisError(
        f"turno {index} inválido: se esperaba un mapeo o DialogueTurnInput"
    )


def _provider_attr(provider: object, *names: str) -> object | None:
    for name in names:
        value = getattr(provider, name, None)
        if value is not None:
            return value
    return None


def _normalize_token(word: str) -> str:
    decomposed = unicodedata.normalize("NFKD", word.casefold())
    without_accents = "".join(char for char in decomposed if not unicodedata.combining(char))
    return "".join(char for char in without_accents if char.isalnum())


def _timing_field(timing: object, name: str) -> object | None:
    if isinstance(timing, Mapping):
        return timing.get(name)
    return getattr(timing, name, None)


def _word_timestamps_from_timings(
    timings: Sequence[object], line: DialogueLine
) -> list[WordTimestamp] | None:
    """Convert provider word timings to absolute WordTimestamps, or None if mismatched."""

    from mcp_videos.audio.aligner import tokenize_words

    script_tokens = tokenize_words(line.text_content)
    if len(timings) != len(script_tokens):
        return None
    words: list[WordTimestamp] = []
    cursor = line.start_ms
    for index, (timing, token) in enumerate(zip(timings, script_tokens, strict=True)):
        word_text = _timing_field(timing, "word")
        if word_text is None or _normalize_token(str(word_text)) != _normalize_token(token):
            return None
        start_raw = _timing_field(timing, "start_ms")
        end_raw = _timing_field(timing, "end_ms")
        if start_raw is None:
            start_s = _timing_field(timing, "start_s") or _timing_field(timing, "start")
            start_ms = round(float(start_s) * 1000) if start_s is not None else cursor
        else:
            start_ms = int(start_raw)  # type: ignore[arg-type]
        if end_raw is None:
            end_s = _timing_field(timing, "end_s") or _timing_field(timing, "end")
            end_ms = round(float(end_s) * 1000) if end_s is not None else start_ms + 1
        else:
            end_ms = int(end_raw)  # type: ignore[arg-type]
        confidence_raw = _timing_field(timing, "confidence")
        confidence = float(confidence_raw) if isinstance(confidence_raw, (int, float)) else 1.0
        source_raw = _timing_field(timing, "source") or "provider"
        source_value = source_raw.value if hasattr(source_raw, "value") else str(source_raw)
        absolute_start = line.start_ms + start_ms
        absolute_end = line.start_ms + end_ms
        # Clamp into line bounds preserving at least 1ms
        absolute_start = min(max(absolute_start, line.start_ms), line.end_ms - 1)
        absolute_end = min(max(absolute_end, absolute_start + 1), line.end_ms)
        if absolute_start < cursor:
            absolute_start = cursor
            if absolute_end <= absolute_start:
                absolute_end = absolute_start + 1
        try:
            words.append(
                WordTimestamp(
                    line_id=line.id,
                    word_index=index,
                    word=token,
                    start_ms=absolute_start,
                    end_ms=absolute_end,
                    confidence=min(1.0, max(0.0, confidence)),
                    source=source_value,  # type: ignore[arg-type]
                )
            )
        except Exception:
            return None
        cursor = absolute_end
    return words


class DialogueSynthesizer:
    """Execute Flow 2: per-line TTS, normalization and master track assembly."""

    def __init__(
        self,
        db: DatabaseManager,
        workspace: WorkspaceManager,
        settings: AppSettings | None = None,
        *,
        provider_factory: ProviderFactory | None = None,
    ) -> None:
        self.db = db
        self.workspace = workspace
        self.settings = settings or AppSettings()
        self.voices = VoiceRepository(db)
        self.provider_factory = provider_factory or get_tts_provider

    def synthesize_project(
        self,
        project_id: str,
        turns: Sequence[object],
    ) -> DialogueSynthesisResult:
        """Synthesize every turn atomically and persist dialogue + provenance."""

        prepared = [_coerce_turn(turn, index) for index, turn in enumerate(turns)]
        if not prepared:
            raise DialogueSynthesisError("el guion debe contener al menos un turno")
        self.workspace.ensure_project_dirs(project_id)
        audio_dir = self.workspace.audio_dir(project_id)
        audio_dir.mkdir(parents=True, exist_ok=True)

        lines: list[DialogueLine] = []
        normalized_temp_paths: list[Path] = []
        timings_by_index: dict[int, list[object]] = {}
        cursor_ms = 0

        # Temporary directory *inside* the workspace so os.replace is atomic
        # (same filesystem) and a failure mid-synthesis leaves no orphans.
        with tempfile.TemporaryDirectory(
            prefix=".dialogue-synth-", dir=str(audio_dir)
        ) as directory:
            temp_root = Path(directory)
            raw_dir = temp_root / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            staged_dir = temp_root / "staged"
            staged_dir.mkdir(parents=True, exist_ok=True)
            backup_dir = temp_root / "backup"
            backup_dir.mkdir(parents=True, exist_ok=True)

            for index, turn in enumerate(prepared):
                voice = self.voices.get_or_raise(turn.voice_id)
                provider = self.provider_factory(voice, self.settings)
                raw_path = raw_dir / f"line_{index:02d}_raw.wav"
                staged_path = staged_dir / f"line_{index:02d}.wav"
                generated_path: Path = raw_path
                result_timings: Any = None
                result_engine: Any = None
                result_fallback: Any = None
                try:
                    returned: Any = provider.synthesize_to_wav(turn.text_content, voice, raw_path)
                    # Support providers returning a details object instead of a Path
                    if returned is not None and not isinstance(returned, (str, Path, os.PathLike)):
                        candidate = getattr(returned, "path", None) or getattr(
                            returned, "output_path", None
                        )
                        if candidate is not None:
                            generated_path = Path(candidate)  # type: ignore[arg-type]
                            result_timings = getattr(returned, "word_timings", None)
                            result_engine = getattr(returned, "engine_actual", None)
                            result_fallback = getattr(returned, "fallback_reason", None)
                        else:
                            generated_path = Path(str(returned))
                    elif returned is not None:
                        generated_path = Path(returned)  # type: ignore[arg-type]
                finally:
                    # Capture provenance before closing owning HTTP clients
                    captured_timings = (
                        result_timings
                        if result_timings is not None
                        else _provider_attr(
                            provider, "word_timings", "last_word_timings", "timings"
                        )
                    )
                    if captured_timings:
                        timings_by_index[index] = list(captured_timings)  # type: ignore[arg-type]
                    engine_actual = (
                        result_engine
                        if result_engine is not None
                        else _provider_attr(
                            provider,
                            "engine_actual",
                            "last_engine_actual",
                            "actual_engine",
                            "engine_used",
                            "last_engine",
                        )
                    )
                    fallback_reason = (
                        result_fallback
                        if result_fallback is not None
                        else _provider_attr(
                            provider,
                            "fallback_reason",
                            "last_fallback_reason",
                            "fallback",
                        )
                    )
                    close = getattr(provider, "close", None)
                    if callable(close):
                        with contextlib.suppress(Exception):
                            close()

                normalize_audio_lufs(generated_path, staged_path, target_lufs=TARGET_LUFS)
                duration_ms = get_wav_duration_ms(staged_path)
                if duration_ms <= 0:
                    raise DialogueSynthesisError(
                        f"el turno {index} generó un audio de duración inválida"
                    )
                start_ms = cursor_ms
                end_ms = start_ms + duration_ms
                engine_text = (
                    engine_actual.value
                    if hasattr(engine_actual, "value")
                    else (str(engine_actual) if engine_actual is not None else voice.engine.value)
                )
                fallback_text = str(fallback_reason) if fallback_reason is not None else None
                lines.append(
                    DialogueLine(
                        project_id=project_id,
                        line_index=index,
                        voice_id=voice.id,
                        speaker_label=turn.speaker_label or voice.name,
                        text_content=turn.text_content,
                        pause_after_ms=turn.pause_after_ms,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        audio_path=f"audio/line_{index:02d}.wav",
                        engine_actual=engine_text,
                        fallback_reason=fallback_text,
                    )
                )
                normalized_temp_paths.append(staged_path)
                cursor_ms = end_ms + turn.pause_after_ms

            staged_master = staged_dir / "dialogue_master.wav"
            concat_audio_segments_with_pauses(
                normalized_temp_paths,
                staged_master,
                [line.pause_after_ms for line in lines],
            )
            master_duration_ms = get_wav_duration_ms(staged_master)
            # El master en disco debe cuadrar con la suma de lineas+pausas:
            # un desajuste mayor que la tolerancia de redondeo indicaria una
            # cola truncada o extendida, y publicar con max() la enmascararia
            # (escenas/frames desincronizados del audio real). Se aborta sin
            # publicar nada en lugar de recortar la narracion en silencio.
            drift_ms = abs(master_duration_ms - cursor_ms)
            if drift_ms > MASTER_CONCAT_TOLERANCE_MS:
                raise DialogueSynthesisError(
                    "dialogue_master.wav no cuadra con las lineas sintetizadas: "
                    f"master={master_duration_ms} ms, esperado={cursor_ms} ms "
                    f"(desviacion {drift_ms} ms > {MASTER_CONCAT_TOLERANCE_MS} ms)"
                )
            total_duration_ms = cursor_ms

            master_path = self.workspace.dialogue_master_path(project_id)
            master_relative_path = self.workspace.relative_project_path(project_id, master_path)
            publish_targets: list[Path] = [
                self.workspace.line_audio_path(project_id, line.line_index) for line in lines
            ]
            publish_sources: list[Path] = [*normalized_temp_paths, staged_master]
            publish_final: list[Path] = [*publish_targets, master_path]

            # Back up any pre-existing artifacts so a DB failure can restore them.
            backed_up: list[tuple[Path, Path]] = []
            published: list[Path] = []
            try:
                for final_path in publish_final:
                    if final_path.is_file():
                        backup_path = backup_dir / final_path.name
                        os.replace(final_path, backup_path)
                        backed_up.append((final_path, backup_path))
                for source_path, final_path in zip(publish_sources, publish_final, strict=True):
                    os.replace(source_path, final_path)
                    published.append(final_path)
                persisted = replace_project_dialogue(
                    self.db,
                    project_id,
                    lines,
                    total_duration_ms,
                    master_audio_path=master_relative_path,
                    status=ProjectStatus.AUDIO_READY,
                )
            except BaseException:
                # Roll back filesystem publication; DB transaction already rolled back.
                for final_path in published:
                    with contextlib.suppress(FileNotFoundError, OSError):
                        final_path.unlink()
                for final_path, backup_path in backed_up:
                    with contextlib.suppress(FileNotFoundError, OSError):
                        if backup_path.is_file():
                            os.replace(backup_path, final_path)
                raise
            else:
                for _final, backup_path in backed_up:
                    with contextlib.suppress(FileNotFoundError, OSError):
                        backup_path.unlink(missing_ok=True)

        # Persist provider word timings (ElevenLabs /with-timestamps) if present.
        word_timings_by_line: dict[int, object] = {}
        if timings_by_index:
            dialogue_repo = DialogueRepository(self.db)
            for index, timings in timings_by_index.items():
                persisted_line = persisted[index]
                if persisted_line.id is None:
                    continue
                words = _word_timestamps_from_timings(list(timings), persisted_line)
                if words is None:
                    continue
                try:
                    dialogue_repo.replace_word_timestamps(persisted_line.id, words)
                except Exception:
                    continue
                word_timings_by_line[persisted_line.line_index] = words

        return DialogueSynthesisResult(
            project_id=project_id,
            lines=tuple(persisted),
            total_duration_ms=total_duration_ms,
            master_audio_relative_path=master_relative_path,
            master_path=master_path,
            word_timings_by_line=word_timings_by_line,
        )

    def synthesize_project_lines(
        self,
        project_id: str,
        lines: Sequence[object],
    ) -> DialogueSynthesisResult:
        """Alias matching the Flow 2 sequence naming used by the orchestrator."""

        return self.synthesize_project(project_id, lines)

    def synthesize(self, project_id: str, turns: Sequence[object]) -> DialogueSynthesisResult:
        """Alias for :meth:`synthesize_project`."""

        return self.synthesize_project(project_id, turns)


def synthesize_dialogue(
    db: DatabaseManager,
    workspace: WorkspaceManager,
    project_id: str,
    turns: Sequence[object],
    settings: AppSettings | None = None,
    *,
    provider_factory: ProviderFactory | None = None,
) -> DialogueSynthesisResult:
    """Convenience wrapper around :class:`DialogueSynthesizer`."""

    synthesizer = DialogueSynthesizer(
        db,
        workspace,
        settings,
        provider_factory=provider_factory,
    )
    return synthesizer.synthesize_project(project_id, turns)


__all__ = [
    "DialogueSynthesisError",
    "DialogueSynthesisResult",
    "DialogueSynthesizer",
    "DialogueTurnInput",
    "ProviderFactory",
    "synthesize_dialogue",
]
