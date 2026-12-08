"""Word-level alignment with faster-whisper and deterministic interpolation fallback."""

from __future__ import annotations

import itertools
import json
import logging
import math
import re
import tempfile
import unicodedata
import wave
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from mcp_videos.audio.ffmpeg_utils import convert_to_pcm_wav, get_wav_duration_ms, trim_silence
from mcp_videos.config import AppSettings
from mcp_videos.core.models import DialogueLine, VoiceProfile, WordSource, WordTimestamp
from mcp_videos.core.workspace import PathTraversalError, WorkspaceError, WorkspaceManager
from mcp_videos.db.connection import DatabaseManager
from mcp_videos.db.repositories import (
    DialogueRepository,
    ProjectRepository,
    VoiceRepository,
)

logger = logging.getLogger(__name__)

WORD_PATTERN = re.compile(r"[^\W_]+(?:['\-][^\W_]+)*", flags=re.UNICODE)
VOWEL_PATTERN = re.compile(r"[aeiouáéíóúü]+", flags=re.IGNORECASE)
INTERPOLATED_CONFIDENCE = 0.5
CUES_FILENAME = "cues.json"


class AlignmentError(ValueError):
    """Raised when dialogue lines cannot be aligned into valid word timestamps."""


@dataclass(frozen=True)
class TranscribedWord:
    """One word returned by an ASR backend, relative to the line audio."""

    word: str
    start_ms: int
    end_ms: int
    confidence: float = 1.0
    source: str = "whisper"


REAL_SOURCES = frozenset({"provider", "tts_boundary", "whisper"})


def _source_value(source: object) -> str:
    value = source.value if hasattr(source, "value") else str(source)
    return value if value in REAL_SOURCES or value == "interpolated" else "interpolated"


def real_word_ratio(words: Sequence[WordTimestamp]) -> float:
    """Fraction of words with a real (non-interpolated) source."""

    if not words:
        return 0.0
    real = sum(1 for word in words if _source_value(word.source) in REAL_SOURCES)
    return real / len(words)


# Aliases
compute_real_word_ratio = real_word_ratio
alignment_real_word_ratio = real_word_ratio


def _leading_silence_ms(path: Path) -> int:
    """Estimate leading silence (ms) of a PCM WAV by thresholding samples."""

    try:
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            sample_width = handle.getsampwidth()
            sample_rate = handle.getframerate()
            frames = handle.getnframes()
            raw = handle.readframes(frames)
    except (wave.Error, EOFError, OSError):
        return 0
    if sample_rate <= 0 or frames <= 0:
        return 0
    # Decode mono 16-bit (the pipeline canonical format); fall back to 0 otherwise.
    if sample_width != 2 or channels < 1:
        return 0
    import struct

    total_samples = len(raw) // 2
    if total_samples == 0:
        return 0
    values = struct.unpack(f"<{total_samples}h", raw[: total_samples * 2])
    threshold = 300  # ~ -50 dBFS for 16-bit (32768 * 10^(-50/20) ~= 104, headroom)
    # Only scan first 2 seconds to bound cost
    scan_limit = min(total_samples // max(1, channels), sample_rate * 2)
    for index in range(scan_limit):
        base = index * channels
        sample = values[base] if base < len(values) else 0
        if abs(sample) > threshold:
            return round(index * 1000.0 / sample_rate)
    return 0


Transcriber = Callable[[Path, str | None], Sequence[TranscribedWord] | None]
ModelFactory = Callable[[], Any]


@dataclass(frozen=True)
class AlignmentResult(Sequence[WordTimestamp]):
    """Summary of a project alignment and its exported ``cues.json``."""

    project_id: str
    lines: tuple[DialogueLine, ...]
    words_by_line: Mapping[int, tuple[WordTimestamp, ...]]
    cues_path: Path
    total_duration_ms: int

    @property
    def words(self) -> list[WordTimestamp]:
        """Flatten every word timestamp ordered by line and word index."""

        return [word for line in self.lines for word in self.words_by_line.get(line.id or 0, ())]

    def __getitem__(self, index: int | slice) -> WordTimestamp | list[WordTimestamp]:
        return self.words[index]

    def __len__(self) -> int:
        return sum(len(words) for words in self.words_by_line.values())

    def __iter__(self) -> Iterator[WordTimestamp]:
        return iter(self.words)


def tokenize_words(text: str) -> list[str]:
    """Split a dialogue line into pronounceable words without punctuation tokens."""

    if not isinstance(text, str):
        raise TypeError("text debe ser una cadena")
    tokens = WORD_PATTERN.findall(text)
    if tokens:
        return tokens
    stripped = text.strip()
    return [stripped] if stripped else []


def _normalize_word(word: str) -> str:
    decomposed = unicodedata.normalize("NFKD", word.casefold())
    without_accents = "".join(char for char in decomposed if not unicodedata.combining(char))
    return "".join(char for char in without_accents if char.isalnum())


def _word_weight(word: str) -> float:
    normalized = _normalize_word(word)
    if not normalized:
        return 1.0
    syllables = max(1, len(VOWEL_PATTERN.findall(normalized)))
    return max(1.0, 0.75 * len(normalized) + 0.5 * syllables)


def _validate_span(start_ms: int, end_ms: int, count: int) -> tuple[int, int]:
    if isinstance(start_ms, bool) or not isinstance(start_ms, int):
        raise AlignmentError("start_ms debe ser un entero")
    if isinstance(end_ms, bool) or not isinstance(end_ms, int):
        raise AlignmentError("end_ms debe ser un entero")
    if start_ms < 0 or end_ms <= start_ms:
        raise AlignmentError("el intervalo debe cumplir 0 <= start_ms < end_ms")
    if count > end_ms - start_ms:
        raise AlignmentError(
            "el intervalo es demasiado corto para garantizar un timestamp por palabra"
        )
    return start_ms, end_ms


def _allocate_durations(weights: Sequence[float], span_ms: int) -> list[int]:
    count = len(weights)
    if count == 0:
        return []
    if span_ms < count:
        raise AlignmentError(
            "el intervalo es demasiado corto para garantizar un timestamp por palabra"
        )
    total_weight = sum(weights)
    remaining = span_ms - count
    exact = [remaining * (weight / total_weight) for weight in weights]
    floors = [math.floor(value) for value in exact]
    leftover = remaining - sum(floors)
    order = sorted(
        range(count),
        key=lambda index: (exact[index] - floors[index], -index),
        reverse=True,
    )
    for index in order[:leftover]:
        floors[index] += 1
    return [duration + 1 for duration in floors]


def interpolate_words(
    text: str | Sequence[str],
    start_ms: int,
    end_ms: int,
) -> list[WordTimestamp]:
    """Distribute words proportionally by length and syllables inside a line span."""

    tokens = tokenize_words(text) if isinstance(text, str) else list(text)
    if not tokens:
        return []
    start_ms, end_ms = _validate_span(start_ms, end_ms, len(tokens))
    durations = _allocate_durations([_word_weight(token) for token in tokens], end_ms - start_ms)
    timestamps: list[WordTimestamp] = []
    cursor = start_ms
    for index, (token, duration) in enumerate(zip(tokens, durations, strict=True)):
        word_end = cursor + duration
        timestamps.append(
            WordTimestamp(
                word_index=index,
                word=token,
                start_ms=cursor,
                end_ms=word_end,
                confidence=INTERPOLATED_CONFIDENCE,
                source=WordSource.INTERPOLATED,
            )
        )
        cursor = word_end
    return timestamps


def _clamp_interval(start_ms: int, end_ms: int, line: DialogueLine) -> tuple[int, int]:
    clamped_start = min(max(start_ms, line.start_ms), line.end_ms - 1)
    clamped_end = min(max(end_ms, clamped_start + 1), line.end_ms)
    return clamped_start, clamped_end


def _fuzzy_word_equal(script_word: str, asr_word: str) -> bool:
    """Igualdad tolerante para fusiones del ASR (``cura`` ~ ``acura``)."""
    if not script_word or not asr_word:
        return False
    if script_word == asr_word:
        return True
    shorter, longer = sorted((script_word, asr_word), key=len)
    if len(shorter) >= 3 and longer.endswith(shorter) and len(longer) - len(shorter) <= 2:
        return True
    if min(len(script_word), len(asr_word)) >= 4:
        return SequenceMatcher(a=script_word, b=asr_word).ratio() >= 0.78
    return False


def _number_canonical_match(script_word: str, asr_word: str) -> bool:
    """Casa palabras-numerico del guion (``noventa``) con digitos ASR (``90``)."""
    from mcp_videos.scenes.manifest import extract_spoken_numbers

    script_numbers = extract_spoken_numbers(script_word)
    asr_numbers = extract_spoken_numbers(asr_word)
    return bool(script_numbers) and script_numbers == asr_numbers


def _match_anchors(
    tokens: Sequence[str],
    transcribed: Sequence[TranscribedWord],
) -> dict[int, TranscribedWord]:
    script_words = [_normalize_word(token) for token in tokens]
    asr_words = [_normalize_word(word.word) for word in transcribed]
    matcher = SequenceMatcher(a=script_words, b=asr_words, autojunk=False)
    anchors: dict[int, TranscribedWord] = {}
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            anchors[block.a + offset] = transcribed[block.b + offset]

    # Paso difuso monotonico: rescata tokens que el ASR fusiona o transcribe
    # como digitos, sin romper el orden de las anclas exactas.
    used_asr = {
        next(i for i, item in enumerate(transcribed) if item is word)
        for word in anchors.values()
    }
    last_asr = -1
    for script_index, script_word in enumerate(script_words):
        if script_index in anchors:
            last_asr = next(
                i for i, item in enumerate(transcribed) if item is anchors[script_index]
            )
            continue
        for asr_index in range(last_asr + 1, len(asr_words)):
            if asr_index in used_asr:
                continue
            if script_index + 1 in anchors:
                next_asr = next(
                    i
                    for i, item in enumerate(transcribed)
                    if item is anchors[script_index + 1]
                )
                if asr_index >= next_asr:
                    break
            asr_word = asr_words[asr_index]
            if _fuzzy_word_equal(script_word, asr_word) or _number_canonical_match(
                script_word, asr_word
            ):
                anchors[script_index] = transcribed[asr_index]
                used_asr.add(asr_index)
                last_asr = asr_index
                break

    # Paso posicional acotado: entre dos anclas (o los bordes) con el mismo
    # numero de tokens en guion y en ASR, el emparejamiento en orden usa los
    # tiempos acusticos reales del intervalo en lugar de interpolar a ciegas.
    anchor_positions = {
        script_index: next(
            i for i, item in enumerate(transcribed) if item is word
        )
        for script_index, word in anchors.items()
    }
    boundaries = [(-1, -1), *sorted(anchor_positions.items()), (len(script_words), len(asr_words))]
    for (left_s, left_a), (right_s, right_a) in itertools.pairwise(boundaries):
        run_script = list(range(left_s + 1, right_s))
        run_asr = list(range(left_a + 1, right_a))
        if run_script and len(run_script) == len(run_asr) and len(run_script) <= 4:
            for script_index, asr_index in zip(run_script, run_asr, strict=True):
                anchors[script_index] = transcribed[asr_index]
    return anchors


def _candidate_intervals(
    tokens: Sequence[str],
    transcribed: Sequence[TranscribedWord],
    line: DialogueLine,
) -> list[tuple[int, int, float, str] | None]:
    candidates: list[tuple[int, int, float, str] | None] = [None] * len(tokens)
    for index, word in _match_anchors(tokens, transcribed).items():
        absolute_start = line.start_ms + word.start_ms
        absolute_end = line.start_ms + word.end_ms
        start_ms, end_ms = _clamp_interval(absolute_start, absolute_end, line)
        candidates[index] = (
            start_ms,
            end_ms,
            min(1.0, max(0.0, word.confidence)),
            _source_value(getattr(word, "source", "whisper")),
        )

    index = 0
    while index < len(candidates):
        if candidates[index] is not None:
            index += 1
            continue
        run_end = index
        while run_end < len(candidates) and candidates[run_end] is None:
            run_end += 1
        previous = candidates[index - 1] if index > 0 else None
        following = candidates[run_end] if run_end < len(candidates) else None
        low = previous[1] if previous is not None else line.start_ms
        high = following[0] if following is not None else line.end_ms
        count = run_end - index
        if high - low < count:
            high = min(line.end_ms, low + count)
        if high - low < count:
            low = max(line.start_ms, high - count)
        weights = [_word_weight(token) for token in tokens[index:run_end]]
        durations = _allocate_durations(weights, high - low)
        cursor = low
        for offset, duration in enumerate(durations):
            candidates[index + offset] = (
                cursor,
                cursor + duration,
                INTERPOLATED_CONFIDENCE,
                "interpolated",
            )
            cursor += duration
        index = run_end
    return candidates


def _repair_intervals(
    candidates: Sequence[tuple[int, int, float, str] | tuple[int, int, float] | None],
    tokens: Sequence[str],
    line: DialogueLine,
) -> list[WordTimestamp]:
    count = len(candidates)
    timestamps: list[WordTimestamp] = []
    cursor = line.start_ms
    for index, (token, candidate) in enumerate(zip(tokens, candidates, strict=True)):
        remaining = count - 1 - index
        max_end = line.end_ms - remaining
        source_value = "interpolated"
        if candidate is None:
            start_ms = cursor
            end_ms = start_ms + 1
            confidence = INTERPOLATED_CONFIDENCE
        else:
            start_ms = max(cursor, min(candidate[0], max_end - 1))
            end_ms = max(start_ms + 1, min(candidate[1], max_end))
            confidence = candidate[2]
            if len(candidate) > 3:
                source_value = _source_value(candidate[3])
        timestamps.append(
            WordTimestamp(
                word_index=index,
                word=token,
                start_ms=start_ms,
                end_ms=end_ms,
                confidence=confidence,
                source=WordSource(source_value),
            )
        )
        cursor = end_ms
    return timestamps


def validate_alignment(words: Sequence[WordTimestamp], line: DialogueLine) -> None:
    """Assert full coverage and strict monotonicity inside a dialogue line."""

    if not words:
        raise AlignmentError(f"la línea {line.line_index} no produjo palabras alineadas")
    previous_end = line.start_ms
    for index, word in enumerate(words):
        if word.word_index != index:
            raise AlignmentError("word_index debe ser contiguo y comenzar en 0")
        if not line.start_ms <= word.start_ms < word.end_ms <= line.end_ms:
            raise AlignmentError(
                f"la palabra {word.word!r} queda fuera de [{line.start_ms}, {line.end_ms}]"
            )
        if word.start_ms < previous_end:
            raise AlignmentError(f"monotonía rota en la palabra {word.word!r}")
        previous_end = word.end_ms


class WordAligner:
    """Execute Flow 3: transcribe words and guarantee timestamps for every script token."""

    def __init__(
        self,
        db: DatabaseManager,
        workspace: WorkspaceManager,
        settings: AppSettings | None = None,
        *,
        enable_whisper: bool = True,
        allow_model_download: bool = False,
        transcriber: Transcriber | None = None,
        model_factory: ModelFactory | None = None,
        trim_silence: bool = True,
        strict_alignment: bool = False,
        min_real_word_ratio: float = 0.90,
        real_word_ratio_threshold: float | None = None,
        whisper_model_size: str | None = None,
        whisper_compute_type: str | None = None,
        whisper_device: str | None = None,
        real_word_ratio: float | None = None,
        **kwargs: Any,
    ) -> None:
        # Accepted aliases (kept for caller compatibility)
        if "trim_silence_enabled" in kwargs:
            trim_silence = bool(kwargs.pop("trim_silence_enabled"))
        if "trim_leading_trailing_silence" in kwargs:
            trim_silence = bool(kwargs.pop("trim_leading_trailing_silence"))
        if "allow_download" in kwargs:
            allow_model_download = bool(kwargs.pop("allow_download"))
        for alias in (
            "min_real_ratio",
            "quality_threshold",
            "min_quality",
            "threshold",
            "alignment_threshold",
        ):
            if alias in kwargs:
                real_word_ratio = float(kwargs.pop(alias))
        if kwargs:
            raise TypeError(f"argumentos no soportados para WordAligner: {sorted(kwargs)}")
        if real_word_ratio is not None:
            real_word_ratio_threshold = float(real_word_ratio)
        self.db = db
        self.workspace = workspace
        self.settings = settings or AppSettings()
        self.enable_whisper = enable_whisper
        self.allow_model_download = allow_model_download
        self.transcriber = transcriber
        self.model_factory = model_factory
        self.trim_silence_enabled = trim_silence
        # ``trim_silence`` attribute name kept intuitive for callers
        self.trim_silence = trim_silence
        self.strict_alignment = strict_alignment
        threshold = (
            real_word_ratio_threshold
            if real_word_ratio_threshold is not None
            else min_real_word_ratio
        )
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("min_real_word_ratio debe estar entre 0 y 1")
        self.min_real_word_ratio = threshold
        self.real_word_ratio_threshold = threshold
        self.whisper_model_size = whisper_model_size or self.settings.whisper_model_size
        self.whisper_compute_type = whisper_compute_type or self.settings.whisper_compute_type
        self.whisper_device = whisper_device or self.settings.resolved_device
        self.dialogues = DialogueRepository(db)
        self.projects = ProjectRepository(db)
        self.voices = VoiceRepository(db)
        self._whisper_model: Any | None = None
        self._whisper_unavailable = False

    def cues_path(self, project_id: str) -> Path:
        """Return the exported cues path inside the project workspace."""

        return self.workspace.project_dir(project_id) / CUES_FILENAME

    def align_project(self, project_id: str) -> AlignmentResult:
        """Align every dialogue line, persist word timestamps and export ``cues.json``."""

        lines = self.dialogues.list_by_project(project_id)
        if not lines:
            raise AlignmentError(f"el proyecto {project_id!r} no tiene líneas de diálogo")
        self.workspace.ensure_project_dirs(project_id)

        words_by_line: dict[int, tuple[WordTimestamp, ...]] = {}
        for line in lines:
            if line.id is None:
                raise AlignmentError(f"la línea {line.line_index} no tiene id persistido")
            aligned = self.align_line(line, persist=True)
            words_by_line[line.id] = tuple(aligned)

        if self.strict_alignment:
            flat = [word for words in words_by_line.values() for word in words]
            self._enforce_quality_gate(flat)

        project = self.projects.get(project_id)
        total_duration_ms = (
            project.total_duration_ms
            if project is not None
            else max((line.end_ms for line in lines), default=0)
        )
        cues_path = self._write_cues(project_id, lines, words_by_line, total_duration_ms)
        return AlignmentResult(
            project_id=project_id,
            lines=tuple(lines),
            words_by_line=words_by_line,
            cues_path=cues_path,
            total_duration_ms=total_duration_ms,
        )

    def align_line(
        self,
        line: DialogueLine,
        *,
        transcribed: Sequence[TranscribedWord] | None = None,
        persist: bool = True,
    ) -> list[WordTimestamp]:
        """Align one line and optionally replace its persisted word timestamps."""

        tokens = tokenize_words(line.text_content)
        if transcribed is None and persist and line.id is not None:
            # Preserve provider timings persisted during synthesis (ElevenLabs)
            try:
                existing = self.dialogues.list_word_timestamps(line.id)
            except Exception:
                existing = []
            if (
                existing
                and len(existing) == len(tokens)
                and real_word_ratio(existing) >= self.min_real_word_ratio
                and [_normalize_word(w.word) for w in existing]
                == [_normalize_word(t) for t in tokens]
            ):
                validate_alignment(existing, line)
                return list(existing)
        if transcribed is None:
            audio_path = self._line_audio_path(line)
            if audio_path is not None:
                transcribed = self._transcribe_line(audio_path, line)
        words = self._build_words(line, tokens, transcribed)
        validate_alignment(words, line)
        if self.strict_alignment:
            self._enforce_quality_gate(words)
        if persist:
            if line.id is None:
                raise AlignmentError(f"la línea {line.line_index} no tiene id persistido")
            return self.dialogues.replace_word_timestamps(line.id, words)
        return words

    def _enforce_quality_gate(self, words: Sequence[WordTimestamp]) -> float:
        ratio = real_word_ratio(words)
        if ratio < self.min_real_word_ratio:
            real_count = sum(1 for w in words if _source_value(w.source) in REAL_SOURCES)
            raise AlignmentError(
                "alignment quality gate failed: "
                f"real_word_ratio={ratio:.2f} < {self.min_real_word_ratio:.2f} "
                f"({real_count}/{len(words)} real)"
            )
        return ratio

    # Public alias
    enforce_quality_gate = _enforce_quality_gate

    @staticmethod
    def real_word_ratio(words: Sequence[WordTimestamp]) -> float:  # type: ignore[no-redef]
        return real_word_ratio(words)

    def _build_words(
        self,
        line: DialogueLine,
        tokens: Sequence[str],
        transcribed: Sequence[TranscribedWord] | None,
    ) -> list[WordTimestamp]:
        if not tokens:
            return []
        if not transcribed:
            interpolated = interpolate_words(tokens, line.start_ms, line.end_ms)
            return [word.model_copy(update={"line_id": line.id}) for word in interpolated]
        candidates = _candidate_intervals(tokens, transcribed, line)
        repaired = _repair_intervals(candidates, tokens, line)
        return [word.model_copy(update={"line_id": line.id}) for word in repaired]

    def _line_audio_path(self, line: DialogueLine) -> Path | None:
        if not line.audio_path or not line.audio_path.strip():
            return None
        candidate = Path(line.audio_path)
        if candidate.is_absolute():
            return candidate.expanduser()
        try:
            return self.workspace.resolve_project_path(line.project_id, candidate)
        except (WorkspaceError, PathTraversalError):
            return None

    def _voice_language(self, voice_id: str) -> str | None:
        voice: VoiceProfile | None = self.voices.get(voice_id)
        return voice.language.value if voice is not None else None

    def _load_whisper_model(self) -> Any | None:
        if self._whisper_model is not None:
            return self._whisper_model
        if self._whisper_unavailable or not self.enable_whisper:
            return None
        try:
            model = (
                self.model_factory()
                if self.model_factory is not None
                else self._build_whisper_model()
            )
        except Exception as exc:
            logger.warning(
                "faster-whisper no disponible (model=%s compute=%s device=%s "
                "allow_model_download=%s): %s",
                self.whisper_model_size,
                self.whisper_compute_type,
                self.whisper_device,
                self.allow_model_download,
                exc,
                exc_info=True,
            )
            model = None
        if model is None:
            logger.warning(
                "faster-whisper no disponible; alineacion interpolada (model=%s)",
                self.whisper_model_size,
            )
            self._whisper_unavailable = True
            return None
        self._whisper_model = model
        return model

    def preload_whisper_model(self) -> Any | None:
        """Explicitly warm/load the Whisper model (controlled download)."""

        return self._load_whisper_model()

    warm_up = preload_whisper_model
    warmup = preload_whisper_model

    def _build_whisper_model(self) -> Any | None:
        from faster_whisper import WhisperModel

        return WhisperModel(
            self.whisper_model_size,
            device=self.whisper_device,
            compute_type=self.whisper_compute_type,
            local_files_only=not self.allow_model_download,
        )

    def _trimmed_audio_for_transcription(
        self, audio_path: Path
    ) -> tuple[Path, int, tempfile.TemporaryDirectory | None]:
        """Trim leading/trailing silence via ffmpeg_utils; return (path, leading_ms, tmp)."""

        if not self.trim_silence_enabled:
            return audio_path, 0, None
        leading_ms = _leading_silence_ms(audio_path)
        try:
            temporary = tempfile.TemporaryDirectory(
                prefix="mcp-videos-trim-", dir=str(audio_path.parent)
            )
            trimmed = Path(temporary.name) / "trimmed.wav"
            trim_silence(audio_path, trimmed)
            # Only use the trimmed file when it is a valid, non-empty WAV
            if trimmed.is_file() and get_wav_duration_ms(trimmed) > 0:
                return trimmed, leading_ms, temporary
            temporary.cleanup()
            return audio_path, 0, None
        except Exception as exc:
            logger.warning(
                "no se pudo recortar el silencio de %s (%s); se usara el audio original",
                audio_path,
                exc,
                exc_info=True,
            )
            return audio_path, 0, None

    def _load_audio_16k(self, path: Path) -> Any | None:
        """Decodifica un WAV a float32 mono 16 kHz para faster-whisper.

        Pasar la ruta a ``model.transcribe`` depende de PyAV, cuya version
        instalada rechaza ``metadata_errors`` y haria fallar toda la
        transcripcion (caida silenciosa a interpolado). Decodificar aqui
        con ``wave`` (+ ffmpeg solo si hace falta remuestrear) evita esa
        dependencia de ruta.
        """
        import numpy as np

        source = path
        temporary: tempfile.TemporaryDirectory | None = None
        try:
            with wave.open(str(source), "rb") as handle:
                rate = handle.getframerate()
            if rate != 16000:
                temporary = tempfile.TemporaryDirectory(
                    prefix="mcp-videos-16k-", dir=str(path.parent)
                )
                converted = Path(temporary.name) / "audio16k.wav"
                convert_to_pcm_wav(source, converted, sample_rate=16000, channels=1)
                source = converted
            with wave.open(str(source), "rb") as handle:
                channels = handle.getnchannels()
                if handle.getsampwidth() != 2 or handle.getframerate() != 16000:
                    return None
                raw = handle.readframes(handle.getnframes())
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            if channels > 1:
                samples = samples.reshape(-1, channels).mean(axis=1)
            return np.ascontiguousarray(samples, dtype=np.float32)
        except Exception:
            return None
        finally:
            if temporary is not None:
                temporary.cleanup()

    def _transcribe_line(
        self,
        audio_path: Path,
        line: DialogueLine,
    ) -> Sequence[TranscribedWord] | None:
        if not audio_path.is_file():
            logger.warning("audio de linea no encontrado para alinear: %s", audio_path)
            return None
        language = self._voice_language(line.voice_id)
        trimmed_path, leading_ms, temporary = self._trimmed_audio_for_transcription(audio_path)
        try:
            if self.transcriber is not None:
                try:
                    transcribed = self.transcriber(trimmed_path, language)
                except Exception as exc:
                    logger.warning(
                        "transcriber personalizado fallo para la linea %s: %s",
                        line.line_index,
                        exc,
                        exc_info=True,
                    )
                    return None
                if transcribed is None:
                    return None
                if leading_ms:
                    return [
                        TranscribedWord(
                            word=w.word,
                            start_ms=w.start_ms + leading_ms,
                            end_ms=w.end_ms + leading_ms,
                            confidence=w.confidence,
                            source=_source_value(getattr(w, "source", "whisper")),
                        )
                        for w in transcribed
                    ]
                return transcribed
            model = self._load_whisper_model()
            if model is None:
                return None
            try:
                decoded = self._load_audio_16k(trimmed_path)
                audio_input: Any = decoded if decoded is not None else str(trimmed_path)
                # El audio proviene de sintetizar exactamente este guion: usarlo
                # como initial_prompt adapta el decodificador al vocabulario
                # (nombres, cifras en palabras) sin inventar tiempos, que
                # siguen saliendo del audio. Sin prompt, el ASR funde tokens
                # («A cura» -> «acura», «noventa» -> «90») y la mayoria de
                # palabras caeria a interpolado pese a haber audio real.
                segments, _ = model.transcribe(
                    audio_input,
                    language=language,
                    word_timestamps=True,
                    vad_filter=False,
                    initial_prompt=line.text_content,
                )
                words: list[TranscribedWord] = []
                for segment in segments:
                    for word in getattr(segment, "words", None) or ():
                        words.append(
                            TranscribedWord(
                                word=str(word.word).strip(),
                                start_ms=round(float(word.start) * 1000) + leading_ms,
                                end_ms=round(float(word.end) * 1000) + leading_ms,
                                confidence=min(1.0, max(0.0, float(word.probability))),
                                source="whisper",
                            )
                        )
            except Exception as exc:
                logger.warning(
                    "faster-whisper fallo al transcribir la linea %s: %s",
                    line.line_index,
                    exc,
                    exc_info=True,
                )
                return None
            return words or None
        finally:
            if temporary is not None:
                temporary.cleanup()

    def _write_cues(
        self,
        project_id: str,
        lines: Sequence[DialogueLine],
        words_by_line: Mapping[int, Sequence[WordTimestamp]],
        total_duration_ms: int,
    ) -> Path:
        line_payloads: list[dict[str, object]] = []
        flat_words: list[dict[str, object]] = []
        for line in lines:
            line_words = list(words_by_line.get(line.id or 0, ()))
            word_payloads = [
                {
                    "word_index": word.word_index,
                    "word": word.word,
                    "start_ms": word.start_ms,
                    "end_ms": word.end_ms,
                    "confidence": word.confidence,
                    "source": word.source.value
                    if hasattr(word.source, "value")
                    else str(word.source),
                }
                for word in line_words
            ]
            line_payloads.append(
                {
                    "line_id": line.id,
                    "line_index": line.line_index,
                    "voice_id": line.voice_id,
                    "speaker_label": line.speaker_label,
                    "text_content": line.text_content,
                    "start_ms": line.start_ms,
                    "end_ms": line.end_ms,
                    "audio_path": line.audio_path,
                    "words": word_payloads,
                }
            )
            flat_words.extend(
                {
                    "line_id": line.id,
                    "line_index": line.line_index,
                    **payload,
                }
                for payload in word_payloads
            )
        payload = {
            "project_id": project_id,
            "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "total_duration_ms": total_duration_ms,
            "real_word_ratio": real_word_ratio(
                [word for words in words_by_line.values() for word in words]
            ),
            "lines": line_payloads,
            "words": flat_words,
            "cues": flat_words,
        }
        content = json.dumps(payload, ensure_ascii=False, indent=2)
        return self.workspace.write_project_file(project_id, CUES_FILENAME, content)


def warmup_whisper_model(
    model_size: str | None = None,
    compute_type: str | None = None,
    device: str | None = None,
    *,
    settings: AppSettings | None = None,
) -> dict[str, Any]:
    """Descarga/precarga el modelo faster-whisper en la cache local de HF.

    Con el modelo en disco, :class:`WordAligner` (``local_files_only=True``
    por defecto) encuentra los pesos sin red y produce timestamps
    acusticos reales con ``source='whisper'``.
    """
    from faster_whisper import WhisperModel

    resolved_settings = settings or AppSettings()
    resolved_model = model_size or resolved_settings.whisper_model_size
    resolved_compute = compute_type or resolved_settings.whisper_compute_type
    resolved_device = device or resolved_settings.resolved_device
    WhisperModel(
        resolved_model,
        device=resolved_device,
        compute_type=resolved_compute,
        local_files_only=False,
    )
    return {
        "model": resolved_model,
        "compute_type": resolved_compute,
        "device": resolved_device,
        "loaded": True,
    }


def align_project(
    db: DatabaseManager,
    workspace: WorkspaceManager,
    project_id: str,
    settings: AppSettings | None = None,
    **kwargs: object,
) -> AlignmentResult:
    """Convenience wrapper around :class:`WordAligner`."""

    aligner = WordAligner(db, workspace, settings, **kwargs)
    return aligner.align_project(project_id)


__all__ = [
    "CUES_FILENAME",
    "INTERPOLATED_CONFIDENCE",
    "REAL_SOURCES",
    "AlignmentError",
    "AlignmentResult",
    "TranscribedWord",
    "Transcriber",
    "WordAligner",
    "align_project",
    "alignment_real_word_ratio",
    "compute_real_word_ratio",
    "interpolate_words",
    "real_word_ratio",
    "tokenize_words",
    "validate_alignment",
    "warmup_whisper_model",
]
