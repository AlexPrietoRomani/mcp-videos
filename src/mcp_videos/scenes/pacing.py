"""Pacing semantico de escenas: duracion acotada y detector de freeze.

Una escena larga (> 9000 ms) solo se acepta si su manifiesto declara al
menos dos pasos/beats anclados a palabras, de modo que mientras haya voz
exista cambio visual ligado a lo que se dice. Ademas, cualquier tramo de
frames visualmente identicos que dure >= ``min_freeze_ms`` *con energia de
voz* (intervalos o mascara por frame) se marca como segmento congelado.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

MAX_SCENE_DURATION_MS = 9000
SCENE_PACING_LIMIT_MS = MAX_SCENE_DURATION_MS
DEFAULT_FREEZE_MIN_MS = 1000
MIN_STEPS_FOR_LONG_SCENE = 2


@dataclass(frozen=True)
class PacingIssue:
    """Problema de pacing detectado en una escena."""

    scene_index: int | None
    kind: str  # "duration" | "freeze"
    message: str
    duration_ms: int = 0
    severity: str = "error"  # "error" | "warning"

    @property
    def is_error(self) -> bool:
        return self.severity == "error"


@dataclass(frozen=True)
class FrozenSegment:
    """Tramo de frames identicos consecutivos (congelado) con voz."""

    start_frame: int
    end_frame: int  # exclusivo
    duration_ms: int
    scene_index: int | None = None


@dataclass
class PacingReport:
    """Resultado de validar el pacing semantico de un conjunto de escenas."""

    issues: list[PacingIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[PacingIssue]:
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[PacingIssue]:
        return [issue for issue in self.issues if issue.severity != "error"]

    @property
    def valid(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "issues": [
                {
                    "scene_index": issue.scene_index,
                    "kind": issue.kind,
                    "message": issue.message,
                    "duration_ms": issue.duration_ms,
                    "severity": issue.severity,
                }
                for issue in self.issues
            ],
        }


def _scene_bounds(scene: Any, fallback_index: int) -> tuple[int, int, int]:
    """Extrae (scene_index, start_ms, end_ms) de un Scene, mapping u objeto."""
    if isinstance(scene, Mapping):
        index = int(scene.get("scene_index", fallback_index))
        start = int(scene.get("start_ms", 0))
        if "end_ms" in scene:
            end = int(scene["end_ms"])
        elif "duration_ms" in scene:
            end = start + int(scene["duration_ms"])
        else:
            end = start
        return index, start, end
    index = int(getattr(scene, "scene_index", fallback_index))
    start = int(getattr(scene, "start_ms", 0))
    end_value = getattr(scene, "end_ms", None)
    if end_value is None:
        duration = getattr(scene, "duration_ms", 0)
        end = start + int(duration)
    else:
        end = int(end_value)
    return index, start, end


def _manifest_step_count(manifest: Any) -> int:
    if manifest is None:
        return 0
    if isinstance(manifest, Mapping):
        steps = manifest.get("steps") or []
        return len(list(steps))
    steps = getattr(manifest, "steps", None)
    return len(list(steps)) if steps is not None else 0


def _manifest_for(
    manifests: Any,
    position: int,
    scene_index: int,
) -> Any:
    if manifests is None:
        return None
    if isinstance(manifests, Mapping):
        return manifests.get(scene_index)
    sequence = list(manifests)
    return sequence[position] if position < len(sequence) else None


def split_into_beats(
    duration_ms: int,
    *,
    max_beat_ms: int = MAX_SCENE_DURATION_MS,
    min_beats: int = 1,
) -> list[int]:
    """Divide ``duration_ms`` en beats de <= ``max_beat_ms`` (suma exacta)."""
    if duration_ms <= 0:
        raise ValueError("duration_ms debe ser > 0")
    if max_beat_ms <= 0:
        raise ValueError("max_beat_ms debe ser > 0")
    needed = -(-int(duration_ms) // int(max_beat_ms))
    count = max(int(min_beats), needed, 1)
    base, extra = divmod(int(duration_ms), count)
    return [base + (1 if offset < extra else 0) for offset in range(count)]


def check_scene_durations(
    scenes: Sequence[Any],
    manifests: Any = None,
    *,
    max_duration_ms: int = MAX_SCENE_DURATION_MS,
    severity: str = "error",
) -> list[PacingIssue]:
    """Verifica la duracion recomendada de cada escena (<= 9000 ms).

    Una escena mas larga solo pasa si su manifiesto tiene >= 2 pasos
    (beats dinamicos anclados a palabras). ``severity`` configura si el
    exceso es ``"error"`` o solo ``"warning"``.
    """
    if severity not in {"error", "warning"}:
        raise ValueError("severity debe ser 'error' o 'warning'")
    issues: list[PacingIssue] = []
    for position, scene in enumerate(scenes):
        index, start, end = _scene_bounds(scene, position)
        duration = end - start
        if duration <= max_duration_ms:
            continue
        steps = _manifest_step_count(_manifest_for(manifests, position, index))
        if steps >= MIN_STEPS_FOR_LONG_SCENE:
            continue
        issues.append(
            PacingIssue(
                scene_index=index,
                kind="duration",
                message=(
                    f"escena {index}: duracion {duration} ms supera "
                    f"{max_duration_ms} ms sin beats suficientes "
                    f"(steps={steps}, se requieren >= {MIN_STEPS_FOR_LONG_SCENE})"
                ),
                duration_ms=int(duration),
                severity=severity,
            )
        )
    return issues


def _voice_in_run(
    run_start: int,
    run_end: int,
    *,
    voice_active: Sequence[bool] | None,
    voice_intervals_ms: Sequence[tuple[int, int]] | None,
    fps: int,
    frame_offset_ms: int,
) -> bool:
    if voice_active is not None:
        return any(bool(voice_active[i]) for i in range(run_start, min(run_end, len(voice_active))))
    if voice_intervals_ms is not None:
        for frame in range(run_start, run_end):
            time_ms = frame_offset_ms + (frame * 1000 // max(1, fps))
            if any(start <= time_ms < end for start, end in voice_intervals_ms):
                return True
        return False
    return True


def detect_frozen_segments(
    frame_signatures: Sequence[Any],
    *,
    fps: int,
    voice_active: Sequence[bool] | None = None,
    voice_intervals_ms: Sequence[tuple[int, int]] | None = None,
    min_freeze_ms: int = DEFAULT_FREEZE_MIN_MS,
    scene_index: int | None = None,
    frame_offset_ms: int = 0,
    frame_start: int = 0,
) -> list[FrozenSegment]:
    """Detecta tramos de frames identicos prolongados (freeze con voz).

    ``frame_signatures`` son hashes/bytes comparables por frame. Si se
    aporta voz (mascara por frame o intervalos en ms), solo se reportan
    los freezes que solapan voz; sin voz, cualquier freeze prolongado.
    """
    if fps <= 0:
        raise ValueError("fps debe ser > 0")
    if min_freeze_ms < 0:
        raise ValueError("min_freeze_ms debe ser >= 0")
    signatures = list(frame_signatures)
    segments: list[FrozenSegment] = []
    if not signatures:
        return segments
    run_start = 0
    for index in range(1, len(signatures) + 1):
        if index < len(signatures) and signatures[index] == signatures[run_start]:
            continue
        run_end = index  # exclusivo
        run_frames = run_end - run_start
        duration_ms = run_frames * 1000 // fps
        if duration_ms >= min_freeze_ms and _voice_in_run(
            run_start,
            run_end,
            voice_active=voice_active,
            voice_intervals_ms=voice_intervals_ms,
            fps=fps,
            frame_offset_ms=frame_offset_ms,
        ):
            segments.append(
                FrozenSegment(
                    start_frame=int(frame_start + run_start),
                    end_frame=int(frame_start + run_end),
                    duration_ms=int(duration_ms),
                    scene_index=scene_index,
                )
            )
        run_start = index
    return segments


def _signatures_for(
    by_scene: Any,
    position: int,
    scene_index: int,
) -> Sequence[Any] | None:
    if by_scene is None:
        return None
    if isinstance(by_scene, Mapping):
        value = by_scene.get(scene_index)
        return list(value) if value is not None else None
    sequence = list(by_scene)
    value = sequence[position] if position < len(sequence) else None
    return list(value) if value is not None else None


def validate_pacing(
    scenes: Sequence[Any],
    manifests: Any = None,
    *,
    max_duration_ms: int = MAX_SCENE_DURATION_MS,
    duration_severity: str = "error",
    frame_signatures_by_scene: Any = None,
    fps: int = 30,
    voice_active_by_scene: Any = None,
    voice_intervals_ms: Sequence[tuple[int, int]] | None = None,
    min_freeze_ms: int = DEFAULT_FREEZE_MIN_MS,
    freeze_severity: str = "error",
) -> PacingReport:
    """Valida duraciones (<= 9 s o beats) y freezes ligados a voz."""
    if freeze_severity not in {"error", "warning"}:
        raise ValueError("freeze_severity debe ser 'error' o 'warning'")
    issues = check_scene_durations(
        scenes,
        manifests,
        max_duration_ms=max_duration_ms,
        severity=duration_severity,
    )
    if frame_signatures_by_scene is not None:
        for position, scene in enumerate(scenes):
            index, start, _end = _scene_bounds(scene, position)
            signatures = _signatures_for(frame_signatures_by_scene, position, index)
            if not signatures:
                continue
            voice_active = _signatures_for(voice_active_by_scene, position, index)
            segments = detect_frozen_segments(
                signatures,
                fps=fps,
                voice_active=[bool(v) for v in voice_active] if voice_active else None,
                voice_intervals_ms=voice_intervals_ms,
                min_freeze_ms=min_freeze_ms,
                scene_index=index,
                frame_offset_ms=start,
            )
            for segment in segments:
                issues.append(
                    PacingIssue(
                        scene_index=index,
                        kind="freeze",
                        message=(
                            f"escena {index}: freeze de {segment.duration_ms} ms "
                            f"con voz (frames {segment.start_frame}-{segment.end_frame})"
                        ),
                        duration_ms=segment.duration_ms,
                        severity=freeze_severity,
                    )
                )
    return PacingReport(issues=issues)


# Alias legible en el contrato de la tarea.
validate_scene_pacing = validate_pacing

__all__ = [
    "DEFAULT_FREEZE_MIN_MS",
    "MAX_SCENE_DURATION_MS",
    "MIN_STEPS_FOR_LONG_SCENE",
    "SCENE_PACING_LIMIT_MS",
    "FrozenSegment",
    "PacingIssue",
    "PacingReport",
    "check_scene_durations",
    "detect_frozen_segments",
    "split_into_beats",
    "validate_pacing",
    "validate_scene_pacing",
]
