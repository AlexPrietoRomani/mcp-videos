"""Verificacion post-render: ffprobe + pacing semantico ligado a voz (SF7.3).

Capa de humo barata sobre el MP4 ya codificado: metadatos ffprobe
(``nb_frames``/duracion/codecs) y el pacing de ``scenes.pacing`` (escenas
<= 9000 ms o con beats, sin freezes en tramos con voz).
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp_videos.scenes.pacing import PacingReport, validate_pacing

MAX_AV_DURATION_DRIFT_S = 0.75


@dataclass
class RenderQAReport:
    """Informe de QA post-render con errores accionables."""

    probe: dict[str, Any] = field(default_factory=dict)
    pacing: PacingReport | None = None
    errors: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.errors and (self.pacing is None or self.pacing.valid)

    @property
    def summary(self) -> dict[str, Any]:
        return summarize_probe(self.probe)

    def as_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": list(self.errors),
            "probe": self.summary,
            "pacing": self.pacing.as_dict() if self.pacing is not None else None,
        }


def probe_video(path: Path | str, *, ffprobe_binary: str = "ffprobe") -> dict[str, Any]:
    """Ejecuta ffprobe y devuelve su JSON (``{}`` si no se puede)."""
    target = Path(path)
    if not target.is_file():
        return {}
    completed = subprocess.run(
        [
            ffprobe_binary,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(target),
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    if completed.returncode != 0 or not completed.stdout.strip():
        return {}
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _stream(probe: dict[str, Any], codec_type: str) -> dict[str, Any]:
    for stream in probe.get("streams") or []:
        if isinstance(stream, dict) and stream.get("codec_type") == codec_type:
            return stream
    return {}


def _fps_of(stream: dict[str, Any]) -> float:
    text = str(stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "0/1")
    numerator, _, denominator = text.partition("/")
    try:
        return float(numerator) / float(denominator or "1")
    except (ValueError, ZeroDivisionError):
        return 0.0


def _stream_duration_s(stream: dict[str, Any]) -> float | None:
    try:
        value = float(stream.get("duration") or 0)
    except (TypeError, ValueError):
        return None
    return value or None


def summarize_probe(probe: dict[str, Any]) -> dict[str, Any]:
    """Resume un JSON de ffprobe en campos comprobables (puro, sin IO)."""
    video = _stream(probe, "video")
    audio = _stream(probe, "audio")
    fmt = probe.get("format") if isinstance(probe.get("format"), dict) else {}
    nb_frames: int | None = None
    raw_frames = video.get("nb_frames")
    if raw_frames is not None:
        try:
            nb_frames = int(raw_frames)
        except (TypeError, ValueError):
            nb_frames = None
    duration_s: float | None = None
    try:
        duration_s = float(fmt.get("duration") or video.get("duration") or 0) or None
    except (TypeError, ValueError):
        duration_s = None
    if nb_frames is None and duration_s and _fps_of(video):
        nb_frames = round(duration_s * _fps_of(video))
    return {
        "video_codec": video.get("codec_name"),
        "audio_codec": audio.get("codec_name"),
        "width": video.get("width"),
        "height": video.get("height"),
        "fps": _fps_of(video) if video else 0.0,
        "nb_frames": nb_frames,
        "duration_s": duration_s,
        "video_duration_s": _stream_duration_s(video),
        "audio_duration_s": _stream_duration_s(audio),
        "has_video": bool(video),
        "has_audio": bool(audio),
    }


def qa_rendered_video(
    path: Path | str,
    scenes: Sequence[Any] = (),
    manifests: Any = None,
    *,
    expected_frames: int | None = None,
    ffprobe_binary: str = "ffprobe",
    **pacing_kwargs: Any,
) -> RenderQAReport:
    """Verifica el MP4 con ffprobe y el pacing semantico de las escenas."""
    errors: list[str] = []
    probe = probe_video(path, ffprobe_binary=ffprobe_binary)
    if not probe:
        errors.append(f"qa: ffprobe no pudo leer {path}")
        summary: dict[str, Any] = summarize_probe(probe)
    else:
        summary = summarize_probe(probe)
        if not summary["has_video"]:
            errors.append("qa: el MP4 no tiene stream de video")
        if not summary["has_audio"]:
            errors.append("qa: el MP4 no tiene stream de audio")
        if expected_frames is not None and summary["nb_frames"] != expected_frames:
            errors.append(f"qa: nb_frames={summary['nb_frames']} != esperado {expected_frames}")
        video_duration = summary.get("video_duration_s")
        audio_duration = summary.get("audio_duration_s")
        if (
            isinstance(video_duration, float)
            and isinstance(audio_duration, float)
            and abs(video_duration - audio_duration) > MAX_AV_DURATION_DRIFT_S
        ):
            errors.append(
                "qa: duraciones audio/video desincronizadas "
                f"(video={video_duration:.3f}s, audio={audio_duration:.3f}s); "
                "posible cola de audio cortada por -frames:v"
            )
    pacing = validate_pacing(scenes, manifests, **pacing_kwargs) if scenes else None
    if pacing is not None:
        errors.extend(issue.message for issue in pacing.errors)
    return RenderQAReport(probe=probe, pacing=pacing, errors=errors)


__all__ = [
    "RenderQAReport",
    "probe_video",
    "qa_rendered_video",
    "summarize_probe",
]
