"""Deterministic frame-by-frame rendering from validated HTML scenes to MP4."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import wave
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from playwright.sync_api import Browser, Playwright, sync_playwright
from playwright.sync_api import Error as PlaywrightError

from mcp_videos.config import AppSettings
from mcp_videos.core.models import (
    Project,
    ProjectStatus,
    RenderJob,
    RenderStatus,
    Scene,
    ValidationStatus,
    WordTimestamp,
    frame_to_time_ms,
    total_frames_for_duration,
    validate_scenes_timeline_coverage,
)
from mcp_videos.core.workspace import WorkspaceManager
from mcp_videos.db.connection import DatabaseManager
from mcp_videos.db.repositories import (
    DialogueRepository,
    ProjectRepository,
    RenderJobRepository,
    SceneRepository,
)
from mcp_videos.render.subtitles import generate_ass_subtitles

SUBTITLES_FILENAME = "subtitles.ass"
DEFAULT_FALLBACK_CHROMIUM_PATH = Path("/usr/bin/chromium")
FALLBACK_CHROMIUM_BINARIES = (
    "chromium",
    "chromium-browser",
    "google-chrome",
    "google-chrome-stable",
    "chrome",
)
DEFAULT_AUDIO_BITRATE = "192k"
DEFAULT_PAGE_LOAD_TIMEOUT_MS = 30_000
DEFAULT_FFMPEG_TIMEOUT_S = 600.0
ProgressCallback = Callable[[int], None]
RENDER_MODE_CSS = (
    ".word-cue, .word-cues, .cue, .cues, .caption-card, .caption-words, "
    "[data-preview-only] { display: none !important; }"
)
SUPPORTED_IMAGE_FORMATS = ("png", "jpeg")
DEFAULT_JPEG_QUALITY = 92
MAX_PARALLEL_WORKERS = 4
DEFAULT_PROGRESS_INTERVAL_S = 1.0
RENDER_MODE_CLASS = "render-mode"
RENDER_MODE_ATTRIBUTE = "data-render-mode"


class RenderEngineError(RuntimeError):
    """Raised when the deterministic render pipeline cannot complete."""


class SceneNotValidatedError(RenderEngineError):
    """Raised when one or more scenes did not pass the validation gate."""

    def __init__(self, message: str, *, scene_indexes: Sequence[int] = ()) -> None:
        super().__init__(message)
        self.scene_indexes = tuple(scene_indexes)


@dataclass(frozen=True)
class RenderOptions:
    """Opciones de captura Chromium configurables para un render (SF7.3).

    ``image_format='jpeg'`` captura en JPEG (``jpeg_quality``, por defecto
    92) y alimenta FFmpeg ``image2pipe`` con ``-vcodec mjpeg``; el defecto
    compatible sigue siendo ``'png'`` sin perdida. ``parallel_workers``
    (1..4) captura rangos contiguos de escenas en paralelo manteniendo el
    orden determinista exacto de frames hacia FFmpeg.
    ``progress_interval_s`` limita el flush de progreso en SQLite.
    """

    image_format: str = "png"
    jpeg_quality: int = DEFAULT_JPEG_QUALITY
    parallel_workers: int = 1
    progress_interval_s: float = DEFAULT_PROGRESS_INTERVAL_S

    def __post_init__(self) -> None:
        if self.image_format not in SUPPORTED_IMAGE_FORMATS:
            raise ValueError("image_format debe ser 'png' o 'jpeg'")
        if isinstance(self.jpeg_quality, bool) or not (1 <= int(self.jpeg_quality) <= 100):
            raise ValueError("jpeg_quality debe estar entre 1 y 100")
        if isinstance(self.parallel_workers, bool) or not (
            1 <= int(self.parallel_workers) <= MAX_PARALLEL_WORKERS
        ):
            raise ValueError(f"parallel_workers debe estar entre 1 y {MAX_PARALLEL_WORKERS}")
        if float(self.progress_interval_s) < 0:
            raise ValueError("progress_interval_s debe ser >= 0")

    @property
    def screenshot_format(self) -> str:
        """Alias historico de ``image_format`` (nombre previo de la opcion)."""
        return self.image_format


class ProgressThrottler:
    """Limita los callbacks de progreso a uno por ``interval_s`` (SF7.3).

    El primer valor siempre se emite, despues como maximo uno cada
    ``interval_s`` segundos, y el valor final (``total_frames``, 100 %)
    siempre. :meth:`flush` fuerza la emision si el valor cambio.
    """

    def __init__(
        self,
        callback: ProgressCallback,
        *,
        total_frames: int,
        interval_s: float = DEFAULT_PROGRESS_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if total_frames <= 0:
            raise ValueError("total_frames debe ser > 0")
        if float(interval_s) < 0:
            raise ValueError("interval_s debe ser >= 0")
        self._callback = callback
        self.total_frames = int(total_frames)
        self.interval_s = float(interval_s)
        self._clock = clock
        self._last_flush_at: float | None = None
        self._last_value: int | None = None
        self.flush_count = 0

    def __call__(self, rendered_frames: int) -> bool:
        """Emite el progreso si toca (devuelve ``True`` si se emitio)."""
        now = self._clock()
        is_final = rendered_frames >= self.total_frames
        due = (
            is_final
            or self._last_flush_at is None
            or (now - self._last_flush_at) >= self.interval_s
        )
        if not due:
            return False
        return self._emit(rendered_frames, now)

    def flush(self, rendered_frames: int) -> bool:
        """Fuerza la emision salvo que ese valor ya se haya emitido."""
        if rendered_frames == self._last_value:
            return False
        return self._emit(rendered_frames, self._clock())

    def _emit(self, rendered_frames: int, now: float) -> bool:
        self._callback(int(rendered_frames))
        self._last_flush_at = now
        self._last_value = int(rendered_frames)
        self.flush_count += 1
        return True


# Alias descriptivo usado por la tarea SF7.3 (throttle de progreso 1/s).
ThrottledProgressCallback = ProgressThrottler


def partition_scene_indexes(counts: Sequence[int], workers: int) -> list[list[int]]:
    """Parte posiciones de escena en grupos contiguos balanceados por frames.

    Devuelve como maximo ``workers`` grupos contiguos (en orden) que cubren
    cada posicion exactamente una vez.
    """
    if workers < 1:
        raise ValueError("workers debe ser >= 1")
    positions = list(range(len(counts)))
    if not positions or workers == 1 or len(positions) == 1:
        return [positions] if positions else []
    effective = min(int(workers), len(positions))
    total = sum(int(c) for c in counts)
    target = -(-total // effective)  # ceil sin flotantes
    groups: list[list[int]] = []
    current: list[int] = []
    current_frames = 0
    for position in positions:
        remaining_groups = effective - len(groups) - 1
        remaining_positions = len(positions) - position
        if (
            current
            and len(groups) < effective - 1
            and current_frames >= target
            and remaining_positions > remaining_groups
        ):
            groups.append(current)
            current = []
            current_frames = 0
        current.append(position)
        current_frames += int(counts[position])
    if current:
        groups.append(current)
    return groups


def scene_frame_ranges(
    project: Project,
    scenes: Sequence[Scene],
    total_frames: int,
) -> list[tuple[Scene, int, int]]:
    """Devuelve ``(escena, primer_frame, frame_excluido)`` por escena, en orden."""
    if not scenes:
        raise RenderEngineError("no hay escenas para capturar")
    ranges: list[tuple[Scene, int, int]] = []
    scene_position = 0
    range_start = 0
    for frame_index in range(total_frames):
        time_ms = frame_to_time_ms(frame_index, project.fps)
        while scene_position + 1 < len(scenes) and time_ms >= scenes[scene_position].end_ms:
            ranges.append((scenes[scene_position], range_start, frame_index))
            scene_position += 1
            range_start = frame_index
        scene = scenes[scene_position]
        is_last_scene = scene_position == len(scenes) - 1
        if not scene.start_ms <= time_ms < scene.end_ms and not (
            is_last_scene and time_ms >= scene.end_ms
        ):
            # Solo la ultima escena puede sobrepasar su fin: absorbe los
            # frames extra cuando el master real dura mas que el total en
            # DB, en lugar de truncar el audio con -frames:v.
            raise RenderEngineError(
                f"el frame {frame_index} ({time_ms} ms) queda fuera de la "
                f"escena {scene.scene_index}"
            )
    ranges.append((scenes[scene_position], range_start, total_frames))
    return ranges


@dataclass(frozen=True)
class RenderResult:
    """Summary of a completed deterministic render."""

    job: RenderJob
    output_path: Path
    subtitles_path: Path | None
    total_frames: int
    rendered_frames: int
    image_format: str = "png"
    parallel_workers: int = 1
    effective_duration_ms: int | None = None
    master_duration_ms: int | None = None


def apply_render_mode_to_page(page: object) -> None:
    """Oculta cues/timecode de preview en una pagina capturada para MP4.

    Marca ``html``/``body`` con la clase ``render-mode`` y el atributo
    ``data-render-mode="mp4"``, e inyecta el CSS que oculta
    ``.word-cue``/``.word-cues``/``.caption-card``/``[data-preview-only]``:
    en el MP4 solo queda la capa ASS quemada en la banda segura, mientras
    que en el Preview Web los cues siguen visibles e interactivos.
    """

    evaluate = getattr(page, "evaluate", None)
    if callable(evaluate):
        evaluate(
            "() => {"
            "document.documentElement.classList.add('render-mode');"
            "if (document.body) {"
            "document.body.classList.add('render-mode');"
            "document.body.setAttribute('data-render-mode', 'mp4');"
            "}}"
        )
    add_style_tag = getattr(page, "add_style_tag", None)
    if callable(add_style_tag):
        try:
            add_style_tag(content=RENDER_MODE_CSS)
            return
        except Exception:
            pass
    if callable(evaluate):
        evaluate(
            "(css) => {"
            "const style = document.createElement('style');"
            "style.setAttribute('data-mcp-render-mode', '1');"
            "style.textContent = css;"
            "document.head.appendChild(style);"
            "}",
            RENDER_MODE_CSS,
        )


logger = logging.getLogger(__name__)


def _escape_filter_path(path: Path) -> str:
    posix_path = path.as_posix()
    escaped = posix_path.replace(":", "\\:").replace("'", "\\'")
    return f"'{escaped}'"


@functools.lru_cache(maxsize=8)
def _ffmpeg_supports_ass_filter(ffmpeg_bin: str) -> bool:
    """Comprueba si el binario de FFmpeg soporta el filtro 'ass' (libass).

    Ejecuta `ffmpeg -hide_banner -filters` y verifica si el filtro ass está presente.
    Si el binario no existe o la ejecución falla, devuelve False sin lanzar excepciones.
    """
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return bool(re.search(r"\bass\b", proc.stdout))
    except (OSError, subprocess.SubprocessError):
        return False


class DeterministicRenderEngine:
    """Execute Flow 6: capture validated scenes at a constant frame rate and mux MP4."""

    def __init__(
        self,
        db: DatabaseManager,
        workspace: WorkspaceManager,
        settings: AppSettings | None = None,
        *,
        ffmpeg_binary: str | None = None,
        chromium_executable_path: str | Path | None = None,
        fallback_chromium_path: str | Path | None = DEFAULT_FALLBACK_CHROMIUM_PATH,
        screenshot_format: str | None = None,
        image_format: str | None = None,
        jpeg_quality: int | None = None,
        parallel_workers: int | None = None,
        progress_interval_s: float | None = None,
        render_options: RenderOptions | None = None,
        job_repository: RenderJobRepository | None = None,
    ) -> None:
        self.db = db
        self.workspace = workspace
        self.settings = settings or AppSettings()
        self._settings = self.settings
        self.ffmpeg_binary = ffmpeg_binary or os.environ.get("FFMPEG_BINARY", "ffmpeg")
        self.chromium_executable_path = (
            str(chromium_executable_path) if chromium_executable_path is not None else None
        )
        self.fallback_chromium_path = (
            str(fallback_chromium_path) if fallback_chromium_path is not None else None
        )
        self.render_options = self._resolve_render_options(
            render_options=render_options,
            screenshot_format=screenshot_format,
            image_format=image_format,
            jpeg_quality=jpeg_quality,
            parallel_workers=parallel_workers,
            progress_interval_s=progress_interval_s,
        )
        # Compatibilidad: screenshot_format era el nombre previo de la opcion.
        self.screenshot_format = self.render_options.image_format
        self.image_format = self.render_options.image_format
        self.jpeg_quality = self.render_options.jpeg_quality
        self.parallel_workers = self.render_options.parallel_workers
        self.progress_interval_s = self.render_options.progress_interval_s
        self.last_capture_stats: dict[str, float] | None = None
        self.projects = ProjectRepository(db)
        self.scenes = SceneRepository(db)
        self.dialogues = DialogueRepository(db)
        self.jobs = job_repository or RenderJobRepository(db)

    def _resolve_render_options(
        self,
        *,
        render_options: RenderOptions | None = None,
        screenshot_format: str | None = None,
        image_format: str | None = None,
        jpeg_quality: int | None = None,
        parallel_workers: int | None = None,
        progress_interval_s: float | None = None,
    ) -> RenderOptions:
        """Combina ``RenderOptions`` + kwargs explicitos + ``AppSettings``."""
        if (
            screenshot_format is not None
            and image_format is not None
            and screenshot_format != image_format
        ):
            raise ValueError(
                "screenshot_format e image_format no pueden diferir: "
                f"{screenshot_format!r} != {image_format!r}"
            )
        chosen_format = image_format or screenshot_format
        base = render_options
        if base is None:
            base = RenderOptions(
                image_format=str(getattr(self.settings, "render_image_format", "png")),
                jpeg_quality=int(getattr(self.settings, "render_jpeg_quality", 92)),
                parallel_workers=int(getattr(self.settings, "render_parallel_workers", 1)),
                progress_interval_s=float(
                    getattr(self.settings, "render_progress_interval_s", 1.0)
                ),
            )
        return RenderOptions(
            image_format=chosen_format or base.image_format,
            jpeg_quality=base.jpeg_quality if jpeg_quality is None else int(jpeg_quality),
            parallel_workers=(
                base.parallel_workers if parallel_workers is None else int(parallel_workers)
            ),
            progress_interval_s=(
                base.progress_interval_s
                if progress_interval_s is None
                else float(progress_interval_s)
            ),
        )

    def _effective_options(
        self,
        *,
        image_format: str | None = None,
        jpeg_quality: int | None = None,
        parallel_workers: int | None = None,
        progress_interval_s: float | None = None,
    ) -> RenderOptions:
        """Opciones efectivas de una llamada (sobrescriben las del motor)."""
        return self._resolve_render_options(
            render_options=self.render_options,
            image_format=image_format,
            jpeg_quality=jpeg_quality,
            parallel_workers=parallel_workers,
            progress_interval_s=progress_interval_s,
        )

    def subtitles_path(self, project_id: str) -> Path:
        """Return the canonical ASS subtitle path inside the project workspace."""

        self.workspace.project_dir(project_id)
        return self.workspace.output_dir(project_id) / SUBTITLES_FILENAME

    def generate_subtitles(
        self,
        project: Project | str,
        words: Sequence[WordTimestamp] | None = None,
        *,
        safe_band_bottom_px: int | None = None,
    ) -> Path:
        """Generate the project ``subtitles.ass`` from persisted word timestamps."""

        resolved = self._resolve_project(project)
        if resolved.total_duration_ms <= 0:
            raise RenderEngineError("el proyecto no tiene una duración de audio válida")
        if words is None:
            words = self.dialogues.word_timestamps_in_window(
                0,
                resolved.total_duration_ms,
                project_id=resolved.id,
            )
        return generate_ass_subtitles(
            list(words),
            resolved.width,
            resolved.height,
            self.subtitles_path(resolved.id),
            safe_band_bottom_px=safe_band_bottom_px,
        )

    def validate_scene_preconditions(
        self,
        project: Project,
        scenes: Sequence[Scene],
    ) -> tuple[Scene, ...]:
        """Ensure every scene is valid and continuously covers the project timeline."""

        ordered = tuple(sorted(scenes, key=lambda scene: scene.scene_index))
        invalid = [
            scene.scene_index
            for scene in ordered
            if scene.validation_status != ValidationStatus.VALID
        ]
        if invalid:
            raise SceneNotValidatedError(
                "las escenas deben estar validadas antes de renderizar: "
                f"índices no válidos {invalid}",
                scene_indexes=invalid,
            )

        for scene in ordered:
            if scene.project_id != project.id:
                raise RenderEngineError(
                    f"la escena {scene.scene_index} pertenece a {scene.project_id!r}, "
                    f"no a {project.id!r}"
                )

        validate_scenes_timeline_coverage(ordered, project.total_duration_ms)

        for scene in ordered:
            html_path = self._resolve_scene_html(project, scene)
            if not html_path.is_file():
                raise RenderEngineError(
                    f"no existe el HTML de la escena {scene.scene_index}: {html_path}"
                )
            expected_hash = scene.html_sha256
            if expected_hash:
                actual_hash = hashlib.sha256(html_path.read_bytes()).hexdigest()
                if actual_hash != expected_hash:
                    raise RenderEngineError(
                        f"html_sha256 no coincide en la escena {scene.scene_index}: "
                        f"esperado {expected_hash}, recibido {actual_hash}"
                    )
        return ordered

    def build_ffmpeg_command(
        self,
        project: Project,
        master_audio_path: Path | str,
        output_path: Path | str,
        *,
        burn_subtitles: bool = True,
        subtitles_path: Path | str | None = None,
        total_frames: int | None = None,
        image_format: str | None = None,
    ) -> list[str]:
        """Build the FFmpeg invocation used to mux captured frames and master audio."""

        if total_frames is None:
            total_frames = total_frames_for_duration(project.total_duration_ms, project.fps)
        if total_frames <= 0:
            raise ValueError("total_frames debe ser mayor que 0")

        command = [
            self.ffmpeg_binary,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "image2pipe",
            "-framerate",
            str(project.fps),
        ]
        resolved_format = image_format or self.image_format
        if resolved_format not in SUPPORTED_IMAGE_FORMATS:
            raise ValueError("image_format debe ser 'png' o 'jpeg'")
        if resolved_format == "jpeg":
            # Frames JPEG por pipe: el demuxer image2pipe necesita mjpeg.
            command.extend(["-vcodec", "mjpeg"])
        command.extend(
            [
                "-i",
                "-",
                "-i",
                str(master_audio_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                str(self.settings.ffmpeg_crf),
                "-pix_fmt",
                "yuv420p",
            ]
        )

        if burn_subtitles:
            if subtitles_path is None:
                raise ValueError("subtitles_path es obligatorio cuando burn_subtitles=True")
            command.extend(["-vf", f"ass={_escape_filter_path(Path(subtitles_path))}"])

        command.extend(
            [
                "-c:a",
                "aac",
                "-b:a",
                DEFAULT_AUDIO_BITRATE,
                "-frames:v",
                str(total_frames),
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )
        return command

    def render_project(
        self,
        project: Project | str,
        scenes: Sequence[Scene] | None = None,
        master_audio_path: Path | str | None = None,
        *,
        burn_subtitles: bool | None = None,
        words: Sequence[WordTimestamp] | None = None,
        image_format: str | None = None,
        jpeg_quality: int | None = None,
        parallel_workers: int | None = None,
        progress_interval_s: float | None = None,
    ) -> RenderResult:
        """Render every scene into ``output/final.mp4`` and persist the render job."""

        effective = self._effective_options(
            image_format=image_format,
            jpeg_quality=jpeg_quality,
            parallel_workers=parallel_workers,
            progress_interval_s=progress_interval_s,
        )
        resolved = self._resolve_project(project)
        project_scenes = self.validate_scene_preconditions(
            resolved,
            scenes if scenes is not None else self.scenes.list_by_project(resolved.id),
        )
        self._validate_frame_dimensions(resolved)
        master_path = self._resolve_master_audio(resolved, master_audio_path)
        master_duration_ms = self._measure_audio_duration_ms(master_path)
        # La duracion efectiva sale MAX(total en DB, master real en disco):
        # si el WAV maestro durara mas que el total persistido, derivar los
        # frames solo de la DB haria que `-frames:v` cortara la cola del
        # audio en el MP4. Extender frames nunca corta la narracion.
        effective_duration_ms = max(resolved.total_duration_ms, master_duration_ms or 0)
        if master_duration_ms is not None and master_duration_ms > resolved.total_duration_ms:
            logger.warning(
                "el audio maestro dura %s ms pero el proyecto registra %s ms; "
                "se extienden los frames al master real para no cortar la cola",
                master_duration_ms,
                resolved.total_duration_ms,
            )
        total_frames = total_frames_for_duration(effective_duration_ms, resolved.fps)
        should_burn_subtitles = True if burn_subtitles is None else bool(burn_subtitles)
        if should_burn_subtitles and not _ffmpeg_supports_ass_filter(self.ffmpeg_binary):
            logger.warning(
                "El binario FFmpeg %r no incluye soporte libass (filtro 'ass'). "
                "Se omitirá el quemado de subtítulos ASS en el contenedor de video "
                "(los subtítulos ya se renderizan en el DOM de la escena).",
                self.ffmpeg_binary,
            )
            should_burn_subtitles = False

        job = RenderJob(
            project_id=resolved.id,
            status=RenderStatus.QUEUED,
            total_frames=total_frames,
            burn_subtitles=should_burn_subtitles,
        )
        job = self.jobs.create(job)
        output_path = self.workspace.final_mp4_path(resolved.id)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_output = output_path.with_name(f".{output_path.name}.{job.id}.tmp.mp4")
        subtitles_path: Path | None = None
        process: subprocess.Popen[bytes] | None = None
        stderr_chunks: list[bytes] = []
        stderr_reader: threading.Thread | None = None

        try:
            self.jobs.update_progress(job.id, 0, status=RenderStatus.RUNNING)

            if should_burn_subtitles:
                subtitles_path = self.generate_subtitles(resolved, words)

            command = self.build_ffmpeg_command(
                resolved,
                master_path,
                temporary_output,
                burn_subtitles=should_burn_subtitles,
                subtitles_path=subtitles_path,
                total_frames=total_frames,
                image_format=effective.image_format,
            )
            process = self._start_ffmpeg(command)
            assert process.stdin is not None
            # Drain stderr concurrently from the moment FFmpeg starts so a
            # full pipe (>64 KiB) can never deadlock stdin/stdout or defeat
            # the wait(timeout=...) below.
            stderr_chunks, stderr_reader = self._start_stderr_thread(process)

            # Throttle SQLite: como maximo un flush por segundo y el final.
            throttler = ProgressThrottler(
                lambda rendered: self.jobs.update_progress(job.id, rendered),
                total_frames=total_frames,
                interval_s=effective.progress_interval_s,
            )
            self._capture_frames(
                resolved,
                project_scenes,
                process.stdin,
                total_frames,
                throttler,
                hide_preview_overlays=should_burn_subtitles,
                image_format=effective.image_format,
                jpeg_quality=effective.jpeg_quality,
                parallel_workers=effective.parallel_workers,
            )
            throttler.flush(total_frames)
            process.stdin.close()
            returncode = process.wait(timeout=DEFAULT_FFMPEG_TIMEOUT_S)
            if stderr_reader is not None:
                stderr_reader.join(timeout=5)
            stderr = self._join_stderr_chunks(stderr_chunks, process)
            if returncode != 0:
                raise RenderEngineError(
                    f"FFmpeg falló con código {returncode}: {stderr.strip()[-1200:]}"
                )

            os.replace(temporary_output, output_path)
            relative_output = self.workspace.relative_project_path(
                resolved.id,
                output_path,
            )
            completed_job = self.jobs.complete(job.id, relative_output)
            self.projects.update_status(resolved.id, ProjectStatus.RENDERED)
            return RenderResult(
                job=completed_job,
                output_path=output_path,
                subtitles_path=subtitles_path,
                total_frames=total_frames,
                rendered_frames=total_frames,
                image_format=effective.image_format,
                parallel_workers=effective.parallel_workers,
                effective_duration_ms=effective_duration_ms,
                master_duration_ms=master_duration_ms,
            )
        except (BrokenPipeError, OSError) as exc:
            stderr_detail = ""
            if process is not None:
                with contextlib.suppress(Exception):
                    if process.stdin and not process.stdin.closed:
                        process.stdin.close()
                with contextlib.suppress(subprocess.TimeoutExpired, Exception):
                    process.wait(timeout=5.0)
                if stderr_reader is not None:
                    stderr_reader.join(timeout=2)
                stderr_detail = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
                if not stderr_detail:
                    stderr_detail = self._read_process_stderr(process).strip()
                self._abort_process(process)
            elif stderr_reader is not None:
                stderr_reader.join(timeout=2)
            with contextlib.suppress(FileNotFoundError):
                temporary_output.unlink()
            error_message = (
                f"FFmpeg cerró su stdin prematuramente: {stderr_detail[-1200:]}"
                if stderr_detail
                else "FFmpeg cerró su stdin antes de terminar la captura"
            )
            with contextlib.suppress(Exception):
                self.jobs.fail(job.id, error_message)
            with contextlib.suppress(Exception):
                self.projects.update_status(resolved.id, ProjectStatus.FAILED)
            raise RenderEngineError(error_message) from exc
        except Exception as exc:
            stderr_detail = ""
            if process is not None:
                with contextlib.suppress(Exception):
                    if process.stdin and not process.stdin.closed:
                        process.stdin.close()
                with contextlib.suppress(subprocess.TimeoutExpired, Exception):
                    process.wait(timeout=5.0)
                stderr_detail = self._read_process_stderr(process).strip()
                self._abort_process(process)
            with contextlib.suppress(FileNotFoundError):
                temporary_output.unlink()
            error_message = str(exc)
            if stderr_detail and (
                "BrokenPipe" in type(exc).__name__
                or "BrokenPipe" in error_message
                or "stdin" in error_message
            ):
                error_message = f"FFmpeg cerró su stdin prematuramente: {stderr_detail[-1200:]}"
                exc = RenderEngineError(error_message)
            with contextlib.suppress(Exception):
                self.jobs.fail(job.id, error_message)
            with contextlib.suppress(Exception):
                self.projects.update_status(resolved.id, ProjectStatus.FAILED)
            if isinstance(exc, (RenderEngineError, ValueError)):
                raise
            raise RenderEngineError(f"falló el render determinista: {exc}") from exc

    def render(
        self,
        project: Project,
        scenes: Sequence[Scene],
        master_audio_path: Path | str | None = None,
        *,
        burn_subtitles: bool | None = None,
        words: Sequence[WordTimestamp] | None = None,
        image_format: str | None = None,
        jpeg_quality: int | None = None,
        parallel_workers: int | None = None,
        progress_interval_s: float | None = None,
    ) -> RenderResult:
        """Alias for :meth:`render_project` accepting an explicit project and scenes."""

        return self.render_project(
            project,
            scenes,
            master_audio_path,
            burn_subtitles=burn_subtitles,
            words=words,
            image_format=image_format,
            jpeg_quality=jpeg_quality,
            parallel_workers=parallel_workers,
            progress_interval_s=progress_interval_s,
        )

    def _resolve_project(self, project: Project | str) -> Project:
        if isinstance(project, Project):
            return project
        return self.projects.get_or_raise(str(project))

    def _resolve_scene_html(self, project: Project, scene: Scene) -> Path:
        candidate = Path(scene.html_path)
        if candidate.is_absolute():
            return candidate
        return self.workspace.resolve_project_path(project.id, candidate)

    def _resolve_master_audio(
        self,
        project: Project,
        master_audio_path: Path | str | None,
    ) -> Path:
        if master_audio_path is None:
            if project.master_audio_path:
                candidate = Path(project.master_audio_path)
                path = (
                    candidate
                    if candidate.is_absolute()
                    else self.workspace.resolve_project_path(project.id, candidate)
                )
            else:
                path = self.workspace.dialogue_master_path(project.id)
        else:
            candidate = Path(master_audio_path)
            path = (
                candidate
                if candidate.is_absolute()
                else self.workspace.resolve_project_path(project.id, candidate)
            )
        if not path.is_file():
            raise RenderEngineError(f"no existe el audio maestro: {path}")
        return path

    @staticmethod
    def _measure_audio_duration_ms(path: Path) -> int | None:
        """Mide la duracion real de un WAV PCM o, via ffprobe, de otro audio."""
        if path.suffix.lower() == ".wav":
            try:
                with wave.open(str(path), "rb") as handle:
                    rate = handle.getframerate()
                    if rate > 0:
                        return round(handle.getnframes() * 1000.0 / rate)
            except (wave.Error, EOFError, OSError):
                return None
            return None
        ffprobe = shutil.which("ffprobe")
        if ffprobe is None:
            return None
        try:
            completed = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(path),
                ],
                capture_output=True,
                check=False,
                text=True,
                timeout=30,
            )
            if completed.returncode == 0 and completed.stdout.strip():
                return round(float(completed.stdout.strip()) * 1000.0)
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
        return None

    def _validate_frame_dimensions(self, project: Project) -> None:
        if project.width % 2 or project.height % 2:
            raise RenderEngineError(
                "width y height deben ser pares para codificar con yuv420p: "
                f"{project.width}x{project.height}"
            )

    def _start_ffmpeg(self, command: Sequence[str]) -> subprocess.Popen[bytes]:
        try:
            return subprocess.Popen(
                list(command),
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except OSError as exc:
            raise RenderEngineError(f"no se pudo iniciar FFmpeg: {exc}") from exc

    @staticmethod
    def _start_stderr_thread(
        process: subprocess.Popen[bytes],
    ) -> tuple[list[bytes], threading.Thread]:
        """Start a daemon thread draining ``process.stderr`` into a chunk list."""

        chunks: list[bytes] = []

        def _drain_stderr() -> None:
            if process.stderr is None:
                return
            try:
                while True:
                    chunk = process.stderr.read(8192)
                    if not chunk:
                        break
                    chunks.append(chunk)
            except (OSError, ValueError):
                return

        reader = threading.Thread(target=_drain_stderr, daemon=True, name="ffmpeg-stderr")
        reader.start()
        return chunks, reader

    # Aliases for discoverability
    _start_stderr_reader = _start_stderr_thread
    start_stderr_thread = _start_stderr_thread

    @staticmethod
    def _join_stderr_chunks(
        chunks: list[bytes], process: subprocess.Popen[bytes] | None = None
    ) -> str:
        detail = b"".join(chunks).decode("utf-8", errors="replace")
        if process is not None and process.stderr is not None:
            with contextlib.suppress(OSError, ValueError):
                process.stderr.close()
        return detail

    @staticmethod
    def _run_process_with_stderr_thread(
        process: subprocess.Popen[bytes], *, timeout_s: float
    ) -> tuple[int, str]:
        """Wait for ``process`` with timeout while draining stderr in a thread."""

        chunks, reader = DeterministicRenderEngine._start_stderr_thread(process)
        returncode = process.wait(timeout=timeout_s)
        reader.join(timeout=5)
        return returncode, DeterministicRenderEngine._join_stderr_chunks(chunks, process)

    # Public alias
    run_process_with_stderr_thread = _run_process_with_stderr_thread

    @staticmethod
    def _read_process_stderr(process: subprocess.Popen[bytes]) -> str:
        """Legacy blocking read; prefer :meth:`_start_stderr_thread` in pipelines."""

        if process.stderr is None:
            return ""
        try:
            detail = process.stderr.read().decode("utf-8", errors="replace")
        except (OSError, ValueError):
            detail = ""
        with contextlib.suppress(OSError, ValueError):
            process.stderr.close()
        return detail

    @staticmethod
    def _abort_process(process: subprocess.Popen[bytes]) -> None:
        with contextlib.suppress(OSError, ValueError):
            if process.stdin is not None:
                process.stdin.close()
        if process.poll() is None:
            with contextlib.suppress(OSError):
                process.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                process.wait(timeout=10.0)
        if process.poll() is None:
            with contextlib.suppress(OSError):
                process.kill()
            with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                process.wait(timeout=10.0)
        if process.stderr is not None:
            with contextlib.suppress(OSError, ValueError):
                process.stderr.close()

    def _launch_browser(self, playwright: Playwright) -> Browser:
        launch_options: dict[str, object] = {
            "headless": True,
            "args": ["--hide-scrollbars", "--mute-audio"],
        }
        if self.chromium_executable_path is not None:
            launch_options["executable_path"] = self.chromium_executable_path
            try:
                return playwright.chromium.launch(**launch_options)
            except PlaywrightError as exc:
                raise RenderEngineError(
                    f"no se pudo abrir Chromium en {self.chromium_executable_path}: {exc}"
                ) from exc

        try:
            return playwright.chromium.launch(**launch_options)
        except PlaywrightError as bundled_error:
            fallback = self._fallback_chromium()
            if fallback is None:
                raise RenderEngineError(
                    "no se pudo abrir Chromium y no hay un binario de respaldo disponible: "
                    f"{bundled_error}"
                ) from bundled_error
            try:
                return playwright.chromium.launch(
                    **launch_options,
                    executable_path=str(fallback),
                )
            except PlaywrightError as fallback_error:
                raise RenderEngineError(
                    "no se pudo abrir Chromium ni con el binario empaquetado ni con "
                    f"{fallback}: {fallback_error}"
                ) from fallback_error

    @staticmethod
    def _apply_render_mode(page: object) -> None:
        """Aplica el modo render MP4 (oculta overlays de preview) a la pagina."""

        apply_render_mode_to_page(page)

    # Alias publico para pruebas e integraciones del visor de render
    apply_render_mode = _apply_render_mode

    def _fallback_chromium(self) -> str | None:
        if self.fallback_chromium_path is not None:
            candidate = Path(self.fallback_chromium_path)
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate)
        for binary in FALLBACK_CHROMIUM_BINARIES:
            located = shutil.which(binary)
            if located is not None:
                return located
        return None

    @staticmethod
    def _wait_for_fonts(page: object) -> None:
        """Espera ``document.fonts.ready`` tras cargar una escena (SF7.3)."""
        with contextlib.suppress(PlaywrightError, AttributeError):
            page.evaluate("() => document.fonts.ready")  # type: ignore[attr-defined]

    @staticmethod
    def _screenshot(page: object, *, image_format: str, jpeg_quality: int) -> bytes:
        """Captura un frame en PNG o JPEG (con calidad) segun el formato."""
        kwargs: dict[str, object] = {"type": image_format}
        if image_format == "jpeg":
            kwargs["quality"] = int(jpeg_quality)
        return page.screenshot(**kwargs)  # type: ignore[attr-defined]

    def _capture_range_frames(
        self,
        project: Project,
        ranges_subset: list[tuple[Scene, int, int]],
        *,
        hide_preview_overlays: bool,
        options: RenderOptions,
    ) -> tuple[list[bytes], dict[str, float]]:
        """Captura los frames de un rango contiguo de escenas en un worker."""
        local_stats: dict[str, float] = {
            "frames": 0.0,
            "evaluate_ms": 0.0,
            "screenshot_ms": 0.0,
            "pipe_ms": 0.0,
            "goto_ms": 0.0,
        }
        images: list[bytes] = []
        with sync_playwright() as playwright:
            browser = self._launch_browser(playwright)
            try:
                context = browser.new_context(
                    viewport={"width": project.width, "height": project.height},
                    device_scale_factor=1,
                )
                page = context.new_page()
                page.set_default_timeout(DEFAULT_PAGE_LOAD_TIMEOUT_MS)
                loaded_scene_index: int | None = None
                for scene, first_frame, end_frame in ranges_subset:
                    for frame_index in range(first_frame, end_frame):
                        time_ms = frame_to_time_ms(frame_index, project.fps)
                        if loaded_scene_index != scene.scene_index:
                            html_path = self._resolve_scene_html(project, scene)
                            try:
                                started = time.perf_counter()
                                page.goto(
                                    html_path.as_uri(),
                                    wait_until="load",
                                    timeout=DEFAULT_PAGE_LOAD_TIMEOUT_MS,
                                )
                                page.wait_for_function(
                                    "typeof window.__setFrameTime === 'function'",
                                    timeout=DEFAULT_PAGE_LOAD_TIMEOUT_MS,
                                )
                                self._wait_for_fonts(page)
                                local_stats["goto_ms"] += (time.perf_counter() - started) * 1000.0
                            except PlaywrightError as exc:
                                raise RenderEngineError(
                                    f"no se pudo cargar la escena {scene.scene_index}: {exc}"
                                ) from exc
                            if hide_preview_overlays:
                                self._apply_render_mode(page)
                            loaded_scene_index = scene.scene_index
                        local_time_ms = min(
                            max(0.0, time_ms - scene.start_ms),
                            float(scene.end_ms - scene.start_ms),
                        )
                        try:
                            started = time.perf_counter()
                            page.evaluate(
                                "(timeMs) => window.__setFrameTime(timeMs)",
                                local_time_ms,
                            )
                            local_stats["evaluate_ms"] += (time.perf_counter() - started) * 1000.0
                            started = time.perf_counter()
                            image = self._screenshot(
                                page,
                                image_format=options.image_format,
                                jpeg_quality=options.jpeg_quality,
                            )
                            local_stats["screenshot_ms"] += (time.perf_counter() - started) * 1000.0
                        except PlaywrightError as exc:
                            raise RenderEngineError(
                                f"falló la captura de la escena {scene.scene_index} "
                                f"en el frame {frame_index}: {exc}"
                            ) from exc
                        images.append(image)
                        local_stats["frames"] += 1.0
            finally:
                browser.close()
        return images, local_stats

    def _capture_frames_parallel(
        self,
        project: Project,
        scenes: Sequence[Scene],
        stdin: BinaryIO,
        total_frames: int,
        progress: ProgressCallback,
        *,
        hide_preview_overlays: bool,
        options: RenderOptions,
        stats: dict[str, float],
    ) -> None:
        """Captura por rangos de escena en paralelo y escribe en orden exacto.

        Cada worker captura su rango contiguo en su propio hilo/navegador;
        el hilo principal escribe los buffers a FFmpeg en el orden original
        de escenas/frames, de modo que el resultado es identico al secuencial.
        """
        ranges = scene_frame_ranges(project, scenes, total_frames)
        counts = [end - start for _scene, start, end in ranges]
        groups = partition_scene_indexes(counts, options.parallel_workers)
        subsets = [[ranges[pos] for pos in group] for group in groups if group]

        def run_worker(
            subset: list[tuple[Scene, int, int]],
        ) -> tuple[list[bytes], dict[str, float]]:
            return self._capture_range_frames(
                project,
                subset,
                hide_preview_overlays=hide_preview_overlays,
                options=options,
            )

        with ThreadPoolExecutor(max_workers=max(1, len(subsets))) as executor:
            futures = [executor.submit(run_worker, subset) for subset in subsets]
            # result() en orden de grupo: buffers siempre en orden original.
            results = [future.result() for future in futures]

        written = 0
        for images, local_stats in results:
            for key in ("evaluate_ms", "screenshot_ms", "goto_ms", "frames"):
                stats[key] = stats.get(key, 0.0) + float(local_stats.get(key, 0.0))
            for image in images:
                try:
                    started = time.perf_counter()
                    stdin.write(image)
                    stdin.flush()
                    stats["pipe_ms"] = (
                        stats.get("pipe_ms", 0.0) + (time.perf_counter() - started) * 1000.0
                    )
                except (BrokenPipeError, OSError) as exc:
                    raise RenderEngineError(
                        "FFmpeg cerró su stdin antes de terminar la captura"
                    ) from exc
                written += 1
                progress(written)
        if written != total_frames:
            raise RenderEngineError(
                f"la captura paralela escribio {written} frames, se esperaban {total_frames}"
            )

    def _capture_frames(
        self,
        project: Project,
        scenes: Sequence[Scene],
        stdin: BinaryIO,
        total_frames: int,
        progress: ProgressCallback,
        *,
        hide_preview_overlays: bool = False,
        image_format: str | None = None,
        jpeg_quality: int | None = None,
        parallel_workers: int | None = None,
        capture_stats: dict[str, float] | None = None,
    ) -> None:
        if not scenes:
            raise RenderEngineError("no hay escenas para capturar")
        effective = self._effective_options(
            image_format=image_format,
            jpeg_quality=jpeg_quality,
            parallel_workers=parallel_workers,
        )
        stats = capture_stats if capture_stats is not None else {}
        stats.setdefault("frames", 0.0)
        stats.setdefault("evaluate_ms", 0.0)
        stats.setdefault("screenshot_ms", 0.0)
        stats.setdefault("pipe_ms", 0.0)
        stats.setdefault("goto_ms", 0.0)
        self.last_capture_stats = stats
        if effective.parallel_workers > 1:
            self._capture_frames_parallel(
                project,
                scenes,
                stdin,
                total_frames,
                progress,
                hide_preview_overlays=hide_preview_overlays,
                options=effective,
                stats=stats,
            )
            return

        with sync_playwright() as playwright:
            browser = self._launch_browser(playwright)
            try:
                context = browser.new_context(
                    viewport={"width": project.width, "height": project.height},
                    device_scale_factor=1,
                )
                page = context.new_page()
                page.set_default_timeout(DEFAULT_PAGE_LOAD_TIMEOUT_MS)
                loaded_scene_index: int | None = None
                scene_position = 0

                for frame_index in range(total_frames):
                    time_ms = frame_to_time_ms(frame_index, project.fps)
                    while (
                        scene_position + 1 < len(scenes)
                        and time_ms >= scenes[scene_position].end_ms
                    ):
                        scene_position += 1
                    scene = scenes[scene_position]
                    is_last_scene = scene_position == len(scenes) - 1
                    if not scene.start_ms <= time_ms < scene.end_ms and not (
                        is_last_scene and time_ms >= scene.end_ms
                    ):
                        raise RenderEngineError(
                            f"el frame {frame_index} ({time_ms} ms) queda fuera de la "
                            f"escena {scene.scene_index}"
                        )

                    if loaded_scene_index != scene.scene_index:
                        html_path = self._resolve_scene_html(project, scene)
                        try:
                            page.goto(
                                html_path.as_uri(),
                                wait_until="load",
                                timeout=DEFAULT_PAGE_LOAD_TIMEOUT_MS,
                            )
                            page.wait_for_function(
                                "typeof window.__setFrameTime === 'function'",
                                timeout=DEFAULT_PAGE_LOAD_TIMEOUT_MS,
                            )
                            self._wait_for_fonts(page)
                        except PlaywrightError as exc:
                            raise RenderEngineError(
                                f"no se pudo cargar la escena {scene.scene_index}: {exc}"
                            ) from exc
                        if hide_preview_overlays:
                            # MP4 con ASS quemado: fuera cues/timecode HTML
                            # de preview; el Preview Web los conserva.
                            self._apply_render_mode(page)
                        loaded_scene_index = scene.scene_index

                    # Clamp al fin de la escena: los frames extra del master
                    # mas largo que la DB sostienen el estado final.
                    local_time_ms = min(
                        max(0.0, time_ms - scene.start_ms),
                        float(scene.end_ms - scene.start_ms),
                    )
                    try:
                        started = time.perf_counter()
                        page.evaluate(
                            "(timeMs) => window.__setFrameTime(timeMs)",
                            local_time_ms,
                        )
                        stats["evaluate_ms"] += (time.perf_counter() - started) * 1000.0
                        started = time.perf_counter()
                        image = self._screenshot(
                            page,
                            image_format=effective.image_format,
                            jpeg_quality=effective.jpeg_quality,
                        )
                        stats["screenshot_ms"] += (time.perf_counter() - started) * 1000.0
                    except PlaywrightError as exc:
                        raise RenderEngineError(
                            f"falló la captura de la escena {scene.scene_index} "
                            f"en el frame {frame_index}: {exc}"
                        ) from exc

                    try:
                        started = time.perf_counter()
                        stdin.write(image)
                        stdin.flush()
                        stats["pipe_ms"] += (time.perf_counter() - started) * 1000.0
                    except (BrokenPipeError, OSError) as exc:
                        raise BrokenPipeError(
                            "FFmpeg cerró su stdin antes de terminar la captura"
                        ) from exc

                    stats["frames"] += 1.0
                    progress(frame_index + 1)
            finally:
                browser.close()


# Alias para conveniencia y compatibilidad de nombres
RenderEngine = DeterministicRenderEngine
DeterministicRenderEngine._build_ffmpeg_command = (  # type: ignore[attr-defined]
    DeterministicRenderEngine.build_ffmpeg_command
)


__all__ = [
    "DEFAULT_AUDIO_BITRATE",
    "DEFAULT_FALLBACK_CHROMIUM_PATH",
    "DEFAULT_JPEG_QUALITY",
    "DEFAULT_PROGRESS_INTERVAL_S",
    "MAX_PARALLEL_WORKERS",
    "RENDER_MODE_ATTRIBUTE",
    "RENDER_MODE_CLASS",
    "RENDER_MODE_CSS",
    "SUBTITLES_FILENAME",
    "SUPPORTED_IMAGE_FORMATS",
    "DeterministicRenderEngine",
    "ProgressThrottler",
    "RenderEngine",
    "RenderEngineError",
    "RenderOptions",
    "RenderResult",
    "SceneNotValidatedError",
    "ThrottledProgressCallback",
    "_ffmpeg_supports_ass_filter",
    "apply_render_mode_to_page",
    "partition_scene_indexes",
    "scene_frame_ranges",
]
