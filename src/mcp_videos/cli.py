"""Interfaz de linea de comandos de mcp-videos."""

import json
import os
import platform
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import typer

from mcp_videos import __version__
from mcp_videos.config import AppSettings
from mcp_videos.core.orchestrator import DEMO_PROJECT_ID, DEMO_TITLE, ProjectOrchestrator
from mcp_videos.scenes.figure_catalog import list_figures

CHROMIUM_BINARIES = (
    "chromium",
    "chromium-browser",
    "google-chrome",
    "google-chrome-stable",
    "chrome",
)

PLAYWRIGHT_CACHE_DIR = Path.home() / ".cache" / "ms-playwright"

PLAYWRIGHT_CHROMIUM_PATTERNS = (
    "chromium-*/chrome-linux/chrome",
    "chromium-*/chrome-linux64/chrome",
    "chromium-*/chrome-win64/chrome.exe",
    "chromium_headless_shell-*/chrome-linux/headless_shell",
    "chromium_headless_shell-*/chrome-linux64/headless_shell",
    "chromium_headless_shell-*/chrome-win64/chrome-headless-shell.exe",
    "chromium_headless_shell-*/chrome-headless-shell-win64/chrome-headless-shell.exe",
    "chromium-*/chrome-mac/Chromium.app/Contents/MacOS/Chromium",
)

WINDOWS_CHROME_SYSTEM_PATHS = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
)

MAC_CHROME_SYSTEM_PATHS = ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",)

app = typer.Typer(
    name="mcp-videos",
    help="Servidor MCP, CLI y motor determinista de videos cortos.",
    no_args_is_help=True,
    add_completion=False,
)


@app.callback()
def main() -> None:
    """Servidor MCP, CLI y motor determinista de videos cortos."""


@dataclass(frozen=True)
class SystemCheckResult:
    """Resultado del diagnostico de dependencias externas del sistema."""

    ffmpeg_path: str | None
    ffprobe_path: str | None
    chromium_path: str | None
    hyperframes_path: str | None = None

    @property
    def is_healthy(self) -> bool:
        """Indica si todas las dependencias externas requeridas estan disponibles."""
        return bool(self.ffmpeg_path and self.ffprobe_path and self.chromium_path)


def _detect_playwright_chromium() -> str | None:
    """Localiza Chromium o Chrome en PATH, variables de entorno, sistema o cache de Playwright."""
    env_custom = os.environ.get("MCP_VIDEOS_CHROMIUM_PATH")
    if env_custom and Path(env_custom).is_file():
        return str(Path(env_custom))

    for binary in CHROMIUM_BINARIES:
        path = shutil.which(binary)
        if path:
            return path

    for system_path in (*WINDOWS_CHROME_SYSTEM_PATHS, *MAC_CHROME_SYSTEM_PATHS):
        cand = Path(system_path)
        if cand.is_file():
            return str(cand)

    return _find_playwright_chromium()


def _detect_hyperframes_cli() -> str | None:
    """Localiza el ejecutable de HyperFrames (@hyperframes/cli) o npx para invocarlo."""
    env_dir = os.environ.get("MCP_VIDEOS_HYPERFRAMES_DIR")
    if env_dir:
        base = Path(env_dir)
        if base.is_file():
            return str(base)
        if base.is_dir():
            candidates = (
                base / "node_modules" / ".bin" / "hyperframes.cmd",
                base / "node_modules" / ".bin" / "hyperframes",
                base / "hyperframes.cmd",
                base / "hyperframes",
                base / "bin" / "hyperframes.js",
            )
            for candidate in candidates:
                if candidate.is_file():
                    return str(candidate)

    located = shutil.which("hyperframes")
    if located:
        return located

    for local_cand in (
        Path.cwd() / "node_modules" / ".bin" / "hyperframes.cmd",
        Path.cwd() / "node_modules" / ".bin" / "hyperframes",
    ):
        if local_cand.is_file():
            return str(local_cand)

    npx_bin = shutil.which("npx")
    if npx_bin:
        return npx_bin

    return None


def _find_playwright_chromium(cache_dir: Path | None = None) -> str | None:
    """Busca un Chromium descargado por Playwright en su cache local."""
    if cache_dir is not None:
        if not cache_dir.is_dir():
            return None
        for pattern in PLAYWRIGHT_CHROMIUM_PATTERNS:
            for candidate in sorted(cache_dir.glob(pattern), reverse=True):
                if candidate.is_file():
                    if (
                        platform.system() != "Windows"
                        and candidate.suffix.lower() != ".exe"
                        and not os.access(candidate, os.X_OK)
                    ):
                        continue
                    return str(candidate)
        return None

    roots: list[Path] = []
    env_playwright_browsers = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    if env_playwright_browsers:
        roots.append(Path(env_playwright_browsers))

    roots.extend(
        [
            Path.home() / ".cache" / "ms-playwright",
            Path.home() / "Library" / "Caches" / "ms-playwright",
        ]
    )

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        roots.append(Path(local_app_data) / "ms-playwright")

    for root in roots:
        if root.is_dir():
            for pat in PLAYWRIGHT_CHROMIUM_PATTERNS:
                matches = sorted(root.glob(pat), reverse=True)
                for candidate in matches:
                    if candidate.is_file():
                        if (
                            platform.system() != "Windows"
                            and candidate.suffix.lower() != ".exe"
                            and not os.access(candidate, os.X_OK)
                        ):
                            continue
                        return str(candidate)
    return None


def find_chromium() -> str | None:
    """Localiza Chromium en PATH o en la cache de navegadores de Playwright."""
    return _detect_playwright_chromium()


def check_system_dependencies() -> SystemCheckResult:
    """Comprueba la disponibilidad de `ffmpeg`, `ffprobe`, Chromium y HyperFrames."""
    return SystemCheckResult(
        ffmpeg_path=shutil.which("ffmpeg"),
        ffprobe_path=shutil.which("ffprobe"),
        chromium_path=_detect_playwright_chromium(),
        hyperframes_path=_detect_hyperframes_cli(),
    )


def get_orchestrator() -> ProjectOrchestrator:
    """Construye el orquestador de aplicacion usado por los comandos de datos."""
    return ProjectOrchestrator()


def _abort(error: Exception) -> None:
    typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=1)


def _emit(payload: object, as_json: bool, human_lines: list[str]) -> None:
    if as_json:
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False, default=str))
        return
    for line in human_lines:
        typer.echo(line)


def _parse_config(raw: str | None) -> dict[str, Any] | None:
    if raw is None or not raw.strip():
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        raise typer.BadParameter(f"--config debe contener JSON válido: {error}") from error
    if not isinstance(payload, dict):
        raise typer.BadParameter("--config debe contener un objeto JSON")
    return payload


def _load_script_turns(script_file: Path) -> list[dict[str, Any]]:
    try:
        payload = json.loads(script_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise typer.BadParameter(f"no se pudo leer --script-file: {error}") from error
    if isinstance(payload, dict):
        payload = payload.get("lines", payload.get("turns"))
    if not isinstance(payload, list) or not payload:
        raise typer.BadParameter(
            "--script-file debe contener una lista de turnos o {'lines': [...]}"
        )
    turns: list[dict[str, Any]] = []
    for index, turn in enumerate(payload):
        if not isinstance(turn, dict):
            raise typer.BadParameter(f"el turno {index} no es un objeto JSON")
        turns.append(dict(turn))
    return turns


@app.command()
def doctor(
    as_json: bool = typer.Option(False, "--json", help="Emite el diagnostico en formato JSON."),
) -> None:
    """Diagnostica ffmpeg, ffprobe, Chromium, HyperFrames y la configuracion activa."""
    result = check_system_dependencies()
    hyperframes_path = _detect_hyperframes_cli()
    settings = AppSettings()
    status = "ok" if result.is_healthy else "error"
    payload = {
        "status": status,
        "healthy": result.is_healthy,
        "version": __version__,
        "python": platform.python_version(),
        "ffmpeg": result.ffmpeg_path,
        "ffprobe": result.ffprobe_path,
        "chromium": result.chromium_path,
        "hyperframes": hyperframes_path,
        "binaries": {
            "ffmpeg": result.ffmpeg_path,
            "ffprobe": result.ffprobe_path,
            "chromium": result.chromium_path,
            "hyperframes": hyperframes_path,
        },
        "settings": {
            "db_path": str(settings.mcp_videos_db_path),
            "workspaces_dir": str(settings.mcp_videos_workspaces_dir),
            "voices_dir": str(settings.mcp_videos_voices_dir),
            "device": settings.resolved_device,
            "preview_port": settings.preview_port,
            "default_video_fps": settings.default_video_fps,
            "default_render_backend": settings.default_render_backend,
        },
    }

    if as_json:
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        typer.echo(f"mcp-videos {__version__} — doctor")
        typer.echo(f"Python: {payload['python']}")
        for label, key in (
            ("ffmpeg", "ffmpeg"),
            ("ffprobe", "ffprobe"),
            ("chromium", "chromium"),
            ("hyperframes", "hyperframes"),
        ):
            value = payload[key]
            if value:
                state = "OK"
            elif key == "hyperframes":
                state = "NOT FOUND (opcional)"
            else:
                state = "MISSING"
            typer.echo(f"{label}: {state} ({value or 'no encontrado'})")
        typer.echo(f"device: {settings.resolved_device}")
        typer.echo(f"preview_port: {settings.preview_port}")
        typer.echo(f"status: {status.upper()}")

    if not result.is_healthy:
        raise typer.Exit(code=1)


@app.command()
def voices(
    language: str | None = typer.Option(None, "--language", help="Filtra por idioma (es/en)."),
    gender: str | None = typer.Option(
        None, "--gender", help="Filtra por género vocal (female/male/neutral)."
    ),
    accent: str | None = typer.Option(
        None, "--accent", help="Filtra por acento o variante regional (ej. es-MX)."
    ),
    mode: str | None = typer.Option(None, "--mode", help="Filtra por modo (preset/clone)."),
    as_json: bool = typer.Option(False, "--json", help="Emite la lista en formato JSON."),
) -> None:
    """Lista el catalogo de voces registradas, con filtros de casting de la Fase 8."""
    filters: dict[str, Any] = {}
    if gender is not None:
        filters["gender"] = gender
    if accent is not None:
        filters["accent"] = accent
    if mode is not None:
        filters["mode"] = mode
    try:
        payload = get_orchestrator().list_voices(language, **filters)
    except Exception as error:
        _abort(error)
        return
    human = [
        f"{voice.get('voice_id')}  [{voice.get('engine')}/{voice.get('mode')}]  "
        f"{voice.get('name')}  ({voice.get('language')}/{voice.get('gender', 'neutral')}"
        f"/{voice.get('accent', '')})"
        for voice in payload
    ]
    _emit(payload, as_json, human or ["No hay voces registradas."])


@app.command()
def figures(
    category: str | None = typer.Option(
        None, "--category", help="Filtra por categoría de figura (chart, diagram, custom...)."
    ),
    aspect_ratio: str | None = typer.Option(
        None, "--aspect-ratio", help="Filtra por formato (9:16, 16:9, 1:1, 4:5)."
    ),
    search: str | None = typer.Option(None, "--search", help="Busca en id, nombre o descripción."),
    as_json: bool = typer.Option(False, "--json", help="Emite el catálogo en formato JSON."),
) -> None:
    """Lista el catalogo declarativo de figuras creables, incluida `custom_figure`."""
    catalog = list_figures(category=category, aspect_ratio=aspect_ratio, search=search)
    payload = [spec.model_dump(mode="json") for spec in catalog]
    human = [
        f"{spec.figure_id}  [{spec.category.value}]  {spec.name} — {spec.description}"
        for spec in catalog
    ]
    _emit(payload, as_json, human or ["No hay figuras en el catálogo."])


@app.command("brief")
def brief(
    project_id: str | None = typer.Argument(None, help="Slug del proyecto."),
    project_id_opt: str | None = typer.Option(
        None, "--project-id", help="Slug del proyecto (alias de la posición)."
    ),
    voice_mode: str | None = typer.Option(
        None, "--voice-mode", help="Modo de voces: monologue (1) o dialogue (>= 2)."
    ),
    speakers: int | None = typer.Option(
        None, "--speakers", "--speaker-count", help="Número de hablantes (>= 1)."
    ),
    gender: str | None = typer.Option(
        None,
        "--gender",
        help="Género(s) de casting separados por comas (female/male/neutral/any).",
    ),
    accent: str = typer.Option("", "--accent", help="Acento preferido para el casting."),
    tone: str | None = typer.Option(
        None,
        "--tone",
        "--script-tone",
        help="Tono del guion: divulgativo_dinamico, academico_riguroso, "
        "humor_sarcastico, ejecutivo_conciso o storytelling.",
    ),
    style: str | None = typer.Option(
        None,
        "--style",
        "--visual-style",
        help="Estilo visual: graficos_estadisticos, isometrico_3d, "
        "motion_graphics_2d, diagramas_flujo o mixto.",
    ),
    figures: str | None = typer.Option(
        None, "--figures", help="figure_ids del catálogo separados por comas."
    ),
    custom_figure: str | None = typer.Option(
        None,
        "--custom-figure",
        "--custom-figure-spec",
        help="Especificación libre para custom_figure.",
    ),
    language: str = typer.Option("es", "--language", help="Idioma del brief."),
    aspect_ratio: str = typer.Option(
        "9:16", "--aspect-ratio", help="Formato (9:16, 16:9, 1:1, 4:5)."
    ),
    target_duration_s: int = typer.Option(
        35, "--target-duration-s", "--duration-s", help="Duración objetivo en segundos."
    ),
    palette: str = typer.Option(
        "dark_neon",
        "--palette",
        help="Paleta: dark_neon, editorial_claro o cientifico_3b1b.",
    ),
    burn_subtitles: bool = typer.Option(
        True, "--burn-subtitles/--no-burn-subtitles", help="Quema subtítulos en el MP4."
    ),
    notes: str = typer.Option("", "--notes", help="Notas creativas libres."),
    voice_ids: str | None = typer.Option(
        None, "--voice-ids", help="voice_id explícitos por hablante, separados por comas."
    ),
    show: bool = typer.Option(False, "--show", help="Muestra el brief persistido."),
    as_json: bool = typer.Option(False, "--json", help="Emite la respuesta en formato JSON."),
) -> None:
    """Configura el brief creativo de un proyecto o lo consulta con --show."""
    target_project_id = project_id or project_id_opt
    if not target_project_id:
        _abort(typer.BadParameter("Debe indicar el slug del proyecto."))
        return

    orchestrator = get_orchestrator()
    if show:
        try:
            stored = orchestrator.get_project_brief(target_project_id)
        except Exception as error:
            _abort(error)
            return
        payload: dict[str, Any] = (
            stored if stored is not None else {"project_id": target_project_id, "brief": None}
        )
        human = (
            [f"Brief de {target_project_id}: {stored}"]
            if stored is not None
            else [f"El proyecto {target_project_id} aún no tiene brief configurado."]
        )
        _emit(payload, as_json, human)
        return

    speaker_count = speakers if speakers is not None else 1
    resolved_voice_mode = voice_mode or ("monologue" if speaker_count == 1 else "dialogue")

    genders = [item.strip().casefold() for item in (gender or "").split(",") if item.strip()]
    explicit_ids = [item.strip() for item in (voice_ids or "").split(",") if item.strip()]
    voice_cast: list[dict[str, Any]] = []
    if genders or explicit_ids:
        roles = ["Narrador", "Invitado"]
        for index in range(speaker_count):
            spec: dict[str, Any] = {
                "role": roles[index] if index < len(roles) else f"Participante {index + 1}",
                "gender": genders[index] if index < len(genders) else "any",
            }
            if accent:
                spec["accent"] = accent
            if index < len(explicit_ids):
                spec["voice_id"] = explicit_ids[index]
            voice_cast.append(spec)

    figure_ids = [item.strip() for item in (figures or "").split(",") if item.strip()]
    if custom_figure and "custom_figure" not in figure_ids:
        figure_ids.append("custom_figure")

    brief_data: dict[str, Any] = {
        "voice_mode": resolved_voice_mode,
        "speaker_count": speaker_count,
        "language": language,
        "aspect_ratio": aspect_ratio,
        "target_duration_s": target_duration_s,
        "palette": palette,
        "burn_subtitles": burn_subtitles,
        "notes": notes,
        "figure_ids": figure_ids,
    }
    if tone is not None:
        brief_data["script_tone"] = tone
    if style is not None:
        brief_data["visual_style"] = style
    if voice_cast:
        brief_data["voice_cast"] = voice_cast
    if custom_figure is not None:
        brief_data["custom_figure_spec"] = custom_figure

    try:
        payload = orchestrator.configure_video_brief(target_project_id, brief_data)
    except Exception as error:
        _abort(error)
        return
    cast_lines = [
        f"  {member.get('role')}: {member.get('voice_id')}"
        f" ({member.get('gender')}/{member.get('accent', '')})"
        for member in payload.get("resolved_cast", [])
    ]
    _emit(
        payload,
        as_json,
        [
            f"Brief configurado para {payload.get('project_id', target_project_id)}.",
            *cast_lines,
            "figuras: " + ", ".join(figure_ids),
        ],
    )


@app.command("script")
def script(
    project_id: str | None = typer.Argument(None, help="Slug del proyecto."),
    project_id_opt: str | None = typer.Option(
        None, "--project-id", help="Slug del proyecto (alias de la posición)."
    ),
    from_file: Annotated[
        Path | None,
        typer.Option("--from-file", help="Lee el guion del usuario desde un archivo."),
    ] = None,
    text: str | None = typer.Option(None, "--text", help="Guion del usuario en línea."),
    source: str | None = typer.Option(
        None,
        "--source",
        "--script-source",
        help="Fuente del guion: topic, user_exact o user_polish.",
    ),
    approve: bool = typer.Option(
        False, "--approve", help="Aprueba el guion tras prepararlo (puerta previa al audio)."
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Aprueba con --approve aun si la auditoría de claridad no pasa.",
    ),
    show: bool = typer.Option(
        False, "--show", help="Muestra el plan de guion persistido sin preparar uno nuevo."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emite la respuesta en formato JSON."),
) -> None:
    """Prepara/revisa el plan de guion de un proyecto y lo aprueba con --approve (SF9.2)."""
    target_project_id = project_id or project_id_opt
    if not target_project_id:
        _abort(typer.BadParameter("Debe indicar el slug del proyecto."))
        return

    orchestrator = get_orchestrator()
    if show:
        try:
            stored = orchestrator.get_script_plan(target_project_id)
        except Exception as error:
            _abort(error)
            return
        payload: dict[str, Any] = (
            stored
            if stored is not None
            else {"project_id": target_project_id, "script_plan": None, "approved": False}
        )
        human = (
            str(stored.get("review_markdown") or "").splitlines()
            if stored is not None
            else [f"El proyecto {target_project_id} aún no tiene plan de guion preparado."]
        )
        _emit(payload, as_json, human)
        return

    raw_text: str | None = text
    if from_file is not None:
        try:
            raw_text = from_file.read_text(encoding="utf-8")
        except OSError as error:
            _abort(typer.BadParameter(f"no se pudo leer --from-file: {error}"))
            return

    try:
        # --approve a secas (sin texto/fuente nuevos) aprueba el plan ya
        # preparado y persistido en vez de intentar preparar uno nuevo.
        if approve and raw_text is None and source is None:
            existing = orchestrator.get_script_plan(target_project_id)
            if existing is not None:
                payload = orchestrator.approve_script_plan(
                    target_project_id, approved=True, force=force
                )
            else:
                payload = orchestrator.prepare_script_plan(target_project_id)
                payload = orchestrator.approve_script_plan(
                    target_project_id, approved=True, force=force
                )
        else:
            payload = orchestrator.prepare_script_plan(
                target_project_id,
                raw_text=raw_text,
                script_source=source,
            )
            if approve:
                payload = orchestrator.approve_script_plan(
                    target_project_id, approved=True, force=force
                )
    except Exception as error:
        _abort(error)
        return

    report = payload.get("clarity_report") or {}
    status_line = (
        f"Guion {'aprobado' if payload.get('approved') else 'preparado (pendiente de aprobación)'}"
        f" para {payload.get('project_id', target_project_id)}: "
        f"claridad {'OK' if report.get('passed') else 'REVISAR'} "
        f"(score {report.get('score')}/100, {report.get('estimated_total_s')}s)."
    )
    human = [status_line, *(str(payload.get("review_markdown") or "").splitlines())]
    _emit(payload, as_json, human)


@app.command("register-voice")
def register_voice(
    voice_id: str = typer.Option(..., "--voice-id", help="Slug canonico de la voz."),
    name: str = typer.Option(..., "--name", help="Nombre visible del personaje."),
    engine: str = typer.Option("kokoro", "--engine", help="Motor TTS (kokoro, piper, f5...)."),
    mode: str = typer.Option("preset", "--mode", help="Modo preset o clone."),
    sample: Annotated[
        Path | None,
        typer.Option(
            "--sample",
            help="WAV de 3-30 s para voces clonadas.",
            exists=True,
            dir_okay=False,
            readable=True,
        ),
    ] = None,
    language: str = typer.Option("es", "--language", help="Idioma de la voz."),
    config: str | None = typer.Option(None, "--config", help="Config del motor como JSON."),
    gender: str | None = typer.Option(
        None, "--gender", help="Género vocal para casting (female/male/neutral)."
    ),
    accent: str | None = typer.Option(None, "--accent", help="Acento o variante regional."),
    style_tags: str | None = typer.Option(
        None, "--style-tags", help="Etiquetas de estilo separadas por comas."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emite la respuesta en formato JSON."),
) -> None:
    """Registra una voz predefinida o clona una voz desde un archivo WAV."""
    casting: dict[str, Any] = {}
    if gender is not None:
        casting["gender"] = gender
    if accent is not None:
        casting["accent"] = accent
    if style_tags is not None:
        casting["style_tags"] = [tag.strip() for tag in style_tags.split(",") if tag.strip()]
    try:
        payload = get_orchestrator().register_voice(
            voice_id,
            name,
            engine=engine,
            mode=mode,
            sample_wav_path=str(sample) if sample is not None else None,
            language=language,
            config=_parse_config(config),
            **casting,
        )
    except Exception as error:
        _abort(error)
        return
    _emit(
        payload,
        as_json,
        [
            f"Voz {payload['voice_id']} registrada ({payload['engine']}/{payload['mode']}).",
            f"sample_rate: {payload['sample_rate']} Hz",
        ],
    )


@app.command("create-project")
def create_project(
    project_id: str = typer.Option(..., "--project-id", help="Slug canonico del proyecto."),
    title: str = typer.Option(..., "--title", help="Titulo del short."),
    width: int = typer.Option(1080, "--width", help="Ancho del viewport."),
    height: int = typer.Option(1920, "--height", help="Alto del viewport."),
    fps: int = typer.Option(60, "--fps", help="FPS deterministas (24/30/60)."),
    description: str = typer.Option("", "--description", help="Descripcion opcional."),
    as_json: bool = typer.Option(False, "--json", help="Emite la respuesta en formato JSON."),
) -> None:
    """Crea un proyecto de video y su workspace."""
    try:
        payload = get_orchestrator().create_project(
            project_id,
            title,
            width=width,
            height=height,
            fps=fps,
            description=description,
        )
    except Exception as error:
        _abort(error)
        return
    _emit(
        payload,
        as_json,
        [
            f"Proyecto {payload['project_id']} creado ({payload['width']}x{payload['height']} "
            f"@ {payload['fps']} FPS).",
            f"workspace: {payload['workspace_dir']}",
        ],
    )


@app.command()
def synthesize(
    script_file: Annotated[
        Path,
        typer.Option(
            "--script-file",
            help="JSON con la lista de turnos de dialogo.",
            exists=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    project_id: str = typer.Option(..., "--project-id", help="Slug del proyecto."),
    as_json: bool = typer.Option(False, "--json", help="Emite la respuesta en formato JSON."),
) -> None:
    """Sintetiza el dialogo multivoz y alinea los word timestamps."""
    turns = _load_script_turns(script_file)
    try:
        payload = get_orchestrator().synthesize_and_align(project_id, turns)
    except Exception as error:
        _abort(error)
        return
    _emit(
        payload,
        as_json,
        [
            f"Dialogo sintetizado: {payload['lines_count']} lineas, "
            f"{payload['words_count']} palabras.",
            f"duracion: {payload['total_duration_ms']} ms",
            f"audio maestro: {payload['master_audio_path']}",
        ],
    )


@app.command("save-scene")
def save_scene(
    project_id: str = typer.Option(..., "--project-id", help="Slug del proyecto."),
    scene_index: int = typer.Option(..., "--scene-index", help="Indice contiguo de la escena."),
    start_ms: int = typer.Option(..., "--start-ms", help="Inicio absoluto en ms."),
    end_ms: int = typer.Option(..., "--end-ms", help="Fin absoluto en ms."),
    title: str = typer.Option("", "--title", help="Titulo de la escena."),
    html_file: Annotated[
        Path | None,
        typer.Option(
            "--html-file",
            help="HTML autocontenido a guardar y validar.",
            exists=True,
            dir_okay=False,
            readable=True,
        ),
    ] = None,
    prompt: str = typer.Option("", "--prompt", help="Prompt o nota de generacion."),
    provider: str | None = typer.Option(None, "--provider", help="Proveedor LLM de escenas."),
    as_json: bool = typer.Option(False, "--json", help="Emite la respuesta en formato JSON."),
) -> None:
    """Guarda o genera una escena HTML y la valida en Chromium Headless."""
    html_content = html_file.read_text(encoding="utf-8") if html_file is not None else None
    scene_title = title or f"Escena {scene_index:02d}"
    try:
        payload = get_orchestrator().save_and_validate_scene(
            project_id,
            scene_index,
            scene_title,
            start_ms,
            end_ms,
            html_content=html_content,
            prompt=prompt,
            provider=provider,
        )
    except Exception as error:
        _abort(error)
        return
    errors = payload.get("console_errors") or []
    _emit(
        payload,
        as_json,
        [
            f"Escena {payload['scene_index']} guardada: {payload['validation_status']}.",
            f"proyecto: {payload['project_status']}",
            *[f"error: {message}" for message in errors],
        ],
    )


@app.command()
def render(
    project_id: str | None = typer.Argument(None, help="Slug del proyecto."),
    project_id_opt: str | None = typer.Option(
        None,
        "--project-id",
        help="Slug del proyecto.",
    ),
    burn_subtitles: bool = typer.Option(
        True,
        "--burn-subtitles/--no-burn-subtitles",
        help="Quema los subtitulos ASS en el MP4.",
    ),
    backend: str = typer.Option(
        "auto",
        "--backend",
        "-b",
        help="Motor de render: auto, hyperframes o playwright.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emite la respuesta en formato JSON."),
) -> None:
    """Renderiza el video determinista a FPS constantes y subtitulos dinamicos."""
    target_project_id = project_id or project_id_opt
    if not target_project_id:
        _abort(typer.BadParameter("Debe indicar el slug del proyecto."))
        return
    try:
        payload = get_orchestrator().render_project(
            target_project_id,
            burn_subtitles=burn_subtitles,
            backend=backend,  # type: ignore[arg-type]
        )
    except Exception as error:
        _abort(error)
        return
    _emit(
        payload,
        as_json,
        [
            f"Render {payload['status']}: {payload['rendered_frames']}/"
            f"{payload['total_frames']} frames.",
            f"video: {payload['output_mp4_path']}",
            f"backend: {payload.get('backend_used', 'n/a')}",
            f"subtitulos: {payload['subtitles_path'] or 'desactivados'}",
        ],
    )


@app.command("check")
def check(
    project_id: str | None = typer.Argument(None, help="Slug del proyecto a auditar."),
    project_id_opt: str | None = typer.Option(
        None,
        "--project-id",
        help="Slug del proyecto a auditar (alias opcional).",
    ),
    backend: str = typer.Option(
        "auto",
        "--backend",
        "-b",
        help="Motor de auditoría: auto, hyperframes o playwright.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emite la respuesta en formato JSON."),
) -> None:
    """Audita visualmente las escenas y la composición de un proyecto."""
    target_project_id = project_id or project_id_opt
    if not target_project_id:
        _abort(ValueError("Debe especificar el slug del proyecto."))
        return
    try:
        payload = get_orchestrator().audit_project_visuals(
            target_project_id,
            backend=backend,  # type: ignore[arg-type]
        )
    except Exception as error:
        _abort(error)
        return
    state = "OK" if payload.get("ok") else "CON ERRORES"
    _emit(
        payload,
        as_json,
        [
            f"Auditoría visual de {target_project_id}: {state}",
            f"backend: {payload.get('backend_used')}",
            f"composición: {payload.get('composition_html_path')}",
        ],
    )


@app.command()
def preview(
    host: str = typer.Option("127.0.0.1", "--host", help="Host del Estudio Web."),
    port: int | None = typer.Option(None, "--port", help="Puerto HTTP del Estudio Web."),
) -> None:
    """Levanta el Estudio Web de Previsualizacion Interactiva."""
    import uvicorn

    from mcp_videos.preview.server import create_preview_app

    settings = AppSettings()
    uvicorn.run(
        create_preview_app(),
        host=host,
        port=port or settings.preview_port,
    )


@app.command("warmup-whisper")
def warmup_whisper(
    model: str | None = typer.Option(
        None, "--model", help="Tamano del modelo faster-whisper (defecto: settings)."
    ),
    compute_type: str | None = typer.Option(
        None, "--compute-type", help="Compute type (defecto: settings, int8)."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emite la respuesta en formato JSON."),
) -> None:
    """Precalienta el modelo faster-whisper en la cache local (descarga si falta)."""
    from mcp_videos.audio.aligner import warmup_whisper_model

    try:
        payload = warmup_whisper_model(model_size=model, compute_type=compute_type)
    except Exception as error:
        _abort(error)
        return
    _emit(
        payload,
        as_json,
        [
            f"faster-whisper listo: {payload['model']} ({payload['compute_type']}, "
            f"{payload['device']}) en cache local."
        ],
    )


@app.command("build-demo")
def build_demo(
    project_id: str = typer.Option(DEMO_PROJECT_ID, "--project-id", help="Slug del proyecto demo."),
    title: str = typer.Option(DEMO_TITLE, "--title", help="Titulo del short demo."),
    width: int = typer.Option(1080, "--width", help="Ancho del viewport."),
    height: int = typer.Option(1920, "--height", help="Alto del viewport."),
    fps: int = typer.Option(60, "--fps", help="FPS deterministas (24/30/60)."),
    scene_count: int = typer.Option(2, "--scene-count", help="Numero de escenas HTML."),
    render_video: bool = typer.Option(
        True,
        "--render/--no-render",
        help="Renderiza el MP4 final al terminar.",
    ),
    burn_subtitles: bool = typer.Option(
        True,
        "--burn-subtitles/--no-burn-subtitles",
        help="Quema los subtitulos ASS en el MP4.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emite la respuesta en formato JSON."),
) -> None:
    """Construye y renderiza el short demostrativo completo de la antena."""
    try:
        payload = get_orchestrator().build_demo_short(
            project_id,
            title=title,
            width=width,
            height=height,
            fps=fps,
            scene_count=scene_count,
            burn_subtitles=burn_subtitles,
            render=render_video,
        )
    except Exception as error:
        _abort(error)
        return
    render_summary = payload.get("render") or {}
    _emit(
        payload,
        as_json,
        [
            f"Demo {payload['project_id']} lista: {len(payload['scenes'])} escenas.",
            f"audio: {payload['synthesis']['total_duration_ms']} ms",
            f"video: {render_summary.get('output_mp4_path', payload['final_video_path'])}",
        ],
    )


if __name__ == "__main__":
    app()
