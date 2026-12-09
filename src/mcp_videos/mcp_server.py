"""FastMCP server exposing the mcp-videos application service to AI agents."""

from __future__ import annotations

from typing import Any

try:
    from mcp.server.fastmcp import FastMCP
except ModuleNotFoundError:  # pragma: no cover - mcp >= 2 renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as FastMCP

from mcp_videos.core.orchestrator import ProjectOrchestrator
from mcp_videos.scenes.figure_catalog import list_figures as list_catalog_figures

mcp = FastMCP("mcp-videos")

_orchestrator: ProjectOrchestrator | None = None


def get_orchestrator() -> ProjectOrchestrator:
    """Return the process-wide orchestrator, creating it lazily."""

    global _orchestrator
    if _orchestrator is None:
        _orchestrator = ProjectOrchestrator()
    return _orchestrator


def set_orchestrator(orchestrator: ProjectOrchestrator | None) -> None:
    """Inject a custom orchestrator (used by tests and embedders)."""

    global _orchestrator
    _orchestrator = orchestrator


def _error_payload(error: Exception) -> dict[str, Any]:
    message = str(error).strip() or error.__class__.__name__
    return {
        "status": "error",
        "error": message,
        "error_type": error.__class__.__name__,
    }


@mcp.tool()
def register_voice(
    voice_id: str,
    name: str | None = None,
    engine: str = "kokoro",
    mode: str = "preset",
    sample_wav_path: str | None = None,
    language: str = "es",
    config: dict[str, Any] | None = None,
    gender: str | None = None,
    accent: str | None = None,
    style_tags: list[str] | None = None,
) -> dict[str, Any]:
    """Register a preset voice or clone one from a 3-30 second WAV sample."""

    casting: dict[str, Any] = {}
    if gender is not None:
        casting["gender"] = gender
    if accent is not None:
        casting["accent"] = accent
    if style_tags is not None:
        casting["style_tags"] = style_tags
    try:
        return get_orchestrator().register_voice(
            voice_id,
            name,
            engine=engine,
            mode=mode,
            sample_wav_path=sample_wav_path,
            language=language,
            config=config,
            **casting,
        )
    except Exception as error:
        return _error_payload(error)


@mcp.tool()
def list_voices(
    language: str | None = None,
    gender: str | None = None,
    accent: str | None = None,
    mode: str | None = None,
) -> list[dict[str, Any]]:
    """List voices, optionally filtered by language/gender/accent/mode (Fase 8)."""

    filters: dict[str, Any] = {}
    if gender is not None:
        filters["gender"] = gender
    if accent is not None:
        filters["accent"] = accent
    if mode is not None:
        filters["mode"] = mode
    try:
        return get_orchestrator().list_voices(language, **filters)
    except Exception as error:
        return [_error_payload(error)]


@mcp.tool()
def list_figure_catalog(
    category: str | None = None,
    aspect_ratio: str | None = None,
    search: str | None = None,
) -> list[dict[str, Any]]:
    """List the declarative catalog of creatable figures, including ``custom_figure``."""

    try:
        return [
            spec.model_dump(mode="json")
            for spec in list_catalog_figures(
                category=category,
                aspect_ratio=aspect_ratio,
                search=search,
            )
        ]
    except Exception as error:
        return [_error_payload(error)]


@mcp.tool()
def configure_video_brief(
    project_id: str,
    voice_mode: str,
    speaker_count: int,
    script_tone: str,
    visual_style: str,
    figure_ids: list[str],
    voice_cast: list[dict[str, Any]] | None = None,
    custom_figure_spec: str | None = None,
    language: str = "es",
    aspect_ratio: str = "9:16",
    target_duration_s: int = 35,
    palette: str = "dark_neon",
    burn_subtitles: bool = True,
    notes: str = "",
    script_source: str = "topic",
    user_script: str | None = None,
) -> dict[str, Any]:
    """Configura el brief creativo, resuelve el casting y lo persiste (Fase 8).

    ``voice_mode`` es ``monologue`` (1 voz) o ``dialogue`` (>= 2 voces);
    ``voice_cast`` admite por hablante ``role``, ``gender``
    (female/male/neutral/any), ``accent``, ``mode`` (preset/clone/any),
    ``voice_id`` explícito y ``reference_audio_path`` para clonación.
    ``script_source`` es ``topic`` (por defecto), ``user_exact`` o
    ``user_polish``; ``user_script`` opcional se persiste en el brief para
    entregarlo luego en ``prepare_and_review_script`` (SF9.2).
    """

    brief_data: dict[str, Any] = {
        "voice_mode": voice_mode,
        "speaker_count": speaker_count,
        "script_tone": script_tone,
        "visual_style": visual_style,
        "figure_ids": figure_ids,
        "language": language,
        "aspect_ratio": aspect_ratio,
        "target_duration_s": target_duration_s,
        "palette": palette,
        "burn_subtitles": burn_subtitles,
        "notes": notes,
        "script_source": script_source,
    }
    if voice_cast is not None:
        brief_data["voice_cast"] = voice_cast
    if custom_figure_spec is not None:
        brief_data["custom_figure_spec"] = custom_figure_spec
    if user_script is not None:
        brief_data["user_script"] = user_script
    try:
        return get_orchestrator().configure_video_brief(project_id, brief_data)
    except Exception as error:
        return _error_payload(error)


@mcp.tool()
def get_project_brief(project_id: str) -> dict[str, Any] | None:
    """Devuelve el brief creativo persistido del proyecto, o ``None`` si falta."""

    try:
        return get_orchestrator().get_project_brief(project_id)
    except Exception as error:
        return _error_payload(error)


@mcp.tool()
def prepare_and_review_script(
    project_id: str,
    raw_text: str | None = None,
    beats: list[dict[str, Any]] | None = None,
    script_source: str | None = None,
) -> dict[str, Any]:
    """Prepara el guion, lo audita y devuelve el storyboard para revisión (SF9.2).

    Acepta ``beats`` estructurados o ``raw_text`` del usuario (o el
    ``user_script`` del brief); ``script_source`` es ``topic`` (defecto del
    brief), ``user_exact`` o ``user_polish``. Persiste el plan con
    ``script_approved=False`` y devuelve ``{project_id, script_plan,
    clarity_report, approved: False, review_markdown}``.
    """

    try:
        return get_orchestrator().prepare_script_plan(
            project_id,
            beats=beats,
            raw_text=raw_text,
            script_source=script_source,
        )
    except Exception as error:
        return _error_payload(error)


@mcp.tool()
def approve_script(
    project_id: str,
    approved: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """Aprueba (o revoca) el guion preparado antes de sintetizar audio (SF9.2).

    Exige un plan previo y claridad aprobada; con ``force=True`` aprueba aun
    con issues. Devuelve el plan actualizado y su ``review_markdown``.
    """

    try:
        return get_orchestrator().approve_script_plan(project_id, approved=approved, force=force)
    except Exception as error:
        return _error_payload(error)


@mcp.tool()
def get_project_script(project_id: str) -> dict[str, Any] | None:
    """Devuelve el plan de guion persistido y su storyboard, o ``None`` si falta."""

    try:
        return get_orchestrator().get_script_plan(project_id)
    except Exception as error:
        return _error_payload(error)


@mcp.prompt()
def video_production_intake(topic: str = "") -> str:
    """Guía estructurada de intake creativo antes de generar guion o escenas.

    El cliente MCP hace estas preguntas al usuario y solo después llama a
    ``configure_video_brief``; no redacta guion ni escenas antes del brief.
    """

    topic_text = topic.strip() or "(tema aún por definir)"
    return (
        "Guía de intake de producción de video — completa estos pasos con el "
        f"usuario ANTES de generar guion o escenas. Tema: {topic_text}.\n"
        "\n"
        "1. Voces: ¿monólogo o diálogo multi-voz?\n"
        "   - Pregunta si quiere 1 voz (`voice_mode='monologue'`, "
        "`speaker_count=1`) o N voces (`voice_mode='dialogue'`, "
        "`speaker_count>=2`). Una sola voz es más directa; el diálogo reparte "
        "roles (narrador, invitado, participante...).\n"
        "2. Reparto (`voice_cast`, uno por hablante, en orden):\n"
        "   - Para cada hablante pregunta el rol, el género de la voz "
        "(`female`/`male`/`neutral`/`any`), el acento/variante regional si "
        "importa (ej. `es-ES`, `es-MX`, `es-CO`) y si prefiere una voz "
        "`preset` del catálogo (ver `list_voices`) o una voz `clone` con su "
        "muestra (campo `reference_audio_path`).\n"
        "   - Si el usuario ya sabe qué voz quiere, acepta un `voice_id` "
        "explícito; si no, deja `gender`/`accent` y el sistema resuelve voces "
        "distintas automáticamente sin repetir.\n"
        "3. Tono del guion (`script_tone`): elige uno entre "
        "`divulgativo_dinamico`, `academico_riguroso`, `humor_sarcastico`, "
        "`ejecutivo_conciso` o `storytelling`.\n"
        "4. Estilo visual y paleta: elige `visual_style` entre "
        "`graficos_estadisticos`, `isometrico_3d`, `motion_graphics_2d`, "
        "`diagramas_flujo` o `mixto`, y `palette` entre `dark_neon`, "
        "`editorial_claro` o `cientifico_3b1b`.\n"
        "5. Figuras (`figure_ids`): consulta antes `list_figure_catalog` y "
        "ofrece al usuario las figuras creables (IDs) que encajen con el "
        "tema. Si ninguna encaja, elige `custom_figure` y pide la "
        "`custom_figure_spec` libre (qué debe mostrar, datos y parámetros) "
        "en lenguaje natural.\n"
        "6. Duración y formato: pregunta la duración objetivo "
        "(`target_duration_s`, defecto 35 s) y el `aspect_ratio` (`9:16` "
        "vertical-short, `16:9`, `1:1` o `4:5`), más `language` y si quiere "
        "subtítulos quemados (`burn_subtitles`).\n"
        "7. Fuente del guion (pregunta obligatoria): ¿El usuario trae su "
        "propio guion (`user_exact` literal o `user_polish` borrador) o quiere "
        "una propuesta desde el tema (`topic`) para revisarla con "
        "`prepare_and_review_script` y aprobarla con `approve_script` ANTES de "
        "sintetizar audio?\n"
        "   - Si trae su guion, pídeselo literal (o como borrador a pulir), "
        "configúralo con `script_source='user_exact'|'user_polish'` y "
        "`user_script` en `configure_video_brief`.\n"
        "   - Si quiere una propuesta (`topic`), redacta beats claros "
        "(pocos números por beat, <= 9 s por beat, un beat que explique el "
        "porqué y nada de jerga sin traducir) y entrégalos estructurados.\n"
        "8. Cierre: presenta un resumen del brief, llama a "
        "`configure_video_brief(project_id, ...)` con las respuestas, prepara "
        "el guion con `prepare_and_review_script(project_id, ...)` y muestra "
        "su `review_markdown`; solo tras `approve_script(project_id)` "
        "aprobado sintetiza audio y genera escenas usando el "
        "`resolved_cast` devuelto."
    )


@mcp.tool()
def create_project(
    project_id: str,
    title: str,
    width: int = 1080,
    height: int = 1920,
    fps: int = 60,
    description: str = "",
    topic: str = "",
) -> dict[str, Any]:
    """Create a video project workspace (vertical 9:16 by default, 60 FPS).

    ``topic`` is an alias for ``description`` so agents can use either name.
    """

    try:
        return get_orchestrator().create_project(
            project_id,
            title,
            width=width,
            height=height,
            fps=fps,
            description=description or topic,
        )
    except Exception as error:
        return _error_payload(error)


@mcp.tool()
def synthesize_dialogue(
    project_id: str,
    lines: list[dict[str, Any]],
) -> dict[str, Any]:
    """Synthesize multi-voice dialogue, build dialogue_master.wav and align words."""

    try:
        return get_orchestrator().synthesize_and_align(project_id, lines)
    except Exception as error:
        return _error_payload(error)


@mcp.tool()
def save_and_validate_scene(
    project_id: str,
    scene_index: int,
    title: str,
    start_ms: int,
    end_ms: int,
    html_content: str | None = None,
    prompt: str = "",
    provider: str | None = None,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save or generate one HTML scene and validate it in headless Chromium."""

    try:
        kwargs: dict[str, Any] = {}
        if manifest is not None:
            kwargs["manifest"] = manifest
        return get_orchestrator().save_and_validate_scene(
            project_id,
            scene_index,
            title,
            start_ms,
            end_ms,
            html_content=html_content,
            prompt=prompt,
            provider=provider,
            **kwargs,
        )
    except Exception as error:
        return _error_payload(error)


@mcp.tool()
def render_project_video(
    project_id: str,
    burn_subtitles: bool = True,
    fps: int | None = None,
    image_format: str | None = None,
    jpeg_quality: int | None = None,
    parallel_workers: int | None = None,
    backend: str = "auto",
) -> dict[str, Any]:
    """Render validated scenes frame-by-frame at the project FPS into final.mp4.

    ``fps`` optionally overrides and persists the project frame rate before render.
    ``image_format``/``jpeg_quality``/``parallel_workers`` (SF7.3) ajustan la
    captura Chromium sin cambiar el defecto PNG mono-worker.
    ``backend`` chooses between 'auto', 'hyperframes' or 'playwright'.
    """

    try:
        orchestrator = get_orchestrator()
        kwargs: dict[str, Any] = {
            "burn_subtitles": burn_subtitles,
            "backend": backend,
        }
        if fps is not None:
            kwargs["fps"] = fps
        if image_format is not None:
            kwargs["image_format"] = image_format
        if jpeg_quality is not None:
            kwargs["jpeg_quality"] = jpeg_quality
        if parallel_workers is not None:
            kwargs["parallel_workers"] = parallel_workers
        return orchestrator.render_project(project_id, **kwargs)
    except Exception as error:
        return _error_payload(error)


@mcp.tool()
def audit_project_visuals(
    project_id: str,
    backend: str = "auto",
) -> dict[str, Any]:
    """Audita las escenas visuales y la composición HyperFrames o Playwright."""
    try:
        return get_orchestrator().audit_project_visuals(
            project_id=project_id,
            backend=backend,  # type: ignore[arg-type]
        )
    except Exception as error:
        return _error_payload(error)


def main() -> None:
    """Run the MCP server over stdio (used by IDE and agent integrations)."""

    mcp.run()


if __name__ == "__main__":
    main()


__all__ = [
    "FastMCP",
    "approve_script",
    "audit_project_visuals",
    "configure_video_brief",
    "create_project",
    "get_orchestrator",
    "get_project_brief",
    "get_project_script",
    "list_figure_catalog",
    "list_voices",
    "main",
    "mcp",
    "prepare_and_review_script",
    "register_voice",
    "render_project_video",
    "save_and_validate_scene",
    "set_orchestrator",
    "synthesize_dialogue",
    "video_production_intake",
]
