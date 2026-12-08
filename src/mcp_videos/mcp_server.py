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
    "audit_project_visuals",
    "create_project",
    "get_orchestrator",
    "list_figure_catalog",
    "list_voices",
    "main",
    "mcp",
    "register_voice",
    "render_project_video",
    "save_and_validate_scene",
    "set_orchestrator",
    "synthesize_dialogue",
]
