"""Deterministic virtual-clock harness injection and Playwright scene validation."""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

from mcp_videos.core.models import Project, Scene, ValidationStatus
from mcp_videos.core.workspace import WorkspaceManager
from mcp_videos.db.repositories import SceneRepository
from mcp_videos.scenes.manifest import (
    SceneManifest,
    find_manifest_for_html,
    find_step_anchor_positions,
    parse_manifest,
    validate_manifest,
)

HARNESS_MARKER = "data-mcp-videos-harness"
HARNESS_GLOBAL = "__MCP_VIDEOS_HARNESS__"
HARNESS_PATH = Path(__file__).with_name("harness.js")
CHROMIUM_ENV_VARS = (
    "MCP_VIDEOS_CHROMIUM_PATH",
    "PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH",
)
CHROMIUM_BINARIES = (
    "chromium",
    "chromium-browser",
    "google-chrome",
    "google-chrome-stable",
    "microsoft-edge",
)
DEFAULT_VIEWPORT_WIDTH = 1080
DEFAULT_VIEWPORT_HEIGHT = 1920
DEFAULT_TIMEOUT_MS = 15_000.0
DEFAULT_LAUNCH_ARGS = ("--disable-dev-shm-usage", "--hide-scrollbars")
_HEAD_OPEN_RE = re.compile(r"<head\b[^>]*>", flags=re.IGNORECASE)
_HTML_OPEN_RE = re.compile(r"<html\b[^>]*>", flags=re.IGNORECASE)
_DOCTYPE_RE = re.compile(r"^\s*<!doctype\b[^>]*>", flags=re.IGNORECASE)
_CLOCK_RE = re.compile(r"__setFrameTime\s*(?:=|:)", flags=re.IGNORECASE)
_COMPOSITION_ID_RE = re.compile(r"data-composition-id\s*=", flags=re.IGNORECASE)
_HARNESS_CACHE: str | None = None


class SceneValidationError(RuntimeError):
    """Raised when the validator cannot prepare or run a scene."""


class ManifestValidationError(SceneValidationError):
    """Escena rechazada por su manifiesto; el estado previo queda intacto."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = list(errors)
        super().__init__("escena rechazada por su manifiesto: " + "; ".join(self.errors))


def compute_html_sha256(content: str | bytes) -> str:
    """Devuelve el SHA-256 hex del HTML aprobado que persiste ``scenes``."""
    payload = content.encode("utf-8") if isinstance(content, str) else bytes(content)
    return hashlib.sha256(payload).hexdigest()


def resolve_manifest(
    manifest: SceneManifest | Mapping[str, Any] | str | Path | None,
    *,
    html_path: Path | None = None,
) -> SceneManifest | None:
    """Resuelve un manifiesto explicito o el sidecar junto al HTML, si existe."""
    if manifest is not None:
        return parse_manifest(manifest)
    if html_path is not None:
        sidecar = find_manifest_for_html(html_path)
        if sidecar is not None:
            return parse_manifest(sidecar)
    return None


@dataclass(slots=True)
class ValidationResult:
    """Structured outcome of a headless DOM/JS validation pass."""

    duration_ms: int = 0
    checked_times_ms: list[float] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    iso_line_problems: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.errors

    @property
    def status(self) -> ValidationStatus:
        return ValidationStatus.VALID if self.valid else ValidationStatus.INVALID

    @property
    def validation_status(self) -> ValidationStatus:
        return self.status

    @property
    def console_errors(self) -> list[str]:
        return list(self.errors)

    def as_dict(self) -> dict[str, Any]:
        return {
            "validation_status": self.status.value,
            "valid": self.valid,
            "duration_ms": self.duration_ms,
            "checked_times_ms": list(self.checked_times_ms),
            "validation_errors": list(self.errors),
            "iso_line_problems": list(self.iso_line_problems),
        }


def load_harness_script() -> str:
    """Read the JavaScript harness bundled inside the scenes package."""

    global _HARNESS_CACHE
    if _HARNESS_CACHE is None:
        try:
            _HARNESS_CACHE = HARNESS_PATH.read_text(encoding="utf-8")
        except OSError as exc:
            raise SceneValidationError(f"No se pudo leer harness.js: {exc}") from exc
    return _HARNESS_CACHE


def _is_instrumented(html: str) -> bool:
    lower = html.lower()
    return HARNESS_MARKER in lower or HARNESS_GLOBAL.lower() in lower


def html_declares_clock(html: str) -> bool:
    """Whether the document already assigns its own ``__setFrameTime``."""

    return _CLOCK_RE.search(html) is not None


def is_hyperframes_composition(html: str) -> bool:
    """Indica si el documento HTML declara una composición HyperFrames."""

    return _COMPOSITION_ID_RE.search(html) is not None


def needs_harness(html: str) -> bool:
    """Return ``True`` when neither the harness nor a clock contract is present."""

    return not _is_instrumented(html) and not html_declares_clock(html)


def _harness_script_tag(harness_js: str | None = None) -> str:
    script = load_harness_script() if harness_js is None else harness_js
    safe_script = re.sub(r"</script", r"<\\/script", script, flags=re.IGNORECASE)
    return f'<script {HARNESS_MARKER}="1">\n{safe_script}\n</script>'


def inject_harness(
    html: str,
    harness_js: str | None = None,
    *,
    force: bool = False,
) -> str:
    """Inject ``harness.js`` into ``<head>`` without touching the rest of the document."""

    if not isinstance(html, str):
        raise TypeError("html debe ser una cadena de texto")

    if _is_instrumented(html):
        return html
    if not force and html_declares_clock(html):
        return html

    tag = _harness_script_tag(harness_js)
    head_match = _HEAD_OPEN_RE.search(html)
    if head_match is not None:
        return html[: head_match.end()] + "\n" + tag + html[head_match.end() :]

    html_match = _HTML_OPEN_RE.search(html)
    if html_match is not None:
        return html[: html_match.end()] + f"\n<head>{tag}</head>" + html[html_match.end() :]

    doctype_match = _DOCTYPE_RE.match(html)
    if doctype_match is not None:
        return html[: doctype_match.end()] + f"\n<head>{tag}</head>" + html[doctype_match.end() :]

    return f"{tag}\n{html}"


def prepare_scene_html(html: str, harness_js: str | None = None) -> str:
    """Alias used by generators and orchestrators to prepare a scene document."""

    return inject_harness(html, harness_js)


def inject_harness_into_html(
    html: str,
    harness_js: str | None = None,
    *,
    force: bool = False,
) -> str:
    """Explicit alias for harness injection."""

    return inject_harness(html, harness_js, force=force)


def find_chromium_executable() -> str | None:
    """Resolve an explicit or system Chromium binary when Playwright's bundle is absent."""

    for variable in CHROMIUM_ENV_VARS:
        value = os.environ.get(variable)
        if value:
            candidate = Path(value).expanduser()
            if candidate.is_file():
                return str(candidate)
    for binary in CHROMIUM_BINARIES:
        resolved = shutil.which(binary)
        if resolved:
            return resolved

    # Búsqueda en rutas de instalación de Playwright en Windows y Linux
    roots = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "ms-playwright",
        Path.home() / ".cache" / "ms-playwright",
    ]
    patterns = (
        "chromium-*/chrome-win64/chrome.exe",
        "chromium_headless_shell-*/chrome-headless-shell-win64/chrome-headless-shell.exe",
        "chromium-*/chrome-linux/chrome",
        "chromium_headless_shell-*/chrome-linux/chrome",
    )
    for root in roots:
        if root.is_dir():
            for pat in patterns:
                matches = sorted(root.glob(pat), reverse=True)
                for match in matches:
                    if match.is_file():
                        return str(match)

    return None


def _normalize_message(error: object) -> str:
    message = str(error).strip()
    return message or error.__class__.__name__


def _deduplicate(errors: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for error in errors:
        if error not in seen:
            seen.add(error)
            unique.append(error)
    return unique


class SceneValidator:
    """Validate scene HTML inside headless Chromium and persist the quality gate."""

    def __init__(
        self,
        repository: SceneRepository | None = None,
        workspace: WorkspaceManager | None = None,
        *,
        width: int = DEFAULT_VIEWPORT_WIDTH,
        height: int = DEFAULT_VIEWPORT_HEIGHT,
        timeout_ms: float = DEFAULT_TIMEOUT_MS,
        headless: bool = True,
        executable_path: str | Path | None = None,
        launch_args: Sequence[str] | None = None,
    ) -> None:
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ValueError("width debe ser un entero > 0")
        if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
            raise ValueError("height debe ser un entero > 0")
        if timeout_ms <= 0:
            raise ValueError("timeout_ms debe ser > 0")
        if executable_path is not None:
            executable_path = Path(executable_path).expanduser()

        self.repository = repository
        self.workspace = workspace
        self.width = width
        self.height = height
        self.timeout_ms = float(timeout_ms)
        self.headless = headless
        self.executable_path = executable_path
        self.launch_args = tuple(DEFAULT_LAUNCH_ARGS if launch_args is None else launch_args)

    def _launch_browser(self, playwright: Any) -> Any:
        kwargs: dict[str, Any] = {
            "headless": self.headless,
            "args": list(self.launch_args),
        }
        if self.executable_path is not None:
            return playwright.chromium.launch(
                executable_path=str(self.executable_path),
                **kwargs,
            )
        try:
            return playwright.chromium.launch(**kwargs)
        except PlaywrightError as bundled_error:
            fallback = find_chromium_executable()
            if fallback is None:
                raise SceneValidationError(
                    "No hay Chromium disponible para Playwright ni en el sistema"
                ) from bundled_error
            return playwright.chromium.launch(executable_path=fallback, **kwargs)

    def validate_html(
        self,
        html: str,
        *,
        duration_ms: int,
        html_path: Path | str | None = None,
        width: int | None = None,
        height: int | None = None,
        manifest: SceneManifest | Mapping[str, Any] | str | Path | None = None,
        words: Sequence[object] | None = None,
        scene_start_ms: int = 0,
        check_iso_lines: bool | None = None,
    ) -> ValidationResult:
        """Instrument ``html`` and validate it at ``t=0``, ``t=dur/2`` and ``t=dur``.

        Si se pasa un manifiesto (o existe su sidecar junto a ``html_path``),
        anade los errores de contrato guion-pantalla y el chequeo de timing
        por ancla a :attr:`ValidationResult.errors`.
        """

        if isinstance(duration_ms, bool) or not isinstance(duration_ms, int):
            raise ValueError("duration_ms debe ser un entero")
        if duration_ms <= 0:
            raise ValueError("duration_ms debe ser > 0")

        prepared = inject_harness(html)
        viewport_width = self.width if width is None else width
        viewport_height = self.height if height is None else height
        resolved_manifest = resolve_manifest(
            manifest,
            html_path=Path(html_path) if html_path is not None else None,
        )

        if html_path is None:
            with tempfile.TemporaryDirectory(prefix="mcp-videos-scene-") as temp_dir:
                target = Path(temp_dir) / "scene.html"
                target.write_text(prepared, encoding="utf-8")
                result = self._validate_file(
                    target,
                    duration_ms=duration_ms,
                    width=viewport_width,
                    height=viewport_height,
                    manifest=resolved_manifest,
                    words=words,
                    scene_start_ms=scene_start_ms,
                    check_iso_lines=check_iso_lines,
                    raw_html=prepared,
                )
        else:
            target = Path(html_path).expanduser()
            if not target.is_absolute():
                target = target.resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(prepared, encoding="utf-8")
            result = self._validate_file(
                target,
                duration_ms=duration_ms,
                width=viewport_width,
                height=viewport_height,
                manifest=resolved_manifest,
                words=words,
                scene_start_ms=scene_start_ms,
                check_iso_lines=check_iso_lines,
                raw_html=prepared,
            )

        if resolved_manifest is not None:
            extra = validate_manifest(resolved_manifest, html=prepared, words=words)
            result.errors = _deduplicate([*result.errors, *extra])
        return result

    def validate_file(
        self,
        html_path: Path | str,
        *,
        duration_ms: int,
        width: int | None = None,
        height: int | None = None,
        check_iso_lines: bool | None = None,
    ) -> ValidationResult:
        """Read, instrument and validate an existing scene file."""

        target = Path(html_path).expanduser()
        if not target.is_file():
            raise SceneValidationError(f"No existe la escena: {target}")
        html = target.read_text(encoding="utf-8")
        return self.validate_html(
            html,
            duration_ms=duration_ms,
            html_path=target,
            width=width,
            height=height,
            check_iso_lines=check_iso_lines,
        )

    def _validate_file(
        self,
        scene_path: Path,
        *,
        duration_ms: int,
        width: int,
        height: int,
        manifest: SceneManifest | None = None,
        words: Sequence[object] | None = None,
        scene_start_ms: int = 0,
        check_iso_lines: bool | None = None,
        raw_html: str | None = None,
    ) -> ValidationResult:
        times = [0.0, duration_ms / 2.0, float(duration_ms)]
        result = ValidationResult(duration_ms=duration_ms, checked_times_ms=list(times))

        with sync_playwright() as playwright:
            browser = self._launch_browser(playwright)
            try:
                context = browser.new_context(
                    viewport={"width": width, "height": height},
                    device_scale_factor=1,
                )
                page = context.new_page()
                page.set_default_timeout(self.timeout_ms)

                page.on("pageerror", self._make_pageerror_handler(result))
                page.on("console", self._make_console_handler(result))
                page.on("requestfailed", self._make_requestfailed_handler(result))
                page.on("response", self._make_response_handler(result))

                try:
                    page.goto(
                        scene_path.resolve().as_uri(),
                        wait_until="load",
                        timeout=self.timeout_ms,
                    )
                except PlaywrightError as exc:
                    result.errors.append(f"navigation: {_normalize_message(exc)}")
                else:
                    self._inspect_and_seek(
                        page,
                        times,
                        result,
                        manifest=manifest,
                        words=words,
                        scene_start_ms=scene_start_ms,
                    )
                    html_source = raw_html or ""
                    if not html_source and scene_path.is_file():
                        with contextlib.suppress(OSError):
                            html_source = scene_path.read_text(encoding="utf-8")

                    should_check_iso = check_iso_lines is True or (
                        check_iso_lines is None
                        and (
                            'data-audit-lines="1"' in html_source
                            or 'data-audit-lines="true"' in html_source
                            or ".iso-plate" in html_source
                            or 'class="iso-plate"' in html_source
                        )
                    )
                    if should_check_iso:
                        self._audit_iso_lines(
                            page,
                            result,
                            check_iso_lines=check_iso_lines,
                            raw_html=html_source,
                        )

                with contextlib.suppress(PlaywrightError):
                    context.close()
            finally:
                browser.close()

        result.errors = _deduplicate(result.errors)
        return result

    def _audit_iso_lines(
        self,
        page: Any,
        result: ValidationResult,
        *,
        check_iso_lines: bool | None = None,
        raw_html: str = "",
    ) -> None:
        try:
            has_target = page.evaluate(
                """() => Boolean(document.querySelector(".iso-plate, .iso-svg"))"""
            )
            if not has_target:
                return

            from mcp_videos.scenes.anatomy_kit import load_line_ends_script

            page.evaluate(load_line_ends_script())
            selector = page.evaluate(
                """() => document.querySelector(".iso-plate") ? ".iso-plate" : ".iso-svg" """
            )
            audit_result = page.evaluate(
                f"""() => {{
                    if (typeof window.lineEnds !== 'function') return null;
                    try {{
                        return window.lineEnds({{ select: '{selector}', tolerance: 1.5 }});
                    }} catch (e) {{
                        return {{ error: String(e) }};
                    }}
                }}"""
            )
            if audit_result and isinstance(audit_result, dict):
                problems = audit_result.get("problems") or []
                strict = (
                    check_iso_lines is True
                    or 'data-audit-lines="1"' in raw_html
                    or 'data-audit-lines="true"' in raw_html
                )
                for item in problems:
                    prob_str = f"iso-line flotante: {item}" if isinstance(item, dict) else str(item)
                    result.iso_line_problems.append(prob_str)
                    if strict:
                        result.errors.append(prob_str)
        except PlaywrightError as exc:
            result.errors.append(f"iso_lines: {_normalize_message(exc)}")

    @staticmethod
    def _make_pageerror_handler(result: ValidationResult) -> Any:
        def handle_pageerror(error: object) -> None:
            result.errors.append(f"pageerror: {_normalize_message(error)}")

        return handle_pageerror

    @staticmethod
    def _make_console_handler(result: ValidationResult) -> Any:
        def handle_console(message: Any) -> None:
            try:
                if message.type == "error":
                    result.errors.append(f"console.error: {message.text}")
            except Exception:
                return

        return handle_console

    @staticmethod
    def _make_requestfailed_handler(result: ValidationResult) -> Any:
        def handle_requestfailed(request: Any) -> None:
            failure = getattr(request, "failure", None)
            reason = failure if isinstance(failure, str) and failure else "fallo de carga"
            result.errors.append(f"requestfailed: {request.url} ({reason})")

        return handle_requestfailed

    @staticmethod
    def _make_response_handler(result: ValidationResult) -> Any:
        def handle_response(response: Any) -> None:
            try:
                status = int(response.status)
                if status >= 400:
                    result.errors.append(f"http {status}: {response.url}")
            except Exception:
                return

        return handle_response

    def _inspect_and_seek(
        self,
        page: Any,
        times: Sequence[float],
        result: ValidationResult,
        *,
        manifest: SceneManifest | None = None,
        words: Sequence[object] | None = None,
        scene_start_ms: int = 0,
    ) -> None:
        try:
            contracts = page.evaluate(
                """
                () => ({
                    hasClock: typeof window.__setFrameTime === 'function',
                    hasTimeline: Boolean(
                        window.__timelines &&
                        typeof window.__timelines["main"] === 'object' &&
                        window.__timelines["main"] !== null
                    ),
                })
                """
            )
        except PlaywrightError as exc:
            result.errors.append(f"clock: {_normalize_message(exc)}")
            return

        has_clock = bool(contracts.get("hasClock"))
        has_timeline = bool(contracts.get("hasTimeline"))

        if not has_clock and not has_timeline:
            result.errors.append(
                "window.__setFrameTime ni window.__timelines['main'] están definidos"
            )
            return

        try:
            has_content = bool(
                page.evaluate(
                    """
                    () => Boolean(
                      document.body &&
                      (document.body.childElementCount > 0 ||
                       document.body.textContent.trim().length > 0)
                    )
                    """
                )
            )
        except PlaywrightError as exc:
            result.errors.append(f"dom: {_normalize_message(exc)}")
            has_content = False

        if not has_content:
            result.errors.append("el DOM de la escena está vacío")

        for time_ms in times:
            try:
                page.evaluate(
                    """
                    (timeMs) => {
                      if (typeof window.__setFrameTime === 'function') {
                        return window.__setFrameTime(timeMs);
                      }
                      if (
                        window.__timelines &&
                        window.__timelines["main"] &&
                        typeof window.__timelines["main"].seek === 'function'
                      ) {
                        return window.__timelines["main"].seek(timeMs / 1000.0);
                      }
                      throw new Error(
                        'Ni window.__setFrameTime ni window.__timelines["main"].seek existen'
                      );
                    }
                    """,
                    time_ms,
                )
            except PlaywrightError as exc:
                result.errors.append(f"seek t={time_ms:g}ms: {_normalize_message(exc)}")

        if manifest is not None and words:
            self._check_step_timing(page, manifest, words, scene_start_ms, result)

    def _check_step_timing(
        self,
        page: Any,
        manifest: SceneManifest,
        words: Sequence[object],
        scene_start_ms: int,
        result: ValidationResult,
    ) -> None:
        """Verifica en Chromium que cada ``[data-claim]`` llega con su palabra.

        Para cada step busca ``seek(t_ancla-50ms)`` vs ``seek(t_ancla+150ms)``:
        el valor declarado no debe verse en ``[data-claim="<clave>"]`` antes
        del ancla y si debe verse despues. Si la escena no usa la convencion
        ``data-claim`` el chequeo se omite (no se inventa un defecto).
        """

        starts: list[int] = []
        for item in words:
            if isinstance(item, Mapping):
                raw_start = item.get("start_ms", item.get("startMs", 0))
            else:
                raw_start = getattr(item, "start_ms", 0)
            starts.append(int(raw_start) if isinstance(raw_start, (int, float)) else 0)
        positions = find_step_anchor_positions(manifest, words)
        for step, position in zip(manifest.steps, positions, strict=False):
            if position < 0 or position >= len(starts) or not step.show:
                continue
            absolute_ms = starts[position]
            anchor_ms = (
                absolute_ms - scene_start_ms
                if scene_start_ms > 0 and absolute_ms >= scene_start_ms
                else absolute_ms
            )
            for key, expected in step.show.items():
                safe_key = str(key).replace('"', "").replace("\\", "")
                selector = f'[data-claim="{safe_key}"]'
                try:
                    probe = page.evaluate(
                        """
                        ([selector, timeMs]) => {
                          const setter = window.__setFrameTime;
                          if (typeof setter !== 'function') return null;
                          setter(timeMs);
                          const node = document.querySelector(selector);
                          return node ? node.textContent : null;
                        }
                        """,
                        [selector, max(0.0, float(anchor_ms) - 50.0)],
                    )
                except PlaywrightError as exc:
                    result.errors.append(f"step timing: {_normalize_message(exc)}")
                    return
                if probe is None:
                    continue  # la escena no usa data-claim para esta clave
                if anchor_ms > 0 and str(expected) in str(probe):
                    result.errors.append(
                        f"manifest: {key}={expected!r} ya visible antes de "
                        f"su ancla {step.anchor_word!r} (t-50ms)"
                    )
                try:
                    after = page.evaluate(
                        """
                        ([selector, timeMs]) => {
                          const setter = window.__setFrameTime;
                          if (typeof setter !== 'function') return null;
                          setter(timeMs);
                          const node = document.querySelector(selector);
                          return node ? node.textContent : null;
                        }
                        """,
                        [selector, float(anchor_ms) + 150.0],
                    )
                except PlaywrightError as exc:
                    result.errors.append(f"step timing: {_normalize_message(exc)}")
                    return
                if after is not None and str(expected) not in str(after):
                    result.errors.append(
                        f"manifest: {key}={expected!r} no aparece tras "
                        f"su ancla {step.anchor_word!r} (t+150ms)"
                    )

    def validate_scene(
        self,
        scene: Scene,
        *,
        project: Project | None = None,
        workspace: WorkspaceManager | None = None,
        html_content: str | None = None,
        manifest: SceneManifest | Mapping[str, Any] | str | Path | None = None,
        words: Sequence[object] | None = None,
        check_iso_lines: bool | None = None,
    ) -> Scene:
        """Validate an already persisted scene and update its repository gate.

        Con manifiesto (explicito o sidecar), la validacion es atomica: se
        valida en temporal y solo se escribe/publica si pasa; si falla se
        lanza :class:`ManifestValidationError` sin tocar el HTML en disco
        ni el registro previo (incluido su ``html_sha256``).
        """

        resolved_workspace = workspace or self.workspace
        if resolved_workspace is None:
            raise SceneValidationError("Se requiere un WorkspaceManager para validar escenas")

        candidate = Path(scene.html_path)
        if candidate.is_absolute():
            scene_path = candidate.resolve()
        else:
            scene_path = resolved_workspace.resolve_project_path(scene.project_id, candidate)

        if html_content is None:
            if not scene_path.is_file():
                raise SceneValidationError(f"No existe la escena: {scene_path}")
            html_content = scene_path.read_text(encoding="utf-8")

        prepared = inject_harness(html_content)
        resolved_manifest = resolve_manifest(manifest, html_path=scene_path)
        width = project.width if project is not None else self.width
        height = project.height if project is not None else self.height
        if resolved_manifest is not None:
            result = self.validate_html(
                prepared,
                duration_ms=scene.end_ms - scene.start_ms,
                html_path=None,
                width=width,
                height=height,
                manifest=resolved_manifest,
                words=words,
                scene_start_ms=scene.start_ms,
                check_iso_lines=check_iso_lines,
            )
            if not result.valid:
                raise ManifestValidationError(result.errors)
            scene_path.parent.mkdir(parents=True, exist_ok=True)
            scene_path.write_text(prepared, encoding="utf-8")
            html_sha256 = compute_html_sha256(prepared)
        else:
            scene_path.parent.mkdir(parents=True, exist_ok=True)
            scene_path.write_text(prepared, encoding="utf-8")
            result = self.validate_html(
                prepared,
                duration_ms=scene.end_ms - scene.start_ms,
                html_path=scene_path,
                width=width,
                height=height,
                check_iso_lines=check_iso_lines,
            )
            html_sha256 = compute_html_sha256(prepared) if result.valid else None

        if self.repository is None:
            updates: dict[str, Any] = {
                "validation_status": result.status,
                "validation_errors": list(result.errors),
            }
            if html_sha256 is not None:
                updates["html_sha256"] = html_sha256
            return scene.model_copy(update=updates)
        return self.repository.update_validation(
            scene.project_id,
            scene.scene_index,
            result.status,
            result.errors,
            html_sha256=html_sha256,
        )

    def validate_and_save(
        self,
        project_id: str,
        scene_index: int,
        html_content: str,
        start_ms: int,
        end_ms: int,
        *,
        title: str | None = None,
        prompt_used: str = "",
        width: int | None = None,
        height: int | None = None,
        workspace: WorkspaceManager | None = None,
        manifest: SceneManifest | Mapping[str, Any] | str | Path | None = None,
        words: Sequence[object] | None = None,
        scene_start_ms: int | None = None,
        check_iso_lines: bool | None = None,
    ) -> Scene:
        """Write a scene into its workspace, validate it and persist the result.

        Modo atomico (manifiesto explicito o sidecar ``scene_XX.manifest.json``
        en el workspace): valida cifras/pasos y Chromium en temporal ANTES de
        escribir el HTML o hacer ``upsert``; si algo falla lanza
        :class:`ManifestValidationError` y preserva intactos el HTML y el
        registro previos. Al aprobar persiste ``html_sha256``. Sin manifiesto
        se conserva el flujo legacy (persiste ``invalid`` con errores).
        """

        if self.repository is None:
            raise SceneValidationError("Se requiere un SceneRepository para persistir escenas")

        resolved_workspace = workspace or self.workspace
        if resolved_workspace is None:
            raise SceneValidationError("Se requiere un WorkspaceManager para persistir escenas")

        if isinstance(start_ms, bool) or not isinstance(start_ms, int) or start_ms < 0:
            raise ValueError("start_ms debe ser un entero >= 0")
        if isinstance(end_ms, bool) or not isinstance(end_ms, int) or end_ms <= start_ms:
            raise ValueError("end_ms debe ser mayor que start_ms")

        resolved_workspace.ensure_project_dirs(project_id)
        prepared = inject_harness(html_content)
        scene_path = resolved_workspace.scene_html_path(project_id, scene_index)
        sidecar = resolved_workspace.scene_manifest_path(project_id, scene_index)
        resolved_manifest = (
            parse_manifest(sidecar)
            if manifest is None and sidecar.is_file()
            else resolve_manifest(manifest)
        )

        if resolved_manifest is not None:
            return self._validate_and_save_atomic(
                project_id=project_id,
                scene_index=scene_index,
                prepared=prepared,
                start_ms=start_ms,
                end_ms=end_ms,
                title=title,
                prompt_used=prompt_used,
                width=width,
                height=height,
                workspace=resolved_workspace,
                manifest=resolved_manifest,
                words=words,
                scene_start_ms=start_ms if scene_start_ms is None else scene_start_ms,
            )

        scene_path = resolved_workspace.write_scene_html(project_id, scene_index, prepared)
        relative_path = resolved_workspace.relative_project_path(project_id, scene_path)

        scene = Scene(
            project_id=project_id,
            scene_index=scene_index,
            title=title or f"Escena {scene_index:02d}",
            start_ms=start_ms,
            end_ms=end_ms,
            html_path=relative_path,
            prompt_used=prompt_used,
            validation_status=ValidationStatus.PENDING,
        )
        self.repository.upsert(scene)

        try:
            result = self.validate_html(
                prepared,
                duration_ms=end_ms - start_ms,
                html_path=scene_path,
                width=width,
                height=height,
                check_iso_lines=check_iso_lines,
            )
        except Exception as exc:
            result = ValidationResult(
                duration_ms=end_ms - start_ms,
                checked_times_ms=[0.0, (end_ms - start_ms) / 2.0, float(end_ms - start_ms)],
                errors=[f"validation exception: {_normalize_message(exc)}"],
            )

        return self.repository.update_validation(
            project_id,
            scene_index,
            result.status,
            result.errors,
            html_sha256=compute_html_sha256(prepared) if result.valid else None,
        )

    def _validate_and_save_atomic(
        self,
        *,
        project_id: str,
        scene_index: int,
        prepared: str,
        start_ms: int,
        end_ms: int,
        title: str | None,
        prompt_used: str,
        width: int | None,
        height: int | None,
        workspace: WorkspaceManager,
        manifest: SceneManifest,
        words: Sequence[object] | None,
        scene_start_ms: int | None = None,
    ) -> Scene:
        """Valida en memoria/temporal y solo publica si el contrato pasa."""

        pure_errors = validate_manifest(manifest, html=prepared, words=words)
        if pure_errors:
            raise ManifestValidationError(pure_errors)

        try:
            result = self.validate_html(
                prepared,
                duration_ms=end_ms - start_ms,
                html_path=None,
                width=width,
                height=height,
                manifest=manifest,
                words=words,
                scene_start_ms=start_ms if scene_start_ms is None else scene_start_ms,
            )
        except Exception as exc:
            raise ManifestValidationError(
                [f"validation exception: {_normalize_message(exc)}"]
            ) from exc
        if not result.valid:
            raise ManifestValidationError(result.errors)

        scene_path = workspace.write_scene_html(project_id, scene_index, prepared)
        relative_path = workspace.relative_project_path(project_id, scene_path)
        scene = Scene(
            project_id=project_id,
            scene_index=scene_index,
            title=title or f"Escena {scene_index:02d}",
            start_ms=start_ms,
            end_ms=end_ms,
            html_path=relative_path,
            prompt_used=prompt_used,
            validation_status=ValidationStatus.VALID,
            validation_errors=[],
            html_sha256=compute_html_sha256(prepared),
        )
        assert self.repository is not None
        return self.repository.upsert(scene)


__all__ = [
    "CHROMIUM_BINARIES",
    "CHROMIUM_ENV_VARS",
    "DEFAULT_TIMEOUT_MS",
    "DEFAULT_VIEWPORT_HEIGHT",
    "DEFAULT_VIEWPORT_WIDTH",
    "HARNESS_GLOBAL",
    "HARNESS_MARKER",
    "HARNESS_PATH",
    "ManifestValidationError",
    "SceneValidationError",
    "SceneValidator",
    "ValidationResult",
    "compute_html_sha256",
    "find_chromium_executable",
    "html_declares_clock",
    "inject_harness",
    "inject_harness_into_html",
    "is_hyperframes_composition",
    "load_harness_script",
    "needs_harness",
    "prepare_scene_html",
    "resolve_manifest",
]
