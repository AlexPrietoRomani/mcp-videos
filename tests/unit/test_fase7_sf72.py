"""Unit tests for Fase 7 SF7.2: single ASS layer and declarative scene contract."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from mcp_videos.core.models import Project, Scene, WordTimestamp
from mcp_videos.core.workspace import WorkspaceManager
from mcp_videos.db.connection import DatabaseManager
from mcp_videos.db.repositories import ProjectRepository, SceneRepository
from mcp_videos.render.engine import (
    RENDER_MODE_CSS,
    DeterministicRenderEngine,
    RenderEngineError,
    apply_render_mode_to_page,
)
from mcp_videos.render.subtitles import build_ass_document, compute_margin_v
from mcp_videos.scenes.manifest import (
    ManifestError,
    SceneManifest,
    extract_spoken_numbers,
    load_manifest,
    manifest_path_for_html,
    parse_manifest,
    validate_manifest,
    write_manifest,
)
from mcp_videos.scenes.validator import (
    ManifestValidationError,
    SceneValidator,
    ValidationResult,
)

PROJECT_ID = "short-sf72-unit"
PREVIEW_INDEX = (
    Path(__file__).resolve().parents[2] / "src" / "mcp_videos" / "preview" / "static" / "index.html"
)


@pytest.fixture
def db(tmp_path: Path) -> DatabaseManager:
    manager = DatabaseManager(tmp_path / "data" / "mcp_videos.sqlite")
    manager.apply_migrations()
    ProjectRepository(manager).create(
        Project(
            id=PROJECT_ID,
            title="SF7.2 unit",
            width=360,
            height=640,
            fps=60,
            total_duration_ms=1000,
        )
    )
    return manager


@pytest.fixture
def workspace(tmp_path: Path) -> WorkspaceManager:
    return WorkspaceManager(
        workspaces_root=tmp_path / "workspaces",
        voices_root=tmp_path / "data" / "voices",
    )


def margin_v_of(document: str) -> int:
    for line in document.splitlines():
        if line.startswith("Style: Shorts,"):
            return int(line.split(",")[21])
    raise AssertionError("falta la linea Style en el ASS")


class TestMarginV:
    def test_default_is_twelve_percent_not_eighteen(self) -> None:
        assert compute_margin_v(1920) == 230
        assert margin_v_of(build_ass_document([], 1080, 1920)) == 230

    def test_band_derived_margin(self) -> None:
        assert compute_margin_v(1920, 300) == 300
        document = build_ass_document([], 1080, 1920, safe_band_bottom_px=300)
        assert margin_v_of(document) == 300

    @pytest.mark.parametrize(
        ("height", "band", "expected"),
        [(640, 260, 260), (640, 5000, 640), (640, 10, 40), (100, None, 40)],
    )
    def test_clamps_and_floor(self, height: int, band: int | None, expected: int) -> None:
        assert compute_margin_v(height, band) == expected

    @pytest.mark.parametrize("value", [0, -5, True, 1.5])
    def test_rejects_invalid(self, value: object) -> None:
        with pytest.raises(ValueError):
            compute_margin_v(value)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            compute_margin_v(1920, value)  # type: ignore[arg-type]


class FakePage:
    """Pagina falsa que registra evaluate/add_style_tag sin navegador."""

    def __init__(self) -> None:
        self.evaluations: list[tuple[str, object]] = []
        self.styles: list[str] = []

    def evaluate(self, script: str, arg: object = None) -> None:
        self.evaluations.append((script, arg))

    def add_style_tag(self, *, content: str) -> None:
        self.styles.append(content)


class TestRenderModeHiding:
    def test_apply_render_mode_marks_and_hides_preview_overlays(self) -> None:
        page = FakePage()
        apply_render_mode_to_page(page)
        scripts = "\n".join(script for script, _ in page.evaluations)
        assert "render-mode" in scripts
        assert "data-render-mode" in scripts
        assert page.styles == [RENDER_MODE_CSS]
        assert ".word-cue" in RENDER_MODE_CSS
        assert ".caption-card" in RENDER_MODE_CSS
        assert "[data-preview-only]" in RENDER_MODE_CSS
        assert "display: none" in RENDER_MODE_CSS

    def test_templates_hide_caption_and_timecode_in_render_mode(self) -> None:
        root = Path(__file__).resolve().parents[2] / "src" / "mcp_videos" / "scenes" / "templates"
        technical = (root / "technical_explainer.html").read_text(encoding="utf-8")
        base = (root / "base_scene.html").read_text(encoding="utf-8")
        assert ".render-mode .caption-card" in technical
        assert 'data-preview-only="caption"' in technical
        assert 'data-preview-only="timecode"' in technical
        assert ".render-mode .clock" in base
        assert 'data-preview-only="timecode"' in base

    def test_preview_keeps_word_cues_visible(self) -> None:
        text = PREVIEW_INDEX.read_text(encoding="utf-8")
        assert ".word-cue {" in text
        assert "render-mode" not in text


class TestSpanishNumbers:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("treinta y uno grados", {"31"}),
            ("treinta y uno coma cuatro grados", {"31.4"}),
            ("treinta y uno punto veintiseis", {"31.26"}),
            ("a las quince treinta", {"15:30"}),
            ("noventa por ciento", {"90"}),
            ("31.4 °C", {"31.4"}),
            ("31,4 °C", {"31.4"}),
            ("15:30", {"15:30"}),
            ("90%", {"90"}),
        ],
    )
    def test_extraction(self, text: str, expected: set[str]) -> None:
        assert extract_spoken_numbers(text) == expected


def valid_manifest() -> SceneManifest:
    return parse_manifest(
        {
            "say": ["A las quince treinta hace treinta y uno coma cuatro grados de forma puntual"],
            "claims": {"reloj": "15:30", "temp": "31.4 °C"},
            "steps": [{"until_word": "puntual", "show": {"temp": "31.4 °C"}}],
        }
    )


VALID_HTML = (
    "<!DOCTYPE html><html><head></head><body>"
    "<p>A las 15:30</p><p>31.4 °C</p>"
    "<script>window.onFrameTime = function () {};</script>"
    "</body></html>"
)


class TestManifestParsing:
    def test_say_string_is_coerced_and_roundtrip(self, tmp_path: Path) -> None:
        manifest = parse_manifest({"say": "Hola puntual", "steps": []})
        assert manifest.say == ["Hola puntual"]
        target = manifest_path_for_html(tmp_path / "scene_00.html")
        assert target.name == "scene_00.manifest.json"
        write_manifest(manifest, target)
        assert load_manifest(target) == manifest

    def test_step_without_anchor_is_rejected(self) -> None:
        with pytest.raises(ManifestError):
            parse_manifest({"say": ["Hola"], "steps": [{"show": {"x": "1"}}]})

    def test_workspace_manifest_path(self, workspace: WorkspaceManager) -> None:
        path = workspace.scene_manifest_path(PROJECT_ID, 3)
        assert path.name == "scene_03.manifest.json"
        assert path.parent == workspace.scenes_dir(PROJECT_ID)


class TestManifestValidation:
    def test_valid_manifest_and_html_pass(self) -> None:
        assert validate_manifest(valid_manifest(), html=VALID_HTML) == []

    def test_decimal_contradiction_is_rejected(self) -> None:
        manifest = parse_manifest({"say": ["Hace treinta y uno grados puntual"]})
        errors = validate_manifest(manifest, html="<p>31.4 °C</p>")
        assert any("31.4" in error and "ausentes del guion" in error for error in errors)

    def test_time_contradiction_is_rejected(self) -> None:
        manifest = parse_manifest({"say": ["Llegamos a las tres en punto"]})
        errors = validate_manifest(manifest, html="<p>15:30</p>")
        assert any("15:30" in error for error in errors)

    def test_declared_value_not_in_script_is_rejected(self) -> None:
        manifest = parse_manifest(
            {
                "say": ["Tiempo puntual"],
                "steps": [{"until_word": "puntual", "show": {"temp": "31.4 °C"}}],
            }
        )
        errors = validate_manifest(manifest, html="<p>31.4 °C</p>")
        assert any("ausentes del guion" in error for error in errors)

    def test_step_without_valid_anchor_is_rejected(self) -> None:
        manifest = parse_manifest(
            {
                "say": ["Texto puntual y luego adelante"],
                "steps": [{"until_word": "inexistente", "show": {"x": "1"}}],
            }
        )
        errors = validate_manifest(manifest)
        assert any("sin ancla valida" in e and "inexistente" in e for e in errors)

    def test_steps_out_of_order_are_rejected(self) -> None:
        manifest = parse_manifest(
            {
                "say": ["Primero puntual y despues adelante"],
                "steps": [
                    {"until_word": "adelante", "show": {}},
                    {"start_word": "puntual", "show": {}},
                ],
            }
        )
        errors = validate_manifest(manifest)
        assert any("sin ancla valida" in error for error in errors)

    def test_anchor_must_exist_in_word_timestamps_range(self) -> None:
        manifest = parse_manifest(
            {
                "say": ["Texto puntual tranquilo"],
                "steps": [{"until_word": "puntual", "show": {}}],
            }
        )
        words = [
            WordTimestamp(word_index=0, word="Texto", start_ms=0, end_ms=200),
            WordTimestamp(word_index=1, word="tranquilo", start_ms=200, end_ms=400),
        ]
        errors = validate_manifest(manifest, words=words)
        assert any("sin ancla valida" in error for error in errors)
        words_ok = [
            *words,
            WordTimestamp(word_index=2, word="puntual", start_ms=400, end_ms=600),
        ]
        # orden: puntual aparece tras tranquilo en el rango nuevo
        assert validate_manifest(manifest, words=words_ok) == []

    def test_claims_must_be_visible_when_html_given(self) -> None:
        errors = validate_manifest(valid_manifest(), html="<p>Sin cifras</p>")
        assert any("no aparece en pantalla" in error for error in errors)


def stub_browser_ok(validator: SceneValidator, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(html: str, **kwargs: object) -> ValidationResult:
        return ValidationResult(duration_ms=int(kwargs.get("duration_ms", 0) or 0), errors=[])

    monkeypatch.setattr(validator, "validate_html", fake)


class TestAtomicValidateAndSave:
    def test_valid_manifest_persists_html_sha256(
        self, db: DatabaseManager, workspace: WorkspaceManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        validator = SceneValidator(SceneRepository(db), workspace)
        stub_browser_ok(validator, monkeypatch)
        scene = validator.validate_and_save(
            PROJECT_ID, 0, VALID_HTML, 0, 1000, title="Valida", manifest=valid_manifest()
        )
        assert scene.validation_status.value == "valid"
        path = workspace.scene_html_path(PROJECT_ID, 0)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert scene.html_sha256 == digest
        stored = SceneRepository(db).get_or_raise(PROJECT_ID, 0)
        assert stored.html_sha256 == digest

    def test_contradiction_rolls_back_previous_valid_scene(
        self, db: DatabaseManager, workspace: WorkspaceManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        validator = SceneValidator(SceneRepository(db), workspace)
        stub_browser_ok(validator, monkeypatch)
        validator.validate_and_save(
            PROJECT_ID, 0, VALID_HTML, 0, 1000, title="Valida", manifest=valid_manifest()
        )
        path = workspace.scene_html_path(PROJECT_ID, 0)
        before_bytes = path.read_bytes()
        before_row = SceneRepository(db).get_or_raise(PROJECT_ID, 0)

        bad_html = VALID_HTML.replace("31.4 °C", "99.9 °C")
        with pytest.raises(ManifestValidationError) as excinfo:
            validator.validate_and_save(
                PROJECT_ID, 0, bad_html, 0, 1000, title="Rota", manifest=valid_manifest()
            )
        assert any("99.9" in error for error in excinfo.value.errors)
        assert path.read_bytes() == before_bytes
        assert SceneRepository(db).get_or_raise(PROJECT_ID, 0) == before_row

    def test_unanchored_step_rolls_back_and_leaves_no_trace_on_first_save(
        self, db: DatabaseManager, workspace: WorkspaceManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        validator = SceneValidator(SceneRepository(db), workspace)
        stub_browser_ok(validator, monkeypatch)
        manifest = parse_manifest(
            {
                "say": ["Texto puntual"],
                "steps": [{"until_word": "fantasma", "show": {}}],
            }
        )
        with pytest.raises(ManifestValidationError):
            validator.validate_and_save(
                PROJECT_ID, 1, VALID_HTML, 0, 1000, title="Sin ancla", manifest=manifest
            )
        assert not workspace.scene_html_path(PROJECT_ID, 1).exists()
        assert SceneRepository(db).get(PROJECT_ID, 1) is None

    def test_browser_failure_rolls_back_when_manifest_present(
        self, db: DatabaseManager, workspace: WorkspaceManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        validator = SceneValidator(SceneRepository(db), workspace)
        stub_browser_ok(validator, monkeypatch)
        validator.validate_and_save(
            PROJECT_ID, 0, VALID_HTML, 0, 1000, title="Valida", manifest=valid_manifest()
        )
        path = workspace.scene_html_path(PROJECT_ID, 0)
        before_bytes = path.read_bytes()
        before_row = SceneRepository(db).get_or_raise(PROJECT_ID, 0)

        def fake_broken(html: str, **kwargs: object) -> ValidationResult:
            return ValidationResult(duration_ms=1000, errors=["pageerror: boom en Chromium"])

        monkeypatch.setattr(validator, "validate_html", fake_broken)
        with pytest.raises(ManifestValidationError):
            validator.validate_and_save(
                PROJECT_ID, 0, VALID_HTML, 0, 1000, title="Otra", manifest=valid_manifest()
            )
        assert path.read_bytes() == before_bytes
        assert SceneRepository(db).get_or_raise(PROJECT_ID, 0) == before_row

    def test_sidecar_manifest_enables_atomic_mode(
        self, db: DatabaseManager, workspace: WorkspaceManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        validator = SceneValidator(SceneRepository(db), workspace)
        stub_browser_ok(validator, monkeypatch)
        write_manifest(valid_manifest(), workspace.scene_manifest_path(PROJECT_ID, 0))
        scene = validator.validate_and_save(PROJECT_ID, 0, VALID_HTML, 0, 1000, title="Sidecar")
        assert scene.validation_status.value == "valid"
        assert scene.html_sha256

    def test_legacy_without_manifest_stamps_hash_when_valid(
        self, db: DatabaseManager, workspace: WorkspaceManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        validator = SceneValidator(SceneRepository(db), workspace)
        stub_browser_ok(validator, monkeypatch)
        scene = validator.validate_and_save(PROJECT_ID, 0, VALID_HTML, 0, 1000, title="Legacy")
        path = workspace.scene_html_path(PROJECT_ID, 0)
        assert scene.html_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


class TestRenderHashGate:
    def _engine(
        self, db: DatabaseManager, workspace: WorkspaceManager
    ) -> DeterministicRenderEngine:
        from mcp_videos.config import AppSettings

        return DeterministicRenderEngine(
            db, workspace, AppSettings(_env_file=None), fallback_chromium_path=None
        )

    def test_matching_hash_passes_and_tampering_is_rejected(
        self, db: DatabaseManager, workspace: WorkspaceManager
    ) -> None:
        engine = self._engine(db, workspace)
        project = ProjectRepository(db).get_or_raise(PROJECT_ID)
        path = workspace.write_scene_html(PROJECT_ID, 0, "<html><body>ok</body></html>")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        scene = Scene(
            project_id=PROJECT_ID,
            scene_index=0,
            title="Escena",
            start_ms=0,
            end_ms=1000,
            html_path="scenes/scene_00.html",
            validation_status="valid",
            html_sha256=digest,
        )
        assert engine.validate_scene_preconditions(project, [scene]) == (scene,)
        path.write_text("<html><body>manipulado</body></html>", encoding="utf-8")
        with pytest.raises(RenderEngineError, match="html_sha256"):
            engine.validate_scene_preconditions(project, [scene])

    def test_scene_without_hash_keeps_legacy_behaviour(
        self, db: DatabaseManager, workspace: WorkspaceManager
    ) -> None:
        engine = self._engine(db, workspace)
        project = ProjectRepository(db).get_or_raise(PROJECT_ID)
        workspace.write_scene_html(PROJECT_ID, 0, "<html></html>")
        scene = Scene(
            project_id=PROJECT_ID,
            scene_index=0,
            title="Escena",
            start_ms=0,
            end_ms=1000,
            html_path="scenes/scene_00.html",
            validation_status="valid",
        )
        assert engine.validate_scene_preconditions(project, [scene]) == (scene,)
