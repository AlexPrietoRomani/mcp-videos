"""Tests unitarios SF9.1: migración 0005, VideoBrief ampliado y script_planner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from mcp_videos.core import (
    BeatRole,
    ScriptBeat,
    ScriptClarityReport,
    ScriptPlan,
    ScriptSource,
    audit_script_clarity,
    estimate_spoken_duration_s,
    format_script_for_review,
    parse_user_script,
)
from mcp_videos.core.brief import VideoBrief
from mcp_videos.core.models import Project
from mcp_videos.db.connection import DatabaseManager
from mcp_videos.db.repositories import ProjectNotFoundError, ProjectRepository


@pytest.fixture
def db(tmp_path: Path) -> DatabaseManager:
    manager = DatabaseManager(tmp_path / "fase9.sqlite")
    manager.apply_migrations()
    return manager


def _brief(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "voice_mode": "monologue",
        "speaker_count": 1,
        "script_tone": "divulgativo_dinamico",
        "visual_style": "motion_graphics_2d",
        "figure_ids": ["kpi_counter"],
    }
    payload.update(overrides)
    return payload


def _beat(index: int, text: str, role: BeatRole = BeatRole.CUSTOM) -> ScriptBeat:
    return ScriptBeat(
        beat_index=index,
        role=role,
        speaker_role="Narrador",
        spoken_text=text,
        estimated_duration_s=estimate_spoken_duration_s(text),
    )


CLEAR_SCRIPT = [
    "¿Puede un tratamiento parecer peor aunque en realidad funcione mejor?",
    "Mira solo el total: parece que el tratamiento nuevo pierde.",
    "Pero hay 80 pacientes graves y solo 20 leves en un grupo.",
    "El truco está en el tamaño de cada grupo, porque cada grupo pesa distinto.",
    "Por eso comparamos dentro de cada grupo antes de sacar conclusiones.",
]


class TestMigration0005AndRepository:
    def test_migration_0005_columns_and_idempotence(self, db: DatabaseManager) -> None:
        assert db.apply_migrations() == []
        with db.connection() as conn:
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(projects)")}
            versions = [
                row["version"] for row in conn.execute("SELECT version FROM _schema_migrations")
            ]
            default = conn.execute(
                "SELECT script_approved, script_json FROM projects LIMIT 0"
            ).fetchone()
        assert "script_json" in columns
        assert "script_approved" in columns
        assert "0005_script_plan_and_approval.sql" in versions
        assert default is None

    def test_script_approved_check_constraint(self, db: DatabaseManager) -> None:
        projects = ProjectRepository(db)
        projects.create(Project(id="short-guion", title="Guion"))
        with db.connection() as conn, pytest.raises(Exception):  # noqa: B017 - CHECK SQLite
            conn.execute("UPDATE projects SET script_approved = 2 WHERE id = 'short-guion'")

    def test_repository_script_roundtrip(self, db: DatabaseManager) -> None:
        projects = ProjectRepository(db)
        created = projects.create(Project(id="short-guion", title="Guion"))
        assert created.script_json is None
        assert created.script_approved is False

        plan_payload = {"project_id": "short-guion", "beats": [], "approved": False}
        updated = projects.update_script_plan("short-guion", plan_payload)
        assert json.loads(updated.script_json or "{}") == plan_payload
        assert updated.script_approved is False
        assert projects.get_script_json("short-guion") == updated.script_json
        assert projects.get_script("short-guion") == plan_payload

        approved = projects.set_script_approved("short-guion")
        assert approved.script_approved is True
        assert projects.get_or_raise("short-guion").script_approved is True

        # Un plan nuevo resetea la aprobación por defecto.
        reset = projects.update_script_plan("short-guion", plan_payload)
        assert reset.script_approved is False

    def test_repository_script_missing_project(self, db: DatabaseManager) -> None:
        projects = ProjectRepository(db)
        with pytest.raises(ProjectNotFoundError):
            projects.update_script_plan("short-fantasma", {"beats": []})
        with pytest.raises(ProjectNotFoundError):
            projects.set_script_approved("short-fantasma")

    def test_project_accepts_script_model_and_int_flag(self) -> None:
        plan = ScriptPlan(
            project_id="short-guion",
            script_source=ScriptSource.TOPIC,
            beats=[_beat(0, CLEAR_SCRIPT[0])],
            clarity_report=audit_script_clarity([_beat(0, CLEAR_SCRIPT[0])]),
        )
        project = Project.model_validate(
            {"id": "short-guion", "title": "Guion", "script_json": plan, "script_approved": 1}
        )
        assert project.script_approved is True
        assert project.script is not None
        assert project.script["project_id"] == "short-guion"


class TestVideoBriefScriptSource:
    def test_defaults_topic_without_user_script(self) -> None:
        brief = VideoBrief.model_validate(_brief())
        assert brief.script_source is ScriptSource.TOPIC
        assert brief.user_script is None

    def test_user_modes_accept_non_empty_user_script(self) -> None:
        for source in ("user_exact", "user_polish"):
            brief = VideoBrief.model_validate(
                _brief(script_source=source, user_script="Hola, este es mi guion.")
            )
            assert brief.script_source.value == source
            assert brief.user_script == "Hola, este es mi guion."

    def test_user_modes_allow_missing_user_script_for_later_delivery(self) -> None:
        brief = VideoBrief.model_validate(_brief(script_source="user_exact"))
        assert brief.user_script is None

    def test_empty_user_script_rejected_when_supplied(self) -> None:
        with pytest.raises(ValidationError, match="user_script"):
            VideoBrief.model_validate(_brief(script_source="user_exact", user_script="   "))
        with pytest.raises(ValidationError, match="user_script"):
            VideoBrief.model_validate(_brief(script_source="user_polish", user_script=""))

    def test_invalid_script_source_rejected(self) -> None:
        with pytest.raises(ValidationError):
            VideoBrief.model_validate(_brief(script_source="inventado"))


class TestParseUserScript:
    def test_user_exact_preserves_literal_text_with_speaker_labels(self) -> None:
        raw = "Host: Hola,   qué tal.\nExperto: Todo bien, gracias."
        beats = parse_user_script(raw, mode=ScriptSource.USER_EXACT)
        assert [b.speaker_role for b in beats] == ["Host", "Experto"]
        assert beats[0].spoken_text == "Hola,   qué tal."
        assert beats[1].spoken_text == "Todo bien, gracias."

    def test_user_exact_monologue_paragraphs(self) -> None:
        raw = "Primera idea del video.\n\nSegunda idea, distinta.\n\nTercera idea final."
        beats = parse_user_script(raw)
        assert len(beats) == 3
        assert beats[0].spoken_text == "Primera idea del video."
        assert all(b.speaker_role == "Narrador" for b in beats)

    def test_user_polish_removes_fillers_and_collapses_spaces(self) -> None:
        raw = "Eh, bueno, este... la idea es simple,  porque todo encaja."
        beats = parse_user_script(raw, mode=ScriptSource.USER_POLISH)
        text = beats[0].spoken_text
        assert "Eh" not in text
        assert "bueno" not in text.casefold()
        assert "  " not in text
        assert "encaja" in text

    def test_user_polish_splits_long_blocks_into_breathable_beats(self) -> None:
        words = [f"palabra{i}" for i in range(40)]
        raw = " ".join(words) + "."
        beats = parse_user_script(raw, mode=ScriptSource.USER_POLISH)
        assert len(beats) > 1
        assert all(len(b.spoken_text.split()) <= 26 for b in beats)
        joined = " ".join(b.spoken_text for b in beats)
        assert len(joined.split()) == 40

    def test_voice_cast_resolves_voice_ids_by_role(self) -> None:
        cast = [
            {"role": "Host", "voice_id": "kokoro-es-dora"},
            {"role": "Experto", "voice_id": "kokoro-es-mario"},
        ]
        beats = parse_user_script(
            "Host: Hola.\nExperto: Buenas.", voice_cast=cast, default_figure_id="kpi_counter"
        )
        assert beats[0].voice_id == "kokoro-es-dora"
        assert beats[1].voice_id == "kokoro-es-mario"
        assert all(b.figure_id == "kpi_counter" for b in beats)

    def test_empty_user_script_rejected(self) -> None:
        with pytest.raises(ValueError, match="vacío"):
            parse_user_script("   ")


class TestAuditScriptClarity:
    def test_clear_five_beat_script_passes(self) -> None:
        beats = [
            _beat(0, CLEAR_SCRIPT[0], BeatRole.HOOK),
            _beat(1, CLEAR_SCRIPT[1], BeatRole.SETUP),
            _beat(2, CLEAR_SCRIPT[2], BeatRole.TWIST),
            _beat(3, CLEAR_SCRIPT[3], BeatRole.WHY),
            _beat(4, CLEAR_SCRIPT[4], BeatRole.TAKEAWAY),
        ]
        report = audit_script_clarity(beats)
        assert report.passed is True
        assert report.score >= 80
        assert report.has_why_beat is True
        assert report.max_numbers_in_beat <= 3
        assert report.unexplained_jargon == []
        assert report.issues == []

    def test_dense_numbers_jargon_and_no_why_rejected_in_topic(self) -> None:
        beats = [
            _beat(
                0,
                "Subió 10 %, bajó 20 %, luego 30 %, después 40 %, más 50 % y cerró en 60 %.",
            ),
            _beat(
                1,
                "Al estratificar por la variable oculta aparece "
                "heterocedasticidad y multicolinealidad.",
            ),
            _beat(2, "El resultado fue totalmente distinto al mirar todo junto sin más."),
        ]
        report = audit_script_clarity(beats, script_source=ScriptSource.TOPIC)
        assert report.passed is False
        assert report.max_numbers_in_beat >= 6
        assert report.has_why_beat is False
        assert report.unexplained_jargon
        assert any("cifras" in issue for issue in report.issues)
        assert any("porqué" in issue for issue in report.issues)

    def test_user_exact_literal_passes_despite_warnings(self) -> None:
        beats = [_beat(0, "Al estratificar aparece la variable oculta sin explicar nada más.")]
        report = audit_script_clarity(beats, script_source=ScriptSource.USER_EXACT)
        assert report.passed is True
        assert report.warnings
        assert report.unexplained_jargon

    def test_long_beat_over_nine_seconds_is_warning_in_topic(self) -> None:
        # SF9.2: la duración >9s es warning no bloqueante (el pacing admite
        # escenas largas con cambios visuales anclados a palabras).
        long_text = " ".join(["palabra"] * 40) + "."
        report = audit_script_clarity([_beat(0, long_text)])
        assert report.passed is True
        assert report.score < 100
        assert any("duración" in warning for warning in report.warnings)

    def test_explained_jargon_does_not_fail(self) -> None:
        beats = [
            _beat(
                0,
                "Hay que estratificar, es decir, separar los grupos antes de comparar.",
                BeatRole.WHY,
            )
        ]
        report = audit_script_clarity(beats)
        assert report.unexplained_jargon == []
        assert report.passed is True

    def test_empty_script_fails_even_in_user_exact(self) -> None:
        report = audit_script_clarity([], script_source=ScriptSource.USER_EXACT)
        assert report.passed is False
        assert report.score == 0


class TestScriptModelsAndFormat:
    def test_models_reject_extra_fields_and_bad_score(self) -> None:
        with pytest.raises(ValidationError):
            ScriptBeat.model_validate(
                {
                    "beat_index": 0,
                    "role": "hook",
                    "speaker_role": "Narrador",
                    "spoken_text": "Hola.",
                    "campo_inventado": 1,
                }
            )
        with pytest.raises(ValidationError):
            ScriptClarityReport.model_validate(
                {"passed": True, "score": 101, "estimated_total_s": 1.0}
            )
        with pytest.raises(ValidationError):
            ScriptBeat.model_validate(
                {"beat_index": -1, "role": "hook", "speaker_role": "Narrador", "spoken_text": "x"}
            )

    def test_estimate_spoken_duration(self) -> None:
        assert estimate_spoken_duration_s("uno dos tres", wpm=60.0) == pytest.approx(3.0)
        assert estimate_spoken_duration_s("") == 0.0
        with pytest.raises(ValueError):
            estimate_spoken_duration_s("hola", wpm=0)

    def test_format_script_for_review_storyboard(self) -> None:
        beats = [
            _beat(0, CLEAR_SCRIPT[0], BeatRole.HOOK),
            _beat(3, CLEAR_SCRIPT[3], BeatRole.WHY),
        ]
        beats[0].visual_summary = "Primer plano del tratamiento"
        beats[0].viewer_takeaway = "La paradoja en una frase"
        plan = ScriptPlan(
            project_id="short-guion",
            script_source=ScriptSource.TOPIC,
            beats=beats,
            clarity_report=audit_script_clarity(beats),
        )
        storyboard = format_script_for_review(plan)
        assert "Guion para revisión" in storyboard
        assert "Qué se dice" in storyboard
        assert "Qué se ve" in storyboard
        assert "Idea clave" in storyboard
        assert "Primer plano del tratamiento" in storyboard
        assert "score" in storyboard
