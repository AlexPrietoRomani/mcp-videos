"""Motor de guiones claros: parser del usuario, auditoría pedagógica y storyboard.

SF9.1 (Fase 9): antes de sintetizar audio, todo guion pasa por este control:
un beat no debe acumular demasiadas cifras ni superar ~9 s sin cambio visual,
debe existir una explicación causal del "por qué" y la jerga técnica debe
venir traducida en el propio texto. El guion del usuario se preserva literal
en modo ``user_exact`` o se pule solo en ritmo oral en ``user_polish``.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from mcp_videos.core.brief import ScriptSource

__all__ = [
    "BeatRole",
    "ScriptBeat",
    "ScriptClarityReport",
    "ScriptPlan",
    "ScriptSource",
    "audit_script_clarity",
    "estimate_spoken_duration_s",
    "format_script_for_review",
    "parse_user_script",
]

_DEFAULT_WPM = 155.0
_MAX_POLISH_WORDS = 26
_FILLER_RE = re.compile(
    r"\b(?:eh+|em+|mmm+|uhm+|uh+|um+|estehh?)\b[.,]?",
    re.IGNORECASE,
)
_SPEAKER_RE = re.compile(
    r"^\s*([A-Za-zÁÉÍÓÚÜÑáéíóúüñ][A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9 _-]{0,38}?):\s+(.*\S)\s*$"
)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_DIGIT_RE = re.compile(r"\d+(?:[.,]\d+)?")
_NUMBER_WORD_RE = re.compile(
    r"\b(?:un|una|uno|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|"
    r"trece|catorce|quince|veinte|treinta|cuarenta|cincuenta|sesenta|setenta|"
    r"ochenta|noventa|cien|ciento|doscientos|quinientos|mil|millones)\b\s+por\s+ciento",
)
_CAUSAL_MARKERS = (
    "porque",
    "el truco",
    "por eso",
    "la razon",
    "debido a",
    "ya que",
    "por tanto",
    "en consecuencia",
    "gracias a que",
)
_JARGON_TERMS = (
    "estratificar",
    "variable oculta",
    "confusora",
    "heterocedasticidad",
    "multicolinealidad",
    "p-valor",
    "sesgo de seleccion",
)
_EXPLANATION_MARKERS = (
    "es decir",
    "en otras palabras",
    "significa",
    "en palabras simples",
    "en palabras claras",
    "dicho de otro modo",
    "o sea",
    "basicamente",
    "es simplemente",
    "es cuando",
)


class BeatRole(StrEnum):
    """Función pedagógica de un beat dentro del guion."""

    HOOK = "hook"
    SETUP = "setup"
    TWIST = "twist"
    WHY = "why"
    TAKEAWAY = "takeaway"
    CUSTOM = "custom"


class _StrictModel(BaseModel):
    """Modelo estricto: rechaza campos desconocidos (sin strip: user_exact literal)."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


def _normalize_enum(value: object) -> object:
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, str):
        return value.strip().casefold()
    return value


class ScriptBeat(_StrictModel):
    """Un beat respirable de locución con su intención visual y pedagógica."""

    beat_index: int = Field(ge=0)
    role: BeatRole
    speaker_role: str
    voice_id: str | None = None
    spoken_text: str
    visual_summary: str = ""
    viewer_takeaway: str = ""
    figure_id: str | None = None
    estimated_duration_s: float = Field(default=0.0, ge=0.0)

    @field_validator("role", mode="before")
    @classmethod
    def _normalize_role(cls, value: object) -> object:
        return _normalize_enum(value)


class ScriptClarityReport(_StrictModel):
    """Resultado de la auditoría pedagógica de un plan de guion."""

    passed: bool
    score: int = Field(ge=0, le=100)
    issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    estimated_total_s: float = Field(default=0.0, ge=0.0)
    max_numbers_in_beat: int = Field(default=0, ge=0)
    has_why_beat: bool = False
    unexplained_jargon: list[str] = Field(default_factory=list)


class ScriptPlan(_StrictModel):
    """Plan de guion completo de un proyecto, listo para revisión/aprobación."""

    project_id: str
    script_source: ScriptSource
    approved: bool = False
    beats: list[ScriptBeat] = Field(default_factory=list)
    clarity_report: ScriptClarityReport

    @field_validator("script_source", mode="before")
    @classmethod
    def _normalize_source(cls, value: object) -> object:
        return _normalize_enum(value)


def estimate_spoken_duration_s(text: str, wpm: float = _DEFAULT_WPM) -> float:
    """Estima la duración hablada de ``text`` a ``wpm`` palabras por minuto."""

    if wpm <= 0:
        raise ValueError("wpm debe ser > 0")
    words = len(text.split())
    return round(words * 60.0 / wpm, 3)


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _count_numbers(text: str) -> int:
    """Cuenta cifras: dígitos y palabras numéricas seguidas de «por ciento»."""

    return len(_DIGIT_RE.findall(text)) + len(_NUMBER_WORD_RE.findall(text.casefold()))


def _cast_entries(
    voice_cast: Sequence[Any] | None,
) -> list[tuple[str, str | None]]:
    """Normaliza el reparto (dicts u objetos) a pares ``(role, voice_id)``."""

    entries: list[tuple[str, str | None]] = []
    for item in voice_cast or []:
        if isinstance(item, Mapping):
            role = (
                item.get("role")
                or item.get("speaker_role")
                or item.get("speaker_label")
                or item.get("label")
                or item.get("name")
                or ""
            )
            voice_id = item.get("voice_id") or item.get("id")
        else:
            role = (
                getattr(item, "role", None)
                or getattr(item, "speaker_role", None)
                or getattr(item, "speaker_label", None)
                or getattr(item, "name", None)
                or ""
            )
            voice_id = getattr(item, "voice_id", None) or getattr(item, "id", None)
        entries.append((str(role).strip(), str(voice_id) if voice_id else None))
    return entries


def _is_speaker_label(label: str) -> bool:
    """Un hablante es 1-3 palabras que empiezan en mayúscula (o «Voz 1»)."""

    words = label.split()
    if not 1 <= len(words) <= 3:
        return False
    return label.strip()[0].isupper()


def _segment_with_speakers(text: str) -> list[tuple[str, str]] | None:
    """Segmenta por líneas etiquetadas; ``None`` si no hay etiquetas de hablante."""

    segments: list[tuple[str, str]] = []
    current_speaker: str | None = None
    current_parts: list[str] = []
    found = False
    for raw_line in text.splitlines():
        line = raw_line.strip().strip("*").strip()
        if not line:
            continue
        match = _SPEAKER_RE.match(line)
        if match and _is_speaker_label(match.group(1)):
            found = True
            if current_speaker is not None and current_parts:
                segments.append((current_speaker, " ".join(current_parts)))
            current_speaker = match.group(1).strip()
            current_parts = [match.group(2).strip()]
        elif current_speaker is not None:
            current_parts.append(line)
        else:
            current_parts.append(line)
    if not found:
        return None
    if current_speaker is not None and current_parts:
        segments.append((current_speaker, " ".join(current_parts)))
    return segments


def _split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_RE.split(text) if part.strip()]


def _group_sentences(sentences: Sequence[str], max_words: int) -> list[str]:
    """Agrupa oraciones sin pasar de ``max_words``; trocea oraciones largas."""

    groups: list[str] = []
    current: list[str] = []
    current_words = 0
    for sentence in sentences:
        words = sentence.split()
        if len(words) > max_words:
            if current:
                groups.append(" ".join(current))
                current, current_words = [], 0
            for start in range(0, len(words), max_words):
                groups.append(" ".join(words[start : start + max_words]))
            continue
        if current and current_words + len(words) > max_words:
            groups.append(" ".join(current))
            current, current_words = [sentence], len(words)
        else:
            current.append(sentence)
            current_words += len(words)
    if current:
        groups.append(" ".join(current))
    return groups


def _polish_text(text: str) -> str:
    """Pulido oral para ``user_polish``: muletillas, repeticiones y espacios."""

    polished = _FILLER_RE.sub("", text)
    polished = re.sub(r"\bbueno\s*,", "", polished, flags=re.IGNORECASE)
    # Tartamudeos inmediatos ("la la casa") propios de dictado oral.
    polished = re.sub(r"\b(\w+)(?:\s+\1\b)+", r"\1", polished, flags=re.IGNORECASE)
    polished = re.sub(r"\s+", " ", polished)
    polished = re.sub(r"\s+([.,!?;:])", r"\1", polished)
    polished = re.sub(r"([.!?]){2,}", r"\1", polished)
    return polished.strip()


def parse_user_script(
    raw_text: str,
    voice_cast: list[dict] | None = None,
    *,
    mode: ScriptSource = ScriptSource.USER_EXACT,
    default_figure_id: str | None = None,
) -> list[ScriptBeat]:
    """Convierte el guion del usuario en beats ``ScriptBeat`` respirables.

    Soporta turnos etiquetados (``Host: ...``) y monólogo por párrafos u
    oraciones largas. En ``user_exact`` el texto hablado se preserva literal
    (solo se trocean bloques de >26 palabras por oraciones, sin reescribir
    palabras); en ``user_polish`` se limpian muletillas/espacios y se divide
    todo bloque de >26 palabras en beats <=26 palabras.
    """

    mode = ScriptSource(_normalize_enum(mode))  # type: ignore[arg-type]
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("raw_text no puede estar vacío")

    cast = _cast_entries(voice_cast)
    default_speaker = next((role for role, _ in cast if role), "Narrador")
    by_role = {_strip_accents(role): voice for role, voice in cast if role}

    segments = _segment_with_speakers(raw_text)
    if segments is None:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", raw_text) if p.strip()]
        segments = [(default_speaker, " ".join(p.splitlines()).strip()) for p in paragraphs]

    polished = mode is ScriptSource.USER_POLISH

    expanded: list[tuple[str, str]] = []
    for speaker, text in segments:
        block = _polish_text(text) if polished else text.strip()
        if not block:
            continue
        long_block = len(block.split()) > _MAX_POLISH_WORDS
        if long_block:
            # Troceo por oraciones sin reescribir palabras (también user_exact).
            parts = _group_sentences(_split_sentences(block), _MAX_POLISH_WORDS)
        else:
            parts = [block]
        expanded.extend((speaker, part) for part in parts if part.strip())

    if not expanded:
        raise ValueError("raw_text no contiene texto hablable")

    unique_speakers: list[str] = []
    for speaker, _ in expanded:
        if speaker not in unique_speakers:
            unique_speakers.append(speaker)

    def voice_for(speaker: str) -> str | None:
        exact = by_role.get(_strip_accents(speaker))
        if exact:
            return exact
        index = unique_speakers.index(speaker)
        if index < len(cast):
            return cast[index][1]
        return None

    return [
        ScriptBeat(
            beat_index=index,
            role=BeatRole.CUSTOM,
            speaker_role=speaker,
            voice_id=voice_for(speaker),
            spoken_text=text,
            figure_id=default_figure_id,
            estimated_duration_s=estimate_spoken_duration_s(text),
        )
        for index, (speaker, text) in enumerate(expanded)
    ]


def audit_script_clarity(
    beats: list[ScriptBeat],
    *,
    script_source: ScriptSource = ScriptSource.TOPIC,
    max_beat_duration_s: float = 9.0,
    max_numbers_per_beat: int = 3,
) -> ScriptClarityReport:
    """Audita claridad pedagógica: duración, cifras, «why» causal y jerga.

    En ``user_exact`` el texto literal del usuario pasa aunque acumule
    warnings (salvo guion vacío); en ``topic`` las reglas son issues. La
    duración > ``max_beat_duration_s`` es siempre warning (no bloqueante):
    el pacing de escenas admite beats largos con cambios visuales anclados
    a palabras, así que se señala para revisión sin invalidar el guion.
    """

    mode = ScriptSource(_normalize_enum(script_source))  # type: ignore[arg-type]
    issues: list[str] = []
    warnings: list[str] = []

    def fail_or_warn(message: str, *, be_issue: bool) -> None:
        (issues if be_issue else warnings).append(message)

    if not beats:
        return ScriptClarityReport(
            passed=False,
            score=0,
            issues=["El guion no contiene beats: nada que auditar."],
            estimated_total_s=0.0,
            max_numbers_in_beat=0,
            has_why_beat=False,
        )

    effective_durations: list[float] = []
    max_numbers = 0
    has_why = False
    unexplained: list[str] = []

    for beat in beats:
        text = beat.spoken_text or ""
        if not text.strip():
            issues.append(f"Beat {beat.beat_index}: texto hablado vacío.")
            effective_durations.append(0.0)
            continue

        duration = max(
            float(beat.estimated_duration_s or 0.0),
            estimate_spoken_duration_s(text),
        )
        effective_durations.append(duration)
        if duration > max_beat_duration_s:
            fail_or_warn(
                f"Beat {beat.beat_index}: duración estimada {duration:.1f}s "
                f"> {max_beat_duration_s:.1f}s; requiere cambio visual "
                "anclado a palabras dentro del beat.",
                be_issue=False,
            )

        numbers = _count_numbers(text)
        max_numbers = max(max_numbers, numbers)
        if numbers > max_numbers_per_beat:
            fail_or_warn(
                f"Beat {beat.beat_index}: {numbers} cifras de golpe "
                f"(máximo {max_numbers_per_beat} por beat).",
                be_issue=mode is not ScriptSource.USER_EXACT,
            )

        normalized = _strip_accents(text)
        if beat.role is BeatRole.WHY or any(marker in normalized for marker in _CAUSAL_MARKERS):
            has_why = True

        for term in _JARGON_TERMS:
            if term in normalized and term not in unexplained:
                explained = (
                    "(" in text
                    or any(marker in normalized for marker in _EXPLANATION_MARKERS)
                    or f"{term} es " in normalized
                )
                if not explained:
                    unexplained.append(term)

    if len(beats) >= 3 and not has_why:
        fail_or_warn(
            "El guion no explica el porqué: falta un beat 'why' o un conector "
            "causal ('porque', 'el truco', 'por eso', 'la razón').",
            be_issue=mode is ScriptSource.TOPIC,
        )

    for term in unexplained:
        fail_or_warn(
            f"Jerga sin explicación inline: '{term}'.",
            be_issue=mode is ScriptSource.TOPIC,
        )

    has_text = any((beat.spoken_text or "").strip() for beat in beats)
    score = max(0, min(100, 100 - 15 * len(issues) - 3 * len(warnings)))
    if not has_text:
        score = 0
        passed = False
    elif mode is ScriptSource.USER_EXACT:
        passed = not issues
    else:
        passed = not issues

    return ScriptClarityReport(
        passed=passed,
        score=score,
        issues=issues,
        warnings=warnings,
        estimated_total_s=round(sum(effective_durations), 3),
        max_numbers_in_beat=max_numbers,
        has_why_beat=has_why,
        unexplained_jargon=unexplained,
    )


def _cell(text: str) -> str:
    return " ".join(str(text).replace("|", "\\|").splitlines()).strip()


def format_script_for_review(plan: ScriptPlan) -> str:
    """Formatea el plan como storyboard Markdown legible para revisión humana."""

    report = plan.clarity_report
    status = "APROBADO" if report.passed else "REVISAR"
    lines = [
        f"# Guion para revisión — {plan.project_id}",
        "",
        f"- **Fuente:** `{plan.script_source}`",
        f"- **Aprobación del usuario:** {'Sí' if plan.approved else 'Pendiente'}",
        f"- **Claridad:** {status} · score {report.score}/100 · "
        f"duración estimada {report.estimated_total_s:.1f}s",
        "",
        "| # | Rol | Hablante | Duración | Qué se dice | Qué se ve | Idea clave |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for beat in plan.beats:
        duration = beat.estimated_duration_s or estimate_spoken_duration_s(beat.spoken_text)
        lines.append(
            "| "
            + " | ".join(
                [
                    str(beat.beat_index),
                    str(beat.role.value),
                    _cell(beat.speaker_role),
                    f"{duration:.1f}s",
                    _cell(beat.spoken_text),
                    _cell(beat.visual_summary) or "—",
                    _cell(beat.viewer_takeaway) or "—",
                ]
            )
            + " |"
        )
    lines += ["", "## Reporte de claridad", ""]
    if report.issues:
        lines.append("### Issues")
        lines.extend(f"- {issue}" for issue in report.issues)
    else:
        lines.append("### Issues")
        lines.append("- Sin issues de claridad.")
    if report.warnings:
        lines += ["", "### Warnings"]
        lines.extend(f"- {warning}" for warning in report.warnings)
    if report.unexplained_jargon:
        lines += ["", f"Jerga sin explicar: {', '.join(report.unexplained_jargon)}"]
    return "\n".join(lines) + "\n"
