"""Contrato creativo ``VideoBrief`` y casting declarado de hablantes (Fase 8, SF8.2).

Este módulo formaliza las decisiones de ingesta creativa de un proyecto
(modo de voces, reparto, tono de guion, estilo visual y figuras) antes de
sintetizar audio o generate escenas. El resolvedor automático de
:class:`~mcp_videos.core.orchestrator.ProjectOrchestrator` consume estos
modelos para asignar voces concretas del catálogo.

Convención de nombres: el modo del brief (``monologue``/``dialogue``) se
expone como :class:`BriefVoiceMode` y, con el nombre pedido por la Fase 8 en
este módulo, como :data:`VoiceMode`. No confundir con
``mcp_videos.core.models.VoiceMode`` (``preset``/``clone``), que describe
cómo se obtiene un perfil de voz y se mantiene intacto por
retrocompatibilidad; por eso el re-export en ``core.models``/``core`` usa el
nombre ``BriefVoiceMode``.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mcp_videos.scenes.figure_catalog import ALL_ASPECT_RATIOS, FIGURES

SpeakerGender = Literal["female", "male", "neutral", "any"]
SpeakerMode = Literal["preset", "clone", "any"]
AspectRatio = Literal["9:16", "16:9", "1:1", "4:5"]


class BriefVoiceMode(StrEnum):
    """Modo de reparto del brief: monólogo (1 hablante) o diálogo (>= 2)."""

    MONOLOGUE = "monologue"
    DIALOGUE = "dialogue"


# Nombre corto exigido por el contrato SF8.2 dentro de este módulo; el
# ``VoiceMode`` de ``core.models`` (preset/clone) conserva su significado.
VoiceMode = BriefVoiceMode


class ScriptSource(StrEnum):
    """Procedencia del guion: generado desde el tema o aportado por el usuario.

    ``topic``: el guion se redacta a partir del tema del proyecto.
    ``user_exact``: el usuario aporta su texto literal, sin reescribir palabras.
    ``user_polish``: el usuario aporta su texto y se permite pulir ritmo oral
    (muletillas, espacios y división en beats respirables para TTS).
    """

    TOPIC = "topic"
    USER_EXACT = "user_exact"
    USER_POLISH = "user_polish"


class ScriptTone(StrEnum):
    """Tono editorial del guion que se genera a partir del brief."""

    DIVULGATIVO_DINAMICO = "divulgativo_dinamico"
    ACADEMICO_RIGUROSO = "academico_riguroso"
    HUMOR_SARCASTICO = "humor_sarcastico"
    EJECUTIVO_CONCISO = "ejecutivo_conciso"
    STORYTELLING = "storytelling"


class VisualStyle(StrEnum):
    """Estilo visual dominante de las escenas y figuras del video."""

    GRAFICOS_ESTADISTICOS = "graficos_estadisticos"
    ISOMETRICO_3D = "isometrico_3d"
    MOTION_GRAPHICS_2D = "motion_graphics_2d"
    DIAGRAMAS_FLUJO = "diagramas_flujo"
    MIXTO = "mixto"


class VisualPalette(StrEnum):
    """Paleta de color declarativa del brief creativo."""

    DARK_NEON = "dark_neon"
    EDITORIAL_CLARO = "editorial_claro"
    CIENTIFICO_3B1B = "cientifico_3b1b"


def _normalize_enum_text(value: object) -> object:
    """Normaliza texto de enum a minúsculas para aceptar variantes de casing."""

    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, str):
        return value.strip().casefold()
    return value


class BriefModel(BaseModel):
    """Base estricta del contrato creativo: rechaza campos desconocidos."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
    )


class SpeakerCastSpec(BriefModel):
    """Especificación declarativa de un hablante del reparto.

    Cada campo es una preferencia de casting: el resolvedor empareja la
    spec con una voz real del catálogo o deja ``voice_id=None`` cuando el
    hablante pide clonación pendiente (``mode='clone'`` con muestra).
    """

    role: str = Field(min_length=1)
    gender: SpeakerGender = "any"
    accent: str = ""
    mode: SpeakerMode = "any"
    voice_id: str | None = None
    reference_audio_path: str | None = None

    @field_validator("gender", "mode", mode="before")
    @classmethod
    def _normalize_choice(cls, value: object) -> object:
        return _normalize_enum_text(value)

    @field_validator("voice_id", "reference_audio_path", mode="before")
    @classmethod
    def _empty_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value


# Alias con el nombre usado en documentos de planificación de la Fase 8.
VoiceCastMember = SpeakerCastSpec


class VideoBrief(BriefModel):
    """Brief creativo completo y validado de un proyecto de video.

    Invariantes automáticas: ``monologue`` exige exactamente 1 hablante,
    ``dialogue`` exige >= 2, todo ``figure_id`` existe en el catálogo
    declarativo y ``custom_figure`` exige ``custom_figure_spec`` no vacío.
    """

    voice_mode: BriefVoiceMode
    speaker_count: int = Field(ge=1)
    voice_cast: list[SpeakerCastSpec] = Field(default_factory=list)
    language: str = "es"
    script_tone: ScriptTone = ScriptTone.DIVULGATIVO_DINAMICO
    visual_style: VisualStyle = VisualStyle.MOTION_GRAPHICS_2D
    figure_ids: list[str] = Field(default_factory=list)
    custom_figure_spec: str | None = None
    aspect_ratio: AspectRatio = "9:16"
    target_duration_s: int = Field(default=35, gt=0)
    palette: VisualPalette = VisualPalette.DARK_NEON
    burn_subtitles: bool = True
    notes: str = ""
    script_source: ScriptSource = ScriptSource.TOPIC
    user_script: str | None = None

    @field_validator(
        "voice_mode", "script_tone", "visual_style", "palette", "script_source", mode="before"
    )
    @classmethod
    def _normalize_enums(cls, value: object) -> object:
        return _normalize_enum_text(value)

    @field_validator("language", mode="before")
    @classmethod
    def _normalize_language(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().casefold() or "es"
        return value

    @field_validator("aspect_ratio", mode="before")
    @classmethod
    def _normalize_aspect_ratio(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("figure_ids", mode="before")
    @classmethod
    def _normalize_figure_ids(cls, value: object) -> object:
        if value is None:
            return []
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        if isinstance(value, (list, tuple, set)):
            return [str(item).strip() for item in value if str(item).strip()]
        return value

    @field_validator("custom_figure_spec", mode="before")
    @classmethod
    def _empty_custom_spec_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("user_script", mode="before")
    @classmethod
    def _validate_user_script_not_empty(cls, value: object) -> object:
        # Si se suministra user_script (modo usuario) no puede estar vacío; es
        # opcional aquí porque puede entregarse después, en la preparación
        # del guion (prepare_and_review_script de SF9.2).
        if isinstance(value, str) and not value.strip():
            raise ValueError(
                "user_script no puede estar vacío cuando se suministra; "
                "omítalo (None) si aún no tiene el texto del usuario"
            )
        return value

    @model_validator(mode="after")
    def _validate_brief_invariants(self) -> VideoBrief:
        """Aplica las invariantes de modo, reparto, figuras y figura custom."""

        if self.voice_cast and len(self.voice_cast) != self.speaker_count:
            raise ValueError(
                "voice_cast debe declarar exactamente speaker_count_specs "
                f"({self.speaker_count}), no {len(self.voice_cast)}"
            )
        if self.voice_mode is BriefVoiceMode.MONOLOGUE and self.speaker_count != 1:
            raise ValueError("voice_mode='monologue' exige speaker_count == 1")
        if self.voice_mode is BriefVoiceMode.DIALOGUE and self.speaker_count < 2:
            raise ValueError("voice_mode='dialogue' exige speaker_count >= 2")
        if self.aspect_ratio not in ALL_ASPECT_RATIOS:
            raise ValueError(
                f"aspect_ratio no soportado: {self.aspect_ratio!r}; use uno de {ALL_ASPECT_RATIOS}"
            )
        unknown = [figure_id for figure_id in self.figure_ids if figure_id not in FIGURES]
        if unknown:
            known = ", ".join(sorted(FIGURES))
            raise ValueError(
                f"figure_ids no registrados en el catálogo: {unknown}; válidos: {known}"
            )
        if "custom_figure" in self.figure_ids and not (
            self.custom_figure_spec and self.custom_figure_spec.strip()
        ):
            raise ValueError(
                "custom_figure_spec no vacío es obligatorio cuando "
                "'custom_figure' está en figure_ids"
            )
        if (
            self.script_source in (ScriptSource.USER_EXACT, ScriptSource.USER_POLISH)
            and self.user_script is not None
            and not self.user_script.strip()
        ):
            raise ValueError(
                "user_script no puede estar vacío cuando script_source es "
                f"{self.script_source.value!r}"
            )
        return self


__all__ = [
    "ALL_ASPECT_RATIOS",
    "AspectRatio",
    "BriefModel",
    "BriefVoiceMode",
    "ScriptSource",
    "ScriptTone",
    "SpeakerCastSpec",
    "SpeakerGender",
    "SpeakerMode",
    "VideoBrief",
    "VisualPalette",
    "VisualStyle",
    "VoiceCastMember",
    "VoiceMode",
]
