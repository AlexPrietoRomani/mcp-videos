"""Voice catalog registration, canonicalization and default seeding."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp_videos.audio.ffmpeg_utils import (
    MAX_VOICE_SAMPLE_MS,
    MIN_VOICE_SAMPLE_MS,
    canonicalize_voice_sample,
)
from mcp_videos.core.models import (
    LanguageCode,
    VoiceEngine,
    VoiceGender,
    VoiceMode,
    VoiceProfile,
)
from mcp_videos.core.workspace import WorkspaceManager
from mcp_videos.db.repositories import VoiceRepository

PRESET_ENGINES = frozenset(
    {
        VoiceEngine.KOKORO,
        VoiceEngine.PIPER,
        VoiceEngine.EDGE_TTS,
        VoiceEngine.ELEVENLABS,
        VoiceEngine.OPENAI,
    }
)
CLONE_ENGINES = frozenset({VoiceEngine.XTTS, VoiceEngine.F5})


class VoiceRegistryError(ValueError):
    """Raised when a voice cannot be registered in the local catalog."""


@dataclass(frozen=True)
class SeedVoice:
    """Definition of a default preset voice seeded into an empty catalog."""

    id: str
    name: str
    engine: VoiceEngine
    language: LanguageCode
    config: Mapping[str, Any] = field(default_factory=dict)
    gender: VoiceGender = VoiceGender.NEUTRAL
    accent: str = ""
    style_tags: tuple[str, ...] = ()


DEFAULT_SEED_VOICES: tuple[SeedVoice, ...] = (
    SeedVoice(
        id="preset-narrador-es",
        name="Narrador",
        engine=VoiceEngine.KOKORO,
        language=LanguageCode.ES,
        config={"voice_code": "ef_dora", "gender": "female", "speed": 1.0},
        gender=VoiceGender.FEMALE,
        accent="es",
        style_tags=("narrativa", "documental"),
    ),
    SeedVoice(
        id="preset-ingeniero-es",
        name="Ingeniero",
        engine=VoiceEngine.KOKORO,
        language=LanguageCode.ES,
        config={"voice_code": "em_alex", "gender": "male", "speed": 1.0},
        gender=VoiceGender.MALE,
        accent="es",
        style_tags=("tecnico", "explicativo"),
    ),
    SeedVoice(
        id="preset-narrator-en",
        name="Narrator",
        engine=VoiceEngine.KOKORO,
        language=LanguageCode.EN,
        config={"voice_code": "af_heart", "gender": "female", "speed": 1.0},
        gender=VoiceGender.FEMALE,
        accent="en-US",
        style_tags=("narration", "documentary"),
    ),
    SeedVoice(
        id="preset-host-en",
        name="Host",
        engine=VoiceEngine.KOKORO,
        language=LanguageCode.EN,
        config={"voice_code": "am_adam", "gender": "male", "speed": 1.0},
        gender=VoiceGender.MALE,
        accent="en-US",
        style_tags=("host", "conversational"),
    ),
    # Voces neuronales Edge-TTS reales (Fase 8, SF8.1): casting por género/acento.
    SeedVoice(
        id="edge-es-mx-dalia",
        name="Dalia (México)",
        engine=VoiceEngine.EDGE_TTS,
        language=LanguageCode.ES,
        config={"voice_code": "es-MX-DaliaNeural", "rate": "+0%"},
        gender=VoiceGender.FEMALE,
        accent="es-MX",
        style_tags=("narrativa", "claridad"),
    ),
    SeedVoice(
        id="edge-es-co-salome",
        name="Salomé (Colombia)",
        engine=VoiceEngine.EDGE_TTS,
        language=LanguageCode.ES,
        config={"voice_code": "es-CO-SalomeNeural", "rate": "+0%"},
        gender=VoiceGender.FEMALE,
        accent="es-CO",
        style_tags=("narrativa", "energetica"),
    ),
    SeedVoice(
        id="edge-es-es-elvira",
        name="Elvira (España)",
        engine=VoiceEngine.EDGE_TTS,
        language=LanguageCode.ES,
        config={"voice_code": "es-ES-ElviraNeural", "rate": "+0%"},
        gender=VoiceGender.FEMALE,
        accent="es-ES",
        style_tags=("documental", "formal"),
    ),
    SeedVoice(
        id="edge-es-co-gonzalo",
        name="Gonzalo (Colombia)",
        engine=VoiceEngine.EDGE_TTS,
        language=LanguageCode.ES,
        config={"voice_code": "es-CO-GonzaloNeural", "rate": "+0%"},
        gender=VoiceGender.MALE,
        accent="es-CO",
        style_tags=("tecnico", "explicativo"),
    ),
    SeedVoice(
        id="edge-es-mx-jorge",
        name="Jorge (México)",
        engine=VoiceEngine.EDGE_TTS,
        language=LanguageCode.ES,
        config={"voice_code": "es-MX-JorgeNeural", "rate": "+0%"},
        gender=VoiceGender.MALE,
        accent="es-MX",
        style_tags=("narrativa", "documental"),
    ),
    SeedVoice(
        id="edge-es-es-alvaro",
        name="Álvaro (España)",
        engine=VoiceEngine.EDGE_TTS,
        language=LanguageCode.ES,
        config={"voice_code": "es-ES-AlvaroNeural", "rate": "+0%"},
        gender=VoiceGender.MALE,
        accent="es-ES",
        style_tags=("tecnico", "formal"),
    ),
    SeedVoice(
        id="edge-en-us-aria",
        name="Aria (US)",
        engine=VoiceEngine.EDGE_TTS,
        language=LanguageCode.EN,
        config={"voice_code": "en-US-AriaNeural", "rate": "+0%"},
        gender=VoiceGender.FEMALE,
        accent="en-US",
        style_tags=("narration", "bright"),
    ),
    SeedVoice(
        id="edge-en-us-guy",
        name="Guy (US)",
        engine=VoiceEngine.EDGE_TTS,
        language=LanguageCode.EN,
        config={"voice_code": "en-US-GuyNeural", "rate": "+0%"},
        gender=VoiceGender.MALE,
        accent="en-US",
        style_tags=("host", "conversational"),
    ),
    SeedVoice(
        id="edge-en-gb-sonia",
        name="Sonia (GB)",
        engine=VoiceEngine.EDGE_TTS,
        language=LanguageCode.EN,
        config={"voice_code": "en-GB-SoniaNeural", "rate": "+0%"},
        gender=VoiceGender.FEMALE,
        accent="en-GB",
        style_tags=("documentary", "formal"),
    ),
    SeedVoice(
        id="edge-en-gb-ryan",
        name="Ryan (GB)",
        engine=VoiceEngine.EDGE_TTS,
        language=LanguageCode.EN,
        config={"voice_code": "en-GB-RyanNeural", "rate": "+0%"},
        gender=VoiceGender.MALE,
        accent="en-GB",
        style_tags=("narration", "calm"),
    ),
)


def _coerce_engine(value: str | VoiceEngine) -> VoiceEngine:
    try:
        return VoiceEngine(value)
    except ValueError as exc:
        raise VoiceRegistryError(f"motor TTS no soportado: {value!r}") from exc


def _coerce_language(value: str | LanguageCode) -> LanguageCode:
    try:
        return LanguageCode(value)
    except ValueError as exc:
        raise VoiceRegistryError(f"idioma no soportado: {value!r}") from exc


def _coerce_gender(value: str | VoiceGender | None) -> VoiceGender:
    if value is None:
        return VoiceGender.NEUTRAL
    if isinstance(value, VoiceGender):
        return value
    try:
        return VoiceGender(str(value).strip().casefold())
    except ValueError as exc:
        raise VoiceRegistryError(f"género vocal no soportado: {value!r}") from exc


def _coerce_gender_filter(value: str | VoiceGender | None) -> VoiceGender | None:
    return None if value is None else _coerce_gender(value)


def _coerce_mode_filter(value: str | VoiceMode | None) -> VoiceMode | None:
    if value is None:
        return None
    try:
        return VoiceMode(value) if not isinstance(value, VoiceMode) else value
    except ValueError as exc:
        raise VoiceRegistryError(f"modo de voz no soportado: {value!r}") from exc


def _coerce_style_tags(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    raise VoiceRegistryError("style_tags debe ser una lista de etiquetas de estilo")


def _resolve_gender(
    gender: str | VoiceGender | None,
    config: Mapping[str, Any],
) -> VoiceGender:
    # El género explícito manda; si falta, se hereda el histórico `config["gender"]`.
    if gender is not None:
        return _coerce_gender(gender)
    configured = config.get("gender")
    return _coerce_gender(str(configured)) if configured is not None else VoiceGender.NEUTRAL


def _coerce_config(value: Mapping[str, Any] | None) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise VoiceRegistryError("config debe ser un mapeo de parámetros del motor")
    config = dict(value)
    _validate_no_secrets(config)
    return config


def _validate_no_secrets(config: object) -> None:
    from mcp_videos.core.models import validate_voice_config_no_secrets

    try:
        validate_voice_config_no_secrets(config)
    except ValueError as exc:
        raise VoiceRegistryError(str(exc)) from exc


class VoiceRegistryService:
    """Register preset and cloned voices while enforcing Flow 1 invariants."""

    def __init__(self, repository: VoiceRepository, workspace: WorkspaceManager) -> None:
        self.repository = repository
        self.workspace = workspace

    def register_voice(
        self,
        voice: VoiceProfile,
        sample_path: Path | str | None = None,
        *,
        gender: str | VoiceGender | None = None,
        accent: str | None = None,
        style_tags: object = None,
    ) -> VoiceProfile:
        """Persist ``voice`` after validating its mode and canonicalizing clone samples.

        Los metadatos de casting (``gender``/``accent``/``style_tags``) pueden
        sobrescribirse por argumento; en caso contrario se persisten los del perfil.
        """

        updates: dict[str, Any] = {}
        if gender is not None:
            updates["gender"] = _coerce_gender(gender)
        if accent is not None:
            updates["accent"] = str(accent).strip()
        if style_tags is not None:
            updates["style_tags"] = _coerce_style_tags(style_tags)
        if updates:
            voice = voice.model_copy(update=updates)
        _validate_no_secrets(voice.config)
        engine = _coerce_engine(voice.engine)
        mode = VoiceMode(voice.mode)
        if mode is VoiceMode.PRESET:
            if engine not in PRESET_ENGINES:
                raise VoiceRegistryError(f"el motor {engine.value!r} no admite el modo preset")
            if sample_path is not None:
                raise VoiceRegistryError("una voz preset no requiere muestra de audio")
            return self.repository.upsert(voice.model_copy(update={"sample_wav_path": None}))

        if engine not in CLONE_ENGINES:
            raise VoiceRegistryError(f"el motor {engine.value!r} no admite el modo clone")
        source = sample_path if sample_path is not None else voice.sample_wav_path
        if source is None or not str(source).strip():
            raise VoiceRegistryError("una voz clonada requiere un archivo de muestra")
        self.workspace.ensure_voices_dir()
        target = self.workspace.voice_sample_path(voice.id)
        canonicalize_voice_sample(
            source,
            target,
            min_duration_ms=MIN_VOICE_SAMPLE_MS,
            max_duration_ms=MAX_VOICE_SAMPLE_MS,
        )
        return self.repository.upsert(voice.model_copy(update={"sample_wav_path": str(target)}))

    def register_preset(
        self,
        voice_id: str,
        name: str,
        *,
        engine: str | VoiceEngine = VoiceEngine.KOKORO,
        language: str | LanguageCode = LanguageCode.ES,
        config: Mapping[str, Any] | None = None,
        gender: str | VoiceGender | None = None,
        accent: str = "",
        style_tags: object = None,
    ) -> VoiceProfile:
        """Register or update a preset voice backed by a local or cloud engine."""

        resolved_config = _coerce_config(config)
        voice = VoiceProfile(
            id=voice_id,
            name=name,
            engine=_coerce_engine(engine),
            mode=VoiceMode.PRESET,
            language=_coerce_language(language),
            gender=_resolve_gender(gender, resolved_config),
            accent=str(accent).strip(),
            style_tags=_coerce_style_tags(style_tags),
            config=resolved_config,
        )
        return self.register_voice(voice)

    def register_clone(
        self,
        voice_id: str,
        name: str,
        sample_path: Path | str,
        *,
        engine: str | VoiceEngine = VoiceEngine.F5,
        language: str | LanguageCode = LanguageCode.ES,
        config: Mapping[str, Any] | None = None,
        gender: str | VoiceGender | None = None,
        accent: str = "",
        style_tags: object = None,
    ) -> VoiceProfile:
        """Register or update a cloned voice from a 3-30 second audio sample."""

        resolved_config = _coerce_config(config)
        voice = VoiceProfile(
            id=voice_id,
            name=name,
            engine=_coerce_engine(engine),
            mode=VoiceMode.CLONE,
            language=_coerce_language(language),
            gender=_resolve_gender(gender, resolved_config),
            accent=str(accent).strip(),
            style_tags=_coerce_style_tags(style_tags),
            sample_wav_path=str(sample_path),
            config=resolved_config,
        )
        return self.register_voice(voice, sample_path=sample_path)

    def seed_defaults(self, *, overwrite: bool = False) -> list[VoiceProfile]:
        """Seed the default Spanish and English preset catalog idempotently."""

        seeded: list[VoiceProfile] = []
        for seed in DEFAULT_SEED_VOICES:
            existing = self.repository.get(seed.id)
            if existing is not None and not overwrite:
                seeded.append(existing)
                continue
            seeded.append(
                self.register_preset(
                    seed.id,
                    seed.name,
                    engine=seed.engine,
                    language=seed.language,
                    config=seed.config,
                    gender=seed.gender,
                    accent=seed.accent,
                    style_tags=list(seed.style_tags),
                )
            )
        return seeded

    def seed_default_voices(self, *, overwrite: bool = False) -> list[VoiceProfile]:
        """Alias for :meth:`seed_defaults` used by higher-level services."""

        return self.seed_defaults(overwrite=overwrite)

    def ensure_default_voices(self, *, overwrite: bool = False) -> list[VoiceProfile]:
        """Alias for :meth:`seed_defaults` used by orchestrators."""

        return self.seed_defaults(overwrite=overwrite)

    def get_voice(self, voice_id: str) -> VoiceProfile | None:
        """Return one registered voice or ``None`` when it is missing."""

        return self.repository.get(voice_id)

    def list_voices(
        self,
        language: str | LanguageCode | None = None,
        *,
        gender: str | VoiceGender | None = None,
        accent: str | None = None,
        mode: str | VoiceMode | None = None,
    ) -> list[VoiceProfile]:
        """Return voices ordered by id, optionally filtered for automatic casting."""

        return self.repository.list_all(
            _coerce_language(language) if language is not None else None,
            gender=_coerce_gender_filter(gender),
            accent=accent,
            mode=_coerce_mode_filter(mode),
        )

    def voice_sample_path(self, voice_id: str) -> Path:
        """Return the canonical sample path for a cloned voice."""

        return self.workspace.voice_sample_path(voice_id)


__all__ = [
    "CLONE_ENGINES",
    "DEFAULT_SEED_VOICES",
    "PRESET_ENGINES",
    "SeedVoice",
    "VoiceRegistryError",
    "VoiceRegistryService",
]
