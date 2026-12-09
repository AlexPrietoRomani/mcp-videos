"""High-level application service coordinating every mcp-videos pipeline flow."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from mcp_videos.config import AppSettings
from mcp_videos.core.brief import (
    ScriptSource,
    SpeakerCastSpec,
    VideoBrief,
)
from mcp_videos.core.models import (
    LanguageCode,
    Project,
    ProjectStatus,
    Scene,
    ValidationStatus,
    VoiceEngine,
    VoiceGender,
    VoiceMode,
    VoiceProfile,
    validate_scenes_timeline_coverage,
)
from mcp_videos.core.script_planner import (
    BeatRole,
    ScriptBeat,
    ScriptPlan,
    audit_script_clarity,
    estimate_spoken_duration_s,
    format_script_for_review,
    parse_user_script,
)
from mcp_videos.core.workspace import WorkspaceManager
from mcp_videos.db.connection import DatabaseManager
from mcp_videos.db.repositories import (
    DialogueRepository,
    ProjectRepository,
    SceneRepository,
    VoiceRepository,
)
from mcp_videos.scenes.figure_catalog import get_figure

if TYPE_CHECKING:
    from mcp_videos.audio.aligner import WordAligner
    from mcp_videos.audio.dialogue_synth import DialogueSynthesizer
    from mcp_videos.audio.voice_registry import VoiceRegistryService
    from mcp_videos.render.engine import DeterministicRenderEngine
    from mcp_videos.scenes.generator import SceneGenerator
    from mcp_videos.scenes.validator import SceneValidator

DEMO_PROJECT_ID = "short-antena-st5"
DEMO_TITLE = "La antena más rara que fue al espacio no la diseñó nadie"
DEMO_DIALOGUE: tuple[dict[str, object], ...] = (
    {
        "voice_id": "preset-narrador-es",
        "speaker_label": "Narrador",
        "text_content": (
            "En 2006, la NASA necesitaba una antena imposible: ligera, "
            "flexible y capaz de desplegarse sola en órbita."
        ),
        "pause_after_ms": 300,
    },
    {
        "voice_id": "preset-ingeniero-es",
        "speaker_label": "Ingeniero",
        "text_content": (
            "Nadie la diseñó. Un algoritmo evolutivo probó miles de formas "
            "hasta encontrar la más rara de todas."
        ),
        "pause_after_ms": 200,
    },
)
DEMO_SCENES: tuple[dict[str, str], ...] = (
    {
        "title": "LA ANTENA IMPOSIBLE",
        "subtitle": "Ligera, flexible y desplegable en órbita.",
        "eyebrow": "MISIÓN NASA 2006",
        "accent": "#67e8f9",
    },
    {
        "title": "DISEÑADA POR EVOLUCIÓN",
        "subtitle": "Nadie la dibujó: el algoritmo encontró la forma.",
        "eyebrow": "ALGORITMO GENÉTICO",
        "accent": "#f5c842",
    },
)


class OrchestratorError(RuntimeError):
    """Raised when the application service cannot complete a pipeline step."""


class ProjectNotReadyError(OrchestratorError):
    """Raised when a step requires an audio timeline that does not exist yet."""


class SceneGenerationUnavailableError(OrchestratorError):
    """Raised when neither the LLM provider nor the local template can build a scene."""


def _dump(model: Any) -> dict[str, Any]:
    return model.model_dump(mode="json")


class ProjectOrchestrator:
    """Coordinate voices, dialogue, scenes and rendering behind one clean API."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        *,
        db: DatabaseManager | None = None,
        workspace: WorkspaceManager | None = None,
        voice_registry: VoiceRegistryService | None = None,
        dialogue_synthesizer: DialogueSynthesizer | None = None,
        aligner: WordAligner | None = None,
        scene_validator: SceneValidator | None = None,
        scene_generator: SceneGenerator | None = None,
        render_engine: DeterministicRenderEngine | None = None,
    ) -> None:
        from mcp_videos.audio.aligner import WordAligner as DefaultWordAligner
        from mcp_videos.audio.dialogue_synth import DialogueSynthesizer as DefaultSynthesizer
        from mcp_videos.audio.voice_registry import VoiceRegistryService as DefaultVoiceRegistry
        from mcp_videos.render.engine import DeterministicRenderEngine as DefaultRenderEngine
        from mcp_videos.render.hyperframes_bridge import HyperFramesBridge
        from mcp_videos.scenes.generator import SceneGenerator as DefaultSceneGenerator
        from mcp_videos.scenes.validator import SceneValidator as DefaultSceneValidator

        self.settings = settings or AppSettings()
        self.settings.ensure_base_dirs()
        self.db = db or DatabaseManager(self.settings.mcp_videos_db_path)
        self.db.apply_migrations()
        self.workspace = workspace or WorkspaceManager(
            self.settings.mcp_videos_workspaces_dir,
            self.settings.mcp_videos_voices_dir,
        )
        self.projects = ProjectRepository(self.db)
        self.dialogues = DialogueRepository(self.db)
        self.scenes = SceneRepository(self.db)
        self.voice_catalog = VoiceRepository(self.db)

        self.voice_registry = voice_registry or DefaultVoiceRegistry(
            self.voice_catalog,
            self.workspace,
        )
        self.dialogue_synthesizer = dialogue_synthesizer or DefaultSynthesizer(
            self.db,
            self.workspace,
            self.settings,
        )
        self.aligner = aligner or DefaultWordAligner(
            self.db,
            self.workspace,
            self.settings,
        )
        self.scene_validator = scene_validator or DefaultSceneValidator(
            self.scenes,
            self.workspace,
        )
        self.scene_generator = scene_generator or DefaultSceneGenerator(
            self.settings,
            validator=self.scene_validator,
        )
        self.render_engine = render_engine or DefaultRenderEngine(
            self.db,
            self.workspace,
            self.settings,
        )
        self.hyperframes_bridge = HyperFramesBridge(
            self.settings,
            db_path=self.settings.mcp_videos_db_path,
            render_engine=self.render_engine,
            workspace=self.workspace,
            scene_validator=self.scene_validator,
        )

    def register_voice(
        self,
        voice_id: str,
        name: str | None = None,
        *,
        engine: str | VoiceEngine = VoiceEngine.KOKORO,
        mode: str | VoiceMode = VoiceMode.PRESET,
        sample_wav_path: str | None = None,
        language: str | LanguageCode = LanguageCode.ES,
        config: Mapping[str, Any] | None = None,
        gender: str | VoiceGender | None = None,
        accent: str = "",
        style_tags: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Register or update one preset or cloned voice in the catalog."""

        from mcp_videos.audio.ffmpeg_utils import SAMPLE_RATE_HZ

        display_name = (name or voice_id.replace("-", " ").title()).strip()
        resolved_mode = VoiceMode(mode)
        if resolved_mode is VoiceMode.CLONE:
            if not sample_wav_path:
                raise OrchestratorError(
                    "una voz clonada requiere sample_wav_path con un WAV de 3-30 s"
                )
            voice = self.voice_registry.register_clone(
                voice_id,
                display_name,
                sample_wav_path,
                engine=engine,
                language=language,
                config=config,
                gender=gender,
                accent=accent,
                style_tags=list(style_tags) if style_tags is not None else None,
            )
        else:
            voice = self.voice_registry.register_preset(
                voice_id,
                display_name,
                engine=engine,
                language=language,
                config=config,
                gender=gender,
                accent=accent,
                style_tags=list(style_tags) if style_tags is not None else None,
            )
        payload = _dump(voice)
        payload.update(
            {
                "voice_id": voice.id,
                "status": "ready",
                "sample_rate": SAMPLE_RATE_HZ,
            }
        )
        return payload

    def list_voices(
        self,
        language: str | LanguageCode | None = None,
        *,
        gender: str | VoiceGender | None = None,
        accent: str | None = None,
        mode: str | VoiceMode | None = None,
    ) -> list[dict[str, Any]]:
        """List registered voices, optionally filtered by language/gender/accent/mode."""

        voices = self.voice_registry.list_voices(
            language,
            gender=gender,
            accent=accent,
            mode=mode,
        )
        payloads: list[dict[str, Any]] = []
        for voice in voices:
            payload = _dump(voice)
            payload["voice_id"] = voice.id
            payloads.append(payload)
        return payloads

    def configure_video_brief(
        self,
        project_id: str,
        brief_data: VideoBrief | Mapping[str, Any],
        user_script: str | None = None,
        script_source: ScriptSource | str | None = None,
    ) -> dict[str, Any]:
        """Valida un ``VideoBrief``, resuelve el casting y persiste ``brief_json``.

        El resolvedor asigna a cada hablante una voz concreta del catálogo
        según rol, género, acento, modo (preset/clone) o ``voice_id``
        explícito, evitando repetir voz mientras queden alternativas sin
        usar. Devuelve ``{project_id, brief, resolved_cast,
        selected_figures}`` con el brief ya resuelto y persistido.

        ``user_script`` (opcional) se acepta aquí para persistirlo en el brief
        y entregarlo luego a ``prepare_and_review_script`` (SF9.2); cuando se
        suministra sin ``script_source`` explícito se asume ``user_exact``.
        """

        self.projects.get_or_raise(project_id)
        if isinstance(brief_data, VideoBrief):
            brief = VideoBrief.model_validate(brief_data.model_dump(mode="json"))
        elif isinstance(brief_data, Mapping):
            brief = VideoBrief.model_validate(dict(brief_data))
        else:
            raise OrchestratorError("brief_data debe ser un VideoBrief o un mapping")

        if user_script is not None or script_source is not None:
            overrides: dict[str, Any] = {}
            if user_script is not None:
                overrides["user_script"] = user_script
            if script_source is not None:
                overrides["script_source"] = ScriptSource(script_source).value
            elif user_script is not None and brief.script_source is ScriptSource.TOPIC:
                overrides["script_source"] = ScriptSource.USER_EXACT.value
            brief = VideoBrief.model_validate({**brief.model_dump(mode="json"), **overrides})

        voices = self._voices_for_casting()
        specs = self._expand_voice_cast(brief)
        resolved_cast, resolved_specs = self._resolve_speaker_cast(brief, specs, voices)

        resolved_brief = VideoBrief.model_validate(
            {
                **brief.model_dump(mode="json"),
                "voice_cast": [spec.model_dump(mode="json") for spec in resolved_specs],
            }
        )
        self.projects.update_brief_json(project_id, resolved_brief)
        persisted = self.projects.get_brief(project_id) or resolved_brief.model_dump(mode="json")
        selected_figures = [
            spec.model_dump(mode="json")
            for figure_id in resolved_brief.figure_ids
            if (spec := get_figure(figure_id)) is not None
        ]
        return {
            "project_id": project_id,
            "brief": persisted,
            "resolved_cast": resolved_cast,
            "selected_figures": selected_figures,
        }

    def get_project_brief(self, project_id: str) -> dict[str, Any] | None:
        """Devuelve el brief persistido del proyecto, o ``None`` si falta aún."""

        project = self.projects.get(project_id)
        if project is None:
            return None
        return project.brief

    @staticmethod
    def _normalize_script_beats(
        beats: Sequence[object],
        voice_cast: list[dict[str, Any]] | None,
    ) -> list[ScriptBeat]:
        """Normaliza beats estructurados (modelos o mappings) a ``ScriptBeat``."""

        default_speaker = "Narrador"
        if voice_cast:
            for spec in voice_cast:
                role = spec.get("role") or spec.get("speaker_role")
                if role:
                    default_speaker = str(role)
                    break
        normalized: list[ScriptBeat] = []
        for index, raw in enumerate(beats):
            if isinstance(raw, ScriptBeat):
                beat = raw
            elif isinstance(raw, Mapping):
                payload = dict(raw)
                # Alias tolerados desde clientes MCP/CLI.
                if "spoken_text" not in payload and "text" in payload:
                    payload["spoken_text"] = payload.pop("text")
                if "spoken_text" not in payload and "text_content" in payload:
                    payload["spoken_text"] = payload.pop("text_content")
                if "speaker_role" not in payload and "speaker" in payload:
                    payload["speaker_role"] = payload.pop("speaker")
                if "speaker_role" not in payload and "speaker_label" in payload:
                    payload["speaker_role"] = payload.pop("speaker_label")
                if "figure_id" not in payload and "figure_hint" in payload:
                    payload["figure_id"] = payload.pop("figure_hint")
                payload.setdefault("beat_index", index)
                payload.setdefault("role", BeatRole.CUSTOM.value)
                payload.setdefault("speaker_role", default_speaker)
                beat = ScriptBeat.model_validate(payload)
            else:
                raise OrchestratorError(
                    "cada beat debe ser un ScriptBeat o un mapping con spoken_text"
                )
            if beat.beat_index != index:
                beat = beat.model_copy(update={"beat_index": index})
            if not float(beat.estimated_duration_s or 0.0):
                beat = beat.model_copy(
                    update={"estimated_duration_s": estimate_spoken_duration_s(beat.spoken_text)}
                )
            normalized.append(beat)
        return normalized

    def prepare_script_plan(
        self,
        project_id: str,
        *,
        beats: Sequence[object] | None = None,
        raw_text: str | None = None,
        script_source: ScriptSource | str | None = None,
    ) -> dict[str, Any]:
        """Prepara, audita y persiste el plan de guion sin aprobarlo (SF9.2).

        La fuente se resuelve: ``script_source`` explícito > brief del proyecto
        > ``topic``. Con ``beats`` estructurados se normalizan; con
        ``raw_text`` (o el ``brief.user_script``) se parsea con
        ``parse_user_script`` usando el ``resolved_cast`` del brief. El plan
        queda persistido con ``script_approved=False`` y se devuelve junto a
        su ``clarity_report`` y el storyboard ``review_markdown``.
        """

        project = self.projects.get_or_raise(project_id)
        brief = project.brief or {}
        voice_cast_raw = brief.get("voice_cast") if isinstance(brief, dict) else None
        voice_cast = (
            [dict(spec) for spec in voice_cast_raw if isinstance(spec, Mapping)]
            if isinstance(voice_cast_raw, list)
            else None
        )

        if script_source is not None:
            resolved_source = ScriptSource(script_source)
        elif isinstance(brief, dict) and brief.get("script_source"):
            resolved_source = ScriptSource(brief["script_source"])
        else:
            resolved_source = ScriptSource.TOPIC

        if beats:
            script_beats = self._normalize_script_beats(list(beats), voice_cast or [])
        else:
            text = raw_text
            if text is None and isinstance(brief, dict):
                brief_user_script = brief.get("user_script")
                text = str(brief_user_script) if brief_user_script else None
            if not text or not str(text).strip():
                raise OrchestratorError(
                    "no hay guion para preparar: entregue beats o raw_text, "
                    "o configure brief.user_script con configure_video_brief"
                )
            parse_mode = (
                resolved_source
                if resolved_source is not ScriptSource.TOPIC
                else ScriptSource.USER_EXACT
            )
            script_beats = parse_user_script(
                str(text),
                voice_cast=voice_cast,
                mode=parse_mode,
            )
        if not script_beats:
            raise OrchestratorError("el plan de guion no contiene beats")

        report = audit_script_clarity(script_beats, script_source=resolved_source)
        plan = ScriptPlan(
            project_id=project_id,
            script_source=resolved_source,
            approved=False,
            beats=script_beats,
            clarity_report=report,
        )
        self.projects.update_script_plan(project_id, plan, approved=False)
        return {
            "project_id": project_id,
            "script_plan": plan.model_dump(mode="json"),
            "clarity_report": report.model_dump(mode="json"),
            "approved": False,
            "review_markdown": format_script_for_review(plan),
        }

    def approve_script_plan(
        self,
        project_id: str,
        approved: bool = True,
        *,
        force: bool = False,
    ) -> dict[str, Any]:
        """Marca la puerta de aprobación del guion (SF9.2).

        Exige un plan previo y, para aprobar, un ``clarity_report.passed``;
        con ``force=True`` se aprueba aun con issues de claridad.
        """

        project = self.projects.get_or_raise(project_id)
        if not project.script_json:
            raise OrchestratorError(
                "no hay script_plan previo: ejecute prepare_script_plan primero"
            )
        try:
            plan = ScriptPlan.model_validate(project.script or {})
        except Exception as error:
            raise OrchestratorError(f"script_plan persistido inválido: {error}") from error
        if approved and not plan.clarity_report.passed and not force:
            raise OrchestratorError(
                "el guion no supera la auditoría de claridad "
                f"(score {plan.clarity_report.score}); revise el storyboard "
                "o apruebe con force=True"
            )
        updated = plan.model_copy(update={"approved": bool(approved)})
        self.projects.update_script_plan(project_id, updated, approved=bool(approved))
        return {
            "project_id": project_id,
            "approved": bool(approved),
            "script_plan": updated.model_dump(mode="json"),
            "clarity_report": updated.clarity_report.model_dump(mode="json"),
            "review_markdown": format_script_for_review(updated),
        }

    def get_script_plan(self, project_id: str) -> dict[str, Any] | None:
        """Devuelve el plan persistido con su storyboard, o ``None`` si falta."""

        project = self.projects.get(project_id)
        if project is None or not project.script_json:
            return None
        try:
            plan = ScriptPlan.model_validate(project.script or {})
        except Exception as error:
            raise OrchestratorError(f"script_plan persistido inválido: {error}") from error
        synced = plan.model_copy(update={"approved": bool(project.script_approved)})
        return {
            "project_id": project_id,
            "script_plan": synced.model_dump(mode="json"),
            "clarity_report": synced.clarity_report.model_dump(mode="json"),
            "approved": bool(project.script_approved),
            "review_markdown": format_script_for_review(synced),
        }

    def _voices_for_casting(self) -> list[VoiceProfile]:
        """Devuelve el catálogo de voces, sembrándolo si está completamente vacío."""

        voices = self.voice_registry.list_voices()
        if not voices:
            self.voice_registry.seed_defaults()
            voices = self.voice_registry.list_voices()
        return list(voices)

    @staticmethod
    def _default_speaker_role(index: int, speaker_count: int) -> str:
        """Nombra un hablante generado cuando el brief no declara ``voice_cast``."""

        if speaker_count == 1:
            return "Narrador"
        if index == 0:
            return "Narrador"
        if index == 1:
            return "Invitado"
        return f"Participante {index + 1}"

    def _expand_voice_cast(self, brief: VideoBrief) -> list[SpeakerCastSpec]:
        """Completa specs por defecto hasta alcanzar ``speaker_count``."""

        specs = list(brief.voice_cast)
        while len(specs) < brief.speaker_count:
            index = len(specs)
            specs.append(
                SpeakerCastSpec(role=self._default_speaker_role(index, brief.speaker_count))
            )
        return specs

    def _resolve_speaker_cast(
        self,
        brief: VideoBrief,
        specs: list[SpeakerCastSpec],
        voices: list[VoiceProfile],
    ) -> tuple[list[dict[str, Any]], list[SpeakerCastSpec]]:
        """Asigna una voz concreta a cada spec sin colisiones evitables."""

        language_pool = [
            voice
            for voice in voices
            if brief.language in {LanguageCode.ES.value, LanguageCode.EN.value}
            and voice.language.value == brief.language
        ]
        pool = language_pool or list(voices)
        by_id = {voice.id: voice for voice in voices}
        used_voice_ids: set[str] = set()
        resolved_cast: list[dict[str, Any]] = []
        resolved_specs: list[SpeakerCastSpec] = []

        for spec in specs:
            chosen = self._pick_voice_for_spec(spec, pool, by_id, used_voice_ids)
            if chosen is not None:
                used_voice_ids.add(chosen.id)
            resolved_specs.append(
                spec.model_copy(
                    update={"voice_id": chosen.id if chosen is not None else spec.voice_id}
                )
            )
            resolved_cast.append(
                {
                    "role": spec.role,
                    "speaker_label": spec.role,
                    "voice_id": chosen.id if chosen is not None else None,
                    "id": chosen.id if chosen is not None else None,
                    "gender": chosen.gender.value if chosen is not None else spec.gender,
                    "requested_gender": spec.gender,
                    "accent": chosen.accent if chosen is not None else spec.accent,
                    "requested_accent": spec.accent,
                    "mode": chosen.mode.value if chosen is not None else spec.mode,
                    "requested_mode": spec.mode,
                    "engine": chosen.engine.value if chosen is not None else None,
                    "name": chosen.name if chosen is not None else spec.role,
                    "reference_audio_path": spec.reference_audio_path,
                    "voice": _dump(chosen) if chosen is not None else None,
                }
            )
        return resolved_cast, resolved_specs

    def _pick_voice_for_spec(
        self,
        spec: SpeakerCastSpec,
        pool: list[VoiceProfile],
        by_id: dict[str, VoiceProfile],
        used_voice_ids: set[str],
    ) -> VoiceProfile | None:
        """Elige la mejor voz para una spec: explícita, clonada o por ranking."""

        if spec.voice_id:
            explicit = by_id.get(spec.voice_id)
            if explicit is None:
                raise OrchestratorError(f"la voz explícita no está registrada: {spec.voice_id}")
            if explicit.id not in used_voice_ids:
                return explicit
            # Voz explícita repetida: busca una alternativa distinta sin usar.
            alternative = self._best_ranked_voice(spec, pool, used_voice_ids, unused_only=True)
            return alternative or explicit

        if spec.mode == "clone":
            cloned = self._best_ranked_voice(
                spec,
                [voice for voice in pool if voice.mode is VoiceMode.CLONE],
                used_voice_ids,
                unused_only=True,
            )
            if cloned is not None:
                return cloned
            # Clonación pendiente: conserva la muestra declarada sin inventar voz.
            return None

        candidates = pool
        if spec.mode == "preset":
            presets = [voice for voice in pool if voice.mode is VoiceMode.PRESET]
            if presets:
                candidates = presets
        return self._best_ranked_voice(spec, candidates, used_voice_ids, unused_only=False)

    @staticmethod
    def _voice_penalty(spec: SpeakerCastSpec, voice: VoiceProfile) -> int:
        """Puntúa el desajuste de una voz con la spec (menor es mejor)."""

        penalty = 0
        if spec.gender in {"female", "male", "neutral"} and voice.gender.value != spec.gender:
            penalty += 8
        if spec.mode in {"preset", "clone"} and voice.mode.value != spec.mode:
            penalty += 4
        if spec.accent and voice.accent.casefold() != spec.accent.casefold():
            penalty += 2
        return penalty

    def _best_ranked_voice(
        self,
        spec: SpeakerCastSpec,
        candidates: list[VoiceProfile],
        used_voice_ids: set[str],
        *,
        unused_only: bool,
    ) -> VoiceProfile | None:
        """Devuelve la voz sin usar con menor penalización, o ``None`` si no hay."""

        ranked = [
            (voice.id in used_voice_ids, self._voice_penalty(spec, voice), index, voice)
            for index, voice in enumerate(candidates)
        ]
        if unused_only:
            ranked = [entry for entry in ranked if not entry[0]]
        if not ranked:
            return None
        ranked.sort(key=lambda entry: (entry[0], entry[1], entry[2]))
        return ranked[0][3]

    def create_project(
        self,
        project_id: str,
        title: str,
        *,
        width: int = 1080,
        height: int = 1920,
        fps: int = 60,
        description: str = "",
    ) -> dict[str, Any]:
        """Create (or refresh) a project and its workspace directories."""

        project = Project(
            id=project_id,
            title=title,
            description=description,
            width=width,
            height=height,
            fps=fps,
        )
        existing = self.projects.get(project.id)
        if existing is None:
            project = self.projects.create(project)
        else:
            project = self.projects.save(
                existing.model_copy(
                    update={
                        "title": project.title,
                        "description": project.description,
                        "width": project.width,
                        "height": project.height,
                        "fps": project.fps,
                        "updated_at": datetime.now(UTC),
                    }
                )
            )
        workspace_dir = self.workspace.ensure_project_dirs(project.id)
        return {
            "project_id": project.id,
            "title": project.title,
            "workspace_dir": str(workspace_dir),
            "status": project.status.value,
            "width": project.width,
            "height": project.height,
            "fps": project.fps,
        }

    def get_project(self, project_id: str) -> Project:
        """Return a project or raise :class:`ProjectNotFoundError`."""

        return self.projects.get_or_raise(project_id)

    def get_project_manifest(self, project_id: str) -> dict[str, Any]:
        """Return the full JSON-friendly manifest used by MCP, CLI and preview."""

        project = self.projects.get_or_raise(project_id)
        lines = self.dialogues.list_by_project(project_id)
        line_payloads: list[dict[str, Any]] = []
        flat_words: list[dict[str, Any]] = []
        for line in lines:
            words = self.dialogues.list_word_timestamps(line.id or 0)
            word_payloads = [_dump(word) for word in words]
            line_payload = _dump(line)
            line_payload["words"] = word_payloads
            line_payloads.append(line_payload)
            flat_words.extend(
                {
                    **_dump(word),
                    "line_index": line.line_index,
                    "speaker_label": line.speaker_label,
                }
                for word in words
            )
        scene_payloads = [_dump(scene) for scene in self.scenes.list_by_project(project_id)]
        return {
            "project": _dump(project),
            "lines": line_payloads,
            "words": flat_words,
            "cues": flat_words,
            "scenes": scene_payloads,
            "counts": {
                "lines": len(line_payloads),
                "words": len(flat_words),
                "scenes": len(scene_payloads),
            },
            "workspace_dir": str(self.workspace.project_dir(project_id)),
            "final_video_path": str(self.workspace.final_mp4_path(project_id)),
        }

    def synthesize_and_align(
        self,
        project_id: str,
        turns: Sequence[object],
    ) -> dict[str, Any]:
        """Synthesize the multi-voice dialogue and align every word timestamp."""

        project = self.projects.get_or_raise(project_id)
        if project.script_json and not project.script_approved:
            raise OrchestratorError(
                "el guion debe aprobarse con approve_script antes de sintetizar "
                "audio: prepare el plan con prepare_script_plan, revíselo y apruebelo"
            )
        if not turns:
            raise OrchestratorError("la síntesis requiere al menos un turno de diálogo")
        synthesis = self.dialogue_synthesizer.synthesize_project(project_id, turns)
        alignment = self.aligner.align_project(project_id)
        self.projects.update_status(project_id, ProjectStatus.AUDIO_READY)
        lines = self.dialogues.list_by_project(project_id)
        words = list(alignment.words)
        return {
            "project_id": project_id,
            "status": ProjectStatus.AUDIO_READY.value,
            "total_duration_ms": synthesis.total_duration_ms,
            "master_audio_path": synthesis.master_audio_path,
            "lines_count": len(synthesis.lines),
            "words_count": len(alignment),
            "lines": [_dump(line) for line in lines],
            "words": [_dump(word) for word in words],
        }

    def save_and_validate_scene(
        self,
        project_id: str,
        scene_index: int,
        title: str,
        start_ms: int,
        end_ms: int,
        *,
        html_content: str | None = None,
        prompt: str = "",
        provider: str | None = None,
        manifest: Mapping[str, Any] | Any = None,
    ) -> dict[str, Any]:
        """Persist or generate one scene and run the headless validation gate."""

        project = self.projects.get_or_raise(project_id)
        if project.total_duration_ms <= 0:
            raise ProjectNotReadyError(
                "el proyecto no tiene audio: ejecute synthesize_and_align antes de crear escenas"
            )
        if isinstance(scene_index, bool) or scene_index < 0:
            raise OrchestratorError("scene_index debe ser un entero >= 0")
        if isinstance(start_ms, bool) or start_ms < 0:
            raise OrchestratorError("start_ms debe ser un entero >= 0")
        if isinstance(end_ms, bool) or end_ms <= start_ms:
            raise OrchestratorError("end_ms debe ser mayor que start_ms")
        if end_ms > project.total_duration_ms:
            raise OrchestratorError(
                f"la escena termina en {end_ms} ms pero el proyecto dura "
                f"{project.total_duration_ms} ms"
            )

        if html_content is None:
            html_content = self._generate_scene_html(
                project,
                scene_index,
                title,
                start_ms,
                end_ms,
                prompt=prompt,
                provider=provider,
            )
        if not isinstance(html_content, str) or not html_content.strip():
            raise OrchestratorError("html_content no puede estar vacío")

        validator_kwargs: dict[str, Any] = {}
        if manifest is not None:
            validator_kwargs["manifest"] = manifest
        # Cablear las palabras reales del rango: con manifiesto (explicito o
        # sidecar) el validador ejecuta el chequeo de timing t-50ms/+150ms
        # sobre [data-claim] anclado a ellas, no solo la coherencia de cifras.
        validator_kwargs["words"] = self.dialogues.word_timestamps_in_window(
            start_ms,
            end_ms,
            project_id=project_id,
        )
        validator_kwargs["scene_start_ms"] = start_ms
        scene = self.scene_validator.validate_and_save(
            project_id,
            scene_index,
            html_content,
            start_ms,
            end_ms,
            title=title,
            prompt_used=prompt,
            width=project.width,
            height=project.height,
            workspace=self.workspace,
            **validator_kwargs,
        )
        scenes_ready = self._refresh_scene_status(project_id)
        return self._scene_payload(scene, scenes_ready=scenes_ready)

    def generate_scene_with_ai(
        self,
        project_id: str,
        scene_index: int,
        title: str,
        start_ms: int,
        end_ms: int,
        *,
        prompt: str = "",
        provider: str | None = None,
    ) -> dict[str, Any]:
        """Generate one scene with the configured LLM (local template fallback)."""

        project = self.projects.get_or_raise(project_id)
        if project.total_duration_ms <= 0:
            raise ProjectNotReadyError(
                "el proyecto no tiene audio: ejecute synthesize_and_align antes de crear escenas"
            )
        html_content = self._generate_scene_html(
            project,
            scene_index,
            title,
            start_ms,
            end_ms,
            prompt=prompt,
            provider=provider,
        )
        return self.save_and_validate_scene(
            project_id,
            scene_index,
            title,
            start_ms,
            end_ms,
            html_content=html_content,
            prompt=prompt,
        )

    def render_project(
        self,
        project_id: str,
        *,
        burn_subtitles: bool = True,
        fps: int | None = None,
        output_filename: str = "final.mp4",
        backend: Literal["auto", "hyperframes", "playwright"] = "auto",
        image_format: str | None = None,
        jpeg_quality: int | None = None,
        parallel_workers: int | None = None,
    ) -> dict[str, Any]:
        """Render every validated scene into the project ``final.mp4``."""

        project = self.projects.get_or_raise(project_id)
        if fps is not None:
            project = Project.model_validate(
                {
                    **project.model_dump(),
                    "fps": fps,
                    "updated_at": datetime.now(UTC),
                }
            )
            project = self.projects.save(project)

        scenes = self.scenes.list_by_project(project_id)
        words = self.dialogues.word_timestamps_in_window(
            0,
            project.total_duration_ms,
            project_id=project.id,
        )
        workspace_root = self.workspace.project_dir(project.id)
        output_mp4_path = self.workspace.output_dir(project.id) / output_filename

        render_kwargs: dict[str, Any] = {}
        if image_format is not None:
            render_kwargs["image_format"] = image_format
        if jpeg_quality is not None:
            render_kwargs["jpeg_quality"] = jpeg_quality
        if parallel_workers is not None:
            render_kwargs["parallel_workers"] = parallel_workers

        return self.hyperframes_bridge.render_project(
            project,
            scenes,
            cues_data=words,
            workspace_root=workspace_root,
            output_mp4_path=output_mp4_path,
            burn_subtitles=burn_subtitles,
            backend=backend,
            fallback_engine=self.render_engine,
            **render_kwargs,
        )

    def audit_project_visuals(
        self,
        project_id: str,
        *,
        backend: Literal["auto", "hyperframes", "playwright"] = "auto",
    ) -> dict[str, Any]:
        """Audita visualmente las escenas y la composición de un proyecto."""
        project = self.projects.get_or_raise(project_id)
        scenes = self.scenes.list_by_project(project_id)
        words = self.dialogues.word_timestamps_in_window(
            0,
            project.total_duration_ms,
            project_id=project.id,
        )
        workspace_root = self.workspace.project_dir(project.id)
        return self.hyperframes_bridge.check_project(
            project,
            scenes,
            cues_data=words,
            workspace_root=workspace_root,
            backend=backend,
        )

    def build_demo_short(
        self,
        project_id: str = DEMO_PROJECT_ID,
        *,
        title: str = DEMO_TITLE,
        width: int = 1080,
        height: int = 1920,
        fps: int = 60,
        scene_count: int = 2,
        burn_subtitles: bool = True,
        render: bool = True,
        dialogue: Sequence[object] | None = None,
    ) -> dict[str, Any]:
        """Build the antenna demo short end-to-end through every application flow."""

        from mcp_videos.scenes.generator import build_technical_explainer_scene_html

        self.voice_registry.seed_defaults()
        created = self.create_project(
            project_id,
            title,
            width=width,
            height=height,
            fps=fps,
            description="Short demostrativo construido por ProjectOrchestrator.",
        )
        turns = [dict(turn) for turn in (dialogue or DEMO_DIALOGUE)]
        synthesis = self.synthesize_and_align(project_id, turns)
        total_duration_ms = int(synthesis["total_duration_ms"])
        boundaries = self._scene_boundaries(total_duration_ms, scene_count)

        saved_scenes: list[dict[str, Any]] = []
        for index, (start_ms, end_ms) in enumerate(boundaries):
            spec = DEMO_SCENES[index % len(DEMO_SCENES)]
            words = self.dialogues.word_timestamps_in_window(
                start_ms,
                end_ms,
                project_id=project_id,
            )
            html = build_technical_explainer_scene_html(
                spec["title"],
                words=words,
                start_ms=start_ms,
                end_ms=end_ms,
                subtitle=spec["subtitle"],
                eyebrow=spec["eyebrow"],
                width=width,
                height=height,
                accent=spec["accent"],
                words_are_absolute=True,
            )
            saved = self.save_and_validate_scene(
                project_id,
                index,
                spec["title"],
                start_ms,
                end_ms,
                html_content=html,
                prompt="demo-template",
            )
            if saved["validation_status"] != ValidationStatus.VALID.value:
                errors = "; ".join(saved["validation_errors"]) or "sin diagnóstico"
                raise OrchestratorError(
                    f"la escena {index} no superó la validación headless: {errors}"
                )
            saved_scenes.append(saved)

        render_summary = (
            self.render_project(project_id, burn_subtitles=burn_subtitles) if render else None
        )
        manifest = self.get_project_manifest(project_id)
        project = self.get_project(project_id)
        final_scenes = self.scenes.list_by_project(project_id)
        scenes_ready = self._scenes_are_ready(project, final_scenes)
        saved_scenes = [
            self._scene_payload(scene, scenes_ready=scenes_ready) for scene in final_scenes
        ]
        return {
            "project_id": project_id,
            "title": title,
            "project": manifest["project"],
            "workspace_dir": created["workspace_dir"],
            "voices": self.list_voices(),
            "synthesis": synthesis,
            "scenes": saved_scenes,
            "render": render_summary,
            "final_video_path": (
                Path(render_summary["output_mp4_path"]).as_posix()
                if render_summary is not None
                else self.workspace.final_mp4_path(project_id).as_posix()
            ),
        }

    def _generate_scene_html(
        self,
        project: Project,
        scene_index: int,
        title: str,
        start_ms: int,
        end_ms: int,
        *,
        prompt: str = "",
        provider: str | None = None,
    ) -> str:
        from mcp_videos.scenes.generator import (
            LLMProviderError,
            SceneGenerationError,
            build_technical_explainer_scene_html,
        )

        words = self.dialogues.word_timestamps_in_window(
            start_ms,
            end_ms,
            project_id=project.id,
        )
        resolved_provider = provider or self._default_scene_provider()
        try:
            return self.scene_generator.generate_scene_html(
                title,
                words,
                start_ms,
                end_ms,
                width=project.width,
                height=project.height,
                provider=resolved_provider,
                instructions=prompt,
                words_are_absolute=True,
            )
        except (LLMProviderError, SceneGenerationError) as exc:
            if resolved_provider == "template":
                raise SceneGenerationUnavailableError(
                    f"no se pudo generar la escena {scene_index}: {exc}"
                ) from exc
            spec = DEMO_SCENES[scene_index % len(DEMO_SCENES)]
            return build_technical_explainer_scene_html(
                title,
                words=words,
                start_ms=start_ms,
                end_ms=end_ms,
                subtitle=spec["subtitle"],
                eyebrow=spec["eyebrow"],
                width=project.width,
                height=project.height,
                accent=spec["accent"],
                words_are_absolute=True,
            )

    @staticmethod
    def _default_scene_provider() -> str:
        return (
            os.environ.get("MCP_VIDEOS_LLM_PROVIDER")
            or os.environ.get("LLM_PROVIDER")
            or "template"
        )

    @staticmethod
    def _scene_boundaries(total_duration_ms: int, scene_count: int) -> list[tuple[int, int]]:
        if isinstance(scene_count, bool) or not isinstance(scene_count, int) or scene_count <= 0:
            raise OrchestratorError("scene_count debe ser un entero > 0")
        if total_duration_ms < scene_count:
            raise OrchestratorError(
                "la duración del audio es demasiado corta para el número de escenas"
            )
        cuts = [round(total_duration_ms * index / scene_count) for index in range(scene_count + 1)]
        cuts[0] = 0
        cuts[-1] = total_duration_ms
        for index in range(1, len(cuts)):
            if cuts[index] <= cuts[index - 1]:
                cuts[index] = cuts[index - 1] + 1
        return list(pairwise(cuts))

    def _refresh_scene_status(self, project_id: str) -> bool:
        project = self.projects.get_or_raise(project_id)
        scenes = self.scenes.list_by_project(project_id)
        scenes_ready = self._scenes_are_ready(project, scenes)
        target = ProjectStatus.SCENES_READY if scenes_ready else ProjectStatus.AUDIO_READY
        if project.status is not target:
            self.projects.update_status(project_id, target)
        return scenes_ready

    @staticmethod
    def _scenes_are_ready(project: Project, scenes: Sequence[Scene]) -> bool:
        if not scenes or project.total_duration_ms <= 0:
            return False
        try:
            validate_scenes_timeline_coverage(scenes, project.total_duration_ms)
        except ValueError:
            return False
        return all(scene.validation_status is ValidationStatus.VALID for scene in scenes)

    def _scene_payload(self, scene: Scene, *, scenes_ready: bool) -> dict[str, Any]:
        project = self.projects.get_or_raise(scene.project_id)
        payload = _dump(scene)
        payload.update(
            {
                "scene_id": scene.id,
                "project_id": scene.project_id,
                "console_errors": list(scene.validation_errors),
                "scenes_ready": scenes_ready,
                "project_status": project.status.value,
            }
        )
        return payload


__all__ = [
    "DEMO_DIALOGUE",
    "DEMO_PROJECT_ID",
    "DEMO_SCENES",
    "DEMO_TITLE",
    "OrchestratorError",
    "ProjectNotReadyError",
    "ProjectOrchestrator",
    "SceneGenerationUnavailableError",
]
