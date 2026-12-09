#!/usr/bin/env python3
# ruff: noqa: E501
"""Genera el Short de la Paradoja de Simpson de principio a fin vía MCP.

El script consulta el catálogo de figuras, crea el proyecto, configura el
brief creativo (``configure_video_brief``), prepara y aprueba el guion
cristalino de 5 beats con la puerta SF9.2 (``prepare_and_review_script`` +
``approve_script``: claridad aprobada, score >= 90 y cero jerga) y sintetiza
cinco turnos cortos con las voces resueltas dinámicamente en
``resolved_cast`` (sin ninguna voz hardcodeada), construye las escenas Motion Graphics SVG con manifiesto ``SceneManifest``
declarativo (cada porcentaje visible es un ``[data-claim]`` vacío hasta que
llega su palabra ancla real de la voz), valida pacing <= 9 s, renderiza a
30 FPS con JPEG x 2 workers y subtítulos ASS únicos quemados (sin chips de
palabras en el HTML), y verifica el MP4 con ffprobe + QA de
``render/qa.py`` (probe/pacing, freezedetect, silencedetect y luma).
"""

from __future__ import annotations

import asyncio
import html
import itertools
import json
import math
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from fractions import Fraction
from importlib import import_module
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ID = "paradoja-simpson"
PROJECT_TITLE = "La Paradoja de Simpson: ¿Ganar en todo y perder el total?"
PROJECT_TOPIC = (
    "Un tratamiento gana en casos fáciles y en casos difíciles, pero pierde "
    "al mezclar todo: importa cuántos casos de cada tipo recibe cada uno."
)
RENDER_DIR = ROOT / "projects" / PROJECT_ID / "renders"
FINAL_MP4 = RENDER_DIR / f"{PROJECT_ID}_final.mp4"
CAPTURE_DIR = RENDER_DIR / "captures"
FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"

TURN_PAUSES_MS = (140, 160, 140, 160, 180)
REQUIRED_FIGURE_IDS = ("bar_comparison", "split_comparison")
BEAT_ROLES = ("hook", "setup", "twist", "why", "takeaway")
RENDER_IMAGE_FORMAT = "jpeg"
RENDER_JPEG_QUALITY = 92
RENDER_PARALLEL_WORKERS = 2
RENDER_FPS = 30
TRACK_WIDTH_PX = 600

# Guion cristalino SF9.2 (T9.2.2): 5 beats que se entienden a la primera,
# cero jerga, el porqué explicado con los tamaños de grupo 80 vs 20 y el
# cierre visual «Compara siempre grupos iguales». Los textos son exactos.
DIALOGUE_TEMPLATE: tuple[dict[str, Any], ...] = (
    {
        "speaker_label": "Host",
        "text_content": (
            "Imagina dos medicinas: la medicina A cura mejor los casos fáciles "
            "y también los difíciles... pero en el total pierde. ¿Cómo es posible?"
        ),
        "pause_after_ms": TURN_PAUSES_MS[0],
    },
    {
        "speaker_label": "Experto",
        "text_content": (
            "Mira los casos fáciles: la medicina A cura nueve de cada diez "
            "pacientes, mientras la B cura ocho de cada diez. Gana A."
        ),
        "pause_after_ms": TURN_PAUSES_MS[1],
    },
    {
        "speaker_label": "Host",
        "text_content": (
            "Y en casos difíciles también gana A: salva cinco de cada diez, "
            "frente a cuatro de cada diez con B. Entonces, ¿por qué pierde al "
            "juntar todo?"
        ),
        "pause_after_ms": TURN_PAUSES_MS[2],
    },
    {
        "speaker_label": "Experto",
        "text_content": (
            "Aquí está el truco: a la medicina A le dieron ochenta casos "
            "difíciles y veinte fáciles; a la B al revés, ochenta fáciles y "
            "veinte difíciles."
        ),
        "pause_after_ms": TURN_PAUSES_MS[3],
    },
    {
        "speaker_label": "Host",
        "text_content": (
            "Por eso al mezclar todos en una sola bolsa, B parece ganar con "
            "setenta y dos por ciento frente a cincuenta y ocho de A. Nunca "
            "compares promedios mezclando grupos desiguales."
        ),
        "pause_after_ms": TURN_PAUSES_MS[4],
    },
)

BEAT_VISUALS = (
    "Dos medicinas frente a frente: A mejor en cada grupo y aun así perdiendo.",
    "Barras en casos fáciles: A nueve de cada diez, B ocho de cada diez.",
    "Barras en casos difíciles: A cinco de cada diez, B cuatro de cada diez.",
    "Bloques proporcionales: A con 80 difíciles y 20 fáciles; B al revés.",
    "Total mezclado: B 72 % frente a A 58 %. Compara siempre grupos iguales.",
)
BEAT_TAKEAWAYS = (
    "La pregunta que rompe la intuición.",
    "En fáciles, A va por delante.",
    "En difíciles, A también va por delante.",
    "El tamaño de cada grupo explica el giro.",
    "Compara siempre grupos iguales.",
)
BEAT_FIGURES = ("bar_comparison", "bar_comparison", "bar_comparison", "split_comparison", "bar_comparison")


def build_script_beats() -> list[dict[str, Any]]:
    """Construye los 5 beats estructurados para ``prepare_and_review_script``."""
    return [
        {
            "beat_index": index,
            "role": BEAT_ROLES[index],
            "speaker_role": str(turn["speaker_label"]),
            "spoken_text": str(turn["text_content"]),
            "visual_summary": BEAT_VISUALS[index],
            "viewer_takeaway": BEAT_TAKEAWAYS[index],
            "figure_id": BEAT_FIGURES[index],
        }
        for index, turn in enumerate(DIALOGUE_TEMPLATE)
    ]

def build_dialogue_lines(
    voice_host: str, voice_expert: str
) -> list[dict[str, Any]]:
    """Construye las líneas a sintetizar con las voces de ``resolved_cast``.

    Los turnos Host (0, 2 y 4) usan la voz femenina resuelta y los del Experto
    (1 y 3) la masculina; ninguna voz está hardcodeada en este script.
    """
    voices = (voice_host, voice_expert, voice_host, voice_expert, voice_host)
    lines: list[dict[str, Any]] = []
    for template, voice_id in zip(DIALOGUE_TEMPLATE, voices, strict=True):
        line = dict(template)
        line["voice_id"] = voice_id
        lines.append(line)
    return lines


def _whisper_stats_from_payload(words: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Calcula total/whisper/% desde el campo ``source`` del payload."""
    total = len(words)
    whisper = sum(1 for word in words if word.get("source") == "whisper")
    pct = (100.0 * whisper / total) if total else 0.0
    return {"total": total, "whisper": whisper, "pct": round(pct, 2), "origin": "payload"}


def _whisper_stats_from_sqlite() -> dict[str, Any] | None:
    """Consulta ``word_timestamps`` unida a ``dialogue_lines`` (solo lectura)."""
    _ensure_root_on_path()
    from mcp_videos.config import AppSettings

    db_path = AppSettings().mcp_videos_db_path
    if not db_path.is_absolute():
        candidate = ROOT / db_path
        db_path = candidate if candidate.exists() else db_path
    if not db_path.is_file():
        print(
            f"Aviso: SQLite no encontrada en {db_path}; "
            "solo se reporta el % whisper del payload."
        )
        return None
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        total, whisper = connection.execute(
            """
            SELECT COUNT(*), COALESCE(SUM(CASE WHEN wt.source = 'whisper' THEN 1 ELSE 0 END), 0)
            FROM word_timestamps wt
            JOIN dialogue_lines dl ON dl.id = wt.line_id
            WHERE dl.project_id = ?
            """,
            (PROJECT_ID,),
        ).fetchone()
    finally:
        connection.close()
    pct = (100.0 * int(whisper) / int(total)) if total else 0.0
    print(
        f"Whisper en SQLite ({db_path}, word_timestamps JOIN dialogue_lines "
        f"WHERE project_id={PROJECT_ID!r}): total={total}, whisper={whisper}, "
        f"{pct:.2f} % source=='whisper'"
    )
    return {
        "total": int(total),
        "whisper": int(whisper),
        "pct": round(pct, 2),
        "origin": "sqlite",
        "db_path": str(db_path),
    }


def _normalize_transcript(text: str) -> str:
    """Normaliza minúsculas/puntuación/espacios para comparar el cierre."""
    lowered = text.casefold()
    without_punctuation = re.sub(r"[^\w\s]", " ", lowered, flags=re.UNICODE)
    return re.sub(r"\s+", " ", without_punctuation).strip()


def _transcribe_final_video(path: Path) -> str:
    """Transcribe el MP4 final con faster-whisper y verifica el cierre hablado.

    Exige que el texto normalizado termine en ``grupos desiguales`` (el
    guion hablado termina en «…mezclando grupos desiguales.»).
    """
    import numpy as np
    from faster_whisper import WhisperModel

    model = WhisperModel("small", device="cpu", compute_type="int8")
    # El MP4 se decodifica a PCM mono 16 kHz vía pipe de ffmpeg (sin archivos
    # temporales): PyAV/faster-whisper puede fallar al abrir contenedores
    # en algunos entornos, y el arreglo ya decodificado evita esa ruta.
    completed = subprocess.run(
        [
            FFMPEG,
            "-v",
            "error",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0 or not completed.stdout:
        raise MCPPipelineError(
            "ffmpeg no pudo decodificar el audio del MP4 final: "
            f"{completed.stderr.decode(errors='replace').strip()}"
        )
    audio = np.frombuffer(completed.stdout, dtype=np.float32)
    segments, _info = model.transcribe(audio, language="es", word_timestamps=True)
    transcript = " ".join(segment.text.strip() for segment in segments).strip()
    transcript = re.sub(r"\s+", " ", transcript)
    print(f"Transcripción final del MP4: {transcript!r}")
    if not _normalize_transcript(transcript).endswith("grupos desiguales"):
        raise MCPPipelineError(
            "la transcripción final no termina en 'grupos desiguales': "
            f"{transcript!r}"
        )
    print("Transcripción final: termina en 'grupos desiguales.' (verificado)")
    return transcript


# Conteos enteros exactos (escala de 100 pacientes por medicina) detrás de
# cada afirmación hablada. A recibe 80 casos difíciles y 20 fáciles; B, al
# revés (80 fáciles y 20 difíciles). De ahí nacen el 58 % frente al 72 % del
# total sin redondeos: A cura 18 de 20 fáciles y 40 de 80 difíciles (58/100);
# B cura 64 de 80 fáciles y 8 de 20 difíciles (72/100).
EXACT_COUNTS: dict[str, dict[str, tuple[int, int]]] = {
    "faciles": {"A": (18, 20), "B": (64, 80)},
    "dificiles": {"A": (40, 80), "B": (8, 20)},
    "total": {"A": (58, 100), "B": (72, 100)},
}
EXACT_PERCENTAGES: dict[str, dict[str, int]] = {
    "faciles": {"A": 90, "B": 80},
    "dificiles": {"A": 50, "B": 40},
    "total": {"A": 58, "B": 72},
}

# Claims por escena: toda cifra visible deriva del texto hablado de esa
# escena («nueve de cada diez» -> 9 y 10; «ochenta» -> 80; etc.).
SCENE_MANIFEST_CLAIMS: tuple[dict[str, str], ...] = (
    {},
    {"a_easy": "9 de 10", "b_easy": "8 de 10"},
    {"a_hard": "5 de 10", "b_hard": "4 de 10"},
    {"a_graves": "80", "a_leves": "20", "b_leves": "80", "b_graves": "20"},
    {"b_total": "72 %", "a_total": "58 %"},
)
SCENE_MANIFEST_STEPS: tuple[tuple[dict[str, Any], ...], ...] = (
    (
        {"until_word": "fáciles", "show": {"faciles": "GANA EN FÁCILES"}},
        {"until_word": "difíciles", "show": {"dificiles": "GANA EN DIFÍCILES"}},
        {"until_word": "pierde", "show": {"giro": "PERO PIERDE EN EL TOTAL"}},
        {"until_word": "posible", "show": {"pregunta": "¿CÓMO ES POSIBLE?"}},
    ),
    (
        {"until_word": "nueve", "show": {"a_easy": "9 de 10"}},
        {"until_word": "ocho", "show": {"b_easy": "8 de 10"}},
        {"until_word": "Gana", "show": {"veredicto": "A GANA EN FÁCILES"}},
    ),
    (
        {"until_word": "cinco", "show": {"a_hard": "5 de 10"}},
        {"until_word": "cuatro", "show": {"b_hard": "4 de 10"}},
        {"until_word": "pierde", "show": {"veredicto": "¿POR QUÉ PIERDE?"}},
    ),
    (
        {"until_word": "truco", "show": {"titulo": "EL TRUCO"}},
        {"until_word": "ochenta", "show": {"a_graves": "80", "a_leves": "20"}},
        {"until_word": "revés", "show": {"b_titulo": "LA B, AL REVÉS"}},
        {"until_word": "ochenta", "show": {"b_leves": "80", "b_graves": "20"}},
    ),
    (
        {"until_word": "bolsa", "show": {"llamada": "B PARECE GANAR"}},
        {"until_word": "setenta", "show": {"b_total": "72 %"}},
        {"until_word": "cincuenta", "show": {"a_total": "58 %"}},
        {"until_word": "compares", "show": {"cierre": "COMPARA SIEMPRE GRUPOS IGUALES"}},
    ),
)

COLOR_A = "#34d399"
COLOR_B = "#67e8f9"


def _ensure_root_on_path() -> None:
    """Inserta la raíz del repo en ``sys.path`` si falta."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


def assert_exact_math() -> None:
    """Verifica con fracciones que cada porcentaje hablado es exacto."""
    for stratum, arms in EXACT_COUNTS.items():
        for arm, (cured, total) in arms.items():
            expected = Fraction(EXACT_PERCENTAGES[stratum][arm], 100)
            if Fraction(cured, total) != expected:
                raise RuntimeError(
                    f"fracción inexacta en {stratum}/{arm}: {cured}/{total} != {expected}"
                )
    for arm in ("A", "B"):
        cured = sum(EXACT_COUNTS[name][arm][0] for name in ("faciles", "dificiles"))
        total = sum(EXACT_COUNTS[name][arm][1] for name in ("faciles", "dificiles"))
        if Fraction(cured, total) != Fraction(EXACT_PERCENTAGES["total"][arm], 100):
            raise RuntimeError(f"el total de {arm} no cuadra: {cured}/{total}")


def build_scene_manifests(
    dialogue: Sequence[Mapping[str, Any]] = DIALOGUE_TEMPLATE,
) -> list[Any]:
    """Construye los ``SceneManifest`` desde el mismo guion que se sintetiza."""
    _ensure_root_on_path()
    from mcp_videos.scenes.manifest import SceneManifest

    manifests: list[Any] = []
    for index, line in enumerate(dialogue):
        manifests.append(
            SceneManifest(
                say=[str(line["text_content"])],
                claims=dict(SCENE_MANIFEST_CLAIMS[index]),
                steps=list(SCENE_MANIFEST_STEPS[index]),
            )
        )
    return manifests


def validate_simpson_contract(
    boundaries: Sequence[tuple[int, int]],
    manifests: Sequence[Any] | None = None,
) -> None:
    """Valida manifiestos (guion-pantalla) y pacing antes de renderizar."""
    _ensure_root_on_path()
    from mcp_videos.scenes.manifest import validate_manifest
    from mcp_videos.scenes.pacing import validate_pacing

    resolved = list(manifests) if manifests is not None else build_scene_manifests()
    for index, manifest in enumerate(resolved):
        errors = validate_manifest(manifest)
        if errors:
            raise MCPPipelineError(f"manifiesto {index} invalido: {errors}")
    scenes = [
        {"scene_index": index, "start_ms": start, "end_ms": end}
        for index, (start, end) in enumerate(boundaries)
    ]
    report = validate_pacing(scenes, resolved)
    if not report.valid:
        messages = "; ".join(issue.message for issue in report.errors)
        raise MCPPipelineError(f"pacing invalido: {messages}")
    return report


class MCPPipelineError(RuntimeError):
    """Eleva cuando una tool MCP devuelve un payload de error."""


class MCPClient:
    """Envuelve de forma síncrona ``FastMCP.call_tool``."""

    def __init__(self) -> None:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        self.server = import_module("mcp_videos.mcp_server")

    def call(self, tool: str, arguments: Mapping[str, Any] | None = None) -> Any:
        """Llama a una tool MCP y desempaqueta su payload estructurado."""
        result = asyncio.run(self.server.mcp.call_tool(tool, dict(arguments or {})))
        if result.is_error:
            raise MCPPipelineError(f"{tool} devolvió un error de protocolo: {result.content}")
        payload = result.structured_content
        if payload is None:
            payload = json.loads(result.content[0].text)
        if isinstance(payload, dict) and set(payload) == {"result"}:
            payload = payload["result"]
        if isinstance(payload, Mapping) and payload.get("status") == "error":
            raise MCPPipelineError(
                f"{tool}: {payload.get('error_type', 'Error')}: {payload.get('error')}"
            )
        return payload


def _scene_boundaries(
    lines: Sequence[Mapping[str, Any]], total_duration_ms: int
) -> list[tuple[int, int]]:
    """Deriva las fronteras de escena desde los inicios reales de línea."""
    if len(lines) != 5:
        raise MCPPipelineError(f"se esperaban 5 líneas de diálogo, llegaron {len(lines)}")
    starts = [0]
    for line in lines[1:]:
        starts.append(int(line["start_ms"]))
    if any(right <= left for left, right in itertools.pairwise(starts)):
        raise MCPPipelineError(f"los inicios de escena no son crecientes: {starts}")
    ends = [*starts[1:], total_duration_ms]
    if ends[-1] != total_duration_ms or any(
        end <= start for start, end in zip(starts, ends, strict=True)
    ):
        raise MCPPipelineError(
            f"fronteras de escena inválidas: {list(zip(starts, ends, strict=True))}"
        )
    return list(zip(starts, ends, strict=True))


def _anchor_local_ms(
    manifest: Any,
    words: Sequence[Mapping[str, Any]],
    start_ms: int,
    end_ms: int,
) -> dict[str, int]:
    """Calcula el instante local de cada ancla desde las palabras de Whisper.

    Busca cada palabra ancla en orden dentro de las palabras reales del
    rango; si Whisper la transcribe distinto, estima por posición del token
    dentro del texto del guion. El resultado alimenta los ``[data-claim]``.
    """
    _ensure_root_on_path()
    from mcp_videos.scenes.manifest import normalize_token, tokenize_words

    scene_words = [
        word
        for word in words
        if start_ms <= int(word["start_ms"]) < end_ms
    ]
    tokens = [normalize_token(str(word["word"])) for word in scene_words]
    script_tokens = tokenize_words(manifest.say_text)
    anchors: dict[str, int] = {}
    word_cursor = 0
    script_cursor = 0
    duration_ms = max(1, end_ms - start_ms)
    for step in manifest.steps:
        needle_tokens = tokenize_words(step.anchor_word)
        if not needle_tokens:
            continue
        needle = needle_tokens[0]
        local_ms: int | None = None
        for offset in range(word_cursor, len(tokens)):
            if tokens[offset] == needle:
                local_ms = int(scene_words[offset]["start_ms"]) - start_ms
                word_cursor = offset + 1
                break
        if local_ms is None:
            for offset in range(script_cursor, len(script_tokens)):
                if script_tokens[offset] == needle:
                    fraction = (offset + 0.5) / max(1, len(script_tokens))
                    local_ms = int(fraction * duration_ms)
                    script_cursor = offset + 1
                    break
        if local_ms is None:
            raise MCPPipelineError(
                f"ancla {step.anchor_word!r} no localizada ni en Whisper ni en el guion"
            )
        for key in step.show:
            anchors[key] = max(0, local_ms)
    return anchors


HTML_TEMPLATE = """<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=1080, height=1920">
<title>%%PAGE_TITLE%%</title>
<style>
  :root {
    --bg: #05070d;
    --ink: #f7fbff;
    --muted: #8ea0b8;
    --accent: %%ACCENT%%;
    --accent-glow: %%ACCENT_GLOW%%;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: var(--bg);
    color: var(--ink);
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
  }
  body::before {
    content: "";
    position: fixed;
    inset: 0;
    background-image:
      linear-gradient(rgba(148,163,184,.055) 1px, transparent 1px),
      linear-gradient(90deg, rgba(148,163,184,.055) 1px, transparent 1px);
    background-size: 60px 60px;
    mask-image: radial-gradient(circle at 50% 35%, black, transparent 78%);
    pointer-events: none;
  }
  body::after {
    content: "";
    position: fixed;
    inset: -20%;
    background: radial-gradient(circle at 50% 18%, var(--accent-glow), transparent 55%);
    pointer-events: none;
  }
  .shell {
    position: relative;
    z-index: 1;
    width: 100%;
    height: 100%;
    padding: 62px 62px 54px;
    display: flex;
    flex-direction: column;
    gap: 22px;
  }
  .topline {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 21px;
    letter-spacing: .16em;
    text-transform: uppercase;
    color: var(--muted);
    font-weight: 800;
  }
  .brand { display: flex; align-items: center; gap: 12px; color: var(--ink); }
  .brand::before {
    content: "";
    width: 12px;
    height: 12px;
    border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 26px var(--accent);
  }
  .signal { color: var(--accent); }
  .eyebrow {
    color: var(--accent);
    font-size: 21px;
    font-weight: 900;
    letter-spacing: .19em;
    text-transform: uppercase;
    margin-bottom: 10px;
  }
  h1 {
    margin: 0;
    font-size: 76px;
    line-height: .98;
    letter-spacing: -.045em;
    font-weight: 900;
    max-width: 950px;
    text-wrap: balance;
  }
  h1 .accent { color: var(--accent); }
  .subtitle {
    margin: 16px 0 0;
    font-size: 29px;
    line-height: 1.28;
    color: #c7d3e3;
    max-width: 920px;
  }
  .stage-wrap { flex: 1; min-height: 0; display: flex; }
  .stage {
    position: relative;
    flex: 1;
    min-height: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    border: 1px solid rgba(148,163,184,.2);
    border-radius: 34px;
    background: linear-gradient(180deg, rgba(15,23,42,.8), rgba(5,7,13,.92));
    box-shadow: inset 0 1px 0 rgba(255,255,255,.06), 0 28px 70px rgba(0,0,0,.42);
  }
  .stage svg { width: 100%; height: 100%; display: block; }
  .corner { position: absolute; width: 26px; height: 26px; opacity: .55; }
  .corner.tl { top: 18px; left: 18px; border-top: 2px solid var(--accent); border-left: 2px solid var(--accent); }
  .corner.tr { top: 18px; right: 18px; border-top: 2px solid var(--accent); border-right: 2px solid var(--accent); }
  .corner.bl { bottom: 18px; left: 18px; border-bottom: 2px solid var(--accent); border-left: 2px solid var(--accent); }
  .corner.br { bottom: 18px; right: 18px; border-bottom: 2px solid var(--accent); border-right: 2px solid var(--accent); }
  .svg-label { font-size: 24px; font-weight: 850; letter-spacing: .14em; fill: var(--muted); }
  .svg-pct { font-size: 46px; font-weight: 900; letter-spacing: -.02em; }
  .svg-big { font-size: 52px; font-weight: 900; letter-spacing: -.02em; }
  .svg-mid { font-size: 36px; font-weight: 850; letter-spacing: .04em; }
</style>
</head>
<body>
<div class="shell">
  <div class="topline">
    <div class="brand">MCP VIDEOS / SIMPSON</div>
    <div class="signal">ESCENA %%SCENE_NUMBER%%</div>
  </div>
  <div>
    <div class="eyebrow">%%EYEBROW%%</div>
    <h1>%%TITLE%%</h1>
    <p class="subtitle">%%SUBTITLE%%</p>
  </div>
  <div class="stage-wrap">
    <div class="stage">
      <span class="corner tl"></span>
      <span class="corner tr"></span>
      <span class="corner bl"></span>
      <span class="corner br"></span>
      %%SCENE_BODY%%
    </div>
  </div>
</div>
<script>
%%SCENE_SCRIPT%%
(function () {
  "use strict";
  const DURATION_MS = %%DURATION_MS%%;
  const CLAIMS = %%CLAIMS_JSON%%;
  const ANCHORS = %%ANCHORS_JSON%%;
  const claimEls = {};
  document.querySelectorAll("[data-claim]").forEach(function (el) {
    claimEls[el.getAttribute("data-claim")] = el;
  });
  const barEls = Array.prototype.slice.call(
    document.querySelectorAll("[data-bar-key]")
  );
  function clamp01(value) {
    return Math.max(0, Math.min(1, value));
  }
  function easeOutCubic(value) {
    return 1 - Math.pow(1 - value, 3);
  }
  window.__setFrameTime = function (timeMs) {
    const duration = Math.max(1, DURATION_MS);
    const t = Math.max(0, Math.min(duration, Number(timeMs) || 0));
    const progress = clamp01(t / duration);
    window.__currentTimeMs = t;
    Object.keys(CLAIMS).forEach(function (key) {
      const el = claimEls[key];
      if (!el) return;
      const shown = t >= (ANCHORS[key] || 0);
      el.textContent = shown ? CLAIMS[key] : "";
      el.setAttribute("opacity", shown ? "1" : "0");
    });
    barEls.forEach(function (el) {
      const key = el.getAttribute("data-bar-key");
      const anchor = ANCHORS[key] || 0;
      const target = Number(el.getAttribute("data-target-width") || 0);
      const local = easeOutCubic(clamp01((t - anchor) / 650));
      el.setAttribute("width", String((target * local).toFixed(2)));
    });
    const fill = document.getElementById("scene-progress-fill");
    if (fill) fill.setAttribute("width", String((600 * progress).toFixed(2)));
    const dot = document.getElementById("scene-progress-dot");
    if (dot) dot.setAttribute("cx", String((150 + 600 * progress).toFixed(2)));
    renderScene(t, progress, easeOutCubic(progress), duration);
  };
  window.__setFrameTime(0);
})();
</script>
</body>
</html>
"""


def _scene_script() -> str:
    """Devuelve el script de escena: solo mueve el pulso superior continuo."""
    return """
function renderScene(t, p, e, duration) {
  const shine = document.getElementById("scene-shine");
  if (shine) {
    shine.setAttribute(
      "transform",
      "translate(" + (p * 1450 - 300).toFixed(2) + " 0) skewX(-12)"
    );
  }
}
"""


def _progress_svg() -> str:
    """Dibuja la línea de progreso continua ligada a la voz de la escena."""
    return """
  <rect id="scene-shine" x="0" y="0" width="260" height="1080" fill="rgba(255,255,255,.07)"/>
  <rect x="150" y="86" width="600" height="10" rx="5" fill="rgba(148,163,184,.18)"/>
  <rect id="scene-progress-fill" x="150" y="86" width="0" height="10" rx="5" fill="#f5c842"/>
  <circle id="scene-progress-dot" cx="150" cy="91" r="11" fill="#f5c842"/>
"""


def _bar_row(
    *,
    claim_key: str,
    label: str,
    bar_y: int,
    color: str,
    target_width: int,
    show_value: bool = True,
) -> str:
    """Construye la fila etiqueta/barra/valor anclada de una escena."""
    value_text = ""
    if show_value:
        value_text = (
            f'  <text data-claim="{claim_key}" x="880" y="{bar_y + 54}" '
            f'text-anchor="end" class="svg-pct" fill="{color}"></text>\n'
        )
    return (
        f'  <text x="150" y="{bar_y - 18}" class="svg-label" fill="{color}">{html.escape(label)}</text>\n'
        f'  <rect x="150" y="{bar_y}" width="600" height="84" rx="42" '
        f'fill="rgba(148,163,184,.10)" stroke="rgba(148,163,184,.25)" stroke-width="2"/>\n'
        f'  <rect data-bar-key="{claim_key}" data-target-width="{target_width}" '
        f'x="150" y="{bar_y}" width="0" height="84" rx="42" fill="{color}"/>\n'
        f"{value_text}"
    )


def _pct_width(claim_value: str) -> int:
    """Convierte un porcentaje declarado en ancho de barra proporcional."""
    return int(round(TRACK_WIDTH_PX * int(claim_value.rstrip("%")) / 100))


_BARS_CONFIG: dict[int, dict[str, Any]] = {
    1: {
        "heading": "CASOS FÁCILES",
        "rows": (
            ("a_easy", "MEDICINA A", 250, COLOR_A, 540),
            ("b_easy", "MEDICINA B", 470, COLOR_B, 480),
        ),
        "extras": "veredicto",
    },
    2: {
        "heading": "CASOS DIFÍCILES",
        "rows": (
            ("a_hard", "MEDICINA A", 250, COLOR_A, 300),
            ("b_hard", "MEDICINA B", 470, COLOR_B, 240),
        ),
        "extras": "veredicto",
    },
    4: {
        "heading": "EL TOTAL MEZCLADO",
        "rows": (
            ("b_total", "MEDICINA B", 250, COLOR_B, 432),
            ("a_total", "MEDICINA A", 470, COLOR_A, 348),
        ),
        "extras": "cierre",
    },
}


def _bars_body(scene_index: int) -> str:
    """Construye el SVG de barras de una escena (fáciles, difíciles o total)."""
    config = _BARS_CONFIG[scene_index]
    if config["extras"] == "cierre":
        extras = (
            '  <text data-claim="llamada" x="450" y="700" text-anchor="middle" '
            'class="svg-mid" fill="#f5c842"></text>\n'
            '  <text data-claim="cierre" x="450" y="830" text-anchor="middle" '
            'class="svg-mid" fill="#fb7185"></text>\n'
        )
    else:
        extras = (
            '  <line x1="110" y1="640" x2="790" y2="640" '
            'stroke="rgba(148,163,184,.25)" stroke-width="2"/>\n'
            '  <text data-claim="veredicto" x="450" y="760" text-anchor="middle" '
            f'class="svg-big" fill="{COLOR_A}"></text>\n'
        )
    body_rows = "".join(
        _bar_row(
            claim_key=key,
            label=label,
            bar_y=bar_y,
            color=color,
            target_width=width,
        )
        for key, label, bar_y, color, width in config["rows"]
    )
    return (
        '<svg viewBox="0 0 900 1080" preserveAspectRatio="xMidYMin meet" role="img" aria-label="Barras de curación por medicina">\n'
        f"{_progress_svg()}"
        f'  <text x="450" y="190" text-anchor="middle" class="svg-label">{config["heading"]}</text>\n'
        f"{body_rows}"
        f"{extras}"
        "</svg>\n"
    )


def _scene_0_body() -> str:
    """Construye el SVG del hook: A gana en cada grupo pero pierde el total."""
    return (
        '<svg viewBox="0 0 900 1080" preserveAspectRatio="xMidYMin meet" role="img" aria-label="Ganar en cada grupo y aun así perder en el total">\n'
        f"{_progress_svg()}"
        '  <text x="450" y="185" text-anchor="middle" class="svg-label">IMAGINA DOS MEDICINAS</text>\n'
        '  <rect x="100" y="270" width="700" height="130" rx="28" fill="#34d399" fill-opacity=".16"/>\n'
        '  <rect x="100" y="420" width="700" height="130" rx="28" fill="#34d399" fill-opacity=".13"/>\n'
        '  <rect x="100" y="615" width="700" height="120" rx="28" fill="#fb7185" fill-opacity=".16"/>\n'
        '  <rect x="100" y="780" width="700" height="130" rx="28" fill="#f5c842" fill-opacity=".14"/>\n'
        '  <text data-claim="faciles" x="450" y="360" text-anchor="middle" '
        f'class="svg-big" fill="{COLOR_A}"></text>\n'
        '  <text data-claim="dificiles" x="450" y="500" text-anchor="middle" '
        f'class="svg-big" fill="{COLOR_A}"></text>\n'
        '  <line x1="110" y1="570" x2="790" y2="570" stroke="rgba(148,163,184,.25)" stroke-width="2"/>\n'
        '  <text data-claim="giro" x="450" y="700" text-anchor="middle" '
        'class="svg-mid" fill="#fb7185"></text>\n'
        '  <text data-claim="pregunta" x="450" y="860" text-anchor="middle" '
        'class="svg-big" fill="#f5c842"></text>\n'
        "</svg>\n"
    )


def _composition_block(
    *,
    claim_key: str,
    x: int,
    y: int,
    width: int,
    color: str,
    caption: str,
) -> str:
    """Un bloque proporcional (80/20) con su cifra anclada a la palabra clave."""
    center_x = x + width // 2
    return (
        f'  <rect x="{x}" y="{y}" width="{width}" height="92" rx="20" '
        'fill="rgba(148,163,184,.08)" stroke="rgba(148,163,184,.25)" stroke-width="2"/>\n'
        f'  <rect data-bar-key="{claim_key}" data-target-width="{width}" '
        f'x="{x}" y="{y}" width="0" height="92" rx="20" fill="{color}"/>\n'
        f'  <text data-claim="{claim_key}" x="{center_x}" y="{y + 58}" '
        'text-anchor="middle" class="svg-pct" fill="#ffffff"></text>\n'
        f'  <text x="{center_x}" y="{y + 122}" text-anchor="middle" '
        f'class="svg-label">{caption}</text>\n'
    )


def _scene_3_body() -> str:
    """SVG del porqué visual: bloques 80+20 invertidos entre A y B."""
    color_grave = "#fb7185"
    color_leve = COLOR_A
    return (
        '<svg viewBox="0 0 900 1080" preserveAspectRatio="xMidYMin meet" role="img" aria-label="A recibió ochenta casos difíciles y veinte fáciles; B al revés">\n'
        f"{_progress_svg()}"
        '  <text data-claim="titulo" x="450" y="175" text-anchor="middle" '
        'class="svg-big" fill="#f5c842"></text>\n'
        f'  <text x="150" y="235" class="svg-label" fill="{COLOR_A}">MEDICINA A</text>\n'
        + _composition_block(
            claim_key="a_graves", x=150, y=255, width=480, color=color_grave,
            caption="CASOS DIFÍCILES",
        )
        + _composition_block(
            claim_key="a_leves", x=630, y=255, width=120, color=color_leve,
            caption="FÁCILES",
        )
        + '  <text data-claim="b_titulo" x="450" y="480" text-anchor="middle" '
        f'class="svg-mid" fill="{COLOR_B}"></text>\n'
        f'  <text x="150" y="545" class="svg-label" fill="{COLOR_B}">MEDICINA B</text>\n'
        + _composition_block(
            claim_key="b_leves", x=150, y=565, width=480, color=color_leve,
            caption="CASOS FÁCILES",
        )
        + _composition_block(
            claim_key="b_graves", x=630, y=565, width=120, color=color_grave,
            caption="DIFÍCILES",
        )
        + '  <text x="450" y="800" text-anchor="middle" class="svg-mid" fill="#c7d3e3">'
        "A recibió casi todo el trabajo difícil</text>\n"
        '  <text x="450" y="865" text-anchor="middle" class="svg-mid" fill="#c7d3e3">'
        "B recibió casi todo el trabajo fácil</text>\n"
        "</svg>\n"
    )


SCENE_BODIES = (
    _scene_0_body,
    lambda: _bars_body(1),
    lambda: _bars_body(2),
    _scene_3_body,
    lambda: _bars_body(4),
)

SCENE_META = (
    {
        "title": 'Dos medicinas:<br><span class="accent">¿y pierde la mejor?</span>',
        "eyebrow": "La pregunta",
        "subtitle": "Gana en cada grupo… ¿y pierde en el total?",
        "accent": "#f5c842",
        "accent_glow": "rgba(245,200,66,.18)",
        "prompt": "Medicina A mejor en fáciles y en difíciles, pero perdiendo el total.",
    },
    {
        "title": 'En casos fáciles,<br><span class="accent">A va por delante.</span>',
        "eyebrow": "Casos fáciles",
        "subtitle": "Nueve de cada diez pacientes con A; ocho con B.",
        "accent": COLOR_A,
        "accent_glow": "rgba(52,211,153,.18)",
        "prompt": "Barras en casos fáciles: A nueve de diez, B ocho de diez.",
    },
    {
        "title": 'En casos difíciles,<br><span class="accent">también A.</span>',
        "eyebrow": "Casos difíciles",
        "subtitle": "Cinco de cada diez con A; cuatro con B. ¿Por qué pierde al juntar?",
        "accent": "#f5c842",
        "accent_glow": "rgba(245,200,66,.18)",
        "prompt": "Barras en casos difíciles: A cinco de diez, B cuatro de diez.",
    },
    {
        "title": 'El truco:<br><span class="accent">grupos desiguales.</span>',
        "eyebrow": "El porqué visual",
        "subtitle": "A recibió casi todo el trabajo difícil; B, casi todo el fácil.",
        "accent": "#fb7185",
        "accent_glow": "rgba(251,113,133,.2)",
        "prompt": "Bloques proporcionales: A 80 difíciles y 20 fáciles; B al revés.",
    },
    {
        "title": 'Al mezclar todo,<br><span class="accent">B parece ganar.</span>',
        "eyebrow": "El total",
        "subtitle": "Compara siempre grupos iguales.",
        "accent": "#fb7185",
        "accent_glow": "rgba(251,113,133,.2)",
        "prompt": "Total mezclado: B setenta y dos por ciento, A cincuenta y ocho.",
    },
)


def build_scene_html(
    *,
    scene_index: int,
    meta: Mapping[str, Any],
    duration_ms: int,
    manifest: Any,
    anchors: Mapping[str, int],
) -> str:
    """Renderiza el HTML autocontenido de la escena con sus anclas reales."""
    claims = manifest.declared_values()
    claims_json = (
        json.dumps(dict(claims), ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    anchors_json = json.dumps(dict(anchors), ensure_ascii=False)
    scene_labels = ("PRIMERA", "SEGUNDA", "TERCERA", "CUARTA", "QUINTA")
    replacements = {
        "%%PAGE_TITLE%%": html.escape(PROJECT_TITLE),
        "%%ACCENT%%": str(meta["accent"]),
        "%%ACCENT_GLOW%%": str(meta["accent_glow"]),
        "%%SCENE_NUMBER%%": scene_labels[scene_index],
        "%%EYEBROW%%": html.escape(str(meta["eyebrow"])),
        "%%TITLE%%": str(meta["title"]),
        "%%SUBTITLE%%": html.escape(str(meta["subtitle"])),
        "%%SCENE_BODY%%": SCENE_BODIES[scene_index](),
        "%%SCENE_SCRIPT%%": _scene_script(),
        "%%DURATION_MS%%": str(duration_ms),
        "%%CLAIMS_JSON%%": claims_json,
        "%%ANCHORS_JSON%%": anchors_json,
    }
    document = HTML_TEMPLATE
    for token, value in replacements.items():
        document = document.replace(token, value)
    return document


def _ffprobe_json(path: Path) -> dict[str, Any]:
    """Ejecuta ffprobe sobre el MP4 y devuelve su JSON."""
    completed = subprocess.run(
        [
            FFPROBE,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    if completed.returncode != 0:
        raise MCPPipelineError(f"ffprobe falló: {completed.stderr.strip()}")
    return json.loads(completed.stdout)


def _verify_video(path: Path) -> dict[str, Any]:
    """Verifica códecs, resolución, FPS y duración mínima del MP4 final."""
    if not path.is_file():
        raise MCPPipelineError(f"no se generó el MP4: {path}")
    if path.stat().st_size < 500_000:
        raise MCPPipelineError(f"el MP4 es demasiado pequeño ({path.stat().st_size} bytes)")
    probe = _ffprobe_json(path)
    streams = probe.get("streams") or []
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    audio = next((stream for stream in streams if stream.get("codec_type") == "audio"), None)
    if video is None or audio is None:
        raise MCPPipelineError("el MP4 debe contener video y audio")
    if video.get("codec_name") != "h264":
        raise MCPPipelineError(f"códec de video inesperado: {video.get('codec_name')}")
    if audio.get("codec_name") != "aac":
        raise MCPPipelineError(f"códec de audio inesperado: {audio.get('codec_name')}")
    if (video.get("width"), video.get("height")) != (1080, 1920):
        raise MCPPipelineError(f"resolución inesperada: {video.get('width')}x{video.get('height')}")
    fps_text = str(video.get("avg_frame_rate") or video.get("r_frame_rate") or "0/1")
    numerator, _, denominator = fps_text.partition("/")
    fps = float(numerator) / float(denominator or "1")
    if abs(fps - 30.0) > 0.01:
        raise MCPPipelineError(f"FPS inesperado: {fps_text}")
    duration = float((probe.get("format") or {}).get("duration") or 0.0)
    if duration <= 12.0:
        raise MCPPipelineError(f"duración insuficiente: {duration:.2f}s")
    video_duration_s = float(video.get("duration") or duration)
    audio_duration_s = float(audio.get("duration") or duration)
    av_drift_s = video_duration_s - audio_duration_s
    return {
        "duration_s": round(duration, 3),
        "video_duration_s": round(video_duration_s, 3),
        "audio_duration_s": round(audio_duration_s, 3),
        "av_drift_s": round(av_drift_s, 3),
        "av_drift_ms": round(av_drift_s * 1000.0, 1),
        "fps": fps,
        "width": video.get("width"),
        "height": video.get("height"),
        "video_codec": video.get("codec_name"),
        "audio_codec": audio.get("codec_name"),
        "size_bytes": path.stat().st_size,
    }


def _mean_luma(path: Path) -> float:
    """Mide el brillo medio de una imagen con ffmpeg a gris de un píxel."""
    completed = subprocess.run(
        [
            FFMPEG,
            "-v",
            "error",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-vf",
            "scale=1:1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0 or not completed.stdout:
        raise MCPPipelineError(f"no se pudo medir el brillo de {path.name}")
    return float(completed.stdout[0])


def _extract_captures(video: Path, boundaries: Sequence[tuple[int, int]]) -> list[Path]:
    """Extrae la captura final de cada escena y rechaza frames en negro."""
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    captures: list[Path] = []
    for index, (start_ms, end_ms) in enumerate(boundaries):
        capture_ms = max(start_ms + 300, end_ms - 250)
        midpoint_s = capture_ms / 1000
        target = CAPTURE_DIR / f"scene-{index:02d}.png"
        completed = subprocess.run(
            [
                FFMPEG,
                "-y",
                "-v",
                "error",
                "-i",
                str(video),
                "-ss",
                f"{midpoint_s:.3f}",
                "-frames:v",
                "1",
                str(target),
            ],
            capture_output=True,
            check=False,
        )
        if completed.returncode != 0:
            raise MCPPipelineError(
                f"ffmpeg no pudo extraer la captura {index}: "
                f"{completed.stderr.decode(errors='replace')}"
            )
        luma = _mean_luma(target)
        if luma < 10.0:
            raise MCPPipelineError(f"la captura {target.name} parece negra (luma={luma:.1f})")
        captures.append(target)
    return captures


def _detect_filter_segments(path: Path, filter_expr: str, label: str) -> dict[str, Any]:
    """Ejecuta un filtro detector de ffmpeg y resume duraciones en segundos."""
    completed = subprocess.run(
        [FFMPEG, "-v", "info", "-i", str(path), "-vf", filter_expr, "-f", "null", "-"],
        capture_output=True,
        check=False,
        text=True,
    )
    durations = [
        float(value)
        for value in re.findall(rf"{label}_duration:\s*([0-9.]+)", completed.stderr or "")
    ]
    return {
        "count": len(durations),
        "max_duration_s": round(max(durations), 3) if durations else 0.0,
        "durations_s": [round(value, 3) for value in durations],
    }


def _run_render_qa(
    video: Path,
    boundaries: Sequence[tuple[int, int]],
    manifests: Sequence[Any],
    expected_frames: int | None,
) -> dict[str, Any]:
    """Corre probe+pacing de ``render/qa.py`` y los detectores ffmpeg."""
    _ensure_root_on_path()
    from mcp_videos.render.qa import qa_rendered_video

    scenes = [
        {"scene_index": index, "start_ms": start, "end_ms": end}
        for index, (start, end) in enumerate(boundaries)
    ]
    report = qa_rendered_video(
        video,
        scenes=scenes,
        manifests=list(manifests),
        expected_frames=expected_frames,
        ffprobe_binary=FFPROBE,
    )
    freeze = _detect_filter_segments(video, "freezedetect=n=-60dB:d=1", "freeze")
    silence = _detect_filter_segments(video, "silencedetect=noise=-50dB:d=0.5", "silence")
    if not report.valid:
        raise MCPPipelineError(f"QA probe/pacing falló: {report.errors}")
    if freeze["max_duration_s"] >= 2.5:
        raise MCPPipelineError(f"freezedetect marcó {freeze['max_duration_s']} s: {freeze}")
    if silence["max_duration_s"] > 2.0:
        raise MCPPipelineError(f"silencedetect marcó {silence['max_duration_s']} s: {silence}")
    return {
        "probe": report.summary,
        "pacing": report.pacing.as_dict() if report.pacing is not None else None,
        "freezedetect": freeze,
        "silencedetect": silence,
    }


def _copy_deliverable(source: Path) -> None:
    """Copia el MP4 del workspace a la ruta de entregables del proyecto."""
    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    if source.resolve() == FINAL_MP4.resolve():
        return
    shutil.copy2(source, FINAL_MP4)


def _ensure_voice_catalog_seeded(client: MCPClient) -> None:
    """Siembra (idempotente) el catálogo de voces de sistema si hace falta.

    No elige voces: solo garantiza que el catálogo del sistema exista para
    que ``configure_video_brief`` resuelva el casting por género/acento. Si
    el orquestador en proceso no expone el registro, se continúa con el
    catálogo ya presente en la base.
    """
    try:
        orchestrator = client.server.get_orchestrator()
        seeded = orchestrator.voice_registry.seed_defaults()
    except Exception as exc:  # noqa: BLE001 - degradar a catálogo existente
        print(f"Aviso: no se pudo sembrar el catálogo de voces ({exc}); se usa el actual")
        return
    print(f"Catálogo de voces del sistema: {len(seeded)} voces (seed idempotente)")


def main() -> int:
    """Ejecuta el pipeline completo y reporta métricas verificables."""
    assert_exact_math()
    print(
        "Matemática exacta: fáciles A 18/20 B 64/80 · difíciles A 40/80 B 8/20 "
        "· total A 58/100 B 72/100"
    )
    client = MCPClient()

    # 1) Catálogo de figuras vía MCP: verificar las requeridas.
    catalog = client.call("list_figure_catalog", {})
    if not isinstance(catalog, list):
        raise MCPPipelineError(f"list_figure_catalog no devolvió una lista: {catalog!r}")
    catalog_ids = [
        str(entry.get("figure_id") or entry.get("id"))
        for entry in catalog
        if isinstance(entry, Mapping)
    ]
    print(f"Figuras disponibles en catálogo: {catalog_ids}")
    missing_figures = [fid for fid in REQUIRED_FIGURE_IDS if fid not in catalog_ids]
    if missing_figures:
        raise MCPPipelineError(
            f"faltan figuras requeridas en el catálogo: {missing_figures} "
            f"(disponibles: {catalog_ids})"
        )
    print(f"Figuras seleccionadas para el brief: {list(REQUIRED_FIGURE_IDS)} (verificadas)")

    # El casting lo resuelve configure_video_brief; solo se siembra el
    # catálogo del sistema si la base no lo trae todavía.
    _ensure_voice_catalog_seeded(client)
    existing_voices = client.call("list_voices", {"language": "es"})
    print(f"Voces en catálogo (es): {len(existing_voices)}")

    # 2) Proyecto primero (configure_video_brief exige proyecto existente).
    project = client.call(
        "create_project",
        {
            "project_id": PROJECT_ID,
            "title": PROJECT_TITLE,
            "topic": PROJECT_TOPIC,
            "width": 1080,
            "height": 1920,
            "fps": RENDER_FPS,
        },
    )
    print(f"Proyecto listo: {project.get('project_id')} -> {project.get('workspace_dir')}")

    brief_payload = client.call(
        "configure_video_brief",
        {
            "project_id": PROJECT_ID,
            "voice_mode": "dialogue",
            "speaker_count": 2,
            "voice_cast": [
                {"role": "host", "gender": "female", "accent": "es-MX"},
                {"role": "experto", "gender": "male", "accent": "es-CO"},
            ],
            "script_tone": "divulgativo_dinamico",
            "visual_style": "graficos_estadisticos",
            "figure_ids": list(REQUIRED_FIGURE_IDS),
            "palette": "cientifico_3b1b",
            "aspect_ratio": "9:16",
            "target_duration_s": 30,
            "burn_subtitles": True,
        },
    )
    brief = brief_payload.get("brief") or {}
    resolved_cast = list(brief_payload.get("resolved_cast") or [])
    selected_figures = list(brief_payload.get("selected_figures") or [])
    selected_figure_ids = [
        str(entry.get("figure_id") or entry.get("id"))
        for entry in selected_figures
        if isinstance(entry, Mapping)
    ]
    print(f"Brief configurado: figure_ids={brief.get('figure_ids')}")
    print(f"Figuras resueltas (selected_figures): {selected_figure_ids}")
    print(f"selected_figures (detalle): {json.dumps(selected_figures, ensure_ascii=False)}")
    if len(resolved_cast) < 2:
        raise MCPPipelineError(f"resolved_cast incompleto (<2): {resolved_cast!r}")
    voice_host = str(resolved_cast[0].get("voice_id") or "")
    voice_expert = str(resolved_cast[1].get("voice_id") or "")
    for label, member in (("host", resolved_cast[0]), ("experto", resolved_cast[1])):
        print(
            f"Voz resuelta {label}: voice_id={member.get('voice_id')}, "
            f"gender={member.get('gender')}, accent={member.get('accent')}, "
            f"engine={member.get('engine')}, name={member.get('name')}"
        )
    if not voice_host or not voice_expert:
        raise MCPPipelineError(f"voces resueltas vacías: host={voice_host!r} experto={voice_expert!r}")
    if voice_host == voice_expert:
        raise MCPPipelineError(f"las voces resueltas deben ser distintas: {voice_host!r}")
    if resolved_cast[0].get("gender") != "female":
        raise MCPPipelineError(
            f"la voz host debe ser female, llegó {resolved_cast[0].get('gender')!r}"
        )
    if resolved_cast[1].get("gender") != "male":
        raise MCPPipelineError(
            f"la voz experto debe ser male, llegó {resolved_cast[1].get('gender')!r}"
        )
    print(f"Voces distintas verificadas: host={voice_host} experto={voice_expert}")

    persisted_brief = client.call("get_project_brief", {"project_id": PROJECT_ID})
    if not isinstance(persisted_brief, Mapping) or not persisted_brief:
        raise MCPPipelineError(f"get_project_brief no devolvió el brief persistido: {persisted_brief!r}")
    persisted_voice_ids = [
        str(spec.get("voice_id") or "")
        for spec in (persisted_brief.get("voice_cast") or [])
        if isinstance(spec, Mapping)
    ]
    if dict(persisted_brief) == dict(brief):
        print("get_project_brief: coincide exacto con brief de configure_video_brief")
    elif list(persisted_brief.get("figure_ids") or []) == list(brief.get("figure_ids") or []) and (
        not persisted_voice_ids or persisted_voice_ids == [voice_host, voice_expert]
    ):
        print(
            "get_project_brief: coincide figure_ids/voice_cast persistidos "
            f"con el brief (figure_ids={persisted_brief.get('figure_ids')}, "
            f"voice_ids={persisted_voice_ids})"
        )
    else:
        raise MCPPipelineError(
            "get_project_brief no coincide con el brief: "
            f"persistido figure_ids={persisted_brief.get('figure_ids')} "
            f"voice_ids={persisted_voice_ids} vs brief figure_ids={brief.get('figure_ids')}"
        )
    print(f"Brief persistido: {json.dumps(dict(persisted_brief), ensure_ascii=False)}")

    # 2b) Puerta SF9.2: preparar y auditar el guion de 5 beats, revisarlo y
    # aprobarlo ANTES de sintetizar audio. Exige claridad aprobada,
    # score >= 90 y cero jerga sin explicar.
    script_beats = build_script_beats()
    review = client.call(
        "prepare_and_review_script",
        {
            "project_id": PROJECT_ID,
            "beats": script_beats,
            "script_source": "topic",
        },
    )
    clarity = dict(review.get("clarity_report") or {})
    print(f"Guion preparado: {len(script_beats)} beats (topic)")
    print(
        "Claridad: "
        f"passed={clarity.get('passed')}, score={clarity.get('score')}/100, "
        f"jerga_sin_explicar={clarity.get('unexplained_jargon')}, "
        f"why={clarity.get('has_why_beat')}, "
        f"total={clarity.get('estimated_total_s')}s, "
        f"max_cifras_por_beat={clarity.get('max_numbers_in_beat')}"
    )
    print(f"Issues de claridad: {clarity.get('issues')}")
    print(f"Warnings de claridad: {clarity.get('warnings')}")
    if review.get("approved") not in (False, None):
        raise MCPPipelineError(f"prepare no debe aprobar el guion: {review.get('approved')!r}")
    if len((review.get("script_plan") or {}).get("beats") or []) != 5:
        raise MCPPipelineError("prepare_and_review_script no devolvió los 5 beats")
    if clarity.get("passed") is not True:
        raise MCPPipelineError(f"la claridad del guion no pasó: {clarity}")
    if int(clarity.get("score") or 0) < 90:
        raise MCPPipelineError(f"score de claridad < 90: {clarity.get('score')}")
    if clarity.get("unexplained_jargon"):
        raise MCPPipelineError(f"quedan jergas sin explicar: {clarity.get('unexplained_jargon')}")
    if clarity.get("issues"):
        raise MCPPipelineError(f"quedan issues de claridad: {clarity.get('issues')}")
    print(str(review.get("review_markdown") or "").splitlines()[0])
    approval = client.call("approve_script", {"project_id": PROJECT_ID})
    if approval.get("approved") is not True:
        raise MCPPipelineError(f"approve_script no aprobó el guion: {approval}")
    persisted_script = client.call("get_project_script", {"project_id": PROJECT_ID})
    if not isinstance(persisted_script, Mapping) or persisted_script.get("approved") is not True:
        raise MCPPipelineError(
            f"get_project_script no confirma la aprobación: {persisted_script!r}"
        )
    print("Guion aprobado (approve_script): script_approved=1 confirmado vía get_project_script")

    # 3) Síntesis con las voces dinámicas de resolved_cast.
    dialogue_lines = build_dialogue_lines(voice_host, voice_expert)
    print(f"Líneas a sintetizar (voces dinámicas): {[l['voice_id'] for l in dialogue_lines]}")
    synthesis = client.call(
        "synthesize_dialogue",
        {"project_id": PROJECT_ID, "lines": dialogue_lines},
    )
    total_duration_ms = int(synthesis["total_duration_ms"])
    lines = list(synthesis["lines"])
    words = list(synthesis["words"])
    print(
        f"Audio listo: {total_duration_ms} ms, "
        f"{synthesis.get('lines_count')} líneas, {synthesis.get('words_count')} palabras"
    )
    for index, line in enumerate(lines):
        turn_ms = int(line["end_ms"]) - int(line["start_ms"])
        print(f"Turno {index}: {turn_ms} ms ({line.get('speaker_label')})")

    payload_whisper = _whisper_stats_from_payload(words)
    print(
        f"Whisper en payload de síntesis: total={payload_whisper['total']}, "
        f"whisper={payload_whisper['whisper']}, {payload_whisper['pct']:.2f} % "
        "source=='whisper'"
    )
    sqlite_whisper = _whisper_stats_from_sqlite()
    if sqlite_whisper is None:
        print(
            "Whisper: sin SQLite disponible; el % válido es el del payload "
            f"({payload_whisper['pct']:.2f} %)."
        )

    boundaries = _scene_boundaries(lines, total_duration_ms)
    manifests = build_scene_manifests()
    pacing_report = validate_simpson_contract(boundaries, manifests)
    print("SceneManifest + pacing (<= 9000 ms): válidos")
    for index, (start_ms, end_ms) in enumerate(boundaries):
        print(f"Pacing escena {index}: {end_ms - start_ms} ms ({start_ms}-{end_ms} ms) válido")
    try:
        print(f"Pacing global: {pacing_report.as_dict()}")
    except Exception:  # noqa: BLE001 - el reporte ya validó; solo es evidencia
        print(f"Pacing global: valid={pacing_report.valid}")

    for scene_index, ((start_ms, end_ms), meta) in enumerate(
        zip(boundaries, SCENE_META, strict=True)
    ):
        manifest = manifests[scene_index]
        manifest_anchors = _anchor_local_ms(manifest, words, start_ms, end_ms)
        document = build_scene_html(
            scene_index=scene_index,
            meta=meta,
            duration_ms=end_ms - start_ms,
            manifest=manifest,
            anchors=manifest_anchors,
        )
        payload = client.call(
            "save_and_validate_scene",
            {
                "project_id": PROJECT_ID,
                "scene_index": scene_index,
                "title": f"Escena {scene_index + 1}",
                "start_ms": start_ms,
                "end_ms": end_ms,
                "html_content": document,
                "prompt": meta["prompt"],
                "manifest": manifest.model_dump(exclude_none=True),
            },
        )
        status = payload.get("validation_status")
        if status != "valid":
            raise MCPPipelineError(
                f"la escena {scene_index} no validó: {payload.get('validation_errors')}"
            )
        timing_details = {
            key: value
            for key, value in payload.items()
            if any(token in str(key).lower() for token in ("timing", "claim", "anchor", "pacing"))
        }
        if timing_details:
            print(f"Escena {scene_index + 1} timing/claims del payload: {timing_details}")
        print(
            f"Escena {scene_index + 1}/5 validada: {start_ms}-{end_ms} ms, "
            f"anclas={manifest_anchors} (claves payload: {sorted(payload)})"
        )

    print("Renderizando 30 FPS (JPEG q92, 2 workers, ASS quemado)...")
    render_started = time.perf_counter()
    render = client.call(
        "render_project_video",
        {
            "project_id": PROJECT_ID,
            "burn_subtitles": True,
            "fps": RENDER_FPS,
            "image_format": RENDER_IMAGE_FORMAT,
            "jpeg_quality": RENDER_JPEG_QUALITY,
            "parallel_workers": RENDER_PARALLEL_WORKERS,
        },
    )
    render_elapsed_s = time.perf_counter() - render_started
    if render.get("status") != "completed":
        raise MCPPipelineError(f"el render no terminó: {render}")
    rendered_frames = int(render.get("rendered_frames") or render.get("total_frames") or 0)
    ms_per_frame = (render_elapsed_s * 1000.0 / rendered_frames) if rendered_frames else math.nan
    print(
        f"Render terminado: {rendered_frames} frames en {render_elapsed_s:.3f} s "
        f"({ms_per_frame:.2f} ms/frame), {render.get('duration_ms')} ms de video"
    )

    source = Path(str(render["output_mp4_path"])).expanduser().resolve()
    _copy_deliverable(source)
    metrics = _verify_video(FINAL_MP4)
    captures = _extract_captures(FINAL_MP4, boundaries)
    qa = _run_render_qa(
        FINAL_MP4,
        boundaries,
        manifests,
        rendered_frames if rendered_frames > 0 else None,
    )

    print(f"MP4 final: {FINAL_MP4}")
    print(
        "ffprobe: "
        f"{metrics['video_codec']}+{metrics['audio_codec']} "
        f"{metrics['width']}x{metrics['height']} @ {metrics['fps']:.0f} FPS, "
        f"{metrics['duration_s']:.2f}s, {metrics['size_bytes']} bytes"
    )

    # 6a) Duración exacta por stream (video vs audio) y deriva A/V explícita.
    print(
        f"Duración exacta MP4: video={metrics['video_duration_s']:.3f} s, "
        f"audio={metrics['audio_duration_s']:.3f} s, "
        f"deriva A/V={metrics['av_drift_s']:+.3f} s ({metrics['av_drift_ms']:+.1f} ms)"
    )
    probe_summary = qa.get("probe") or {}
    if isinstance(probe_summary, Mapping) and (
        "video_duration_s" in probe_summary or "audio_duration_s" in probe_summary
    ):
        print(f"QA probe duraciones: {probe_summary}")

    # 6b) Transcripción del MP4 final (faster-whisper small/int8, es).
    transcript = _transcribe_final_video(FINAL_MP4)

    print("=== RESUMEN FINAL ===")
    print(
        f"Voces resueltas: host={voice_host} "
        f"({resolved_cast[0].get('gender')}/{resolved_cast[0].get('accent')}/"
        f"{resolved_cast[0].get('engine')}) · experto={voice_expert} "
        f"({resolved_cast[1].get('gender')}/{resolved_cast[1].get('accent')}/"
        f"{resolved_cast[1].get('engine')})"
    )
    if sqlite_whisper is not None:
        print(
            f"Whisper (SQLite {sqlite_whisper['db_path']}): total={sqlite_whisper['total']}, "
            f"whisper={sqlite_whisper['whisper']}, {sqlite_whisper['pct']:.2f} %"
        )
    print(
        f"Whisper (payload): total={payload_whisper['total']}, "
        f"whisper={payload_whisper['whisper']}, {payload_whisper['pct']:.2f} %"
    )
    print(
        f"Render: {rendered_frames} frames en {render_elapsed_s:.3f} s "
        f"({ms_per_frame:.2f} ms/frame)"
    )
    print(f"MP4 final: {FINAL_MP4} ({metrics['size_bytes']} bytes)")
    print(
        f"Duración video={metrics['video_duration_s']:.3f} s vs "
        f"audio={metrics['audio_duration_s']:.3f} s "
        f"(deriva {metrics['av_drift_ms']:+.1f} ms)"
    )
    print(f"Transcripción final: {transcript!r}")
    print(f"Tiempo de render: {render_elapsed_s:.3f} s ({ms_per_frame:.2f} ms/frame)")
    print(f"QA probe: {qa['probe']}")
    print(f"QA pacing: {qa['pacing']}")
    print(f"QA freezedetect: {qa['freezedetect']}")
    print(f"QA silencedetect: {qa['silencedetect']}")
    for capture in captures:
        print(f"Captura: {capture} (luma={_mean_luma(capture):.1f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
