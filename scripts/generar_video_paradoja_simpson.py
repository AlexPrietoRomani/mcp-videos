#!/usr/bin/env python3
# ruff: noqa: E501
"""Genera el Short de la Paradoja de Simpson de principio a fin vía MCP.

El script registra dos voces Edge-TTS, sintetiza cuatro turnos cortos,
construye las escenas Motion Graphics SVG con manifiesto ``SceneManifest``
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
    "Un tratamiento gana en casos leves y en casos graves, pero pierde al "
    "mezclar todo: la gravedad era la variable oculta."
)
RENDER_DIR = ROOT / "projects" / PROJECT_ID / "renders"
FINAL_MP4 = RENDER_DIR / f"{PROJECT_ID}_final.mp4"
CAPTURE_DIR = RENDER_DIR / "captures"
FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"

VOICE_HOST = "host-es"
VOICE_EXPERT = "experto-es"
TURN_PAUSES_MS = (140, 160, 140, 180)
RENDER_IMAGE_FORMAT = "jpeg"
RENDER_JPEG_QUALITY = 92
RENDER_PARALLEL_WORKERS = 2
RENDER_FPS = 30
TRACK_WIDTH_PX = 600

DIALOGUE: tuple[dict[str, Any], ...] = (
    {
        "voice_id": VOICE_HOST,
        "speaker_label": "Host",
        "text_content": (
            "¿Puede un tratamiento ganar en todos los grupos y aun así perder en el "
            "total? Eso es la Paradoja de Simpson."
        ),
        "pause_after_ms": TURN_PAUSES_MS[0],
    },
    {
        "voice_id": VOICE_EXPERT,
        "speaker_label": "Experto",
        "text_content": (
            "Mira los casos leves: el Tratamiento A cura al noventa por ciento y el B "
            "solo al ochenta por ciento. Aquí gana A."
        ),
        "pause_after_ms": TURN_PAUSES_MS[1],
    },
    {
        "voice_id": VOICE_HOST,
        "speaker_label": "Host",
        "text_content": (
            "Y en casos graves pasa lo mismo: A cura al cincuenta por ciento y B "
            "apenas al cuarenta por ciento. Gana A otra vez."
        ),
        "pause_after_ms": TURN_PAUSES_MS[2],
    },
    {
        "voice_id": VOICE_EXPERT,
        "speaker_label": "Experto",
        "text_content": (
            "Pero al mezclar todo, B sube al setenta y dos por ciento y A cae al "
            "cincuenta y ocho. La gravedad era la variable oculta: estratifica siempre."
        ),
        "pause_after_ms": TURN_PAUSES_MS[3],
    },
)

VOICES: tuple[dict[str, Any], ...] = (
    {
        "voice_id": VOICE_HOST,
        "name": "Host Español",
        "engine": "edge_tts",
        "mode": "preset",
        "language": "es",
        "config": {
            "voice_code": "es-ES-ElviraNeural",
            "rate": "+18%",
            "pitch": "+2Hz",
        },
    },
    {
        "voice_id": VOICE_EXPERT,
        "name": "Experto Español",
        "engine": "edge_tts",
        "mode": "preset",
        "language": "es",
        "config": {
            "voice_code": "es-ES-AlvaroNeural",
            "rate": "+15%",
            "pitch": "-2Hz",
        },
    },
)

# Conteos enteros exactos detrás de cada porcentaje hablado. La composición
# está invertida por brazo (A concentra casos graves; B, casos leves), y de
# ahí nace el 58 % frente al 72 % del total sin redondeos.
EXACT_COUNTS: dict[str, dict[str, tuple[int, int]]] = {
    "leves": {"A": (9, 10), "B": (32, 40)},
    "graves": {"A": (20, 40), "B": (4, 10)},
    "total": {"A": (29, 50), "B": (36, 50)},
}
EXACT_PERCENTAGES: dict[str, dict[str, int]] = {
    "leves": {"A": 90, "B": 80},
    "graves": {"A": 50, "B": 40},
    "total": {"A": 58, "B": 72},
}

SCENE_MANIFEST_CLAIMS: tuple[dict[str, str], ...] = (
    {},
    {"a_pct": "90%", "b_pct": "80%"},
    {"a_pct": "50%", "b_pct": "40%"},
    {"b_total": "72%", "a_total": "58%"},
)
SCENE_MANIFEST_STEPS: tuple[tuple[dict[str, Any], ...], ...] = (
    (
        {"until_word": "ganar", "show": {"gana_grupos": "GANA EN CADA GRUPO"}},
        {"until_word": "perder", "show": {"pierde_total": "PIERDE EN EL TOTAL"}},
        {"until_word": "Paradoja", "show": {"nombre": "PARADOJA DE SIMPSON"}},
    ),
    (
        {"until_word": "noventa", "show": {"a_pct": "90%"}},
        {"until_word": "ochenta", "show": {"b_pct": "80%"}},
        {"until_word": "gana", "show": {"veredicto": "A GANA EN LEVES"}},
    ),
    (
        {"until_word": "cincuenta", "show": {"a_pct": "50%"}},
        {"until_word": "cuarenta", "show": {"b_pct": "40%"}},
        {"until_word": "Gana", "show": {"veredicto": "A GANA EN GRAVES"}},
    ),
    (
        {"until_word": "setenta", "show": {"b_total": "72%"}},
        {"until_word": "cincuenta", "show": {"a_total": "58%"}},
        {
            "until_word": "gravedad",
            "show": {"llamada": "LA GRAVEDAD ERA LA VARIABLE OCULTA"},
        },
        {"until_word": "estratifica", "show": {"cierre": "ESTRATIFICA SIEMPRE"}},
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
        cured = sum(EXACT_COUNTS[name][arm][0] for name in ("leves", "graves"))
        total = sum(EXACT_COUNTS[name][arm][1] for name in ("leves", "graves"))
        if Fraction(cured, total) != Fraction(EXACT_PERCENTAGES["total"][arm], 100):
            raise RuntimeError(f"el total de {arm} no cuadra: {cured}/{total}")


def build_scene_manifests(
    dialogue: Sequence[Mapping[str, Any]] = DIALOGUE,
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
    if len(lines) != 4:
        raise MCPPipelineError(f"se esperaban 4 líneas de diálogo, llegaron {len(lines)}")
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
            f'  <text data-claim="{claim_key}" x="775" y="{bar_y + 54}" '
            f'class="svg-pct" fill="{color}"></text>\n'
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


def _bars_body(scene_index: int) -> str:
    """Construye el SVG de barras de los estratos o del total mezclado."""
    claims = SCENE_MANIFEST_CLAIMS[scene_index]
    if scene_index == 3:
        rows = (
            ("b_total", "TRATAMIENTO B", 250, COLOR_B),
            ("a_total", "TRATAMIENTO A", 470, COLOR_A),
        )
        extras = (
            '  <text data-claim="llamada" x="450" y="700" text-anchor="middle" '
            'class="svg-mid" fill="#f5c842"></text>\n'
            '  <text data-claim="cierre" x="450" y="812" text-anchor="middle" '
            'class="svg-big" fill="#fb7185"></text>\n'
        )
        heading = "MEZCLA TOTAL"
    else:
        rows = (
            ("a_pct", "TRATAMIENTO A", 250, COLOR_A),
            ("b_pct", "TRATAMIENTO B", 470, COLOR_B),
        )
        heading = "CASOS LEVES" if scene_index == 1 else "CASOS GRAVES"
        extras = (
            '  <line x1="110" y1="640" x2="790" y2="640" '
            'stroke="rgba(148,163,184,.25)" stroke-width="2"/>\n'
            f'  <text data-claim="veredicto" x="450" y="745" text-anchor="middle" '
            f'class="svg-big" fill="{COLOR_A}"></text>\n'
        )
    body_rows = "".join(
        _bar_row(
            claim_key=key,
            label=label,
            bar_y=bar_y,
            color=color,
            target_width=_pct_width(claims[key]),
        )
        for key, label, bar_y, color in rows
    )
    return (
        '<svg viewBox="0 0 900 1080" preserveAspectRatio="xMidYMin meet" role="img" aria-label="Barras de curación por tratamiento">\n'
        f"{_progress_svg()}"
        f'  <text x="450" y="190" text-anchor="middle" class="svg-label">{heading}</text>\n'
        f"{body_rows}"
        f"{extras}"
        "</svg>\n"
    )


def _scene_0_body() -> str:
    """Construye el SVG teaser: victoria por grupo frente a derrota total."""
    group_rows = "".join(
        _bar_row(
            claim_key="gana_grupos",
            label=label,
            bar_y=bar_y,
            color=color,
            target_width=520,
            show_value=False,
        )
        for label, bar_y, color in (
            ("TRATAMIENTO A", 235, COLOR_A),
            ("TRATAMIENTO B", 385, COLOR_B),
        )
    )
    total_rows = "".join(
        _bar_row(
            claim_key="pierde_total",
            label=label,
            bar_y=bar_y,
            color=color,
            target_width=target,
            show_value=False,
        )
        for label, bar_y, color, target in (
            ("TRATAMIENTO A", 675, COLOR_A, 300),
            ("TRATAMIENTO B", 815, COLOR_B, 432),
        )
    )
    return (
        '<svg viewBox="0 0 900 1080" preserveAspectRatio="xMidYMin meet" role="img" aria-label="Ganar por grupo y perder en el total">\n'
        f"{_progress_svg()}"
        '  <text x="450" y="185" text-anchor="middle" class="svg-label">POR GRUPO</text>\n'
        f"{group_rows}"
        '  <text data-claim="gana_grupos" x="450" y="525" text-anchor="middle" '
        f'class="svg-big" fill="{COLOR_A}"></text>\n'
        '  <line x1="110" y1="575" x2="790" y2="575" stroke="rgba(148,163,184,.25)" stroke-width="2"/>\n'
        '  <text x="450" y="625" text-anchor="middle" class="svg-label">TOTAL</text>\n'
        f"{total_rows}"
        '  <text data-claim="pierde_total" x="450" y="935" text-anchor="middle" '
        'class="svg-mid" fill="#fb7185"></text>\n'
        '  <text data-claim="nombre" x="450" y="1010" text-anchor="middle" '
        'class="svg-big" fill="#f5c842"></text>\n'
        "</svg>\n"
    )


SCENE_BODIES = (
    _scene_0_body,
    lambda: _bars_body(1),
    lambda: _bars_body(2),
    lambda: _bars_body(3),
)

SCENE_META = (
    {
        "title": '¿Ganar en todo<br><span class="accent">y perder el total?</span>',
        "eyebrow": "La pregunta",
        "subtitle": "La pregunta que rompe la intuición estadística.",
        "accent": "#f5c842",
        "accent_glow": "rgba(245,200,66,.18)",
        "prompt": "Tratamiento que gana por grupo y pierde en el total.",
    },
    {
        "title": 'En casos leves,<br><span class="accent">A va por delante.</span>',
        "eyebrow": "Casos leves",
        "subtitle": "Misma ventaja dentro del estrato leve.",
        "accent": COLOR_A,
        "accent_glow": "rgba(52,211,153,.18)",
        "prompt": "Barras de curación en casos leves: A noventa, B ochenta.",
    },
    {
        "title": 'En casos graves,<br><span class="accent">A va por delante.</span>',
        "eyebrow": "Casos graves",
        "subtitle": "La ventaja se repite dentro del estrato grave.",
        "accent": "#f5c842",
        "accent_glow": "rgba(245,200,66,.18)",
        "prompt": "Barras de curación en casos graves: A cincuenta, B cuarenta.",
    },
    {
        "title": 'Al mezclar todo,<br><span class="accent">el total se invierte.</span>',
        "eyebrow": "El total",
        "subtitle": "Al juntar estratos con distinto peso, el orden se invierte.",
        "accent": "#fb7185",
        "accent_glow": "rgba(251,113,133,.2)",
        "prompt": "Total mezclado: B setenta y dos, A cincuenta y ocho.",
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
    scene_labels = ("PRIMERA", "SEGUNDA", "TERCERA", "CUARTA")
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
    return {
        "duration_s": round(duration, 3),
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


def main() -> int:
    """Ejecuta el pipeline completo y reporta métricas verificables."""
    assert_exact_math()
    print("Matemática exacta: leves A 90 % B 80 % · graves A 50 % B 40 % · total A 58 % B 72 %")
    client = MCPClient()

    existing_voices = client.call("list_voices", {"language": "es"})
    print(f"Voces en catálogo: {len(existing_voices)}")

    for voice in VOICES:
        payload = client.call("register_voice", voice)
        print(f"Voz lista: {payload.get('voice_id')} ({payload.get('engine')})")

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

    synthesis = client.call(
        "synthesize_dialogue",
        {"project_id": PROJECT_ID, "lines": list(DIALOGUE)},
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

    boundaries = _scene_boundaries(lines, total_duration_ms)
    manifests = build_scene_manifests()
    validate_simpson_contract(boundaries, manifests)
    print("SceneManifest + pacing (<= 9000 ms): válidos")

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
        print(
            f"Escena {scene_index + 1}/4 validada: {start_ms}-{end_ms} ms, "
            f"anclas={manifest_anchors}"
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
