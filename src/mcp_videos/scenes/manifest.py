"""Contrato declarativo ``scene_XX.manifest.json`` y verificacion guion-pantalla.

El manifiesto declara, por escena, el texto exacto que se dice (``say``),
las cifras que la pantalla puede mostrar (``claims``) y los pasos de
revelado anclados a palabras (``steps[].until_word``/``start_word`` con
``show``). El verificador normaliza numeros y horas en espanol (digitos
y palabras: ``treinta y uno coma cuatro`` -> ``31.4``, ``quince treinta``
-> ``15:30``) y rechaza cualquier cifra visible que no derive del guion
por esa normalizacion, asi como pasos sin ancla valida o fuera de orden.
"""

from __future__ import annotations

import contextlib
import html as html_lib
import json
import os
import re
import tempfile
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator, model_validator

from mcp_videos.core.models import DomainModel

MANIFEST_SUFFIX = ".manifest.json"
_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_NUMBER_RE = re.compile(r"\d{1,3}(?:[.,]\d{3})+(?:[.,]\d+)?|\d+[.,]\d+|\d+")
_SCRIPT_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1\s*>", flags=re.IGNORECASE | re.DOTALL)
_COMMENT_RE = re.compile(r"<!--.*?-->", flags=re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_CLAIM_ATTR_RE = re.compile(
    r"""data-(?:claim|show|value)\s*=\s*(?:"([^"]*)"|'([^']*)')""",
    flags=re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9ñ]+")
_PUNCTUATION = "¿¡.,;:!?()\"'«»—-"

_SMALL_WORDS: dict[str, int] = {
    "cero": 0,
    "uno": 1,
    "una": 1,
    "dos": 2,
    "tres": 3,
    "cuatro": 4,
    "cinco": 5,
    "seis": 6,
    "siete": 7,
    "ocho": 8,
    "nueve": 9,
    "diez": 10,
    "once": 11,
    "doce": 12,
    "trece": 13,
    "catorce": 14,
    "quince": 15,
    "dieciseis": 16,
    "diecisiete": 17,
    "dieciocho": 18,
    "diecinueve": 19,
    "veinte": 20,
    "veintiuno": 21,
    "veintidos": 22,
    "veintitres": 23,
    "veinticuatro": 24,
    "veinticinco": 25,
    "veintiseis": 26,
    "veintisiete": 27,
    "veintiocho": 28,
    "veintinueve": 29,
}
_TENS_WORDS: dict[str, int] = {
    "treinta": 30,
    "cuarenta": 40,
    "cincuenta": 50,
    "sesenta": 60,
    "setenta": 70,
    "ochenta": 80,
    "noventa": 90,
}
_HUNDRED_WORDS: dict[str, int] = {
    "cien": 100,
    "ciento": 100,
    "doscientos": 200,
    "trescientos": 300,
    "cuatrocientos": 400,
    "quinientos": 500,
    "seiscientos": 600,
    "setecientos": 700,
    "ochocientos": 800,
    "novecientos": 900,
}
_NUMBER_WORDS: dict[str, int] = {**_SMALL_WORDS, **_TENS_WORDS, **_HUNDRED_WORDS}
_DECIMAL_MARKERS = frozenset({"punto", "coma"})


class ManifestError(ValueError):
    """Raised when a ``scene_XX.manifest.json`` document cannot be parsed."""


class SceneStep(DomainModel):
    """Un paso de revelado: al decir la palabra ancla se muestra ``show``."""

    until_word: str | None = None
    start_word: str | None = None
    show: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _require_anchor(self) -> SceneStep:
        if not (self.until_word or self.start_word):
            raise ValueError("cada step requiere until_word o start_word")
        return self

    @property
    def anchor_word(self) -> str:
        """Devuelve la palabra ancla del paso (``until_word`` o ``start_word``)."""
        return str(self.until_word or self.start_word or "")


class SceneManifest(DomainModel):
    """Contrato verificable de una escena: guion, cifras y pasos."""

    say: list[str] = Field(default_factory=list)
    claims: dict[str, str] = Field(default_factory=dict)
    steps: list[SceneStep] = Field(default_factory=list)
    display_format: str | None = None

    @field_validator("say", mode="before")
    @classmethod
    def _coerce_say(cls, value: object) -> object:
        if isinstance(value, str):
            return [value]
        return value

    @property
    def say_text(self) -> str:
        """Devuelve el texto hablado completo de la escena."""
        return "\n".join(self.say)

    def declared_values(self) -> dict[str, str]:
        """Devuelve todos los valores visibles declarados (claims + steps)."""
        declared: dict[str, str] = dict(self.claims)
        for step in self.steps:
            declared.update(step.show)
        return declared


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalize_token(token: str) -> str:
    """Normaliza una palabra para anclas: minusculas, sin acentos ni signos."""
    return _strip_accents(str(token).strip().strip(_PUNCTUATION).casefold())


def tokenize_words(text: str) -> list[str]:
    """Tokeniza un texto en palabras normalizadas comparables."""
    return _WORD_RE.findall(_strip_accents(str(text).casefold()))


def canonical_number(raw: str) -> str:
    """Canoniza un numero en digitos con decimal ``.`` y sin ceros sobrantes."""
    text = str(raw).strip().replace(" ", "")
    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        text = text.replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+", text):
        text = text.replace(".", "")
    elif text.count(".") > 1:
        parts = text.split(".")
        text = "".join(parts[:-1]) + "." + parts[-1]
    try:
        value = float(text)
    except ValueError:
        return text
    if value == int(value):
        return str(int(value))
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _canonical_time(hours: int, minutes: int) -> str:
    return f"{hours}:{minutes:02d}"


def extract_digit_numbers(text: str) -> set[str]:
    """Extrae horas ``HH:MM`` y numeros en digitos de un texto plano."""
    found: set[str] = set()
    remainder = str(text)
    for match in _TIME_RE.finditer(remainder):
        found.add(_canonical_time(int(match.group(1)), int(match.group(2))))
    remainder = _TIME_RE.sub(" ", remainder)
    for match in _NUMBER_RE.finditer(remainder):
        found.add(canonical_number(match.group(0)))
    return found


def _decimal_suffix(tokens: list[str], index: int) -> tuple[str, int] | None:
    """Lee el sufijo decimal tras ``punto``/``coma`` en la posicion indicada."""
    if index >= len(tokens) or tokens[index] not in _DECIMAL_MARKERS:
        return None
    cursor = index + 1
    if cursor >= len(tokens):
        return None
    token = tokens[cursor]
    if token.isdigit():
        return token, cursor + 1
    value = _NUMBER_WORDS.get(token)
    if value is None:
        return None
    if token in _TENS_WORDS and cursor + 2 < len(tokens) and tokens[cursor + 1] == "y":
        unit = _SMALL_WORDS.get(tokens[cursor + 2])
        if unit is not None and 1 <= unit <= 9:
            return str(value + unit), cursor + 3
    return str(value), cursor + 1


def _consume_percent_unit(tokens: list[str], cursor: int) -> int:
    """Consume la unidad ``por ciento`` tras un numero hablado, si aparece."""
    if tokens[cursor : cursor + 2] == ["por", "ciento"]:
        return cursor + 2
    return cursor


def _parse_word_number_at(tokens: list[str], index: int) -> tuple[str, int] | None:
    """Parsea en ``index`` un numero/hora en palabras y devuelve (canonico, siguiente)."""
    token = tokens[index]
    # Hora hablada: dos numeros simples consecutivos ("quince treinta" -> 15:30).
    if token in _SMALL_WORDS and index + 1 < len(tokens):
        hours = _SMALL_WORDS[token]
        minutes = _NUMBER_WORDS.get(tokens[index + 1])
        if (
            hours <= 23
            and minutes is not None
            and minutes <= 59
            and tokens[index + 1] not in _HUNDRED_WORDS
        ):
            return _canonical_time(hours, minutes), index + 2
    if token in _TENS_WORDS:
        value = _TENS_WORDS[token]
        cursor = index + 1
        if (
            cursor + 1 < len(tokens)
            and tokens[cursor] == "y"
            and tokens[cursor + 1] in _SMALL_WORDS
            and 1 <= _SMALL_WORDS[tokens[cursor + 1]] <= 9
        ):
            value += _SMALL_WORDS[tokens[cursor + 1]]
            cursor += 2
        decimal = _decimal_suffix(tokens, cursor)
        if decimal is not None:
            return f"{value}.{decimal[0]}", _consume_percent_unit(tokens, decimal[1])
        return str(value), _consume_percent_unit(tokens, cursor)
    if token in _NUMBER_WORDS:
        value = _NUMBER_WORDS[token]
        decimal = _decimal_suffix(tokens, index + 1)
        if decimal is not None:
            return f"{value}.{decimal[0]}", _consume_percent_unit(tokens, decimal[1])
        return str(value), _consume_percent_unit(tokens, index + 1)
    return None


def extract_word_numbers(text: str) -> set[str]:
    """Extrae numeros y horas expresados con palabras en espanol."""
    tokens = tokenize_words(_NUMBER_RE.sub(" ", _TIME_RE.sub(" ", str(text))))
    found: set[str] = set()
    index = 0
    while index < len(tokens):
        parsed = _parse_word_number_at(tokens, index)
        if parsed is None:
            index += 1
            continue
        found.add(canonical_number(parsed[0]) if ":" not in parsed[0] else parsed[0])
        index = parsed[1]
    return found


def extract_spoken_numbers(text: str) -> set[str]:
    """Extrae todos los numeros/horas que el guion dice en cualquier formato."""
    return extract_digit_numbers(text) | extract_word_numbers(text)


def extract_displayed_numbers(html: str) -> set[str]:
    """Extrae los numeros/horas visibles en el texto (y data-claim) de un HTML."""
    without_scripts = _SCRIPT_RE.sub(" ", str(html))
    without_comments = _COMMENT_RE.sub(" ", without_scripts)
    claim_values = [
        match.group(1) or match.group(2) or ""
        for match in _CLAIM_ATTR_RE.finditer(without_comments)
    ]
    visible_text = html_lib.unescape(_TAG_RE.sub(" ", without_comments))
    visible_text = " ".join(visible_text.split())
    return extract_spoken_numbers(f"{visible_text} {' '.join(claim_values)}")


def visible_text_of(html: str) -> str:
    """Devuelve el texto visible de un documento HTML sin script/style."""
    without_scripts = _SCRIPT_RE.sub(" ", str(html))
    without_comments = _COMMENT_RE.sub(" ", without_scripts)
    return " ".join(html_lib.unescape(_TAG_RE.sub(" ", without_comments)).split())


def word_stream_tokens(
    manifest: SceneManifest,
    words: Sequence[object] | None = None,
) -> list[str]:
    """Devuelve los tokens del rango: timestamps si existen, o el ``say``."""
    if words:
        tokens: list[str] = []
        for item in words:
            if isinstance(item, Mapping):
                raw = item.get("word") or item.get("text") or ""
            else:
                raw = getattr(item, "word", "") or ""
            tokens.append(normalize_token(str(raw)))
        if any(tokens):
            return tokens
    return tokenize_words(manifest.say_text)


def _find_anchor(tokens: list[str], anchor: str, start: int) -> int:
    needle = tokenize_words(anchor)
    if not needle:
        return -1
    for index in range(start, len(tokens) - len(needle) + 1):
        if tokens[index : index + len(needle)] == needle:
            return index
    return -1


def find_step_anchor_positions(
    manifest: SceneManifest,
    words: Sequence[object] | None = None,
) -> list[int]:
    """Localiza cada ancla en orden creciente; ``-1`` si no se encuentra."""
    tokens = word_stream_tokens(manifest, words)
    positions: list[int] = []
    cursor = 0
    for step in manifest.steps:
        position = _find_anchor(tokens, step.anchor_word, cursor)
        positions.append(position)
        if position >= 0:
            cursor = position + 1
    return positions


def validate_manifest(
    manifest: SceneManifest,
    *,
    html: str | None = None,
    words: Sequence[object] | None = None,
) -> list[str]:
    """Valida un manifiesto contra el guion, los timestamps y el HTML visible.

    Comprueba: ``say`` no vacio; cada step anclado a palabras reales del
    rango y en orden creciente; toda cifra declarada (``claims``/``show``)
    derivada del guion; y, si se pasa ``html``, toda cifra visible derivada
    del guion/declarada y todo valor declarado presente en pantalla.
    """
    errors: list[str] = []
    if not manifest.say_text.strip():
        errors.append("manifest: say esta vacio")
    spoken = extract_spoken_numbers(manifest.say_text)
    declared = manifest.declared_values()
    declared_numbers: set[str] = set()
    for key, value in declared.items():
        numbers = extract_spoken_numbers(str(value))
        declared_numbers |= numbers
        missing = sorted(numbers - spoken)
        if missing:
            errors.append(
                f"manifest: el valor declarado {key}={value!r} muestra cifras "
                f"ausentes del guion: {', '.join(missing)}"
            )
    tokens = word_stream_tokens(manifest, words)
    cursor = 0
    for position, step in enumerate(manifest.steps):
        anchor = step.anchor_word
        found_at = _find_anchor(tokens, anchor, cursor)
        if found_at < 0:
            errors.append(
                f"manifest: step {position} sin ancla valida "
                f"({anchor!r} no aparece en orden en el rango de la escena)"
            )
        else:
            cursor = found_at + 1
    if html is not None:
        displayed = extract_displayed_numbers(html)
        allowed = spoken | declared_numbers
        unexpected = sorted(displayed - allowed)
        if unexpected:
            errors.append(
                "manifest: la escena muestra cifras ausentes del guion: " + ", ".join(unexpected)
            )
        visible = visible_text_of(html)
        # Las claves con [data-claim] reciben su valor en tiempo de ejecucion
        # (lo verifica el chequeo t-50ms/+150ms en Chromium), no en el HTML
        # estatico: no se les exige aparecer ya en el texto inicial.
        runtime_keys = set(
            re.findall(r"""data-claim\s*=\s*["']([^"']+)["']""", str(html), flags=re.IGNORECASE)
        )
        for key, value in declared.items():
            if key in runtime_keys:
                continue
            if str(value) not in visible and not (extract_spoken_numbers(str(value)) & displayed):
                errors.append(
                    f"manifest: el valor declarado {key}={value!r} no aparece en pantalla"
                )
    deduped: list[str] = []
    for error in errors:
        if error not in deduped:
            deduped.append(error)
    return deduped


def manifest_path_for_html(html_path: Path | str) -> Path:
    """Devuelve el sidecar ``scene_XX.manifest.json`` junto a un HTML."""
    target = Path(html_path)
    if target.name.endswith(".html"):
        target = target.with_name(target.name[: -len(".html")] + MANIFEST_SUFFIX)
    else:
        target = target.with_name(target.name + MANIFEST_SUFFIX)
    return target


def find_manifest_for_html(html_path: Path | str) -> Path | None:
    """Devuelve el manifiesto sidecar si existe junto al HTML indicado."""
    candidate = manifest_path_for_html(html_path)
    return candidate if candidate.is_file() else None


def parse_manifest(data: object) -> SceneManifest:
    """Parsea un manifiesto desde dict, JSON en texto o ruta a fichero."""
    if isinstance(data, SceneManifest):
        return data
    if isinstance(data, (str, Path)) and Path(data).is_file():
        return load_manifest(Path(data))
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError as exc:
            raise ManifestError(f"manifest: JSON no valido: {exc}") from exc
    if not isinstance(data, Mapping):
        raise ManifestError("manifest: se esperaba un objeto JSON con say/steps")
    try:
        return SceneManifest.model_validate(dict(data))
    except Exception as exc:
        raise ManifestError(f"manifest: {exc}") from exc


def load_manifest(path: Path | str) -> SceneManifest:
    """Lee y parsea un ``scene_XX.manifest.json`` desde disco."""
    target = Path(path)
    try:
        payload: Any = json.loads(target.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ManifestError(f"manifest: no se pudo leer {target}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ManifestError(f"manifest: JSON no valido en {target}: {exc}") from exc
    return parse_manifest(payload)


def write_manifest(manifest: SceneManifest, path: Path | str) -> Path:
    """Escribe el manifiesto atomicamente (temporal + ``os.replace``)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest.model_dump(exclude_none=True), ensure_ascii=False, indent=2)
    descriptor, temporary = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise
    return target


__all__ = [
    "MANIFEST_SUFFIX",
    "ManifestError",
    "SceneManifest",
    "SceneStep",
    "canonical_number",
    "extract_digit_numbers",
    "extract_displayed_numbers",
    "extract_spoken_numbers",
    "extract_word_numbers",
    "find_manifest_for_html",
    "find_step_anchor_positions",
    "load_manifest",
    "manifest_path_for_html",
    "normalize_token",
    "parse_manifest",
    "tokenize_words",
    "validate_manifest",
    "visible_text_of",
    "word_stream_tokens",
    "write_manifest",
]
