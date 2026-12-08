"""Catálogo declarativo de figuras creables para escenas y briefs (Fase 8, SF8.1).

Este módulo centraliza qué figuras visuales soporta ``mcp-videos`` de serie
(gráficos, diagramas, tarjetas de datos y comparativas) y expone la entrada
extensible ``custom_figure`` para piezas a medida. Los agentes MCP/LLM deben
consultar este catálogo —vía :func:`list_figures`, :func:`get_figure` o
:func:`describe_catalog_for_prompt`— antes de redactar escenas o un
``VideoBrief``, para no alucinar componentes inexistentes.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

FIGURE_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")

ALL_ASPECT_RATIOS: tuple[str, ...] = ("9:16", "16:9", "1:1", "4:5")
VERTICAL_AND_WIDE: tuple[str, ...] = ("9:16", "16:9")


class FigureCategory(StrEnum):
    """Categoría visual de una figura declarativa del catálogo."""

    CHART = "chart"
    FORECAST = "forecast"
    DISTRIBUTION = "distribution"
    DIAGRAM = "diagram"
    TIMELINE = "timeline"
    DATA_CARD = "data_card"
    COMPARISON = "comparison"
    CUSTOM = "custom"


_CATEGORY_ALIASES: dict[str, FigureCategory] = {
    "charts": FigureCategory.CHART,
    "grafico": FigureCategory.CHART,
    "gráfico": FigureCategory.CHART,
    "graficos": FigureCategory.CHART,
    "gráficos": FigureCategory.CHART,
    "forecasts": FigureCategory.FORECAST,
    "pronostico": FigureCategory.FORECAST,
    "pronóstico": FigureCategory.FORECAST,
    "distributions": FigureCategory.DISTRIBUTION,
    "distribucion": FigureCategory.DISTRIBUTION,
    "distribución": FigureCategory.DISTRIBUTION,
    "diagrams": FigureCategory.DIAGRAM,
    "diagramas": FigureCategory.DIAGRAM,
    "timelines": FigureCategory.TIMELINE,
    "lineas-de-tiempo": FigureCategory.TIMELINE,
    "data-card": FigureCategory.DATA_CARD,
    "data_cards": FigureCategory.DATA_CARD,
    "tarjeta-de-datos": FigureCategory.DATA_CARD,
    "tarjetas-de-datos": FigureCategory.DATA_CARD,
    "comparisons": FigureCategory.COMPARISON,
    "comparativas": FigureCategory.COMPARISON,
    "comparativa": FigureCategory.COMPARISON,
    "customs": FigureCategory.CUSTOM,
    "personalizada": FigureCategory.CUSTOM,
    "personalizado": FigureCategory.CUSTOM,
}


def _coerce_category(value: object) -> FigureCategory:
    """Resuelve una categoría declarativa (enum o texto) a :class:`FigureCategory`."""

    if isinstance(value, FigureCategory):
        return value
    text = str(value).strip().casefold().replace("-", "_") if value is not None else ""
    try:
        return FigureCategory(text)
    except ValueError:
        pass
    alias = _CATEGORY_ALIASES.get(text) or _CATEGORY_ALIASES.get(text.replace("_", "-"))
    if alias is not None:
        return alias
    raise ValueError(f"categoría de figura no soportada: {value!r}")


class FigureSpec(BaseModel):
    """Especificación declarativa de una figura creable del catálogo."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True, str_strip_whitespace=True)

    figure_id: str = Field(pattern=FIGURE_ID_RE.pattern)
    name: str = Field(min_length=1)
    category: FigureCategory
    description: str = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)
    aspect_ratios: list[str] = Field(default_factory=lambda: list(VERTICAL_AND_WIDE))
    supports_custom: bool = False
    custom_instructions: str = ""
    tags: list[str] = Field(default_factory=list)

    @field_validator("category", mode="before")
    @classmethod
    def _validate_category(cls, value: object) -> object:
        return _coerce_category(value)

    @field_validator("aspect_ratios", mode="before")
    @classmethod
    def _coerce_aspect_ratios(cls, value: object) -> object:
        if value is None:
            return list(ALL_ASPECT_RATIOS)
        if isinstance(value, str):
            return [value]
        return value

    @property
    def params(self) -> dict[str, Any]:
        """Alias de lectura para ``parameters`` (nombre corto usado por clientes LLM)."""

        return self.parameters

    @property
    def required_parameters(self) -> list[str]:
        """Devuelve las claves de parámetros declarados para la figura."""

        return list(self.parameters.keys())


def _spec(
    figure_id: str,
    name: str,
    category: FigureCategory,
    description: str,
    parameters: dict[str, Any],
    *,
    aspect_ratios: tuple[str, ...] = VERTICAL_AND_WIDE,
    supports_custom: bool = False,
    custom_instructions: str = "",
    tags: tuple[str, ...] = (),
) -> FigureSpec:
    return FigureSpec(
        figure_id=figure_id,
        name=name,
        category=category,
        description=description,
        parameters=parameters,
        aspect_ratios=list(aspect_ratios),
        supports_custom=supports_custom,
        custom_instructions=custom_instructions,
        tags=list(tags),
    )


FIGURE_CATALOG: tuple[FigureSpec, ...] = (
    _spec(
        "bar_comparison",
        "Comparación de barras",
        FigureCategory.CHART,
        "Gráfico de barras verticales u horizontales que compara magnitudes entre categorías.",
        {
            "labels": "list[str]: etiquetas de cada categoría",
            "values": "list[number]: magnitud asociada a cada etiqueta",
            "unit": "str opcional: unidad mostrada junto a los valores",
            "highlight_index": "int opcional: barra enfatizada durante la animación",
        },
        tags=("barras", "comparar", "categorias"),
    ),
    _spec(
        "uncertainty_cone",
        "Cono de incertidumbre",
        FigureCategory.FORECAST,
        "Proyección con abanico de incertidumbre que se ensancha hacia el futuro.",
        {
            "history_labels": "list[str]: etiquetas del tramo histórico observado",
            "history_values": "list[number]: valores históricos conocidos",
            "forecast_values": "list[number]: trayectoria central proyectada",
            "uncertainty_values": "list[number]: semiancho creciente del cono por periodo",
            "unit": "str opcional: unidad de la magnitud proyectada",
        },
        tags=("pronostico", "abanico", "futuro"),
    ),
    _spec(
        "distribution_curve",
        "Curva de distribución",
        FigureCategory.DISTRIBUTION,
        "Curva de densidad gaussiana o campana con media y desviación marcadas.",
        {
            "values": "list[number]: concentraciones por tramo o histograma base",
            "mean": "number: valor central destacado de la distribución",
            "stddev": "number opcional: desviación estándar dibujada como guía",
            "unit": "str opcional: unidad del eje de valores",
        },
        tags=("campana", "densidad", "estadistica"),
    ),
    _spec(
        "scatter_regression",
        "Dispersión con regresión",
        FigureCategory.CHART,
        "Nube de puntos con recta de regresión ajustada y lectura de correlación.",
        {
            "points": "list[[number, number]]: pares (x, y) de la nube de puntos",
            "show_regression_line": "bool: dibuja la recta de mejor ajuste",
            "axis_labels": "dict opcional: etiquetas de los ejes x e y",
        },
        tags=("puntos", "regresion", "correlacion"),
    ),
    _spec(
        "isometric_rig",
        "Rig isométrico de pieza",
        FigureCategory.DIAGRAM,
        "Pieza o máquina isométrica del IsoKit (anatomy) con lectura en vivo y piezas móviles.",
        {
            "height": "number: altura principal del sólido isométrico",
            "rotation_deg": "number opcional: giro del conjunto en grados",
            "readouts": "dict opcional: lecturas [data-readout] actualizadas por frame",
        },
        tags=("isometrico", "anatomy", "pieza", "maquina"),
    ),
    _spec(
        "flow_architecture",
        "Arquitectura de flujo",
        FigureCategory.DIAGRAM,
        "Diagrama de cajas y flechas que muestra cómo fluyen datos o etapas entre componentes.",
        {
            "nodes": "list[str]: nombres de los componentes del flujo",
            "edges": "list[[str, str]]: conexiones origen -> destino entre nodos",
            "highlight_path": "list[str] opcional: recorrido enfatizado en la animación",
        },
        tags=("flujo", "flechas", "componentes", "pipeline"),
    ),
    _spec(
        "timeline_beats",
        "Beats de línea de tiempo",
        FigureCategory.TIMELINE,
        "Línea de tiempo horizontal/vertical con hitos sincronizados a las palabras del audio.",
        {
            "events": "list[dict]: hitos con etiqueta, tiempo (ms) y descripción breve",
            "orientation": "str opcional: 'horizontal' o 'vertical' según el aspect ratio",
            "highlight_at_ms": "int opcional: instante que se enfatiza al sonar la línea",
        },
        tags=("hitos", "cronologia", "eventos"),
    ),
    _spec(
        "kpi_counter",
        "Contador KPI",
        FigureCategory.DATA_CARD,
        "Tarjeta de dato clave con contador animado desde cero hasta el valor objetivo.",
        {
            "value": "number: valor final del KPI",
            "label": "str: nombre visible del indicador",
            "unit": "str opcional: sufijo/prefijo junto al número (%, €, x...)",
            "decimals": "int opcional: decimales mostrados durante el conteo",
        },
        tags=("kpi", "contador", "dato", "tarjeta"),
    ),
    _spec(
        "split_comparison",
        "Comparativa dividida (antes/después)",
        FigureCategory.COMPARISON,
        "Vista partida en dos mitades (antes/después, A/B) con divisor animable.",
        {
            "left": "dict: contenido de la mitad izquierda (título, valor, notas)",
            "right": "dict: contenido de la mitad derecha (título, valor, notas)",
            "divider_ratio": "float opcional: posición inicial del divisor (0..1)",
        },
        tags=("split", "antes-despues", "a-b", "vs"),
    ),
    _spec(
        "custom_figure",
        "Figura personalizada",
        FigureCategory.CUSTOM,
        "Especificación libre de una figura a medida: el agente describe la pieza visual "
        "y sus parámetros sin limitarse al catálogo cerrado.",
        {
            "description": "str: qué debe mostrar la figura personalizada",
            "parameters": "dict: parámetros libres que la escena necesita (datos, textos, colores)",
            "notes": "str opcional: restricciones visuales, referencias o estilo deseado",
        },
        aspect_ratios=ALL_ASPECT_RATIOS,
        supports_custom=True,
        custom_instructions=(
            "Acepta una especificación libre: describe en `description` la pieza visual, "
            "enumera en `parameters` los datos/textos necesarios y respeta el contrato "
            "__setFrameTime(t) de las escenas HTML."
        ),
        tags=("custom", "libre", "a-medida", "personalizada"),
    ),
)

FIGURES: dict[str, FigureSpec] = {spec.figure_id: spec for spec in FIGURE_CATALOG}
CATALOG: dict[str, FigureSpec] = dict(FIGURES)

# Unicidad de identificadores declarada en tiempo de importación del catálogo.
assert len(FIGURES) == len(FIGURE_CATALOG), "figure_id duplicado en FIGURE_CATALOG"


def list_figures(
    category: FigureCategory | str | None = None,
    aspect_ratio: str | None = None,
    search: str | None = None,
) -> list[FigureSpec]:
    """Lista las figuras del catálogo filtrando por categoría, aspect ratio y/o búsqueda.

    ``search`` compara sin distinguir mayúsculas contra id, nombre, descripción y
    etiquetas; ``aspect_ratio`` exige que la figura declare ese formato (o ``any``).
    """

    resolved_category: FigureCategory | None = None
    if category is not None:
        try:
            resolved_category = _coerce_category(category)
        except ValueError:
            return []
    search_text = search.strip().casefold() if search else ""
    results: list[FigureSpec] = []
    for spec in FIGURE_CATALOG:
        if resolved_category is not None and spec.category is not resolved_category:
            continue
        if aspect_ratio is not None and not _supports_aspect_ratio(spec, aspect_ratio):
            continue
        if search_text:
            haystack = " ".join(
                [spec.figure_id, spec.name, spec.description, spec.category.value, *spec.tags]
            ).casefold()
            if search_text not in haystack:
                continue
        results.append(spec)
    return results


def _supports_aspect_ratio(spec: FigureSpec, aspect_ratio: str) -> bool:
    wanted = aspect_ratio.strip()
    return wanted in spec.aspect_ratios or "any" in spec.aspect_ratios or aspect_ratio == "any"


def get_figure(figure_id: str) -> FigureSpec | None:
    """Devuelve la figura ``figure_id`` del catálogo, o ``None`` si no existe."""

    return FIGURES.get(figure_id.strip())


def get_figure_or_raise(figure_id: str) -> FigureSpec:
    """Devuelve la figura ``figure_id`` o eleva :class:`KeyError` si no existe."""

    spec = get_figure(figure_id)
    if spec is None:
        raise KeyError(f"figura no registrada en el catálogo: {figure_id!r}")
    return spec


# Alias con nombre de tool MCP para consumidores de la Fase 8.
list_figure_catalog = list_figures


def describe_catalog_for_prompt() -> str:
    """Describe el catálogo como texto listo para prompts de LLM/agentes MCP."""

    lines: list[str] = [
        "Figuras creables disponibles (mcp-videos). Selecciona una por `figure_id` o usa "
        "`custom_figure` con una especificación libre:",
        "",
    ]
    for spec in FIGURE_CATALOG:
        lines.append(
            f"- {spec.figure_id} ({spec.category.value}): {spec.name} — {spec.description}"
        )
        if spec.parameters:
            rendered = "; ".join(f"{key} ({value})" for key, value in spec.parameters.items())
            lines.append(f"  Parámetros recomendados: {rendered}")
        lines.append(f"  Aspect ratios: {', '.join(spec.aspect_ratios)}")
        if spec.supports_custom:
            lines.append(f"  Figura personalizada: {spec.custom_instructions}")
    lines.append(
        "Si ninguna figura encaja, elige `custom_figure` y describe la pieza libremente "
        "en `custom_figure_spec` (descripción + parámetros)."
    )
    return "\n".join(lines)


__all__ = [
    "ALL_ASPECT_RATIOS",
    "CATALOG",
    "FIGURES",
    "FIGURE_CATALOG",
    "FIGURE_ID_RE",
    "FigureCategory",
    "FigureSpec",
    "describe_catalog_for_prompt",
    "get_figure",
    "get_figure_or_raise",
    "list_figure_catalog",
    "list_figures",
]
