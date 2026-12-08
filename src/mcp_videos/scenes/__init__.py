"""Scene generation, validation and the declarative figure catalog."""

from mcp_videos.scenes.figure_catalog import (
    CATALOG,
    FIGURE_CATALOG,
    FIGURES,
    FigureCategory,
    FigureSpec,
    describe_catalog_for_prompt,
    get_figure,
    get_figure_or_raise,
    list_figure_catalog,
    list_figures,
)

__all__ = [
    "CATALOG",
    "FIGURES",
    "FIGURE_CATALOG",
    "FigureCategory",
    "FigureSpec",
    "describe_catalog_for_prompt",
    "get_figure",
    "get_figure_or_raise",
    "list_figure_catalog",
    "list_figures",
]
