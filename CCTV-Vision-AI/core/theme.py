"""Light design tokens + a single Plotly layout helper.

Every colour in the interface is defined here or in ``assets/styles.css``.
Keeping the chart palette in one module means a theme change cannot leave a
stray dark chart behind: there is exactly one place that knows the tokens.

The palette is a light, restrained-blue professional set. All text pairings
below meet WCAG AA for normal text (>= 4.5:1) against their own background.
"""
from __future__ import annotations

# --- surfaces -------------------------------------------------------------
BG = "#F7F9FC"            # main background
CARD = "#FFFFFF"          # card background
SURFACE = "#EEF3F8"       # secondary background

# --- text -----------------------------------------------------------------
TEXT = "#17263B"          # primary text      (contrast on BG 14.3:1)
TEXT_SOFT = "#475569"     # secondary text    (contrast on BG  7.1:1)

# --- structure ------------------------------------------------------------
BORDER = "#DCE3ED"
GRID = "#E8EDF5"          # chart gridlines, a touch lighter than the border

# --- accents --------------------------------------------------------------
ACCENT = "#2563B5"        # primary accent    (contrast on white 5.9:1)
SUCCESS = "#167548"
WARNING = "#9A5A0B"
ERROR = "#B42332"

# A categorical set for multi-series charts. Deliberately blue-forward with
# two supporting hues so charts read as one family, not a rainbow.
SERIES = [ACCENT, "#4C8BD8", WARNING, SUCCESS, ERROR, "#7C8FA8"]

FONT_FAMILY = "system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"


def chart_layout(height: int = 280, *, legend: bool = True,
                 x_title: str = "", y_title: str = "",
                 show_legend: bool | None = None, **overrides) -> dict:
    """Standard light layout for every Plotly figure in the application.

    ``template`` is ``plotly_white`` and the surface colours are stated
    explicitly, so no figure inherits a dark plot background from anywhere.
    """
    layout: dict = {
        "template": "plotly_white",
        "height": height,
        "margin": dict(l=10, r=14, t=16, b=10),
        "paper_bgcolor": CARD,
        "plot_bgcolor": CARD,
        "font": dict(family=FONT_FAMILY, color=TEXT_SOFT, size=11),
        "title": None,
        "hoverlabel": dict(bgcolor=CARD, bordercolor=BORDER,
                           font=dict(color=TEXT, size=11)),
        "xaxis": dict(
            title=x_title or None,
            gridcolor=GRID,
            zerolinecolor=BORDER,
            linecolor=BORDER,
            tickfont=dict(color=TEXT_SOFT, size=10),
            title_font=dict(color=TEXT_SOFT, size=11),
        ),
        "yaxis": dict(
            title=y_title or None,
            gridcolor=GRID,
            zerolinecolor=BORDER,
            linecolor=BORDER,
            tickfont=dict(color=TEXT_SOFT, size=10),
            title_font=dict(color=TEXT_SOFT, size=11),
        ),
        "legend": dict(
            orientation="h", y=1.14, x=0,
            bgcolor="rgba(0,0,0,0)", bordercolor=BORDER, borderwidth=0,
            font=dict(color=TEXT_SOFT, size=10),
        ),
        "showlegend": legend if show_legend is None else show_legend,
        "colorway": SERIES,
    }
    for key, value in overrides.items():
        if key in ("xaxis", "yaxis", "legend") and isinstance(value, dict):
            layout[key] = {**layout[key], **value}
        else:
            layout[key] = value
    return layout


def apply(fig, height: int = 280, **overrides):
    """Apply the standard light layout to an existing figure and return it."""
    fig.update_layout(**chart_layout(height, **overrides))
    return fig
