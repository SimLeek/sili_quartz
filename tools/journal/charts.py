"""Small plotly helpers so every journal chart looks the same.

Colors are the dataviz reference palette (categorical slots in fixed order,
gray for "other", status red only for failures).
"""

import re

import plotly.graph_objects as go

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY = "#a8a8a8"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
CRITICAL = "#dc3c3d"
GOOD = "#0aac23"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

NUMBER = re.compile(r"[-\u2212]?\d[\d,]*\.?\d*(?:e[-+]?\d+)?|[-\u2212]?\.\d+")


def numbers(cell):
    """Every number in a table cell, in order ("16.9 ± 3.1" -> [16.9, 3.1])."""
    text = str(cell).replace("**", "").replace("\u2212", "-")
    found = []
    for match in NUMBER.findall(text):
        match = match.replace(",", "")
        try:
            found.append(float(match))
        except ValueError:
            continue
    return found


def number(cell, index=0):
    """The index-th number in a cell, or None for "–", "—", "" and friends."""
    found = numbers(cell)
    return found[index] if len(found) > index else None


def layout(figure, title=None, x_title=None, y_title=None, height=340, legend=True, y_log=False, x_log=False):
    figure.update_layout(
        template="none",
        height=height,
        margin=dict(l=64, r=24, t=40 if title else 16, b=56),
        font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif', size=13, color=INK),
        title=dict(text=title, font=dict(size=14, color=INK_2), x=0, xanchor="left") if title else None,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        showlegend=legend,
        legend=dict(orientation="h", y=-0.22, x=0, font=dict(color=INK_2, size=12)),
        hoverlabel=dict(bgcolor="#ffffff", font=dict(color=INK)),
        bargap=0.25,
    )
    axis = dict(
        gridcolor=GRID,
        linecolor=AXIS,
        zeroline=False,
        tickfont=dict(color=INK_2),
        title_font=dict(color=INK_2, size=12),
        automargin=True,
    )
    figure.update_xaxes(title_text=x_title, type="log" if x_log else None, **axis)
    figure.update_yaxes(title_text=y_title, type="log" if y_log else None, **axis)
    return figure


def bars(labels, values, colors=None, errors=None, horizontal=False, text=None, name=None, hover=None):
    """One bar trace. colors: one per bar or one for all."""
    marker = dict(color=colors or SERIES[0], line=dict(width=0))
    error = dict(type="data", array=errors, color=INK_2, thickness=1.2, width=4) if errors else None
    if horizontal:
        return go.Bar(
            y=labels,
            x=values,
            orientation="h",
            marker=marker,
            error_x=error,
            text=text,
            textposition="outside",
            name=name,
            hovertext=hover,
            hovertemplate="%{y}: %{x}<extra></extra>" if hover is None else "%{hovertext}<extra></extra>",
        )
    return go.Bar(
        x=labels,
        y=values,
        marker=marker,
        error_y=error,
        text=text,
        textposition="outside",
        name=name,
        hovertext=hover,
        hovertemplate="%{x}: %{y}<extra></extra>" if hover is None else "%{hovertext}<extra></extra>",
    )


def line(x, y, name, color, dash=None, width=2, mode="lines+markers"):
    return go.Scatter(
        x=x,
        y=y,
        name=name,
        mode=mode,
        line=dict(color=color, width=width, dash=dash),
        marker=dict(size=7, color=color),
        hovertemplate=f"{name}: %{{y}}<extra></extra>",
    )


def reference_line(figure, value, text, axis="y", color=INK_2):
    if axis == "y":
        figure.add_hline(
            y=value,
            line=dict(color=color, width=1.2, dash="dot"),
            annotation_text=text,
            annotation_position="top left",
            annotation_font=dict(color=color, size=11),
        )
    else:
        figure.add_vline(
            x=value,
            line=dict(color=color, width=1.2, dash="dot"),
            annotation_text=text,
            annotation_position="top right",
            annotation_font=dict(color=color, size=11),
        )
    return figure
