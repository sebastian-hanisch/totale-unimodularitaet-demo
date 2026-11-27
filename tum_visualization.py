"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import math

import numpy as np
import plotly.graph_objects as go

import tum_constants as C

TEXT_LIMIT = 16                     # bis zu so vielen Zeilen und Spalten werden die Einträge einer Matrix als Zahlen beschriftet


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.2), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_shifts(M, labels, period_order=None):
    """Schichtbalken: jede Zeile ist eine Schicht (eine Spalte der Matrix), gefärbt sind die gedeckten Perioden.
    `period_order` zeigt die Perioden in anderer Reihenfolge (Umnummerieren)."""
    t = M.shape[0]
    order = list(range(t)) if period_order is None else list(period_order)
    z = M[order].T
    fig = go.Figure(go.Heatmap(z=z, x=[str(p) for p in order], y=labels, colorscale=[[0, C.COLOR_EMPTY], [1, C.COLOR_COVER]],
                               zmin=0, zmax=1, showscale=False, xgap=2, ygap=2,
                               hovertemplate="%{y}, Periode %{x}: %{z}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_xaxes(title_text="Periode", type="category", side="top")
    height = max(220, 70 + 20 * len(labels))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_coverage(b, covers: dict):
    """Bedarf je Periode als Balken, darüber die Deckung je Lösung als Verlauf mit Markern."""
    xs = [str(p) for p in range(len(b))]
    fig = go.Figure(go.Bar(x=xs, y=[int(v) for v in b], name="Bedarf", marker_color=C.COLOR_DEMAND,
                           hovertemplate="Periode %{x}: Bedarf %{y}<extra></extra>"))
    symbols = ["circle", "square", "diamond", "x", "triangle-up"]
    for i, (name, cover) in enumerate(covers.items()):
        fig.add_trace(go.Scatter(x=xs, y=[round(float(v), 4) for v in cover], mode="lines+markers", name=name,
                                 line=dict(color=C.SOLUTION_COLORS[name], width=2), marker=dict(symbol=symbols[i % len(symbols)], size=8),
                                 hovertemplate="Periode %{x}: %{y}<extra>" + name + "</extra>"))
    fig.update_xaxes(title_text="Periode", type="category")
    fig.update_yaxes(title_text="Besetzung", rangemode="tozero")
    return _base(fig, 380)


def build_matrix(M, rows=(), cols=(), row_prefix="P", col_prefix="S"):
    """Matrix als Gitter; die Teilmatrix aus `rows` × `cols` ist farbig hervorgehoben."""
    m, n = M.shape
    hi_r, hi_c = set(rows), set(cols)
    z = np.zeros((m, n))
    for i in range(m):
        for j in range(n):
            highlighted = i in hi_r and j in hi_c
            z[i, j] = 3 if highlighted and M[i, j] else 2 if highlighted else 1 if M[i, j] else 0
    scale = [[0.0, C.COLOR_EMPTY], [0.25, C.COLOR_EMPTY], [0.25, "#9bbdb8"], [0.5, "#9bbdb8"], [0.5, "#f6dcc0"], [0.75, "#f6dcc0"],
             [0.75, C.COLOR_WITNESS], [1.0, C.COLOR_WITNESS]]
    heat = go.Heatmap(z=z, x=[f"{col_prefix}{j}" for j in range(n)], y=[f"{row_prefix}{i}" for i in range(m)], colorscale=scale,
                      zmin=-0.5, zmax=3.5, showscale=False, xgap=1, ygap=1, customdata=M,
                      hovertemplate="%{y}, %{x}: %{customdata}<extra></extra>")
    fig = go.Figure(heat)
    if m <= TEXT_LIMIT and n <= TEXT_LIMIT:
        for i in range(m):
            for j in range(n):
                fig.add_annotation(x=f"{col_prefix}{j}", y=f"{row_prefix}{i}", text=str(int(M[i, j])), showarrow=False,
                                   font=dict(size=12, color="#1b1b1b"))
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_xaxes(type="category", side="top")
    fig.update_layout(height=max(200, 70 + 24 * min(m, 24)), margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def circle_positions(n: int) -> list[tuple[float, float]]:
    """Knotenlagen auf einem Kreis, Knoten 0 oben, im Uhrzeigersinn (deterministisch)."""
    return [(math.sin(2 * math.pi * i / n), math.cos(2 * math.pi * i / n)) for i in range(n)]


def build_graph(positions, edges, labels=None, edge_labels=None, directed=False, dashed=(), height=300):
    """Graph mit festen Knotenlagen. `dashed` = Indizes gestrichelter Kanten; `edge_labels` als Anmerkungen mit hellem Grund."""
    fig = go.Figure()
    for k, (u, v) in enumerate(edges):
        x0, y0 = positions[u]
        x1, y1 = positions[v]
        style = "dash" if k in dashed else "solid"
        color = C.COLOR_WITNESS if k in dashed else C.COLOR_COVER
        if directed:
            fig.add_annotation(x=x0 + 0.86 * (x1 - x0), y=y0 + 0.86 * (y1 - y0), ax=x0 + 0.12 * (x1 - x0), ay=y0 + 0.12 * (y1 - y0),
                               xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=3, arrowwidth=2 if k not in dashed else 1.5,
                               arrowcolor=color, text="")
            if k in dashed:
                fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", line=dict(color=color, width=1, dash=style),
                                         hoverinfo="skip", showlegend=False))
        else:
            fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", line=dict(color=color, width=3, dash=style),
                                     hoverinfo="skip", showlegend=False))
        if edge_labels is not None:
            fig.add_annotation(x=(x0 + x1) / 2, y=(y0 + y1) / 2, text=edge_labels[k], showarrow=False,
                               bgcolor="rgba(255,255,255,0.9)", font=dict(color="#1b1b1b", size=12))
    names = labels or [str(i) for i in range(len(positions))]
    fig.add_trace(go.Scatter(x=[p[0] for p in positions], y=[p[1] for p in positions], mode="markers", showlegend=False,
                             marker=dict(size=30, color="#ffffff", line=dict(color=C.COLOR_COVER, width=2)), hoverinfo="skip"))
    for (x, y), name in zip(positions, names):
        fig.add_annotation(x=x, y=y, text=name, showarrow=False, font=dict(color="#1b1b1b", size=13))
    fig.update_xaxes(visible=False, range=[-1.35, 1.35])
    fig.update_yaxes(visible=False, range=[-1.3, 1.3])
    fig.update_layout(height=height, margin=dict(l=5, r=5, t=5, b=5), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)
