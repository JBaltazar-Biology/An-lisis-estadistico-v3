"""
MÓDULO: histogram_module.py
------------------------------
Histograma con curva normal superpuesta + caja de bigotes horizontal,
y prueba de Grubbs (iterativa, un atípico a la vez) para datos extremos.
Independiente: solo necesita un arreglo/serie de valores numéricos.
"""

import numpy as np
import pandas as pd
from scipy import stats
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def grubbs_test(data, alpha=0.05):
    """
    Prueba de Grubbs iterativa para detección de valores atípicos.
    Retorna una lista de dicts: {valor, indice_original, G_calculado, G_critico}.
    Se detiene cuando el punto más extremo restante ya no es significativo.
    """
    s = pd.Series(data).dropna().astype(float).reset_index(drop=True)
    original_index = s.index.tolist()
    work = s.copy()
    outliers = []

    while len(work) > 2:
        n = len(work)
        mean, sd = work.mean(), work.std(ddof=1)
        if sd == 0:
            break
        abs_dev = (work - mean).abs()
        idx_max = abs_dev.idxmax()
        G_calc = abs_dev.loc[idx_max] / sd

        t_crit = stats.t.ppf(1 - alpha / (2 * n), n - 2)
        G_crit = ((n - 1) / np.sqrt(n)) * np.sqrt(t_crit ** 2 / (n - 2 + t_crit ** 2))

        if G_calc > G_crit:
            outliers.append({
                "valor": work.loc[idx_max],
                "indice_original": idx_max,
                "G_calculado": round(G_calc, 4),
                "G_critico": round(G_crit, 4),
            })
            work = work.drop(idx_max)
        else:
            break

    return outliers


def plot_histogram_normal_box(data, bins=None, nombre_variable="Variable"):
    """Histograma + curva normal ajustada (panel superior) y caja de bigotes horizontal (panel inferior)."""
    s = pd.Series(data).dropna().astype(float)
    mean, sd = s.mean(), s.std(ddof=1)
    outliers = grubbs_test(s)
    outlier_vals = [o["valor"] for o in outliers]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                         row_heights=[0.75, 0.25], vertical_spacing=0.04)

    fig.add_trace(go.Histogram(x=s, histnorm="probability density", name="Frecuencia",
                                marker_color="#7fb3d5", opacity=0.75, nbinsx=bins), row=1, col=1)

    x_range = np.linspace(s.min() - sd, s.max() + sd, 300)
    y_norm = stats.norm.pdf(x_range, mean, sd)
    fig.add_trace(go.Scatter(x=x_range, y=y_norm, mode="lines", name="Curva normal",
                              line=dict(color="darkred", width=2)), row=1, col=1)

    fig.add_trace(go.Box(x=s, name="Distribución", boxpoints="outliers",
                          marker_color="#1f77b4", line_color="#1f77b4"), row=2, col=1)

    if outlier_vals:
        fig.add_trace(go.Scatter(x=outlier_vals, y=[0] * len(outlier_vals), mode="markers",
                                  marker=dict(color="red", size=11, symbol="x"),
                                  name="Atípico (Grubbs)"), row=2, col=1)

    fig.update_layout(title=f"Histograma y distribución — {nombre_variable}",
                       template="plotly_white", showlegend=True, height=560)
    fig.update_yaxes(title_text="Densidad", row=1, col=1)
    fig.update_xaxes(title_text=nombre_variable, row=2, col=1)

    return fig, outliers
