"""
MÓDULO: capability_module.py
-------------------------------
Índices de capacidad (Cp, Cpk corto plazo / Pp, Ppk largo plazo), gráfica de
distribución normal con límites de especificación, y pruebas t (1 muestra o
pareada) para comparar contra un valor de referencia u otra columna.
Independiente: solo requiere la serie de datos y, opcionalmente, LIE/LSE.
"""

import numpy as np
import pandas as pd
from scipy import stats
import plotly.graph_objects as go


def estimar_sigma_within(data):
    """
    Estimación de sigma de corto plazo ('within') mediante rango móvil,
    apropiado para datos individuales (no agrupados en subgrupos racionales).
    sigma_within = MR_promedio / d2 (d2=1.128 para rangos móviles de 2 puntos)
    """
    arr = pd.Series(data).dropna().astype(float).values
    if len(arr) < 2:
        return np.nan
    mr_bar = np.abs(np.diff(arr)).mean()
    d2 = 1.128
    return mr_bar / d2


def capability_indices(data, lsl=None, usl=None):
    """
    Calcula Cp/Cpk (con sigma 'within', corto plazo) y Pp/Ppk (con sigma
    muestral total, largo plazo). Si solo hay un límite de especificación,
    retorna únicamente el índice unilateral correspondiente.
    """
    s = pd.Series(data).dropna().astype(float)
    mean = s.mean()
    sigma_overall = s.std(ddof=1)
    sigma_within = estimar_sigma_within(s)

    result = {
        "Media": mean,
        "Sigma corto plazo (within)": sigma_within,
        "Sigma largo plazo (overall)": sigma_overall,
    }

    lsl_ok = lsl is not None and not pd.isna(lsl)
    usl_ok = usl is not None and not pd.isna(usl)

    if lsl_ok and usl_ok:
        cp = (usl - lsl) / (6 * sigma_within) if sigma_within else np.nan
        pp = (usl - lsl) / (6 * sigma_overall) if sigma_overall else np.nan
        cpu = (usl - mean) / (3 * sigma_within) if sigma_within else np.nan
        cpl = (mean - lsl) / (3 * sigma_within) if sigma_within else np.nan
        ppu = (usl - mean) / (3 * sigma_overall) if sigma_overall else np.nan
        ppl = (mean - lsl) / (3 * sigma_overall) if sigma_overall else np.nan
        result.update({"Cp": cp, "Cpk": min(cpu, cpl), "Pp": pp, "Ppk": min(ppu, ppl)})
    elif usl_ok:
        result["Cpk (superior)"] = (usl - mean) / (3 * sigma_within) if sigma_within else np.nan
        result["Ppk (superior)"] = (usl - mean) / (3 * sigma_overall) if sigma_overall else np.nan
    elif lsl_ok:
        result["Cpk (inferior)"] = (mean - lsl) / (3 * sigma_within) if sigma_within else np.nan
        result["Ppk (inferior)"] = (mean - lsl) / (3 * sigma_overall) if sigma_overall else np.nan

    return result


def plot_capability(data, lsl=None, usl=None, target=None, nombre_variable="Variable"):
    """Histograma + curva normal ajustada con líneas de LIE, LSE, objetivo y media."""
    s = pd.Series(data).dropna().astype(float)
    mean, sd = s.mean(), s.std(ddof=1)

    candidatos_min = [s.min()]
    candidatos_max = [s.max()]
    if lsl is not None and not pd.isna(lsl):
        candidatos_min.append(lsl)
    if usl is not None and not pd.isna(usl):
        candidatos_max.append(usl)

    x_range = np.linspace(min(candidatos_min) - sd, max(candidatos_max) + sd, 400)
    y_norm = stats.norm.pdf(x_range, mean, sd)

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=s, histnorm="probability density", name="Datos",
                                marker_color="#a9cce3", opacity=0.6))
    fig.add_trace(go.Scatter(x=x_range, y=y_norm, mode="lines", name="Distribución normal ajustada",
                              line=dict(color="navy", width=2)))
    fig.add_vline(x=mean, line=dict(color="green", dash="dash"), annotation_text="Media")

    if lsl is not None and not pd.isna(lsl):
        fig.add_vline(x=lsl, line=dict(color="red", width=2), annotation_text="LIE")
    if usl is not None and not pd.isna(usl):
        fig.add_vline(x=usl, line=dict(color="red", width=2), annotation_text="LSE")
    if target is not None and not pd.isna(target):
        fig.add_vline(x=target, line=dict(color="purple", dash="dot"), annotation_text="Objetivo")

    fig.update_layout(title=f"Distribución y capacidad del proceso — {nombre_variable}",
                       template="plotly_white", xaxis_title=nombre_variable,
                       yaxis_title="Densidad", height=480)
    return fig


def comparar_columnas(data1, data2=None, tipo="1 muestra", mu0=0.0, alpha=0.05):
    """
    tipo="1 muestra": prueba t de una muestra contra el valor de referencia mu0.
    tipo="pareada": prueba t pareada entre data1 y data2 (se recorta al mínimo n común).
    """
    s1 = pd.Series(data1).dropna().astype(float)

    if tipo == "1 muestra":
        t_stat, p_val = stats.ttest_1samp(s1, popmean=mu0)
        n = len(s1)
        texto = (f"Prueba t de una muestra (n={n}): t={t_stat:.4f}, p-valor={p_val:.4f}. "
                 f"{'No hay' if p_val > alpha else 'Hay'} evidencia significativa de diferencia "
                 f"respecto al valor de referencia {mu0} (α={alpha}).")
    elif tipo == "pareada":
        s2 = pd.Series(data2).dropna().astype(float)
        n = min(len(s1), len(s2))
        t_stat, p_val = stats.ttest_rel(s1.iloc[:n], s2.iloc[:n])
        texto = (f"Prueba t pareada (n={n} pares): t={t_stat:.4f}, p-valor={p_val:.4f}. "
                 f"{'No hay' if p_val > alpha else 'Hay'} evidencia significativa de diferencia "
                 f"entre las dos columnas comparadas (α={alpha}).")
    else:
        raise ValueError("tipo debe ser '1 muestra' o 'pareada'")

    return {"t": t_stat, "p_valor": p_val, "texto": texto}
