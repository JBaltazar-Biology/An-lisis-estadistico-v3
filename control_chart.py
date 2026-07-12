"""
MÓDULO: control_chart.py
--------------------------
Gráfica de control (tipo I-MR para datos individuales) con:
  - Media y límites ±3σ
  - Línea de media teórica/objetivo opcional
  - Límites de alerta opcionales (p.ej. ±2σ)
  - Las 8 reglas de Nelson, seleccionables de forma independiente

Es independiente del resto de módulos: solo recibe un arreglo de valores.
"""

import numpy as np
import plotly.graph_objects as go


# ---------- Reglas de Nelson (cada una retorna los índices que violan la regla) ----------

def nelson_rule_1(data, mean, sigma):
    """Regla 1: un punto más allá de ±3σ."""
    upper, lower = mean + 3 * sigma, mean - 3 * sigma
    return np.where((data > upper) | (data < lower))[0].tolist()


def nelson_rule_2(data, mean, n_points=9):
    """Regla 2: 9 puntos consecutivos del mismo lado de la media."""
    side = np.sign(data - mean)
    side[side == 0] = 1
    idx, count = [], 1
    for i in range(1, len(side)):
        count = count + 1 if side[i] == side[i - 1] else 1
        if count >= n_points:
            idx.extend(range(i - n_points + 1, i + 1))
    return sorted(set(idx))


def nelson_rule_3(data, n_points=6):
    """Regla 3: 6 puntos consecutivos en tendencia continua (ascendente o descendente)."""
    diffs = np.sign(np.diff(data))
    idx, count = [], 1
    for i in range(1, len(diffs)):
        count = count + 1 if (diffs[i] == diffs[i - 1] and diffs[i] != 0) else 1
        if count >= n_points - 1:
            idx.extend(range(i - (n_points - 2), i + 2))
    return sorted(set(j for j in idx if 0 <= j < len(data)))


def nelson_rule_4(data, n_points=14):
    """Regla 4: 14 puntos consecutivos alternando arriba/abajo."""
    diffs = np.sign(np.diff(data))
    idx, count = [], 1
    for i in range(1, len(diffs)):
        count = count + 1 if (diffs[i] != 0 and diffs[i] != diffs[i - 1]) else 1
        if count >= n_points - 1:
            idx.extend(range(i - (n_points - 2), i + 2))
    return sorted(set(j for j in idx if 0 <= j < len(data)))


def nelson_rule_5(data, mean, sigma, k=2, of=3, need=2):
    """Regla 5: 2 de 3 puntos consecutivos más allá de 2σ, en el mismo lado."""
    idx = []
    upper, lower = mean + k * sigma, mean - k * sigma
    for i in range(of - 1, len(data)):
        window = data[i - of + 1: i + 1]
        if np.sum(window > upper) >= need or np.sum(window < lower) >= need:
            idx.extend(range(i - of + 1, i + 1))
    return sorted(set(idx))


def nelson_rule_6(data, mean, sigma, k=1, of=5, need=4):
    """Regla 6: 4 de 5 puntos consecutivos más allá de 1σ, en el mismo lado."""
    idx = []
    upper, lower = mean + k * sigma, mean - k * sigma
    for i in range(of - 1, len(data)):
        window = data[i - of + 1: i + 1]
        if np.sum(window > upper) >= need or np.sum(window < lower) >= need:
            idx.extend(range(i - of + 1, i + 1))
    return sorted(set(idx))


def nelson_rule_7(data, mean, sigma, n_points=15):
    """Regla 7: 15 puntos consecutivos dentro de ±1σ (estratificación)."""
    within = (data > mean - sigma) & (data < mean + sigma)
    idx, count = [], 0
    for i in range(len(within)):
        count = count + 1 if within[i] else 0
        if count >= n_points:
            idx.extend(range(i - n_points + 1, i + 1))
    return sorted(set(idx))


def nelson_rule_8(data, mean, sigma, n_points=8):
    """Regla 8: 8 puntos consecutivos fuera de ±1σ, con puntos en ambos lados (mezcla)."""
    outside = (data > mean + sigma) | (data < mean - sigma)
    idx = []
    for i in range(n_points - 1, len(data)):
        w_out = outside[i - n_points + 1: i + 1]
        w_dat = data[i - n_points + 1: i + 1]
        if np.all(w_out) and np.any(w_dat > mean) and np.any(w_dat < mean):
            idx.extend(range(i - n_points + 1, i + 1))
    return sorted(set(idx))


NELSON_FUNCS = {
    1: "Punto fuera de ±3σ",
    2: "9 puntos del mismo lado de la media",
    3: "6 puntos en tendencia continua",
    4: "14 puntos alternando",
    5: "2 de 3 puntos más allá de 2σ",
    6: "4 de 5 puntos más allá de 1σ",
    7: "15 puntos dentro de 1σ (estratificación)",
    8: "8 puntos fuera de 1σ en ambos lados (mezcla)",
}


def evaluar_nelson(data, mean, sigma, reglas_activas):
    """Evalúa únicamente las reglas seleccionadas en reglas_activas (lista de enteros 1..8)."""
    data = np.asarray(data, dtype=float)
    resultados = {}
    for r in reglas_activas:
        if r == 1:
            idx = nelson_rule_1(data, mean, sigma)
        elif r == 2:
            idx = nelson_rule_2(data, mean)
        elif r == 3:
            idx = nelson_rule_3(data)
        elif r == 4:
            idx = nelson_rule_4(data)
        elif r == 5:
            idx = nelson_rule_5(data, mean, sigma)
        elif r == 6:
            idx = nelson_rule_6(data, mean, sigma)
        elif r == 7:
            idx = nelson_rule_7(data, mean, sigma)
        elif r == 8:
            idx = nelson_rule_8(data, mean, sigma)
        else:
            continue
        resultados[r] = {"nombre": NELSON_FUNCS[r], "indices": idx}
    return resultados


def plot_control_chart(data, mean=None, sigma=None, theoretical_mean=None,
                        warning_limits=None, reglas_activas=None,
                        titulo="Gráfica de Control"):
    """
    data: arreglo de valores en orden secuencial.
    mean, sigma: si se omiten, se calculan a partir de los datos.
    theoretical_mean: línea de media teórica/objetivo (opcional).
    warning_limits: tupla (límite_alerta_inferior, límite_alerta_superior) (opcional).
    reglas_activas: lista de enteros 1..8 con las reglas de Nelson a resaltar.
    """
    data = np.asarray(data, dtype=float)
    x = np.arange(1, len(data) + 1)
    mean = np.nanmean(data) if mean is None else mean
    sigma = np.nanstd(data, ddof=1) if sigma is None else sigma
    ucl, lcl = mean + 3 * sigma, mean - 3 * sigma

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=data, mode="lines+markers", name="Datos",
                              line=dict(color="#1f77b4"), marker=dict(size=6)))
    fig.add_hline(y=mean, line=dict(color="green", dash="dash"), annotation_text="Media")
    fig.add_hline(y=ucl, line=dict(color="red"), annotation_text="LCS (+3σ)")
    fig.add_hline(y=lcl, line=dict(color="red"), annotation_text="LCI (-3σ)")

    if theoretical_mean is not None:
        fig.add_hline(y=theoretical_mean, line=dict(color="purple", dash="dot"),
                      annotation_text="Media teórica")

    if warning_limits is not None:
        lai, las = warning_limits
        fig.add_hline(y=las, line=dict(color="orange", dash="dashdot"), annotation_text="Alerta superior")
        fig.add_hline(y=lai, line=dict(color="orange", dash="dashdot"), annotation_text="Alerta inferior")

    resultados = {}
    if reglas_activas:
        resultados = evaluar_nelson(data, mean, sigma, reglas_activas)
        colores = ["crimson", "darkorange", "magenta", "brown", "teal", "olive", "navy", "gray"]
        for i, (r, info) in enumerate(resultados.items()):
            if info["indices"]:
                fig.add_trace(go.Scatter(
                    x=x[info["indices"]], y=data[info["indices"]], mode="markers",
                    marker=dict(size=12, symbol="circle-open", color=colores[i % len(colores)], line=dict(width=2)),
                    name=f"Regla {r}: {info['nombre']}"
                ))

    fig.update_layout(title=titulo, xaxis_title="Observación", yaxis_title="Valor",
                       template="plotly_white", hovermode="x unified", height=480)
    return fig, resultados
