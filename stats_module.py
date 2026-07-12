"""
MÓDULO: stats_module.py
------------------------
Estadística descriptiva, prueba de normalidad y redacción automática de
interpretación. Independiente del resto: solo requiere un pandas.Series numérico.
"""

import numpy as np
import pandas as pd
from scipy import stats


def descriptive_stats(series):
    """Calcula media, desviación estándar, CV, asimetría, curtosis, mínimo y máximo."""
    s = pd.Series(series).dropna().astype(float)
    n = len(s)
    if n == 0:
        return None

    media = s.mean()
    sd = s.std(ddof=1) if n > 1 else np.nan
    cv = (sd / media * 100) if media != 0 and not np.isnan(sd) else np.nan
    asimetria = stats.skew(s, bias=False) if n > 2 else np.nan
    curtosis = stats.kurtosis(s, bias=False) if n > 3 else np.nan

    return {
        "n": n,
        "Media": media,
        "Desv. Estándar": sd,
        "CV (%)": cv,
        "Asimetría": asimetria,
        "Curtosis (exceso)": curtosis,
        "Mínimo": s.min(),
        "Máximo": s.max(),
    }


def test_normalidad(series, alpha=0.05):
    """Prueba de Shapiro-Wilk. Recomendada para n entre 3 y ~5000."""
    s = pd.Series(series).dropna().astype(float)
    if len(s) < 3:
        return None
    stat, p = stats.shapiro(s)
    es_normal = p > alpha
    texto = (f"Prueba de Shapiro-Wilk: W={stat:.4f}, p-valor={p:.4f}. "
             f"{'No se rechaza' if es_normal else 'Se rechaza'} la hipótesis de "
             f"normalidad de los datos (α={alpha}).")
    return {"estadistico": stat, "p_valor": p, "es_normal": es_normal, "texto": texto}


def interpretar_estadisticos(stats_dict, nombre="la variable"):
    """
    Genera una redacción automática a partir del diccionario producido por
    descriptive_stats(). Los umbrales de CV/asimetría/curtosis son heurísticas
    de uso común y pueden ajustarse según el criterio del analista.
    """
    if stats_dict is None:
        return f"No hay datos suficientes para interpretar {nombre}."

    n = stats_dict["n"]
    media = stats_dict["Media"]
    sd = stats_dict["Desv. Estándar"]
    cv = stats_dict["CV (%)"]
    asim = stats_dict["Asimetría"]
    curt = stats_dict["Curtosis (exceso)"]

    frases = [
        f"Se analizaron n={n} valores de {nombre}, con una media de {media:.4f} "
        f"y una desviación estándar de {sd:.4f}."
    ]

    if not np.isnan(cv):
        if cv < 5:
            frases.append(f"El coeficiente de variación ({cv:.2f}%) indica una dispersión muy baja respecto a la media (alta repetibilidad).")
        elif cv < 15:
            frases.append(f"El coeficiente de variación ({cv:.2f}%) indica una dispersión baja a moderada.")
        elif cv < 30:
            frases.append(f"El coeficiente de variación ({cv:.2f}%) sugiere una dispersión considerable; conviene revisar la variabilidad del proceso.")
        else:
            frases.append(f"El coeficiente de variación ({cv:.2f}%) es elevado, lo que sugiere alta variabilidad o posible heterogeneidad en los datos.")

    if not np.isnan(asim):
        if abs(asim) < 0.5:
            frases.append("La distribución es aproximadamente simétrica (asimetría cercana a 0).")
        elif asim >= 0.5:
            frases.append(f"La distribución presenta asimetría positiva ({asim:.3f}), con cola hacia valores altos.")
        else:
            frases.append(f"La distribución presenta asimetría negativa ({asim:.3f}), con cola hacia valores bajos.")

    if not np.isnan(curt):
        if abs(curt) < 0.5:
            frases.append("La curtosis es similar a la de una distribución normal (mesocúrtica).")
        elif curt >= 0.5:
            frases.append(f"La curtosis ({curt:.3f}) indica una distribución leptocúrtica (más apuntada y colas más pesadas que la normal).")
        else:
            frases.append(f"La curtosis ({curt:.3f}) indica una distribución platicúrtica (más plana que la normal).")

    return " ".join(frases)


def stats_table(dict_series):
    """dict_series: {nombre_columna: pd.Series} -> DataFrame resumen para varias columnas a la vez."""
    rows = {name: descriptive_stats(s) for name, s in dict_series.items()}
    return pd.DataFrame(rows).T
