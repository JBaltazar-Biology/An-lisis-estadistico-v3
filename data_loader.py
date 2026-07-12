"""
MÓDULO: data_loader.py
-----------------------
Carga del archivo Excel (hojas DATOS y ESPECIFICACION) y limpieza de datos.
Este módulo es independiente: puede editarse sin afectar el resto del dashboard,
siempre que conserve las funciones load_excel() y clean_column().
"""

import pandas as pd
import numpy as np


def load_excel(file_path, sheet_datos="DATOS", sheet_spec="ESPECIFICACION"):
    """
    Carga las hojas DATOS y ESPECIFICACION de un archivo Excel.

    Estructura esperada:
      - Hoja DATOS: fila 1 = encabezados, fila 2 en adelante = datos (puede haber "n.a.")
      - Hoja ESPECIFICACION: fila 1 = encabezados (mismos nombres que en DATOS),
                              fila 2 = unidades, fila 3 = límite inferior (LIE),
                              fila 4 = límite superior (LSE)

    Retorna:
        df_datos  : DataFrame con los datos crudos (los "n.a." se convierten en NaN)
        spec_dict : {columna: {"unidad":..., "LSL":..., "USL":...}}
    """
    df_datos = pd.read_excel(file_path, sheet_name=sheet_datos, header=0)
    df_spec_raw = pd.read_excel(file_path, sheet_name=sheet_spec, header=0)

    # Cualquier variante de "n.a." (N.A., n.a, NA, etc.) -> NaN
    df_datos = df_datos.replace(to_replace=r'(?i)^\s*n\.?\s*a\.?\s*$', value=np.nan, regex=True)

    spec_dict = {}
    for col in df_spec_raw.columns:
        try:
            unidad = df_spec_raw[col].iloc[0]
            lsl = pd.to_numeric(df_spec_raw[col].iloc[1], errors="coerce")
            usl = pd.to_numeric(df_spec_raw[col].iloc[2], errors="coerce")
        except IndexError:
            unidad, lsl, usl = None, np.nan, np.nan
        spec_dict[col] = {"unidad": unidad, "LSL": lsl, "USL": usl}

    return df_datos, spec_dict


def clean_column(series, method="omitir"):
    """
    Limpia una columna numérica según el método elegido.

    method:
        "omitir"  -> elimina los registros vacíos (NaN)
        "media"   -> rellena los vacíos con la media de la columna
        "mediana" -> rellena los vacíos con la mediana de la columna
        "ignorar" -> conserva los NaN tal cual (cada cálculo los excluye automáticamente)
    """
    s = pd.to_numeric(series, errors="coerce")

    if method == "omitir":
        return s.dropna().reset_index(drop=True)
    elif method == "media":
        return s.fillna(s.mean())
    elif method == "mediana":
        return s.fillna(s.median())
    elif method == "ignorar":
        return s
    else:
        raise ValueError("method debe ser: 'omitir', 'media', 'mediana' o 'ignorar'")
