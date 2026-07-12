"""
app.py — Dashboard CPV (Verificación Continua del Proceso)
-------------------------------------------------------------
Integra los módulos:
  modules/data_loader.py      -> carga y limpieza
  modules/stats_module.py     -> estadística descriptiva + redacción
  modules/control_chart.py    -> gráfica de control + reglas de Nelson
  modules/histogram_module.py -> histograma + normal + Grubbs
  modules/capability_module.py-> Cp/Cpk/Pp/Ppk + pruebas t

Cada sección vive en su propia pestaña y solo depende de funciones públicas
de su módulo, por lo que se puede editar cada bloque sin romper los demás.
"""

import streamlit as st
import pandas as pd
import numpy as np

from modules.data_loader import load_excel, clean_column
from modules.stats_module import descriptive_stats, interpretar_estadisticos, test_normalidad
from modules.control_chart import plot_control_chart
from modules.histogram_module import plot_histogram_normal_box
from modules.capability_module import capability_indices, plot_capability, comparar_columnas

st.set_page_config(page_title="Dashboard CPV", layout="wide")
st.title("📊 Dashboard de Verificación Continua del Proceso (CPV)")
st.caption("Estadística descriptiva · Gráfica de control (Nelson) · Histograma/Grubbs · Capacidad (Cp/Cpk/Pp/Ppk)")

# ------------------------------------------------------------------
# 1) CARGA DEL ARCHIVO
# ------------------------------------------------------------------
st.sidebar.header("1. Cargar archivo")
archivo = st.sidebar.file_uploader("Excel con hojas 'DATOS' y 'ESPECIFICACION'", type=["xlsx"])

if archivo is None:
    st.info("⬆️ Sube un archivo Excel con las hojas **DATOS** y **ESPECIFICACION** para comenzar. "
            "También puedes usar el archivo de ejemplo `datos_ejemplo_cpv.xlsx` para probar el dashboard.")
    st.stop()

df_datos, spec_dict = load_excel(archivo)
columnas = list(df_datos.columns)

# ------------------------------------------------------------------
# 2) LIMPIEZA DE DATOS
# ------------------------------------------------------------------
st.sidebar.header("2. Limpieza de datos")
metodo_limpieza = st.sidebar.selectbox(
    "Tratamiento de valores faltantes (n.a.)",
    options=["omitir", "media", "mediana", "ignorar"],
    help=("omitir: elimina filas vacías | media/mediana: rellena con ese valor | "
          "ignorar: conserva NaN (se excluyen automáticamente en cada cálculo)")
)

# ------------------------------------------------------------------
# 3) SELECCIÓN DE VARIABLE
# ------------------------------------------------------------------
st.sidebar.header("3. Variable a analizar")
columna = st.sidebar.selectbox("Variable principal", columnas)
columna_comparar = st.sidebar.selectbox("Variable de comparación (opcional, para t pareada)",
                                         options=["(ninguna)"] + columnas)

serie = clean_column(df_datos[columna], method=metodo_limpieza)
spec = spec_dict.get(columna, {"unidad": None, "LSL": np.nan, "USL": np.nan})

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Estadística descriptiva",
    "🛡️ Gráfica de control",
    "📊 Histograma y atípicos",
    "🎯 Capacidad del proceso",
])

# ==================================================================
# TAB 1 — ESTADÍSTICA DESCRIPTIVA
# ==================================================================
with tab1:
    st.subheader(f"Estadística descriptiva — {columna}")
    stats_dict = descriptive_stats(serie)

    if stats_dict is None:
        st.warning("No hay suficientes datos numéricos para calcular estadísticos.")
    else:
        df_stats = pd.DataFrame([stats_dict]).T.rename(columns={0: "Valor"})
        st.dataframe(df_stats.style.format("{:.4f}"), use_container_width=True)

        st.markdown("**Redacción automática**")
        st.info(interpretar_estadisticos(stats_dict, nombre=columna))

        normalidad = test_normalidad(serie)
        if normalidad:
            st.markdown("**Prueba de normalidad**")
            (st.success if normalidad["es_normal"] else st.warning)(normalidad["texto"])

# ==================================================================
# TAB 2 — GRÁFICA DE CONTROL
# ==================================================================
with tab2:
    st.subheader(f"Gráfica de control — {columna}")
    c1, c2, c3 = st.columns(3)
    with c1:
        usar_media_teorica = st.checkbox("Media teórica / objetivo")
        media_teorica = st.number_input("Valor", value=float(serie.mean()), key="media_t") if usar_media_teorica else None
    with c2:
        usar_alerta = st.checkbox("Límites de alerta (±2σ)")
    with c3:
        reglas = st.multiselect("Pruebas de Nelson", options=list(range(1, 9)), default=[1])

    mean_ctrl, sigma_ctrl = serie.mean(), serie.std(ddof=1)
    warning_limits = (mean_ctrl - 2 * sigma_ctrl, mean_ctrl + 2 * sigma_ctrl) if usar_alerta else None

    fig_ctrl, violaciones = plot_control_chart(
        serie.values, mean=mean_ctrl, sigma=sigma_ctrl,
        theoretical_mean=media_teorica, warning_limits=warning_limits,
        reglas_activas=reglas, titulo=f"Gráfica de control — {columna}"
    )
    st.plotly_chart(fig_ctrl, use_container_width=True)

    if violaciones:
        st.markdown("**Resumen de violaciones**")
        for r, info in violaciones.items():
            puntos = [i + 1 for i in info["indices"]]
            if puntos:
                st.warning(f"Regla {r} — {info['nombre']}: puntos {puntos}")
            else:
                st.success(f"Regla {r} — {info['nombre']}: sin violaciones")

# ==================================================================
# TAB 3 — HISTOGRAMA Y ATÍPICOS (GRUBBS)
# ==================================================================
with tab3:
    st.subheader(f"Histograma, normalidad y atípicos — {columna}")
    fig_hist, outliers = plot_histogram_normal_box(serie, nombre_variable=columna)
    st.plotly_chart(fig_hist, use_container_width=True)

    if outliers:
        st.warning(f"Se detectaron {len(outliers)} valor(es) atípico(s) (prueba de Grubbs):")
        st.dataframe(pd.DataFrame(outliers), use_container_width=True)
    else:
        st.success("No se detectaron valores atípicos significativos (prueba de Grubbs).")

# ==================================================================
# TAB 4 — CAPACIDAD DEL PROCESO
# ==================================================================
with tab4:
    st.subheader(f"Capacidad del proceso — {columna}")
    st.caption(f"Unidad: {spec.get('unidad', 'N/D')} | LIE (hoja ESPECIFICACION): {spec.get('LSL')} | "
               f"LSE (hoja ESPECIFICACION): {spec.get('USL')}")

    c4, c5 = st.columns(2)
    with c4:
        lsl_input = st.number_input("LIE", value=float(spec["LSL"]) if pd.notna(spec["LSL"]) else 0.0)
    with c5:
        usl_input = st.number_input("LSE", value=float(spec["USL"]) if pd.notna(spec["USL"]) else 0.0)

    indices = capability_indices(serie, lsl=lsl_input, usl=usl_input)
    st.dataframe(pd.DataFrame([indices]).T.rename(columns={0: "Valor"}).style.format("{:.4f}"),
                 use_container_width=True)

    fig_cap = plot_capability(serie, lsl=lsl_input, usl=usl_input, nombre_variable=columna)
    st.plotly_chart(fig_cap, use_container_width=True)

    st.markdown("---")
    st.markdown("**Comparación estadística (prueba t)**")
    if columna_comparar != "(ninguna)":
        serie2 = clean_column(df_datos[columna_comparar], method=metodo_limpieza)
        resultado_t = comparar_columnas(serie, serie2, tipo="pareada")
        st.info(resultado_t["texto"])
    else:
        mu0 = st.number_input("Valor de referencia (μ₀) para t de 1 muestra", value=float(serie.mean()))
        resultado_t = comparar_columnas(serie, tipo="1 muestra", mu0=mu0)
        st.info(resultado_t["texto"])
