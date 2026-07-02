import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# =========================================================
# CONFIGURACIÓN DE LA PÁGINA
# =========================================================
st.set_page_config(
    page_title="Dashboard Salud - Big Data",
    page_icon="📊",
    layout="wide"
)

# =========================================================
# CARGA DE DATOS (Mantenemos el estado de la sesión)
# =========================================================
@st.cache_data
def cargar_datos():
    # Carga el archivo CSV de salud
    return pd.read_csv("healthcare_dataset.csv")

df = cargar_datos()

# =========================================================
# MENÚ DE NAVEGACIÓN LATERAL
# =========================================================
st.sidebar.markdown("📌 **Menú de Navegación**")
menu = st.sidebar.selectbox(
    "Selecciona una sección:",
    ["📁 Exploración de Datos", "🔄 Transformación de Datos", "📊 Visualización", "📋 Dataset Final"]
)

# =========================================================
# 📁 EXPLORACIÓN DE DATOS
# =========================================================
if menu == "📁 Exploración de Datos":
    st.title("📊 Dashboard de Datos de Salud de Pacientes")
    st.header("Exploración de Datos")
    
    st.subheader("Vista general del dataset original")
    st.dataframe(df)
    
    st.subheader("Información estadística básica")
    st.write(df.describe())
    
    st.subheader("Control de valores nulos")
    st.write(df.isnull().sum())

# =========================================================
# 🔄 TRANSFORMACIÓN DE DATOS (¡Con el renombrado integrado!)
# =========================================================
elif menu == "🔄 Transformación de Datos":
    st.title("🔄 Transformación de Datos")
    st.header("Procesamiento y Limpieza")

    # Copia del dataframe original para transformaciones
    df_t = df.copy()
    
    # 1. Tratamiento de nulos en Plan de Tratamiento
    df_t["Treatment_Plan"] = df_t["Treatment_Plan"].fillna("Sin Plan Asignado")

    # 2. 🏷️ RENOMBRAR COLUMNAS A ESPAÑOL
    columnas_nuevas = {
        "Patient_ID": "ID_Paciente",
        "Age": "Edad",
        "Gender": "Género",
        "Blood_Pressure": "Presión_Arterial",
        "Heart_Rate": "Frecuencia_Cardiaca",
        "Cholesterol_Level": "Nivel_Colesterol",
        "BMI": "IMC",
        "Diagnosis": "Diagnóstico",
        "Treatment_Plan": "Plan_Tratamiento",
        "Follow_Up_Date": "Fecha_Seguimiento"
    }
    df_t = df_t.rename(columns=columnas_nuevas)

    st.subheader("✅ Columnas renombradas con éxito")
    st.write("Nuevas columnas del dataset:", list(df_t.columns))

    # 3. Normalización del IMC (Usando el nuevo nombre 'IMC')
    df_t["IMC_norm"] = (
        (df_t["IMC"] - df_t["IMC"].min()) / 
        (df_t["IMC"].max() - df_t["IMC"].min())
    )

    # 4. Z-score del Nivel de Colesterol
    df_t["Colesterol_z"] = (
        (df_t["Nivel_Colesterol"] - df_t["Nivel_Colesterol"].mean()) / 
        df_t["Nivel_Colesterol"].std()
    )

    # 5. Transformación Logarítmica de la Presión Arterial
    df_t["Presion_log"] = np.log1p(df_t["Presión_Arterial"])

    # 6. Binning / Categorización del IMC
    df_t["Categoria_IMC"] = pd.cut(
        df_t["IMC"],
        bins=[0, 18.5, 25, 30, 100],
        labels=["Bajo peso", "Normal", "Sobrepeso", "Obesidad"]
    )

    # 7. Binning / Categorización de Edad
    df_t["Categoria_Edad"] = pd.cut(
        df_t["Edad"],
        bins=[0, 6, 12, 20, 25, 60, 200],
        labels=["Infancia", "Niñez", "Adolescencia", "Juventud", "Adultez", "Ancianidad"],
        right=False
    )

    st.subheader("Datos transformados y traducidos")
    st.dataframe(df_t)

    # Guardamos en el estado de la sesión para usarlo en otras pestañas
    st.session_state["df_t"] = df_t

# =========================================================
# 📊 VISUALIZACIÓN
# =========================================================
elif menu == "📊 Visualización":
    st.title("📊 Gráficos Estadísticos")
    
    if "df_t" in st.session_state:
        df_visualizar = st.session_state["df_t"]
        
        # Filtro interactivo en la barra lateral usando los nuevos nombres
        st.sidebar.subheader("Filtros de Gráficos")
        diagnosticos = df_visualizar["Diagnóstico"].unique()
        diag_seleccionado = st.sidebar.multiselect("Filtrar por Diagnóstico:", diagnosticos, default=diagnosticos)
        
        df_filtrado = df_visualizar[df_visualizar["Diagnóstico"].isin(diag_seleccionado)]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Distribución por Categorías de Edad")
            fig1 = px.histogram(df_filtrado, x="Categoria_Edad", color="Género", barmode="group", title="Pacientes por Etapa de Vida")
            st.plotly_chart(fig1, use_container_width=True)
            
        with col2:
            st.subheader("Relación Colesterol vs Frecuencia Cardíaca")
            fig2 = px.scatter(df_filtrado, x="Nivel_Colesterol", y="Frecuencia_Cardiaca", color="Diagnóstico", title="Dispersión de Indicadores")
            st.plotly_chart(fig2, use_container_width=True)
            
        st.subheader("Distribución del IMC de los Pacientes")
        fig3 = px.box(df_filtrado, x="Diagnóstico", y="IMC", color="Género", title="Diagrama de Caja del IMC por Patología")
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.warning("⚠️ Por favor, primero ingresa a la sección '🔄 Transformación de Datos' para procesar el dataset.")

# =========================================================
# 📋 DATASET FINAL
# =========================================================
elif menu == "📋 Dataset Final":
    st.title("📋 Descarga del Dataset Final")
    
    if "df_t" in st.session_state:
        df_final = st.session_state["df_t"]
        st.write("Este es el dataset procesado listo para exportación:")
        st.dataframe(df_final)
        
        # Botón para descargar en CSV
        csv = df_final.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Descargar Dataset Procesado (CSV)",
            data=csv,
            file_name="datos_salud_procesados.csv",
            mime="text/csv"
        )
    else:
        st.warning("⚠️ Por favor, primero ingresa a la sección '🔄 Transformación de Datos' para procesar el dataset.")