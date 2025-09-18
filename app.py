import streamlit as st
from transformers import pipeline
import pandas as pd
from typing import List

st.set_page_config(page_title="Zero‑Shot Text Classifier", page_icon="🧠", layout="centered")
st.title("🧠 Clasificador de Tópicos Flexible (Zero‑Shot)")
st.write(
    "Ingresa un **texto** y una lista de **etiquetas** (separadas por comas). "
    "El modelo *facebook/bart-large-mnli* estimará qué tan probable es que el texto trate de cada etiqueta."
)

# --- Sidebar configuration
st.sidebar.header("⚙️ Configuración")
MODEL_NAME = st.sidebar.selectbox(
    "Modelo",
    ["facebook/bart-large-mnli"],
    index=0,
    help="Modelo de Hugging Face para Zero‑Shot (NLI)."
)
MULTI_LABEL = st.sidebar.checkbox(
    "Permitir múltiples etiquetas verdaderas (multi‑label)", value=True,
    help="Si está activado, el modelo no fuerza que solo una etiqueta sea correcta."
)
TEMPLATE = st.sidebar.selectbox(
    "Plantilla de hipótesis",
    [
        "This text is about {}.",
        "Este texto es sobre {}.",
        "The topic of this text is {}."
    ],
    help="Frase que el modelo usa para evaluar cada etiqueta (NLI)."
)

# --- Cache model load so it happens only once
@st.cache_resource(show_spinner=True)
def load_classifier(model_name: str):
    # device_map="auto" is nice but requires accelerate; keep simple/portable
    clf = pipeline("zero-shot-classification", model=model_name)
    return clf

clf = load_classifier(MODEL_NAME)

# --- Inputs
example_text = (
    "El clásico terminó 3-1 con dos goles en el segundo tiempo. "
    "El técnico destacó el rendimiento del nuevo delantero."
)
text = st.text_area("Texto a analizar", value=example_text, height=160)
labels_str = st.text_input(
    "Etiquetas (separadas por comas)",
    value="sports, politics, technology, health, finance, entertainment",
)

# Helper to clean labels string -> list

def parse_labels(s: str) -> List[str]:
    labels = [t.strip() for t in s.split(",")]
    labels = [t for t in labels if t]
    return labels

if st.button("Clasificar", type="primary"):
    labels = parse_labels(labels_str)
    if not text or not labels:
        st.error("Por favor ingresa texto y al menos una etiqueta.")
        st.stop()

    with st.spinner("Clasificando…"):
        result = clf(
            text,
            candidate_labels=labels,
            multi_label=MULTI_LABEL,
            hypothesis_template=TEMPLATE,
        )

    # result contains 'labels' and 'scores' (aligned)
    df = pd.DataFrame({"Etiqueta": result["labels"], "Puntuación": result["scores"]})
    # Ensure descending order
    df = df.sort_values("Puntuación", ascending=False).reset_index(drop=True)

    st.subheader("Resultados")
    st.dataframe(df, use_container_width=True)

    # Bar chart
    chart_df = df.set_index("Etiqueta")
    st.bar_chart(chart_df)

    # Quick best label(s)
    top = df.iloc[0]
    if MULTI_LABEL:
        st.success(f"Etiqueta más probable: **{top['Etiqueta']}** (score {top['Puntuación']:.3f}). *Multi‑label activado*.")
    else:
        st.success(f"Predicción: **{top['Etiqueta']}** (score {top['Puntuación']:.3f}). *Single‑label*.")

st.caption(
    "Construido con Streamlit • Transformers (Hugging Face) • Modelo: facebook/bart-large-mnli"
)
