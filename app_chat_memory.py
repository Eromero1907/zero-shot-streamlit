import os
from typing import List, Dict

import streamlit as st
from groq import Groq

st.set_page_config(page_title="Chat con Memoria (Streamlit + API)", page_icon="🔐", layout="centered")
st.title("🔐 Chatbot con Memoria — usando API Key")
st.caption("Ejercicio 3 · Memoria conversacional + proveedor Groq (LLMs)")

# -------- Sidebar: proveedor, modelo y API Key
st.sidebar.header("⚙️ Configuración")
MODEL = st.sidebar.selectbox(
    "Modelo Groq",
    ["llama3-8b-8192", "llama3-70b-8192", "gemma2-9b-it"],
    index=0,
)
TEMPERATURE = st.sidebar.slider("Temperature", 0.0, 1.2, 0.7, 0.1)
MAX_TOKENS = st.sidebar.slider("Max tokens de respuesta", 64, 1024, 256, 32)

# Cargar una key por defecto desde entorno o secrets si existe
_default_key = os.getenv("GROQ_API_KEY", "")
try:
    _default_key = st.secrets.get("GROQ_API_KEY", _default_key)  # type: ignore[attr-defined]
except Exception:
    pass

api_key_input = st.sidebar.text_input(
    "GROQ_API_KEY",
    value=st.session_state.get("api_key", _default_key),
    type="password",
    help=(
        "Ingresa tu API Key de Groq. También puedes definirla como variable de entorno "
        "GROQ_API_KEY o en .streamlit/secrets.toml."
    ),
)

if api_key_input:
    st.session_state["api_key"] = api_key_input

if st.sidebar.button("🧹 Reiniciar conversación"):
    st.session_state.clear()
    st.rerun()

# -------- Prompt del sistema
system_prompt = st.sidebar.text_area(
    "Instrucciones del sistema",
    value=(
        "Eres un asistente útil y conciso. Responde en español. Mantén el contexto "
        "de la conversación y resume si el usuario lo pide."
    ),
    height=120,
)

# -------- Inicializar memoria de mensajes
if "messages" not in st.session_state:
    st.session_state.messages: List[Dict[str, str]] = []
    st.session_state.messages.append({"role": "system", "content": system_prompt})

# Actualiza el system prompt si cambia
if st.session_state.messages and st.session_state.messages[0]["role"] == "system":
    st.session_state.messages[0]["content"] = system_prompt

# -------- Mostrar historial (ignorando el system)
for msg in st.session_state.messages:
    if msg["role"] == "system":
        continue
    with st.chat_message("user" if msg["role"] == "user" else "assistant"):
        st.markdown(msg["content"])

# -------- Cliente Groq
def get_client() -> Groq:
    key = st.session_state.get("api_key")
    if not key:
        st.warning("Ingresa tu **GROQ_API_KEY** en la barra lateral para enviar mensajes.")
        st.stop()
    return Groq(api_key=key)


def llm_reply(messages: List[Dict[str, str]]) -> str:
    client = get_client()
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        return resp.choices[0].message.content or "(respuesta vacía)"
    except Exception as e:
        return f"Ocurrió un error al llamar al modelo: {e}"

# -------- Entrada del usuario
if prompt := st.chat_input("Escribe tu mensaje…"):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Consultando el modelo…"):
            reply = llm_reply(st.session_state.messages)
            st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})

st.divider()
st.markdown(
    """
    **Cómo usar API Key**

    1. **Local (.env/entorno)**: exporta `GROQ_API_KEY` antes de ejecutar.
       ```bash
       setx GROQ_API_KEY "tu_key"      # Windows (PowerShell)
       export GROQ_API_KEY="tu_key"     # macOS/Linux (bash/zsh)
       ```
    2. **Streamlit Cloud**: crea `.streamlit/secrets.toml`:
       ```toml
       GROQ_API_KEY = "tu_key"
       ```
       y en el código se leerá automáticamente.

    > La app exige una API Key válida para funcionar; sin ella se detiene con un aviso.
    """
)
