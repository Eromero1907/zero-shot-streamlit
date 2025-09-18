import streamlit as st
from typing import List, Dict

st.set_page_config(page_title="Chat con Memoria (Streamlit)", page_icon="💬", layout="centered")
st.title("💬 Chatbot con Memoria en Streamlit")
st.caption("Ejercicio 3 — Memoria conversacional usando st.session_state")

# ---- Sidebar: opciones y acciones
st.sidebar.header("⚙️ Opciones")
system_prompt = st.sidebar.text_area(
    "Instrucciones del sistema (opcional)",
    value=(
        "Eres un asistente amable y conciso. Responde en español y resume si el usuario "
        "se extiende demasiado."
    ),
    height=120,
)

if st.sidebar.button("🧹 Reiniciar conversación"):
    st.session_state.clear()
    st.rerun()

# ---- Inicializar memoria de la conversación
if "messages" not in st.session_state:
    st.session_state.messages: List[Dict[str, str]] = []
    if system_prompt:
        st.session_state.messages.append({"role": "system", "content": system_prompt})

# Permite actualizar el system prompt en caliente (manteniendo historial)
if st.session_state.messages and st.session_state.messages[0]["role"] == "system":
    st.session_state.messages[0]["content"] = system_prompt
else:
    if system_prompt:
        st.session_state.messages.insert(0, {"role": "system", "content": system_prompt})

# ---- Muestra el historial en formato chat (ignorando el system)
for msg in st.session_state.messages:
    if msg["role"] == "system":
        continue
    with st.chat_message("user" if msg["role"] == "user" else "assistant"):
        st.markdown(msg["content"]) 

# ---- Motor de respuesta (simple, sin llamadas externas)
# Para mantenerlo 100% offline por defecto, se usa un bot "reglas" sencillo.
# Si quieres, puedes conectar Transformers/Groq/HF API; ver notas al final.

def rule_based_reply(history: List[Dict[str, str]] , user_text: str) -> str:
    t = user_text.strip().lower()
    if not t:
        return "¿Podrías escribir algo?"
    if any(w in t for w in ["hola", "buenas", "hey", "qué tal", "buenos días", "buenas tardes"]):
        return "¡Hola! ¿En qué te ayudo hoy? Recuerda que mantengo el contexto de la conversación."
    if "resumen" in t or "resume" in t:
        # Genera un pequeño resumen del historial del usuario
        user_msgs = [m["content"] for m in history if m["role"] == "user"]
        joined = " ".join(user_msgs[-6:])
        if not joined:
            return "Aún no hay nada que resumir. Conversemos y luego lo resumo."
        # Mini-resumen heurístico
        parts = joined.split(". ")
        top = parts[:3]
        return "Resumen breve de lo hablado: " + "; ".join(p.strip() for p in top if p.strip()) + "."
    if "gracias" in t or "thank" in t:
        return "¡Con gusto! Si necesitas algo más, aquí estoy."
    # Respuesta por defecto (eco contextual)
    return (
        "Entiendo: " + user_text.strip() + ". "
        "Si quieres que lo resuma, escribe *resumen*. Para reiniciar, usa el botón de la barra lateral."
    )

# ---- Entrada del usuario
if prompt := st.chat_input("Escribe tu mensaje…"):
    # Guardar turno del usuario
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Generar respuesta (modelo simple por reglas)
    with st.chat_message("assistant"):
        with st.spinner("Pensando…"):
            reply = rule_based_reply(st.session_state.messages, prompt)
            st.markdown(reply)
    # Guardar turno del asistente
    st.session_state.messages.append({"role": "assistant", "content": reply})

st.divider()
st.markdown(
    "**Notas:** Este ejemplo mantiene *memoria conversacional* en `st.session_state.messages`. "
    "Puedes sustituir `rule_based_reply` por un generador real (Transformers, Groq, HF Inference API).\n\n"
    "**Integrar Transformers local (opcional):**\n"
    "```python\n"
    "from transformers import pipeline\n"
    "gen = pipeline('text-generation', model='distilgpt2')\n"
    "def llm_reply(history, user_text):\n"
    "    prompt = '\n'.join([f"{m['role']}: {m['content']}" for m in history if m['role']!='system'])\n"
    "    prompt += f"\nuser: {user_text}\nassistant:"\n"
    "    out = gen(prompt, max_new_tokens=120, do_sample=True, top_p=0.9)[0]['generated_text']\n"
    "    return out.split('assistant:')[-1].strip()[:800]\n"
    "```\n"
    "Luego llama `llm_reply(...)` en lugar de `rule_based_reply(...)`."
)
