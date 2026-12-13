"""EcomAssist: the customer support chatbot interface (step 5).

Run it from the project root:
    streamlit run app/streamlit_app.py

The answers come from the vLLM server (see the README, step 5).
"""

import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Lets Streamlit find the project package when it is run from the project root.
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from customer_support_llm.inference.vllm_client import (  # noqa: E402
    VLLMError,
    VLLMSettings,
    ask,
    list_models,
)

# Reads VLLM_BASE_URL, VLLM_MODEL... from the .env file if it exists.
load_dotenv()

EXAMPLE_QUESTIONS = [
    "How can I track my order?",
    "I want to cancel my purchase",
    "How do I get a refund?",
    "What payment methods do you accept?",
]


@st.cache_data(ttl=30, show_spinner=False)
def server_status(base_url, api_key):
    """Ask vLLM which models it serves. Cached 30 s to avoid a call per click."""
    settings = VLLMSettings(base_url=base_url, api_key=api_key)
    try:
        return list_models(settings), None
    except VLLMError as error:
        return [], str(error)


def answer(question, settings, options):
    """Add the question and the answer to the conversation.

    Called by the buttons and the chat box (on_click / on_submit) before the
    page is drawn again, so the new messages appear right away.
    """
    if not question:
        return
    history = st.session_state.messages[:]
    st.session_state.messages.append({"role": "user", "content": question})
    try:
        reply = ask(question, history=history, settings=settings, **options)
    except VLLMError as error:
        st.session_state.messages.pop()  # the question was not answered
        st.session_state.error = str(error)
        return
    st.session_state.messages.append({"role": "assistant", "content": reply})


st.set_page_config(page_title="EcomAssist", page_icon="🛒")
settings = VLLMSettings.from_env()

if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Sidebar: server status and settings ---
with st.sidebar:
    st.header("Réglages")
    models, status_error = server_status(settings.base_url, settings.api_key)
    if status_error:
        st.error(status_error)
    elif settings.model in models:
        st.success(f"Serveur vLLM connecté. Modèle : `{settings.model}`")
    else:
        st.warning(
            f"Le serveur répond, mais le modèle `{settings.model}` est absent. "
            f"Modèles disponibles : {', '.join(models) or 'aucun'}"
        )

    temperature = st.slider(
        "Température",
        0.0,
        1.0,
        0.2,
        0.1,
        help="0 = réponses toujours identiques ; plus haut = réponses plus variées.",
    )
    max_tokens = st.slider("Longueur maximale (tokens)", 50, 600, 300, 50)
    max_history_turns = st.slider(
        "Échanges précédents envoyés au modèle",
        0,
        5,
        2,
        help="Le modèle se souvient de ces derniers échanges.",
    )
    st.button("Nouvelle conversation", on_click=st.session_state.messages.clear)

options = {
    "temperature": temperature,
    "max_tokens": max_tokens,
    "max_history_turns": max_history_turns,
}

# --- Main page: the conversation ---
st.title("🛒 EcomAssist")
st.caption(
    "Assistant du service client : commandes, paiements, remboursements, "
    "livraisons et comptes. Le modèle répond en anglais, comme le dataset."
)

if not st.session_state.messages:
    st.write("Exemples de questions :")
    columns = st.columns(2)
    for index, example in enumerate(EXAMPLE_QUESTIONS):
        columns[index % 2].button(
            example,
            key=f"example_{index}",
            on_click=answer,
            args=(example, settings, options),
        )

st.chat_input(
    "Écris ta question...",
    key="question",
    on_submit=lambda: answer(st.session_state.question, settings, options),
)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Show an error only once, on the page drawn just after it happened.
error = st.session_state.pop("error", None)
if error:
    st.error(error)

st.caption(
    "Les textes entre doubles accolades, comme {{Order Number}}, sont des "
    "emplacements appris du dataset : une vraie boutique les remplacerait par "
    "les informations du client."
)
