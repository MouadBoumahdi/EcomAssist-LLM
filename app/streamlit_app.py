"""EcomAssist: the customer support chatbot interface (step 5).

Run it from the project root:
    streamlit run app/streamlit_app.py

Two ways to get the answers, chosen with BACKEND in the .env file:
- BACKEND=local (default): the app loads the trained model itself, on this PC
  (GPU if there is one, otherwise CPU). No server needed.
- BACKEND=vllm: the app asks a vLLM server (Linux + NVIDIA GPU, see README).

The "Évaluation" page shows the results saved in outputs/evaluation.
"""

import os
import sys
from pathlib import Path

import pandas as pd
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = PROJECT_ROOT / "outputs" / "evaluation"

# Reads BACKEND, LOCAL_ADAPTER, VLLM_BASE_URL... from the .env file if it exists.
load_dotenv(PROJECT_ROOT / ".env")
BACKEND = os.getenv("BACKEND", "local").strip().lower()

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


@st.cache_resource(show_spinner=False)
def load_local_model(adapter, adapter_dir):
    """Load the model once; Streamlit keeps it in memory between clicks."""
    # Imported here: the vLLM mode (Docker image) does not need torch.
    from customer_support_llm.inference import local_backend

    settings = local_backend.LocalSettings(adapter=adapter, adapter_dir=adapter_dir)
    model, tokenizer = local_backend.load_model(settings)
    return model, tokenizer, local_backend.describe_device()


def get_reply(question, history, settings, options):
    """Ask the chosen backend. Raises VLLMError or LocalModelError on problems."""
    if BACKEND == "local":
        from customer_support_llm.inference import local_backend

        model, tokenizer, _ = load_local_model(settings.adapter, settings.adapter_dir)
        return local_backend.ask(question, model, tokenizer, history=history, **options)
    return ask(question, history=history, settings=settings, **options)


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
        with st.spinner("Le modèle réfléchit..."):
            reply = get_reply(question, history, settings, options)
    except Exception as error:  # VLLMError, LocalModelError, out of memory...
        st.session_state.messages.pop()  # the question was not answered
        st.session_state.error = str(error)
        return
    st.session_state.messages.append({"role": "assistant", "content": reply})


def show_evaluation_page():
    """Show the metrics table and chart made by evaluate_models.py."""
    st.title("📊 Évaluation des modèles")
    metrics_path = EVALUATION_DIR / "metrics.csv"
    if not metrics_path.exists():
        st.info(
            "Aucun résultat trouvé. Dézippe results.zip à la racine du projet : "
            f"le fichier doit être ici : {metrics_path}"
        )
        return

    st.write(
        "Scores calculés sur le jeu de test en comparant la réponse du modèle à "
        "la réponse attendue du dataset. Plus c'est haut, mieux c'est."
    )
    table = pd.read_csv(metrics_path, index_col=0)
    st.dataframe(table.round(4))
    st.caption(
        "BLEU : mots et groupes de mots en commun (0-100). ROUGE : morceaux de "
        "texte en commun (0-1). BERTScore : ressemblance du sens (0-1)."
    )

    chart_path = EVALUATION_DIR / "metrics.png"
    if chart_path.exists():
        st.image(str(chart_path))

    sheet_path = EVALUATION_DIR / "human_eval_sheet.csv"
    if sheet_path.exists():
        st.subheader("Évaluation humaine")
        st.write("Feuille à remplir à la main (les modèles sont cachés derrière A, B, C).")
        st.dataframe(pd.read_csv(sheet_path))


st.set_page_config(page_title="EcomAssist", page_icon="🛒")

if BACKEND == "local":
    from customer_support_llm.inference.local_backend import LocalSettings

    settings = LocalSettings.from_env()
else:
    settings = VLLMSettings.from_env()

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    page = st.radio("Page", ["💬 Chat", "📊 Évaluation"], horizontal=True)

if page == "📊 Évaluation":
    show_evaluation_page()
    st.stop()  # do not draw the chat below

# --- Sidebar: model status and settings ---
with st.sidebar:
    st.header("Réglages")
    if BACKEND == "local":
        try:
            with st.spinner(
                "Chargement du modèle (la première fois, Qwen se télécharge : ~3 Go)..."
            ):
                _, _, device = load_local_model(settings.adapter, settings.adapter_dir)
            st.success(f"Modèle local prêt : `{settings.adapter}` sur {device}")
        except Exception as error:
            st.error(str(error))
    else:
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
