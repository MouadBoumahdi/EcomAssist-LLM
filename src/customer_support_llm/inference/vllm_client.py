"""Talk to the vLLM server through its OpenAI-compatible HTTP API.

vLLM is an inference server: it loads the model once on the GPU and answers
many requests quickly. It copies the OpenAI API, so a question is a simple
HTTP POST request to /v1/chat/completions with the list of messages.

This file only needs `requests`: no torch, no transformers. That keeps the
Streamlit Docker image small.
"""

import os
from dataclasses import dataclass

import requests

from customer_support_llm.prompts import SYSTEM_PROMPT

DEFAULT_BASE_URL = "http://localhost:8000/v1"
# The name given to the LoRA adapter when starting vLLM (--lora-modules ecomassist=...).
DEFAULT_MODEL = "ecomassist"


class VLLMError(Exception):
    """A problem with the vLLM server, with a message we can show to the user."""


@dataclass
class VLLMSettings:
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    api_key: str = ""
    timeout: float = 60.0

    @classmethod
    def from_env(cls):
        """Read the settings from environment variables (or the .env file)."""
        return cls(
            base_url=os.getenv("VLLM_BASE_URL", DEFAULT_BASE_URL).rstrip("/"),
            model=os.getenv("VLLM_MODEL", DEFAULT_MODEL),
            api_key=os.getenv("VLLM_API_KEY", ""),
            timeout=float(os.getenv("VLLM_TIMEOUT", "60")),
        )

    def headers(self):
        # vLLM checks this key only if it was started with --api-key.
        if self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}


def build_messages(question, history=None, system_prompt=SYSTEM_PROMPT, max_history_turns=2):
    """Build the message list: system, the last exchanges, then the new question.

    history is a list of {"role": "user" | "assistant", "content": "..."}.
    The model was trained on single questions, so we keep only the last
    max_history_turns exchanges (1 exchange = 1 question + 1 answer).
    """
    messages = [{"role": "system", "content": system_prompt}]
    if history and max_history_turns > 0:
        recent = [m for m in history if m["role"] in ("user", "assistant")]
        messages.extend(recent[-2 * max_history_turns:])
    messages.append({"role": "user", "content": question})
    return messages


def ask(
    question,
    history=None,
    settings=None,
    temperature=0.2,
    max_tokens=300,
    max_history_turns=2,
):
    """Send the question to vLLM and return the assistant's answer as text."""
    if settings is None:
        settings = VLLMSettings.from_env()

    payload = {
        "model": settings.model,
        "messages": build_messages(question, history, max_history_turns=max_history_turns),
        # Temperature: 0 = always the most likely word; higher = more varied answers.
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    try:
        response = requests.post(
            f"{settings.base_url}/chat/completions",
            json=payload,
            headers=settings.headers(),
            timeout=settings.timeout,
        )
    except requests.RequestException as error:
        raise VLLMError(
            f"Impossible de joindre le serveur vLLM ({settings.base_url}). "
            "Vérifie qu'il est démarré."
        ) from error

    if response.status_code != 200:
        raise VLLMError(
            f"Le serveur vLLM a répondu avec l'erreur {response.status_code} : "
            f"{response.text[:300]}"
        )

    try:
        return response.json()["choices"][0]["message"]["content"].strip()
    except (ValueError, KeyError, IndexError) as error:
        raise VLLMError("Réponse inattendue du serveur vLLM.") from error


def list_models(settings=None):
    """Return the model names served by vLLM (base model and LoRA adapters)."""
    if settings is None:
        settings = VLLMSettings.from_env()
    try:
        response = requests.get(
            f"{settings.base_url}/models", headers=settings.headers(), timeout=5
        )
        response.raise_for_status()
        return [model["id"] for model in response.json()["data"]]
    except (requests.RequestException, ValueError, KeyError) as error:
        raise VLLMError(
            f"Impossible de joindre le serveur vLLM ({settings.base_url})."
        ) from error
