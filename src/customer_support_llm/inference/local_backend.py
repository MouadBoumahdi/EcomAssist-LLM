"""Answer questions with the trained model loaded directly on this PC.

This is the "local" mode of the Streamlit app: no vLLM server is needed.
We load Qwen2.5-1.5B-Instruct with transformers, add the trained LoRA (or
QLoRA) adapter with peft, and generate the answer ourselves.

- With an NVIDIA GPU: a few seconds per answer.
- Without a GPU (CPU only): it works, but an answer takes longer (~20-60 s).

torch and transformers are imported only inside the functions, so the app
still starts without them in vLLM mode (for example in the Docker image).
"""

import os
from dataclasses import dataclass
from pathlib import Path

from customer_support_llm.inference.vllm_client import build_messages
from customer_support_llm.prompts import MODEL_NAME

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Where the adapters are after unzipping results.zip at the project root.
ADAPTER_DIRS = {
    "lora": PROJECT_ROOT / "outputs" / "lora_qwen2.5_1.5b" / "adapter",
    "qlora": PROJECT_ROOT / "outputs" / "qlora_qwen2.5_1.5b" / "adapter",
}


class LocalModelError(Exception):
    """A problem with the local model, with a message we can show to the user."""


@dataclass
class LocalSettings:
    adapter: str = "lora"  # "lora", "qlora" or "base" (no adapter)
    adapter_dir: str = ""  # empty = the default folder of the adapter above

    @classmethod
    def from_env(cls):
        """Read LOCAL_ADAPTER and LOCAL_ADAPTER_DIR from the .env file."""
        return cls(
            adapter=os.getenv("LOCAL_ADAPTER", "lora").strip().lower(),
            adapter_dir=os.getenv("LOCAL_ADAPTER_DIR", "").strip(),
        )

    def resolved_adapter_dir(self):
        if self.adapter_dir:
            path = Path(self.adapter_dir)
            return path if path.is_absolute() else PROJECT_ROOT / path
        return ADAPTER_DIRS.get(self.adapter)


def describe_device():
    """Return "GPU (name)" or "CPU": shown in the sidebar."""
    import torch

    if torch.cuda.is_available():
        return f"GPU ({torch.cuda.get_device_name(0)})"
    return "CPU"


def load_model(settings):
    """Load Qwen, then add the adapter on top. Slow: call it only once."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if settings.adapter not in ("lora", "qlora", "base"):
        raise LocalModelError(
            f"LOCAL_ADAPTER={settings.adapter} est inconnu. "
            "Choisis lora, qlora ou base dans le fichier .env."
        )

    adapter_dir = None
    if settings.adapter != "base":
        adapter_dir = settings.resolved_adapter_dir()
        # The adapter folder must contain the file written by peft at the end of training.
        if not (adapter_dir / "adapter_config.json").exists():
            raise LocalModelError(
                f"Adaptateur introuvable dans {adapter_dir}. Dézippe results.zip à la "
                "racine du projet : ce dossier doit contenir adapter_config.json."
            )

    use_gpu = torch.cuda.is_available()
    if settings.adapter == "qlora" and not use_gpu:
        raise LocalModelError(
            "QLoRA charge le modèle en 4 bits et a besoin d'un GPU NVIDIA. "
            "Sur ce PC, mets LOCAL_ADAPTER=lora dans le fichier .env."
        )

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir or MODEL_NAME))

    if settings.adapter == "qlora":
        from customer_support_llm.training.train_qlora import make_bnb_config

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, quantization_config=make_bnb_config(), device_map={"": 0}
        )
    else:
        # float16 = half-size numbers, fine on a GPU; the CPU needs float32.
        dtype = torch.float16 if use_gpu else torch.float32
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=dtype)
        model.to("cuda" if use_gpu else "cpu")

    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    return model, tokenizer


def ask(
    question,
    model,
    tokenizer,
    history=None,
    temperature=0.2,
    max_tokens=300,
    max_history_turns=2,
):
    """Answer the question with the local model (same prompt as in training)."""
    import torch

    messages = build_messages(question, history, max_history_turns=max_history_turns)
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
        return_token_type_ids=False,
    ).to(model.device)

    # Temperature 0 = always the most likely word (no random sampling).
    sampling = {"do_sample": False}
    if temperature > 0:
        sampling = {"do_sample": True, "temperature": temperature, "top_p": 0.9}

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            pad_token_id=tokenizer.eos_token_id,
            **sampling,
        )

    new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
