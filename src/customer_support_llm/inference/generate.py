"""Generate support answers with the base, LoRA or QLoRA model."""

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from customer_support_llm.training.train_lora import MODEL_NAME, SYSTEM_PROMPT


def load_lora_model(adapter_dir, model_name=MODEL_NAME):
    """Load the base model, then add the trained LoRA adapter on top."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    base_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model.to(device)
    model.eval()
    return model, tokenizer


def load_base_model(model_name=MODEL_NAME):
    """Load Qwen without any adapter (the "before fine-tuning" model)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    model.to(device)
    model.eval()
    return model, tokenizer


def load_qlora_model(adapter_dir, model_name=MODEL_NAME):
    """Load the base model in 4 bits, then add the QLoRA adapter (GPU only)."""
    # Imported here so the LoRA functions above work without bitsandbytes.
    from customer_support_llm.training.train_qlora import make_bnb_config

    if not torch.cuda.is_available():
        raise RuntimeError("The 4-bit QLoRA model needs an NVIDIA GPU.")

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=make_bnb_config(),
        device_map={"": 0},
    )
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model.eval()
    return model, tokenizer


def generate_answer(
    model,
    tokenizer,
    question,
    system_prompt=SYSTEM_PROMPT,
    max_new_tokens=200,
):
    """Answer one customer question with the same prompt format used in training."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
        return_token_type_ids=False,
    ).to(model.device)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def generate_answers(
    model,
    tokenizer,
    questions,
    system_prompt=SYSTEM_PROMPT,
    max_new_tokens=200,
    batch_size=8,
):
    """Answer many questions, several at a time (much faster on a GPU)."""
    # Pad on the left: every question then ends just before the answer starts.
    original_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    answers = []
    try:
        for start in range(0, len(questions), batch_size):
            batch_questions = questions[start:start + batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": question},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for question in batch_questions
            ]
            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
                return_token_type_ids=False,
            ).to(model.device)

            with torch.inference_mode():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )

            prompt_length = inputs["input_ids"].shape[1]
            for row in output_ids:
                new_tokens = row[prompt_length:]
                answers.append(
                    tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                )
    finally:
        tokenizer.padding_side = original_padding_side

    return answers
