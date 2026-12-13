"""Fine-tune Qwen2.5-1.5B-Instruct with QLoRA (LoRA on a 4-bit model).

QLoRA = the same LoRA adapter as in step 3, but the frozen base model is
stored in 4 bits instead of 16 bits. The GPU memory drops a lot, which lets
a small GPU (Colab T4, Kaggle) train the model.
"""

import argparse
import json
import sys
from pathlib import Path

# Lets "python src/customer_support_llm/training/train_qlora.py" find the package.
SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch  # noqa: E402
from peft import prepare_model_for_kbit_training  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from customer_support_llm.training.train_lora import (  # noqa: E402
    MODEL_NAME,
    choose_precision,
    load_env_file,
    load_training_data,
    make_lora_config,
    train_lora,
)

# Paged AdamW in 8 bits: the optimizer state takes less memory and can move
# to the CPU memory if the GPU is full (the optimizer used in the QLoRA paper).
QLORA_OPTIMIZER = "paged_adamw_8bit"


def make_bnb_config(compute_dtype=None):
    """Describe how bitsandbytes stores the frozen weights in 4 bits."""
    if compute_dtype is None:
        compute_dtype, _ = choose_precision()
    return BitsAndBytesConfig(
        load_in_4bit=True,
        # NF4 ("NormalFloat 4") is a 4-bit format made for neural network weights.
        bnb_4bit_quant_type="nf4",
        # Also compress the small numbers used to decompress the weights.
        bnb_4bit_use_double_quant=True,
        # The weights are stored in 4 bits but the calculations use 16 bits.
        bnb_4bit_compute_dtype=compute_dtype,
    )


def load_quantized_model_and_tokenizer(model_name=MODEL_NAME):
    """Load the base model in 4 bits on the GPU, ready for QLoRA training."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "QLoRA needs an NVIDIA GPU (bitsandbytes 4-bit). "
            "Use Google Colab or Kaggle if you have no local GPU."
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=make_bnb_config(),
        device_map={"": 0},  # put the whole model on the first GPU
    )
    # Makes the 4-bit model trainable: keeps a few layers in higher precision
    # and turns on gradient checkpointing to save memory.
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    return model, tokenizer


def train_qlora(model, tokenizer, train_dataset, eval_dataset, output_dir, **settings):
    """Train with the same code as LoRA, but with the memory-saving optimizer."""
    settings.setdefault("optim", QLORA_OPTIMIZER)
    return train_lora(
        model,
        tokenizer,
        train_dataset,
        eval_dataset,
        output_dir,
        **settings,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen2.5-1.5B-Instruct with QLoRA (4-bit)."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed"),
        help="Folder with train.jsonl and validation.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/qlora_qwen2.5_1.5b"),
        help="Folder for checkpoints, the final adapter, and the summary.",
    )
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Use only this many training examples (quick test).",
    )
    parser.add_argument(
        "--max-eval-samples",
        type=int,
        default=500,
        help="Validation examples used to measure the loss during training.",
    )
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Stop after this many steps. -1 means use --epochs.",
    )
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from the last checkpoint in --output-dir.",
    )
    args = parser.parse_args()
    load_env_file()

    train_dataset, eval_dataset = load_training_data(
        args.data_dir,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        seed=args.seed,
    )
    model, tokenizer = load_quantized_model_and_tokenizer(args.model_name)
    lora_config = make_lora_config(
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
    )

    _, summary = train_qlora(
        model,
        tokenizer,
        train_dataset,
        eval_dataset,
        args.output_dir,
        lora_config=lora_config,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_length=args.max_length,
        eval_steps=args.eval_steps,
        seed=args.seed,
        resume=args.resume,
    )

    short_summary = dict(summary)
    short_summary.pop("log_history")
    print(json.dumps(short_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
