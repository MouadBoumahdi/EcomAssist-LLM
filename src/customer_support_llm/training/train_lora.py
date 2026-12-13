"""Fine-tune Qwen2.5-1.5B-Instruct with LoRA on the prepared Bitext data."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

# Lets "python src/customer_support_llm/training/train_lora.py" find the package.
SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402
from peft import LoraConfig  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

# MODEL_NAME and SYSTEM_PROMPT live in prompts.py so the app can use them too.
from customer_support_llm.prompts import MODEL_NAME, SYSTEM_PROMPT  # noqa: E402, F401

# The attention and MLP layers of each Qwen Transformer block.
LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def to_prompt_completion(record, system_prompt=SYSTEM_PROMPT):
    """Split one row into the prompt the model reads and the answer it learns."""
    prompt = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": record["instruction"]},
    ]
    completion = [
        {"role": "assistant", "content": record["response"]},
    ]
    return {"prompt": prompt, "completion": completion}


def load_training_data(
    data_dir,
    max_train_samples=None,
    max_eval_samples=None,
    seed=42,
):
    """Read train.jsonl and validation.jsonl and keep only prompt and completion."""
    data_files = {
        "train": str(data_dir / "train.jsonl"),
        "validation": str(data_dir / "validation.jsonl"),
    }
    for file_path in data_files.values():
        if not Path(file_path).exists():
            raise FileNotFoundError(
                f"{file_path} was not found. Run prepare_dataset.py first."
            )

    dataset = load_dataset("json", data_files=data_files)
    train_dataset = dataset["train"].shuffle(seed=seed)
    eval_dataset = dataset["validation"].shuffle(seed=seed)

    # Smaller subsets are useful for a quick first test.
    if max_train_samples is not None:
        train_dataset = train_dataset.select(
            range(min(max_train_samples, len(train_dataset)))
        )
    if max_eval_samples is not None:
        eval_dataset = eval_dataset.select(
            range(min(max_eval_samples, len(eval_dataset)))
        )

    columns_to_remove = train_dataset.column_names
    train_dataset = train_dataset.map(
        to_prompt_completion, remove_columns=columns_to_remove
    )
    eval_dataset = eval_dataset.map(
        to_prompt_completion, remove_columns=columns_to_remove
    )
    return train_dataset, eval_dataset


def make_lora_config(rank=16, alpha=32, dropout=0.05):
    """Describe the small LoRA matrices added next to the frozen model weights."""
    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )


def choose_precision():
    """Pick the number format: bf16 or fp16 on GPU, float32 on CPU."""
    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16, {"bf16": True, "fp16": False}
        return torch.float16, {"bf16": False, "fp16": True}
    return torch.float32, {"bf16": False, "fp16": False}


def load_model_and_tokenizer(model_name=MODEL_NAME):
    """Download (the first time) and load the base model and its tokenizer."""
    dtype, _ = choose_precision()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    return model, tokenizer


def find_last_checkpoint(checkpoints_dir):
    """Return the newest "checkpoint-<step>" folder, or None if there is none."""
    checkpoints_dir = Path(checkpoints_dir)
    if not checkpoints_dir.exists():
        return None
    checkpoints = []
    for folder in checkpoints_dir.glob("checkpoint-*"):
        step = folder.name.split("-")[-1]
        if folder.is_dir() and step.isdigit():
            checkpoints.append((int(step), folder))
    if not checkpoints:
        return None
    return str(max(checkpoints)[1])


def load_env_file():
    """Read the .env file (if any) so HF_TOKEN is used for downloads.

    Hugging Face reads the HF_TOKEN variable by itself. The token is
    optional here: Qwen2.5 and the Bitext dataset are public.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


def count_parameters(model):
    """Count trainable parameters and all parameters."""
    trainable = 0
    total = 0
    for parameter in model.parameters():
        total += parameter.numel()
        if parameter.requires_grad:
            trainable += parameter.numel()
    return trainable, total


def train_lora(
    model,
    tokenizer,
    train_dataset,
    eval_dataset,
    output_dir,
    lora_config=None,
    num_train_epochs=1,
    max_steps=-1,
    learning_rate=2e-4,
    batch_size=4,
    gradient_accumulation_steps=4,
    max_length=512,
    eval_steps=200,
    logging_steps=20,
    seed=42,
    optim="adamw_torch",
    resume=False,
):
    """Train the LoRA adapter, save it, and return a short summary.

    QLoRA (step 4) reuses this function with a 4-bit model and
    optim="paged_adamw_8bit".

    resume=True restarts from the last checkpoint saved in
    output_dir/checkpoints (useful if a rented GPU machine stopped).
    """
    if lora_config is None:
        lora_config = make_lora_config()

    _, precision_flags = choose_precision()
    use_gpu = torch.cuda.is_available()

    training_args = SFTConfig(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=num_train_epochs,
        max_steps=max_steps,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        # Recompute some values instead of storing them: slower but uses less memory.
        gradient_checkpointing=use_gpu,
        max_length=max_length,
        # Learn only from the assistant answer, not from the customer question.
        completion_only_loss=True,
        eval_strategy="steps",
        eval_steps=eval_steps,
        logging_steps=logging_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
        seed=seed,
        # The optimizer updates the weights. QLoRA uses a memory-saving version.
        optim=optim,
        **precision_flags,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    trainable, total = count_parameters(trainer.model)
    print(
        f"Trainable parameters: {trainable:,} of {total:,} "
        f"({100 * trainable / total:.2f}%)"
    )

    if use_gpu:
        torch.cuda.reset_peak_memory_stats()
    resume_from_checkpoint = None
    if resume:
        resume_from_checkpoint = find_last_checkpoint(output_dir / "checkpoints")
        if resume_from_checkpoint:
            print(f"Resuming from {resume_from_checkpoint}")
        else:
            print("No checkpoint found: training starts from the beginning.")

    start_time = perf_counter()
    train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    training_minutes = (perf_counter() - start_time) / 60
    eval_metrics = trainer.evaluate()

    # Highest GPU memory used during training, to compare LoRA and QLoRA.
    peak_gpu_memory_gb = None
    if use_gpu:
        peak_gpu_memory_gb = torch.cuda.max_memory_allocated() / 1024**3

    adapter_dir = output_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    summary = {
        "train_examples": len(train_dataset),
        "eval_examples": len(eval_dataset),
        "trainable_parameters": trainable,
        "total_parameters": total,
        "train_loss": train_result.training_loss,
        "eval_loss": eval_metrics.get("eval_loss"),
        "global_steps": trainer.state.global_step,
        "training_minutes": training_minutes,
        "peak_gpu_memory_gb": peak_gpu_memory_gb,
        "optimizer": optim,
        "adapter_dir": str(adapter_dir),
        "log_history": trainer.state.log_history,
    }
    summary_path = output_dir / "training_summary.json"
    with summary_path.open("w", encoding="utf-8", newline="\n") as summary_file:
        json.dump(summary, summary_file, ensure_ascii=False, indent=2)
        summary_file.write("\n")

    return trainer, summary


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen2.5-1.5B-Instruct with LoRA."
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
        default=Path("outputs/lora_qwen2.5_1.5b"),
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

    if not torch.cuda.is_available():
        print("No GPU found. Training will be very slow on CPU.")

    train_dataset, eval_dataset = load_training_data(
        args.data_dir,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        seed=args.seed,
    )
    model, tokenizer = load_model_and_tokenizer(args.model_name)
    lora_config = make_lora_config(
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
    )

    _, summary = train_lora(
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
