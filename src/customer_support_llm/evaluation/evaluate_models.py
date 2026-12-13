"""Evaluate the base, LoRA and QLoRA models on the same test questions.

For each model, the script:
1. answers the test questions and saves the answers (predictions_<model>.jsonl);
2. computes BLEU, ROUGE and BERTScore against the reference answers.
Then it writes a comparison table, a chart, and a sheet for human evaluation.

Answers already saved are reused: if Colab stops, run the script again and it
continues with the missing models.
"""

import argparse
import gc
import json
import random
import sys
from pathlib import Path

# Lets "python src/customer_support_llm/evaluation/evaluate_models.py" find the package.
SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from customer_support_llm.evaluation.compare import (  # noqa: E402
    make_metrics_table,
    plot_metrics,
)
from customer_support_llm.evaluation.human_eval import make_human_eval_sheet  # noqa: E402
from customer_support_llm.evaluation.metrics import (  # noqa: E402
    DEFAULT_BERTSCORE_MODEL,
    compute_text_metrics,
)

MODEL_CHOICES = ["base", "lora", "qlora"]


def read_jsonl(file_path):
    with Path(file_path).open(encoding="utf-8") as input_file:
        return [json.loads(line) for line in input_file if line.strip()]


def write_jsonl(file_path, records):
    with Path(file_path).open("w", encoding="utf-8", newline="\n") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_test_records(data_dir, num_samples=200, seed=42):
    """Pick the same random test questions every time (fixed seed)."""
    test_path = Path(data_dir) / "test.jsonl"
    if not test_path.exists():
        raise FileNotFoundError(f"{test_path} was not found. Run prepare_dataset.py first.")

    records = read_jsonl(test_path)
    if num_samples is not None and num_samples < len(records):
        records = random.Random(seed).sample(records, num_samples)
    return records


def load_model(model_name, lora_adapter, qlora_adapter):
    """Load one of the three models. Imported here: torch is only needed now."""
    from customer_support_llm.inference.generate import (
        load_base_model,
        load_lora_model,
        load_qlora_model,
    )

    if model_name == "base":
        return load_base_model()
    if model_name == "lora":
        return load_lora_model(lora_adapter)
    if model_name == "qlora":
        return load_qlora_model(qlora_adapter)
    raise ValueError(f"Unknown model: {model_name}")


def predict(model, tokenizer, records, batch_size=8, max_new_tokens=200):
    """Answer every test question and keep the reference next to it."""
    from customer_support_llm.inference.generate import generate_answers

    questions = [record["instruction"] for record in records]
    answers = generate_answers(
        model,
        tokenizer,
        questions,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
    )
    return [
        {
            "instruction": record["instruction"],
            "category": record.get("category"),
            "intent": record.get("intent"),
            "reference": record["response"],
            "prediction": answer,
        }
        for record, answer in zip(records, answers)
    ]


def free_gpu_memory():
    """Release the GPU memory of a model we no longer use."""
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="Evaluate base, LoRA and QLoRA models.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_CHOICES,
        default=MODEL_CHOICES,
        help="Models to evaluate (default: all three).",
    )
    parser.add_argument(
        "--lora-adapter",
        type=Path,
        default=Path("outputs/lora_qwen2.5_1.5b/adapter"),
    )
    parser.add_argument(
        "--qlora-adapter",
        type=Path,
        default=Path("outputs/qlora_qwen2.5_1.5b/adapter"),
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=200,
        help="Number of test questions (the test set has about 2,700).",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--no-bertscore", action="store_true", help="Skip BERTScore.")
    parser.add_argument("--bertscore-model", default=DEFAULT_BERTSCORE_MODEL)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Generate the answers again even if they are already saved.",
    )
    parser.add_argument("--human-eval-questions", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = load_test_records(args.data_dir, args.num_samples, args.seed)
    print(f"{len(records)} test questions")

    predictions_by_model = {}
    for model_name in args.models:
        predictions_path = args.output_dir / f"predictions_{model_name}.jsonl"
        if predictions_path.exists() and not args.overwrite:
            saved = read_jsonl(predictions_path)
            if len(saved) == len(records):
                print(f"[{model_name}] answers already saved: {predictions_path}")
                predictions_by_model[model_name] = saved
                continue

        print(f"[{model_name}] loading the model and answering...")
        model, tokenizer = load_model(model_name, args.lora_adapter, args.qlora_adapter)
        rows = predict(model, tokenizer, records, args.batch_size, args.max_new_tokens)
        write_jsonl(predictions_path, rows)
        predictions_by_model[model_name] = rows
        del model
        free_gpu_memory()

    metrics_by_model = {}
    for model_name, rows in predictions_by_model.items():
        print(f"[{model_name}] computing the metrics...")
        metrics_by_model[model_name] = compute_text_metrics(
            [row["prediction"] for row in rows],
            [row["reference"] for row in rows],
            use_bertscore=not args.no_bertscore,
            bertscore_model=args.bertscore_model,
        )

    table = make_metrics_table(metrics_by_model)
    table.to_csv(args.output_dir / "metrics.csv")
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics_by_model, metrics_file, indent=2)
    plot_metrics(table, args.output_dir / "metrics.png")
    print(table.round(4).to_string())

    # Never replace a sheet that may already contain human scores.
    sheet_path = args.output_dir / "human_eval_sheet.csv"
    if len(predictions_by_model) >= 2 and not sheet_path.exists():
        sheet, key = make_human_eval_sheet(
            predictions_by_model, args.human_eval_questions, args.seed
        )
        sheet.to_csv(sheet_path, index=False, encoding="utf-8-sig")
        key.to_csv(args.output_dir / "human_eval_key.csv", index=False)
        print(f"Human evaluation sheet to fill in: {sheet_path}")

    print(f"Results saved in {args.output_dir}")


if __name__ == "__main__":
    main()
