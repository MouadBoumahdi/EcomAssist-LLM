"""Explore, clean, and split the Bitext customer-support dataset."""

import argparse
import json
import random
import unicodedata
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoTokenizer

DATASET_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
REQUIRED_COLUMNS = ["instruction", "category", "intent", "response"]


def normalize_text(text):
    """Fix Unicode and extra spaces without changing spelling or case."""
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())


def prompt_key(instruction):
    """Make a comparison key so different capitalization counts as the same question."""
    return normalize_text(instruction).casefold()


def is_missing(value):
    """Return True when a value is empty or missing."""
    if value is None:
        return True
    if isinstance(value, str) and normalize_text(value) == "":
        return True
    return False


def analyze_records(records, column_names):
    """Count missing values, duplicates, categories, and intents."""
    missing_counts = {}
    for column in column_names:
        missing_count = 0
        for record in records:
            if is_missing(record.get(column)):
                missing_count += 1
        missing_counts[column] = missing_count

    seen_rows = set()
    exact_duplicate_count = 0
    instruction_groups = {}
    category_counts = {}
    intent_counts = {}

    for record in records:
        # A tuple lets us compare all column values to find identical rows.
        row_key = tuple(record.get(column) for column in column_names)
        if row_key in seen_rows:
            exact_duplicate_count += 1
        else:
            seen_rows.add(row_key)

        instruction = record.get("instruction")
        if isinstance(instruction, str) and normalize_text(instruction):
            key = prompt_key(instruction)
            if key not in instruction_groups:
                instruction_groups[key] = []
            instruction_groups[key].append(record)

        category = record.get("category")
        category_counts[category] = category_counts.get(category, 0) + 1

        intent = record.get("intent")
        intent_counts[intent] = intent_counts.get(intent, 0) + 1

    repeated_groups = []
    for group in instruction_groups.values():
        if len(group) > 1:
            repeated_groups.append(group)

    groups_with_multiple_responses = 0
    rows_in_repeated_groups = 0
    for group in repeated_groups:
        rows_in_repeated_groups += len(group)
        responses = set()
        for record in group:
            responses.add(record.get("response"))
        if len(responses) > 1:
            groups_with_multiple_responses += 1

    return {
        "source_rows": len(records),
        "columns": column_names,
        "missing_values": missing_counts,
        "exact_duplicate_rows": exact_duplicate_count,
        "unique_normalized_instructions": len(instruction_groups),
        "repeated_instruction_groups": len(repeated_groups),
        "rows_in_repeated_instruction_groups": rows_in_repeated_groups,
        "repeated_instruction_groups_with_multiple_responses": (
            groups_with_multiple_responses
        ),
        "category_counts": category_counts,
        "intent_counts": intent_counts,
    }


def clean_records(records, column_names):
    """Normalize required text and remove invalid or identical rows."""
    for column in REQUIRED_COLUMNS:
        if column not in column_names:
            raise ValueError(f"Dataset is missing the required column: {column}")

    cleaned_records = []
    seen_rows = set()
    dropped_missing_count = 0
    dropped_duplicate_count = 0

    for source_record in records:
        has_missing_value = False
        for column in REQUIRED_COLUMNS:
            if is_missing(source_record.get(column)):
                has_missing_value = True
                break

        if has_missing_value:
            dropped_missing_count += 1
            continue

        record = {}
        for column in REQUIRED_COLUMNS:
            record[column] = normalize_text(source_record[column])

        flags = source_record.get("flags")
        if isinstance(flags, str):
            record["flags"] = normalize_text(flags)
        else:
            record["flags"] = ""

        row_key = (
            record["flags"],
            record["instruction"],
            record["category"],
            record["intent"],
            record["response"],
        )
        if row_key in seen_rows:
            dropped_duplicate_count += 1
            continue

        seen_rows.add(row_key)
        cleaned_records.append(record)

    cleaning_summary = {
        "dropped_missing_rows": dropped_missing_count,
        "dropped_exact_duplicate_rows": dropped_duplicate_count,
    }
    return cleaned_records, cleaning_summary


def split_records(records, seed=42):
    """Split by intent while keeping repeated questions together."""
    groups_by_question = {}
    for record in records:
        key = prompt_key(record["instruction"])
        if key not in groups_by_question:
            groups_by_question[key] = []
        groups_by_question[key].append(record)

    groups_by_intent = {}
    for group in groups_by_question.values():
        first_record = group[0]
        category = first_record["category"]
        intent = first_record["intent"]

        for record in group:
            if record["category"] != category or record["intent"] != intent:
                raise ValueError(
                    "The same question has different category or intent labels: "
                    + first_record["instruction"]
                )

        if intent not in groups_by_intent:
            groups_by_intent[intent] = []
        groups_by_intent[intent].append(group)

    splits = {
        "train": [],
        "validation": [],
        "test": [],
    }
    random_generator = random.Random(seed)

    for intent in sorted(groups_by_intent):
        question_groups = groups_by_intent[intent]
        random_generator.shuffle(question_groups)

        total_rows = 0
        for group in question_groups:
            total_rows += len(group)

        train_target = total_rows * 0.8
        validation_target = total_rows * 0.1
        train_rows = 0
        validation_rows = 0

        for group in question_groups:
            if train_rows < train_target:
                split_name = "train"
                train_rows += len(group)
            elif validation_rows < validation_target:
                split_name = "validation"
                validation_rows += len(group)
            else:
                split_name = "test"

            splits[split_name].extend(group)

    return splits


def make_training_example(record, tokenizer):
    """Turn one row into user/assistant messages and Qwen-formatted text."""
    messages = [
        {"role": "user", "content": record["instruction"]},
        {"role": "assistant", "content": record["response"]},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    return {
        "instruction": record["instruction"],
        "response": record["response"],
        "category": record["category"],
        "intent": record["intent"],
        "flags": record["flags"],
        "messages": messages,
        "text": text,
    }


def write_jsonl(file_path, records):
    """Write one JSON conversation per line."""
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with file_path.open("w", encoding="utf-8", newline="\n") as output_file:
        for record in records:
            json_line = json.dumps(record, ensure_ascii=False)
            output_file.write(json_line + "\n")


def count_labels(records, label_name):
    """Count how many examples belong to each category or intent."""
    counts = {}
    for record in records:
        label = record[label_name]
        counts[label] = counts.get(label, 0) + 1
    return counts


def prepare_dataset(output_dir, seed=42, model_name=MODEL_NAME, tokenizer=None):
    """Download, prepare, and save the dataset in JSONL and Hugging Face formats."""
    dataset = load_dataset(DATASET_ID, split="train")
    source_records = dataset.to_list()

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_name)

    report = analyze_records(source_records, dataset.column_names)
    cleaned_records, cleaning_summary = clean_records(
        source_records, dataset.column_names
    )
    splits = split_records(cleaned_records, seed)
    formatted_splits = {}

    for split_name, split_records_for_name in splits.items():
        formatted_records = []
        for record in split_records_for_name:
            formatted_records.append(make_training_example(record, tokenizer))
        formatted_splits[split_name] = Dataset.from_list(formatted_records)

    report["cleaning"] = cleaning_summary
    report["cleaned_rows"] = len(cleaned_records)
    report["split_seed"] = seed
    report["model_name"] = model_name
    report["splits"] = {}

    for split_name, split_records_for_name in splits.items():
        report["splits"][split_name] = {
            "rows": len(split_records_for_name),
            "category_counts": count_labels(split_records_for_name, "category"),
            "intent_counts": count_labels(split_records_for_name, "intent"),
        }

    # Check that each normalized question appears in only one split.
    question_splits = {}
    for split_name, split_records_for_name in splits.items():
        for record in split_records_for_name:
            key = prompt_key(record["instruction"])
            if key not in question_splits:
                question_splits[key] = []
            if split_name not in question_splits[key]:
                question_splits[key].append(split_name)

    leakage_count = 0
    for split_names in question_splits.values():
        if len(split_names) > 1:
            leakage_count += 1

    report["prompt_leakage_groups"] = leakage_count
    if leakage_count > 0:
        raise RuntimeError("A question appears in more than one split.")

    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, split_dataset in formatted_splits.items():
        file_path = output_dir / f"{split_name}.jsonl"
        write_jsonl(file_path, split_dataset.to_list())

    formatted_dataset = DatasetDict(formatted_splits)
    formatted_dataset_path = output_dir / "bitext_chat"
    formatted_dataset.save_to_disk(str(formatted_dataset_path))
    report["formatted_dataset"] = str(formatted_dataset_path)

    report_path = output_dir / "dataset_report.json"
    with report_path.open("w", encoding="utf-8", newline="\n") as report_file:
        json.dump(report, report_file, ensure_ascii=False, indent=2)
        report_file.write("\n")

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Explore and prepare the Bitext customer-support dataset."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Folder for the train, validation, test, and report files.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Number used to make the random split repeatable.",
    )
    parser.add_argument(
        "--model-name",
        default=MODEL_NAME,
        help="Hugging Face model used to format the chat conversations.",
    )
    args = parser.parse_args()

    report = prepare_dataset(
        args.output_dir,
        seed=args.seed,
        model_name=args.model_name,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
