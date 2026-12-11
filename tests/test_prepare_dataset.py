import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from datasets import load_from_disk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from customer_support_llm.data.prepare_dataset import (  # noqa: E402
    clean_records,
    make_training_example,
    normalize_text,
    prepare_dataset,
    split_records,
)


class PrepareDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.columns = ["flags", "instruction", "category", "intent", "response"]

    def test_normalization_preserves_case_and_spelling(self) -> None:
        self.assertEqual(normalize_text("  I   need helpp  "), "I need helpp")
        self.assertEqual(normalize_text("e\u0301"), "é")

    def test_cleaning_drops_missing_and_exact_duplicates(self) -> None:
        records = [
            {
                "flags": "B",
                "instruction": " help  me ",
                "category": "ACCOUNT",
                "intent": "create_account",
                "response": " Sure. ",
            },
            {
                "flags": "B",
                "instruction": "help me",
                "category": "ACCOUNT",
                "intent": "create_account",
                "response": "Sure.",
            },
            {
                "flags": "B",
                "instruction": "",
                "category": "ACCOUNT",
                "intent": "create_account",
                "response": "No request.",
            },
        ]

        cleaned, summary = clean_records(records, self.columns)

        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned[0]["instruction"], "help me")
        self.assertEqual(summary["dropped_exact_duplicate_rows"], 1)
        self.assertEqual(summary["dropped_missing_rows"], 1)

    def test_repeated_prompts_stay_in_one_split(self) -> None:
        records = [
            {
                "flags": "B",
                "instruction": f"request {index}",
                "category": "ACCOUNT",
                "intent": "create_account",
                "response": f"response {index}",
            }
            for index in range(10)
        ]
        records.extend(
            [
                {
                    "flags": "B",
                    "instruction": "same request",
                    "category": "ACCOUNT",
                    "intent": "create_account",
                    "response": "first answer",
                },
                {
                    "flags": "I",
                    "instruction": " SAME   REQUEST ",
                    "category": "ACCOUNT",
                    "intent": "create_account",
                    "response": "another answer",
                },
            ]
        )

        splits = split_records(records, seed=7)
        assignments = {
            name
            for name, rows in splits.items()
            if any(row["instruction"].strip().casefold() == "same request" for row in rows)
        }

        self.assertEqual(len(assignments), 1)
        self.assertEqual(sum(map(len, splits.values())), len(records))

    def test_training_example_includes_chat_template_text(self) -> None:
        class FakeTokenizer:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                self.assert_options = (tokenize, add_generation_prompt)
                return f"<user>{messages[0]['content']}<assistant>{messages[1]['content']}"

        record = {
            "flags": "B",
            "instruction": "help me",
            "category": "ACCOUNT",
            "intent": "create_account",
            "response": "Sure.",
        }
        tokenizer = FakeTokenizer()

        example = make_training_example(record, tokenizer)

        self.assertEqual(tokenizer.assert_options, (False, False))
        self.assertEqual(example["text"], "<user>help me<assistant>Sure.")
        self.assertEqual(example["messages"][0]["role"], "user")
        self.assertEqual(example["messages"][1]["role"], "assistant")

    def test_prepare_dataset_saves_formatted_dataset_and_jsonl(self) -> None:
        class FakeDataset:
            column_names = ["flags", "instruction", "category", "intent", "response"]

            def to_list(self):
                return [
                    {
                        "flags": "B",
                        "instruction": f"request {index}",
                        "category": "ACCOUNT",
                        "intent": "create_account",
                        "response": f"response {index}",
                    }
                    for index in range(10)
                ]

        class FakeTokenizer:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return f"{messages[0]['content']} -> {messages[1]['content']}"

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            with patch(
                "customer_support_llm.data.prepare_dataset.load_dataset",
                return_value=FakeDataset(),
            ):
                report = prepare_dataset(
                    output_dir,
                    seed=42,
                    tokenizer=FakeTokenizer(),
                )

            saved_dataset = load_from_disk(str(output_dir / "bitext_chat"))
            self.assertEqual(len(saved_dataset["train"]), 8)
            self.assertEqual(len(saved_dataset["validation"]), 1)
            self.assertEqual(len(saved_dataset["test"]), 1)
            self.assertEqual(
                sum(len(split) for split in saved_dataset.values()),
                10,
            )
            all_examples = []
            for split in saved_dataset.values():
                all_examples.extend(split.to_list())
            self.assertIn("request 0 -> response 0", [row["text"] for row in all_examples])
            self.assertEqual(report["formatted_dataset"], str(output_dir / "bitext_chat"))
            self.assertTrue((output_dir / "dataset_report.json").exists())

            with (output_dir / "train.jsonl").open(encoding="utf-8") as file:
                first_example = json.loads(file.readline())
            self.assertIn("messages", first_example)
            self.assertIn("text", first_example)


if __name__ == "__main__":
    unittest.main()
