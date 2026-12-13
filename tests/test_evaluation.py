import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import sacrebleu
from rouge_score import rouge_scorer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from customer_support_llm.evaluation import evaluate_models  # noqa: E402
from customer_support_llm.evaluation.compare import (  # noqa: E402
    make_metrics_table,
    plot_metrics,
)
from customer_support_llm.evaluation.human_eval import (  # noqa: E402
    CRITERIA,
    make_human_eval_sheet,
    summarize_human_eval,
)
from customer_support_llm.evaluation.metrics import compute_text_metrics  # noqa: E402
from customer_support_llm.inference.generate import generate_answers  # noqa: E402
from test_train_lora import make_tiny_model, make_tiny_tokenizer  # noqa: E402


class FakeMetric:
    """Same interface as evaluate.load(...), computed locally (no download)."""

    def __init__(self, name):
        self.name = name

    def compute(self, predictions, references, **kwargs):
        if self.name == "sacrebleu":
            reference_streams = [list(stream) for stream in zip(*references)]
            return {"score": sacrebleu.corpus_bleu(predictions, reference_streams).score}
        if self.name == "rouge":
            scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"])
            scores = [scorer.score(r, p) for p, r in zip(predictions, references)]
            return {
                name: sum(score[name].fmeasure for score in scores) / len(scores)
                for name in ["rouge1", "rouge2", "rougeL"]
            }
        if self.name == "bertscore":
            f1 = [1.0 if p == r else 0.5 for p, r in zip(predictions, references)]
            return {"precision": f1, "recall": f1, "f1": f1}
        raise ValueError(self.name)


def make_rows(answers):
    return [
        {
            "instruction": f"question {index}",
            "reference": f"reference {index}",
            "prediction": answer,
        }
        for index, answer in enumerate(answers)
    ]


class MetricsTests(unittest.TestCase):
    def test_identical_answers_get_perfect_scores(self) -> None:
        answers = ["you can track your order in your account", "a refund takes five days"]

        results = compute_text_metrics(answers, answers, load_metric=FakeMetric)

        self.assertEqual(results["num_examples"], 2)
        self.assertAlmostEqual(results["bleu"], 100.0)
        self.assertAlmostEqual(results["rouge1"], 1.0)
        self.assertAlmostEqual(results["rougeL"], 1.0)
        self.assertAlmostEqual(results["bertscore_f1"], 1.0)

    def test_different_answers_score_lower_and_bertscore_is_optional(self) -> None:
        results = compute_text_metrics(
            ["please contact our team"],
            ["you can track your order in your account"],
            use_bertscore=False,
            load_metric=FakeMetric,
        )

        self.assertLess(results["bleu"], 50)
        self.assertLess(results["rouge1"], 0.5)
        self.assertNotIn("bertscore_f1", results)

    def test_lengths_must_match(self) -> None:
        with self.assertRaises(ValueError):
            compute_text_metrics(["a"], ["a", "b"], load_metric=FakeMetric)


class HumanEvalTests(unittest.TestCase):
    def test_sheet_hides_models_and_summary_averages_scores(self) -> None:
        predictions = {
            "base": make_rows(["base 0", "base 1", "base 2"]),
            "lora": make_rows(["lora 0", "lora 1", "lora 2"]),
        }

        sheet, key = make_human_eval_sheet(predictions, num_questions=2, seed=0)

        self.assertEqual(len(sheet), 4)  # 2 questions x 2 models
        self.assertNotIn("model", sheet.columns)
        self.assertEqual(set(sheet["answer_id"]), {"A", "B"})

        merged = sheet.merge(key, on=["question_id", "answer_id"])
        for criterion in CRITERIA:
            sheet[criterion] = [5 if model == "lora" else 3 for model in merged["model"]]

        summary = summarize_human_eval(sheet, key)
        self.assertEqual(summary.loc["lora", "moyenne"], 5)
        self.assertEqual(summary.loc["base", "moyenne"], 3)
        self.assertEqual(summary.loc["base", "answers_scored"], 2)

    def test_empty_sheet_is_reported(self) -> None:
        sheet, key = make_human_eval_sheet({"base": make_rows(["a"])}, num_questions=1)

        with self.assertRaises(ValueError):
            summarize_human_eval(sheet, key)


class CompareTests(unittest.TestCase):
    def test_metrics_table_and_chart(self) -> None:
        table = make_metrics_table(
            {
                "base": {"num_examples": 2, "bleu": 5.0, "rouge1": 0.2, "rougeL": 0.1},
                "lora": {"num_examples": 2, "bleu": 30.0, "rouge1": 0.5, "rougeL": 0.4},
            }
        )
        self.assertEqual(list(table.index), ["base", "lora"])
        self.assertEqual(list(table.columns), ["num_examples", "bleu", "rouge1", "rougeL"])

        with tempfile.TemporaryDirectory() as temporary_dir:
            chart_path = Path(temporary_dir) / "metrics.png"
            plot_metrics(table, chart_path)
            self.assertGreater(chart_path.stat().st_size, 0)


class GenerateAnswersTests(unittest.TestCase):
    def test_batch_generation_returns_one_answer_per_question(self) -> None:
        tokenizer = make_tiny_tokenizer()
        model = make_tiny_model(tokenizer)
        model.eval()

        answers = generate_answers(
            model,
            tokenizer,
            ["where is my order", "refund", "track my order"],
            max_new_tokens=3,
            batch_size=2,
        )

        self.assertEqual(len(answers), 3)
        self.assertTrue(all(isinstance(answer, str) for answer in answers))
        self.assertEqual(tokenizer.padding_side, "right")


class EvaluateModelsScriptTests(unittest.TestCase):
    def test_script_writes_predictions_metrics_and_human_sheet(self) -> None:
        tokenizer = make_tiny_tokenizer()
        model = make_tiny_model(tokenizer)
        records = [
            {"instruction": "where is my order", "response": "track it here",
             "category": "ORDER", "intent": "track_order"},
            {"instruction": "refund", "response": "here is my refund",
             "category": "REFUND", "intent": "get_refund"},
        ]

        def fake_metrics(predictions, references, **kwargs):
            return compute_text_metrics(
                predictions, references, use_bertscore=False, load_metric=FakeMetric
            )

        with tempfile.TemporaryDirectory() as temporary_dir:
            data_dir = Path(temporary_dir) / "processed"
            data_dir.mkdir()
            evaluate_models.write_jsonl(data_dir / "test.jsonl", records)
            output_dir = Path(temporary_dir) / "evaluation"
            argv = [
                "evaluate_models.py",
                "--data-dir", str(data_dir),
                "--output-dir", str(output_dir),
                "--models", "base", "lora",
                "--max-new-tokens", "3",
            ]

            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(evaluate_models, "load_model",
                                      return_value=(model, tokenizer)) as fake_load, \
                    mock.patch.object(evaluate_models, "compute_text_metrics",
                                      side_effect=fake_metrics):
                evaluate_models.main()
                self.assertEqual(fake_load.call_count, 2)

                # Second run: the saved answers are reused, no model is loaded.
                fake_load.reset_mock()
                evaluate_models.main()
                fake_load.assert_not_called()

            self.assertEqual(len(evaluate_models.read_jsonl(output_dir / "predictions_lora.jsonl")), 2)
            metrics = json.loads((output_dir / "metrics.json").read_text())
            self.assertEqual(set(metrics), {"base", "lora"})
            self.assertTrue((output_dir / "metrics.csv").exists())
            self.assertTrue((output_dir / "metrics.png").exists())
            self.assertTrue((output_dir / "human_eval_sheet.csv").exists())
            self.assertTrue((output_dir / "human_eval_key.csv").exists())


if __name__ == "__main__":
    unittest.main()
