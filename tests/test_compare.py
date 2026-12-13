import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from customer_support_llm.evaluation.compare import load_training_summaries  # noqa: E402


class CompareTests(unittest.TestCase):
    def test_training_table_reads_summaries_and_allows_missing_runs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            lora_dir = Path(temporary_dir) / "lora"
            lora_dir.mkdir()
            summary = {"train_loss": 1.2, "eval_loss": 0.9, "optimizer": "adamw_torch"}
            (lora_dir / "training_summary.json").write_text(json.dumps(summary))

            table = load_training_summaries(
                {"LoRA": lora_dir, "QLoRA": Path(temporary_dir) / "missing"}
            )

        self.assertEqual(list(table.index), ["LoRA", "QLoRA"])
        self.assertEqual(table.loc["LoRA", "eval_loss"], 0.9)
        self.assertTrue(pd.isna(table.loc["QLoRA", "train_loss"]))


if __name__ == "__main__":
    unittest.main()
