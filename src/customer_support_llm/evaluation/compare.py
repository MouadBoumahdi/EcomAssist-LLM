"""Put the results of several models side by side (tables and charts)."""

import json
from pathlib import Path

import pandas as pd

# Values copied from each training_summary.json into the comparison table.
TRAINING_COLUMNS = [
    "train_loss",
    "eval_loss",
    "trainable_parameters",
    "global_steps",
    "training_minutes",
    "peak_gpu_memory_gb",
    "optimizer",
]


def load_training_summaries(run_dirs):
    """Read training_summary.json of each run, e.g. {"LoRA": dir, "QLoRA": dir}.

    A missing file or value gives an empty cell instead of an error, so the
    table still works when only one model has been trained.
    """
    rows = []
    for model_name, run_dir in run_dirs.items():
        row = {"model": model_name}
        summary_path = Path(run_dir) / "training_summary.json"
        summary = {}
        if summary_path.exists():
            with summary_path.open(encoding="utf-8") as summary_file:
                summary = json.load(summary_file)
        for column in TRAINING_COLUMNS:
            row[column] = summary.get(column)
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")
