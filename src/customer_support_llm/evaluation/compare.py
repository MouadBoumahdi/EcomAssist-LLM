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


# Names shown in tables and charts.
METRIC_LABELS = {
    "bleu": "BLEU (0-100)",
    "rouge1": "ROUGE-1",
    "rouge2": "ROUGE-2",
    "rougeL": "ROUGE-L",
    "bertscore_f1": "BERTScore F1",
}


def make_metrics_table(metrics_by_model):
    """Turn {"base": {...}, "lora": {...}} into a table with one row per model."""
    table = pd.DataFrame.from_dict(metrics_by_model, orient="index")
    table.index.name = "model"
    columns = [column for column in ["num_examples", *METRIC_LABELS] if column in table]
    return table[columns]


def plot_metrics(table, output_path=None):
    """Draw one small bar chart per metric, models side by side."""
    # Imported here so the tables work even without matplotlib.
    import matplotlib

    if output_path is not None:
        matplotlib.use("Agg")  # draw into a file, no window needed
    import matplotlib.pyplot as plt

    metrics = [metric for metric in METRIC_LABELS if metric in table]
    figure, axes = plt.subplots(1, len(metrics), figsize=(3.2 * len(metrics), 3.5))
    if len(metrics) == 1:
        axes = [axes]

    for axis, metric in zip(axes, metrics):
        values = table[metric]
        bars = axis.bar(values.index, values.values, color="#4C72B0")
        axis.bar_label(bars, fmt="%.2f" if metric != "bleu" else "%.1f", fontsize=8)
        axis.set_title(METRIC_LABELS[metric], fontsize=10)
        axis.set_ylim(0, values.max() * 1.2 if values.max() > 0 else 1)
        axis.tick_params(axis="x", labelrotation=20)

    figure.suptitle("Comparaison des modèles sur le jeu de test")
    figure.tight_layout()
    if output_path is not None:
        figure.savefig(output_path, dpi=120)
    return figure
