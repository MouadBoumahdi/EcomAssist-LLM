"""Human evaluation: a person scores the answers without knowing the model.

1. make_human_eval_sheet writes a CSV file to fill in (Excel, LibreOffice...).
   For each question, the answers of the models are shuffled and called
   "A", "B", "C": the person does not know which model wrote what ("blind"
   evaluation, so nobody favours their preferred model).
2. A second file, the "key", remembers which letter is which model.
3. summarize_human_eval reads both files and gives the average score per model.
"""

import random

import pandas as pd

# Each criterion is scored from 1 (bad) to 5 (very good).
CRITERIA = {
    "pertinence": "Répond-elle vraiment à la question du client ?",
    "exactitude": "Les étapes et informations sont-elles correctes, sans rien inventer ?",
    "ton": "Est-elle polie, claire et professionnelle ?",
}


def make_human_eval_sheet(predictions_by_model, num_questions=20, seed=42):
    """Build the sheet to fill in and its key.

    predictions_by_model: {"base": [rows], "lora": [rows], ...}, where each row
    has "instruction", "reference" and "prediction", in the same order for
    every model.
    Returns (sheet, key) as two pandas DataFrames.
    """
    model_names = list(predictions_by_model)
    num_rows = len(predictions_by_model[model_names[0]])
    for model_name in model_names:
        if len(predictions_by_model[model_name]) != num_rows:
            raise ValueError("Every model must answer the same questions.")

    rng = random.Random(seed)
    question_ids = rng.sample(range(num_rows), min(num_questions, num_rows))

    sheet_rows = []
    key_rows = []
    for question_number, row_index in enumerate(question_ids, start=1):
        first_row = predictions_by_model[model_names[0]][row_index]
        shuffled_models = model_names[:]
        rng.shuffle(shuffled_models)
        for position, model_name in enumerate(shuffled_models):
            letter = "ABCDEFGH"[position]
            sheet_row = {
                "question_id": question_number,
                "answer_id": letter,
                "question": first_row["instruction"],
                "reference": first_row["reference"],
                "answer": predictions_by_model[model_name][row_index]["prediction"],
            }
            for criterion in CRITERIA:
                sheet_row[criterion] = ""  # to fill in: 1 to 5
            sheet_row["comment"] = ""
            sheet_rows.append(sheet_row)
            key_rows.append(
                {"question_id": question_number, "answer_id": letter, "model": model_name}
            )

    return pd.DataFrame(sheet_rows), pd.DataFrame(key_rows)


def summarize_human_eval(sheet, key):
    """Average score of each model for each criterion (only filled rows)."""
    merged = sheet.merge(key, on=["question_id", "answer_id"])
    for criterion in CRITERIA:
        merged[criterion] = pd.to_numeric(merged[criterion], errors="coerce")

    scored = merged.dropna(subset=list(CRITERIA), how="all")
    if scored.empty:
        raise ValueError("No score was filled in the human evaluation sheet yet.")

    summary = scored.groupby("model")[list(CRITERIA)].mean()
    summary["moyenne"] = summary.mean(axis=1)
    summary["answers_scored"] = scored.groupby("model").size()
    return summary.round(2)
