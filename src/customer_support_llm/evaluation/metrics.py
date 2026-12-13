"""Automatic metrics that compare a generated answer with the reference answer.

- BLEU: counts the groups of 1 to 4 words shared with the reference (0-100).
- ROUGE: overlap of words (ROUGE-1), word pairs (ROUGE-2) and the longest
  common word sequence (ROUGE-L) with the reference (0-1).
- BERTScore: compares the meaning with a BERT model, so synonyms also
  count (0-1, usually between 0.8 and 1 for English text).
"""

import evaluate

# A smaller BERT model than the default (roberta-large, 1.4 GB): faster on Colab.
# Use "roberta-large" for the "official" BERTScore value.
DEFAULT_BERTSCORE_MODEL = "distilbert-base-uncased"


def compute_text_metrics(
    predictions,
    references,
    use_bertscore=True,
    bertscore_model=DEFAULT_BERTSCORE_MODEL,
    load_metric=evaluate.load,
):
    """Return BLEU, ROUGE and (optionally) BERTScore for a list of answers.

    load_metric is evaluate.load; the tests replace it to work offline.
    """
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length.")
    if not predictions:
        raise ValueError("There are no answers to evaluate.")

    results = {"num_examples": len(predictions)}

    # sacrebleu accepts several references per answer, so each one is a list.
    bleu = load_metric("sacrebleu")
    bleu_result = bleu.compute(
        predictions=predictions,
        references=[[reference] for reference in references],
    )
    results["bleu"] = bleu_result["score"]

    rouge = load_metric("rouge")
    rouge_result = rouge.compute(predictions=predictions, references=references)
    for name in ["rouge1", "rouge2", "rougeL"]:
        results[name] = float(rouge_result[name])

    if use_bertscore:
        bertscore = load_metric("bertscore")
        bertscore_result = bertscore.compute(
            predictions=predictions,
            references=references,
            lang="en",
            model_type=bertscore_model,
        )
        f1_scores = bertscore_result["f1"]
        results["bertscore_f1"] = sum(f1_scores) / len(f1_scores)

    return results
