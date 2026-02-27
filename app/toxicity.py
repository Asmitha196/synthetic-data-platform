from functools import lru_cache

from transformers import pipeline


@lru_cache(maxsize=1)
def _get_classifier():
    return pipeline("sentiment-analysis")


def score_toxicity(text: str) -> float:
    cleaned_text = text.strip()
    if not cleaned_text:
        return 0.0

    result = _get_classifier()(cleaned_text[:512])[0]
    label = result["label"].upper()
    confidence = float(result["score"])
    toxicity_score = confidence if label == "NEGATIVE" else 1.0 - confidence
    return round(max(0.0, min(1.0, toxicity_score)), 4)

