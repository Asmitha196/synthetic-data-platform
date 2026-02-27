import re
from functools import lru_cache

import spacy

EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_PATTERN = re.compile(r"\+?\d[\d().\-\s]{8,}\d")
ENTITY_MAP = {
    "PERSON": "<PERSON>",
    "ORG": "<ORG>",
    "GPE": "<LOCATION>",
    "LOC": "<LOCATION>",
}


@lru_cache(maxsize=1)
def _get_nlp():
    try:
        return spacy.load("en_core_web_sm")
    except OSError as exc:
        raise RuntimeError(
            "spaCy model 'en_core_web_sm' is required. "
            "Install it with: python -m spacy download en_core_web_sm"
        ) from exc


def _replace_phone(match: re.Match[str]) -> str:
    token = match.group(0)
    digit_count = sum(char.isdigit() for char in token)
    return "<PHONE>" if digit_count >= 10 else token


def redact_privacy(text: str) -> str:
    if not text:
        return ""

    redacted_text = text
    doc = _get_nlp()(redacted_text)

    for ent in sorted(doc.ents, key=lambda entity: entity.start_char, reverse=True):
        replacement = ENTITY_MAP.get(ent.label_)
        if replacement:
            redacted_text = (
                redacted_text[: ent.start_char] + replacement + redacted_text[ent.end_char :]
            )

    redacted_text = EMAIL_PATTERN.sub("<EMAIL>", redacted_text)
    redacted_text = PHONE_PATTERN.sub(_replace_phone, redacted_text)
    return redacted_text
