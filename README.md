# synthetic-data-platform

Minimal hackathon-ready app for synthetic text generation, privacy redaction, and toxicity scoring.

## Features

- Synthetic text generation using HuggingFace `distilgpt2`
- Privacy redaction using spaCy NER (`PERSON`, `ORG`, `GPE`) plus regex for email and phone
- Toxicity scoring using HuggingFace `sentiment-analysis` pipeline
- Streamlit UI with prompt input, language selection, results table, and CSV download

## Project Structure

```text
synthetic-data-platform/
|-- app/
|   |-- __init__.py
|   |-- generator.py
|   |-- privacy.py
|   `-- toxicity.py
|-- ui/
|   `-- streamlit_app.py
|-- requirements.txt
`-- README.md
```

## Setup

```bash
cd synthetic-data-platform
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Run

```bash
streamlit run ui/streamlit_app.py
```

## Notes

- The first run downloads model weights from HuggingFace.
- `ui/streamlit_app.py` includes a `sys.path` fix so imports from `app` work reliably.
