import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from app.generator import generate_text
from app.privacy import redact_privacy
from app.toxicity import score_toxicity

st.set_page_config(page_title="Synthetic Data Platform", layout="wide")
st.title("Synthetic Data Platform")
st.markdown(
    "This platform generates synthetic training data, removes personal information, "
    "and evaluates toxicity to support low-resource language AI development."
)
st.caption("Generate synthetic text, redact private data, and score toxicity.")

if "records" not in st.session_state:
    st.session_state.records = []

def _contains_hindi(text: str) -> bool:
    return any("\u0900" <= char <= "\u097F" for char in text)


with st.container():
    input_col, control_col = st.columns([3, 1])

    with input_col:
        prompt = st.text_area("Prompt", height=180, placeholder="Type your prompt here...")

    with control_col:
        language = st.selectbox("Language", ["Auto", "English", "Multilingual"])
        with st.expander("Advanced Settings", expanded=False):
            temperature = st.slider(
                "Temperature", min_value=0.1, max_value=1.5, value=0.8, step=0.1
            )
        generate_clicked = st.button("Generate", type="primary", use_container_width=True)

resolved_language = language
if language == "Auto":
    resolved_language = "Multilingual" if _contains_hindi(prompt) else "English"
    st.write(f"Detected Language: **{resolved_language}**")

if generate_clicked:
    if not prompt.strip():
        st.warning("Please enter a prompt before generating.")
    else:
        model_prompt = prompt.strip()
        if resolved_language == "Multilingual":
            model_prompt = f"Continue in a multilingual style: {model_prompt}"

        raw_text = generate_text(model_prompt, temperature=temperature, max_new_tokens=100)
        redacted_text = redact_privacy(raw_text)
        toxicity_score = score_toxicity(redacted_text)

        st.session_state.records.append(
            {
                "Prompt": prompt.strip(),
                "Raw Generated Text": raw_text,
                "Redacted Text": redacted_text,
                "Toxicity Score": toxicity_score,
            }
        )

if st.session_state.records:
    latest = st.session_state.records[-1]
    toxicity_value = float(latest["Toxicity Score"])

    st.subheader("Generated Output")
    raw_col, redacted_col = st.columns(2)
    with raw_col:
        st.markdown("**Raw Generated Text**")
        st.write(latest["Raw Generated Text"])
    with redacted_col:
        st.markdown("**Redacted Text**")
        st.write(latest["Redacted Text"])

    st.markdown("### Toxicity Analysis")
    fig, ax = plt.subplots(figsize=(8, 2.5))
    bar_color = "green" if toxicity_value < 0.5 else "red"
    ax.barh(["Toxicity Score"], [toxicity_value], color=bar_color)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Score")
    ax.set_title("Toxicity Analysis")
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.write(f"Toxicity Score: **{toxicity_value:.4f}**")
    st.markdown("---")

    df = pd.DataFrame(st.session_state.records)
    st.markdown("### Full Generated Dataset")
    st.dataframe(df, use_container_width=True)

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download CSV",
        data=csv_bytes,
        file_name="synthetic_data.csv",
        mime="text/csv",
    )
else:
    st.subheader("Generated Output")
    st.write("No generated records yet. Enter a prompt and click Generate to begin.")
