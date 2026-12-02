import html

import pandas as pd
import streamlit as st
from transformers import pipeline

MODEL_ID = "abd87/company-ner-bert"  # change if your Hub username or model name differs

COLORS = {
    "PERSON": "#ffd6a5",
    "ORG": "#caffbf",
    "GPE": "#9bf6ff",
    "LOC": "#a0c4ff",
    "DATE": "#ffc6ff",
    "TIME": "#fdffb6",
    "MONEY": "#bdb2ff",
    "PER": "#ffd6a5",
    "MISC": "#e0e0e0",
}
DEFAULT_COLOR = "#e0e0e0"

st.set_page_config(page_title="Company NER System", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    return pipeline(
        "token-classification",
        model=MODEL_ID,
        aggregation_strategy="simple",
    )


def highlight(text, entities):
    out, last = [], 0
    for e in sorted(entities, key=lambda x: x["start"]):
        out.append(html.escape(text[last:e["start"]]))
        color = COLORS.get(e["entity_group"], DEFAULT_COLOR)
        out.append(
            f'<mark style="background:{color};padding:2px 6px;border-radius:6px;color:#111">'
            f'{html.escape(text[e["start"]:e["end"]])} '
            f'<small><b>{html.escape(e["entity_group"])}</b></small></mark>'
        )
        last = e["end"]
    out.append(html.escape(text[last:]))
    return "".join(out).replace("\n", "<br>")


st.title("Company NER System")
st.write(
    "Automatically extracts persons, organizations, locations, dates and other "
    "named entities from documents, customer messages and reports."
)

ner = load_model()

with st.sidebar:
    st.header("Settings")
    min_score = st.slider("Minimum confidence", 0.0, 1.0, 0.5, 0.05)
    st.caption(f"Model: {MODEL_ID}")

uploaded = st.file_uploader("Upload a .txt file (optional)", type=["txt"])
default_text = (
    "Ali Khan from Microsoft visited Karachi on 5 March 2024 to meet the customer. "
    "The invoice of $2,500 is due next Friday."
)
text = st.text_area(
    "Or paste text here",
    value=uploaded.read().decode("utf-8", errors="ignore") if uploaded else default_text,
    height=220,
)

if st.button("Extract entities", type="primary"):
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        with st.spinner("Running model..."):
            entities = [e for e in ner(text) if e["score"] >= min_score]

        if not entities:
            st.info("No entities found.")
        else:
            st.subheader("Highlighted text")
            st.markdown(highlight(text, entities), unsafe_allow_html=True)

            df = pd.DataFrame(
                [
                    {
                        "Text": text[e["start"]:e["end"]],
                        "Type": e["entity_group"],
                        "Score": round(float(e["score"]), 3),
                    }
                    for e in entities
                ]
            )
            st.subheader("Extracted entities")
            st.dataframe(df, use_container_width=True)
            st.download_button(
                "Download as CSV",
                df.to_csv(index=False).encode("utf-8"),
                file_name="entities.csv",
                mime="text/csv",
            )
