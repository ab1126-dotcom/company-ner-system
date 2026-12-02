# Company NER System

Named Entity Recognition (NER) system that automatically extracts persons, organizations,
locations, dates and other entities from company documents, customer messages and reports.

- **Model:** `bert-base-cased` fine-tuned on OntoNotes 5 (Hugging Face Hub: `abd87/company-ner-bert`)
- **Training:** Hugging Face `transformers` + `datasets`, evaluated with `seqeval` (precision, recall, F1)
- **Demo apps:** Streamlit (this repo) and a Gradio Space on Hugging Face

## Run locally

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Project structure

```
app.py             Streamlit web app
requirements.txt   Dependencies
README.md          This file
```
