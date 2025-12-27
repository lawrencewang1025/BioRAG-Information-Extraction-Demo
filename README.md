# BioRAG: Retrieval-Augmented Information Extraction (BC5CDR)

This project is a minimal, reproducible RAG-style information extraction demo for biomedical text. It uses the classic **BC5CDR** corpus (tner/bc5cdr) and a simple retrieval-augmented dictionary matching baseline:

- Retrieval: TF-IDF over training documents
- Augmentation: entities from the top-k retrieved documents
- Extraction: dictionary matching against the test document
- Evaluation: precision/recall/F1 vs gold entities
- UI: Gradio chatbot-style interface with an editable steps panel

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Prepare data (downloads the dataset and saves processed JSONL):

```bash
python3 scripts/prepare_data.py
```

Build the retrieval index (optional, will be built on-demand if missing):

```bash
python3 scripts/build_index.py
```

Run a small evaluation:

```bash
python3 scripts/run_eval.py --max-test 50 --show-samples 2
```

Launch the Gradio UI:

```bash
python3 src/app.py
```

## Editable steps

Pipeline steps live in `config/steps.yaml`. The Gradio UI has an **Editable Steps** tab that lets you edit and save the file from the browser.

## Project layout

```
config/
  settings.yaml        # pipeline knobs
  steps.yaml           # editable steps shown in UI
scripts/
  prepare_data.py      # download/process dataset
  build_index.py       # build and save TF-IDF index
  run_eval.py          # batch evaluation
src/
  app.py               # Gradio UI
  data.py              # dataset loader
  rag.py               # retrieval + extraction
  utils.py             # helpers
artifacts/
  index_tner_bc5cdr.joblib # optional saved index
```

## Notes

- This is a baseline to demonstrate the end-to-end RAG flow. You can swap the extraction step with a biomedical NER model or an LLM when ready.
- The dataset is fetched via the Hugging Face `datasets` loader (`tner/bc5cdr`).
- `config/settings.yaml` includes the `id2label` mapping because the BC5CDR tags are stored as integers without label names.
