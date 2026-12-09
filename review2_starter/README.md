# Explainable Semantic Plagiarism Detection — Review 2 starter

This starter implements the core pairwise comparison stages from the Review 2 plan:
TF-IDF lexical similarity, SBERT semantic similarity, hybrid fusion, and validation-only
selection of alpha and threshold.

## Project structure

- `src/text_processing.py`: PDF/DOCX extraction, sentence splitting, 3-sentence passages with stride 1.
- `src/scoring.py`: TF-IDF, SBERT, hybrid score, binary metrics and validation search.
- `src/run_experiment.py`: experiment runner for a prepared pairwise CSV.
- `tests/test_scoring.py`: small unit tests for formulas and metrics.

## Setup (Windows Command Prompt)

```cmd
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Input CSV

Prepare a CSV with these exact columns:

```csv
left_text,right_text,label,split
"original passage","matching passage",1,train
"unrelated passage","different passage",0,train
"source text","paraphrased text",1,validation
"topic A text","topic A but different claim",0,validation
"source text","test paraphrase",1,test
"unrelated text","test unrelated text",0,test
```

These rows are only an illustration of the format, not PAN 2013 data or experimental results.
Use the official dataset and your documented split. Keep all related document pairs in only
one split to prevent leakage.

## Run

From the repository root:

```cmd
python src\run_experiment.py --csv data\pairs.csv
```

Outputs are written to `results\experiment_metrics.json` and
`results\test_predictions.csv`.

## Important research protocol notes

1. Do not report the illustrative CSV rows as results.
2. Select alpha and threshold using validation data only; freeze them before evaluating test.
3. For a fair comparison, tune each single-model baseline on validation separately and
   report its frozen test metrics as well. The starter currently uses the selected hybrid
   threshold for the three displayed test score columns, so extend the protocol before
   using those baseline numbers in the final paper.
4. Add hard-negative evaluation as a separate, clearly identified dataset; do not mix it
   silently into PAN 2013.
5. The live web-search/source retrieval API is intentionally not implemented here. It is
   still marked open in the Review 2 plan. Add it only after selecting and documenting a
   provider. Report Hit@5 separately from plagiarism F1.
6. This starter does not claim that the PAN 2013 main experiment has been completed.

## Test

```cmd
python -m pytest -q
```
