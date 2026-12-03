# Equipo6-Midterm

## Setup

python3 -m venv venv
source venv/bin/activate       
Windows: venv\Scripts\activate
pip install -r requirements.txt   # only needed to download the dataset

## Get the data and train the model

python3 hugging_face_download.py:
downloads ParaDetox (s-nlp/paradetox) and creates data/train.csv and data/test.csv (text,label: toxic = 1, neutral = 0)
plus data/pairs_train.csv and data/pairs_test.csv (toxic,neutral) for detection.py.
80% train / 20% test, split by toxic comment so no test sentence is seen during training.

python3 main.py --data data/train.csv --retrain:
trains and saves model.json

Important: always run it this way the first time, and again every time the data changes.
- If model.json already exists, `python3 main.py` (without --retrain) just loads it and does not train again,
  so it can silently use a model trained with old data (e.g. the previous tweet_eval dataset).
- The default --data path is data/train_sample.csv, which does not exist, so always pass --data data/train.csv.

After that, `python3 main.py` reuses the saved model.json.

## Evaluate and compare
python3 compare_knn.py     # logistic regression vs. KNN baseline

## Evaluation (numbers, tables and plots for the report)
python3 evaluation.py                 # everything: detection, KNN, rewriting quality
python3 evaluation.py --skip-knn      # faster, without the KNN comparison
python3 evaluation.py --skip-determinism   # without retraining in new processes

Outputs in results/: tables.md (all tables in Markdown), one .csv per table,
time_vs_length.png, time_vs_dictionary.png, scalability.png, and config.json (seed, sample sizes, machine, git commit).
Fixed setup: seed 42, the same 500 toxic comments from pairs_test (saved in results/sample_comments.csv).

Tables: detection (naive vs Aho-Corasick), time vs length, time vs dictionary size,
classification (logistic vs KNN), rewriting quality (incl. completeness), quality thresholds
(met / not met, defined in CONFIG["quality_thresholds"]), scalability (100-2000 comments),
consistency (repeated executions) and determinism (retrained in new processes with different
PYTHONHASHSEED, plus the remaining sources of variation).

Optional:
- pip install matplotlib             -> plots
- pip install sentence-transformers  -> meaning preservation with embeddings (otherwise n-gram cosine)
- LLM baseline: send results/sample_comments.csv to the LLM, save a CSV with columns toxic,rewrite and run
  python3 evaluation.py --llm-csv data/llm_rewrites.csv
  (pass 2+ CSVs from repeated runs of the same LLM to measure its consistency:
   --llm-csv llm_1.csv llm_2.csv llm_3.csv)
  (or a local model: --llm-model google/flan-t5-base)
- Independent toxicity scorer: --tox-model s-nlp/roberta_toxicity_classifier
