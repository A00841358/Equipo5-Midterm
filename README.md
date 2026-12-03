# Equipo6-Midterm

## Setup

python3 -m venv venv
source venv/bin/activate       
Windows: venv\Scripts\activate
pip install -r requirements.txt   # only needed to download the dataset and for the plots

On Windows use `python` instead of `python3` in all the commands.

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

## Detoxify comments (search_llm.py)

Lowers the toxicity of a comment by changing as few words as possible:

1. Logistic regression gives the toxicity score. Below 0.5 the comment is not changed.
2. Aho-Corasick finds the toxic words (detection.py).
3. The possible replacements come from what people wrote in ParaDetox (data/pairs_train.csv).
4. Greedy or beam search applies the best edits and stops as soon as the score is below 0.5.
5. A local LLM reviews only the ambiguous edits: sensitive words (death, kill...) and changes that
   less than 40% of people would make. It answers accept, soften or reject, with at most 3 calls per comment.

### Install the LLM (once)

Install [Ollama](https://ollama.com/download), leave it open and download the model (3.3 GB):

```
ollama pull qwen3.5:4b
```

It was tested on Windows 11 with an NVIDIA RTX 4050 (6 GB).

### Run it

First download the data and train the model (section above). Then:

```
python3 search_llm.py                                    # demo with greedy search
python3 search_llm.py --beam 3                           # beam search
python3 search_llm.py --comment "Your videos are trash" --context "A comment on a video"
python3 search_llm.py --llm fake                         # simulated LLM, works without Ollama
python3 -m unittest test_search_llm                      # tests, work without Ollama
```

### Evaluate it

Both scripts need Ollama open and use the same 200 toxic comments from the test data.

```
python3 eval_llm.py         # LLM answers vs. what people did, and quality of greedy and beam (about 2 min)
python3 eval_baseline.py    # comparison with "the LLM rewrites everything", and consistency in 5 runs (about 10 min)
```

eval_llm.py prints its tables and eval_baseline.py also saves them in resultados_baseline.txt. Saved results:

- resultados_llm.txt: output of eval_llm.py
- resultados_baseline.txt: output of eval_baseline.py
- resultados_knn.txt: logistic regression vs. KNN with all the ParaDetox data (times and quality)

| Average per comment | Non-toxic | chrF | Words changed | LLM calls | Tokens |
|---|---|---|---|---|---|
| LLM rewrites everything | 87.5% | 0.635 | 4.45 | 1.00 | 78.2 |
| Greedy without LLM | 99.5% | 0.769 | 1.40 | 0 | 0 |
| Greedy + LLM | 99.0% | 0.767 | 1.37 | 0.21 | 19.1 |
| Beam (width 3) + LLM | 99.0% | 0.769 | 1.34 | 0.28 | 25.3 |

Limitations: "non-toxic" is decided by our own classifier, which favors our system. chrF rewards small
changes (the original comment without any edit gets 0.735). Some outputs are not grammatical.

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
