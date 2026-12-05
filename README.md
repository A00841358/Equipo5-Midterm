# Reducing comment toxicity with the fewest possible edits

Team 6 · Analysis and Design of Advanced Algorithms (TC2038) · Tecnológico de Monterrey · Aug–Dec 2026
Sophia Alexandra Ramos García, Marian Guadalupe Willis Lozano, Regina Elizabeth Flores Sosa, Isabella Salas Corpus

## Problem and motivation

Toxic comments are common on social media: in a 2023 survey by the Anti-Defamation League, 52% of
U.S. adults said they had experienced hate or harassment online. A large language model (LLM) can
rewrite a toxic comment, but that costs one call per comment and the model may change what the
author meant.

Often only one or two words make a comment toxic. In "This damn law caused his death", deleting
"damn" is enough; the fact that someone died must stay. Our system makes that kind of minimal edit
and only asks an LLM when an edit is ambiguous.

## Research question

> Can a search over small word edits make a comment non-toxic with fewer LLM calls than a full
> rewrite, and stay close to a human rewrite?

Formally, for a comment x = (s₁, …, sₙ):

```
minimize |E|   subject to   P(toxic | x′) < τ,   τ = 0.5
```

- **Input:** a toxic comment, split into words, and optionally its conversation context.
- **Output:** the edited comment x′ and the list of edits E that produced it.
- **Constraints:** the score must fall below τ; the meaning must be kept; sensitive words (death,
  kill, …) may not be removed without review; at most L_max = 3 LLM calls per comment.

## Architecture

```mermaid
flowchart TD
    A[Comment + context] --> B[Logistic regression<br/>P toxic]
    B -- below 0.5 --> Z[Returned unchanged]
    B -- 0.5 or more --> C[Aho-Corasick<br/>toxic words and phrases]
    C --> D[Replacement counts<br/>up to k = 5 candidates]
    D --> E[Greedy or beam search<br/>best edits first]
    E <-- only ambiguous edits --> F[Local LLM<br/>accept / soften / reject]
    E --> G[Edited comment + list of edits]
```

| Step | File | Algorithm and data structure | Cost |
|---|---|---|---|
| 1. Classify | `classify.py` | Logistic regression over words and word pairs; negated words get their own weight (`NOT_`, VADER negators). Hash map of weights | O(n) per comment |
| 2. Detect | `detection.py` | Aho-Corasick: trie with failure links over the 248 patterns with weight ≥ 1 | O(n + matches) |
| 3. Propose | `detection.py`, `search_llm.py` | Hash map of how people replaced 9,167 words and phrases in ParaDetox | up to k = 5 per segment |
| 4. Search | `search_llm.py` | Edits sorted by value = drop in toxic weight + 2 ln p (p = how often people make that edit). Greedy stops below τ; beam keeps the 3 best partial solutions | O(nk log nk) to rank |
| 5. Validate | `search_llm.py` | Local LLM (qwen3.5:4b via Ollama), asked only if the word is sensitive or p < 0.4. Answers one word | ≤ 3 calls per comment |

Baselines: `knn.py` (k-nearest neighbors classifier), the naive detector in `evaluation.py`
(rereads the comment once per pattern), and "the LLM rewrites the whole comment" in `eval_baseline.py`.

## Algorithmic justification

- **Logistic regression.** The search needs both a score and the weight of each word. Because the
  score is a sum of weights, the system can estimate how much each edit lowers toxicity before
  applying it. Classifying only adds stored weights and never goes back to the training data.
- **Not KNN.** KNN must keep the whole training set and compare every comment against all of it:
  80.5 ms per comment against 0.017 ms, and lower accuracy (79.7% against 96.2%). It also does not
  say which word is toxic.
- **Aho-Corasick.** Finds every pattern in one pass; adding patterns does not add passes. A naive
  scan rereads the comment once per pattern, O(n · m).
- **Greedy search.** Trying every combination of edits is exponential, O((k + 1)ⁿ). Greedy only
  sorts the edits, O(nk log nk). It is exact only if features are additive and every edit costs
  the same; with word pairs and edit frequencies it is a heuristic.
- **Beam search.** Greedy never undoes a choice; beam keeps B = 3 partial solutions to find shorter
  ones, at about B times the cost.
- **LLM only as a reviewer.** It answers one word for ambiguous edits (at most 8 output tokens), so
  tokens per comment are bounded by L_max · (|prompt| + 8) and are zero for most comments.
- **Determinism.** Classifier, detector and search use fixed data and seeds and break ties by
  position, so their decisions do not depend on the run. The LLM uses temperature 0 and seed 42.

Course topics integrated: string matching (trie + Aho-Corasick), combinatorial optimization and
resource allocation (greedy and beam search under an LLM call budget), and nearest-neighbor search
(KNN, as the classical baseline).

## From M1–M2 to M3–M4

| Milestone | Planned in the Midterm 1 report | Implemented in this repository |
|---|---|---|
| M1 | Logistic regression vs. KNN (about 2,000× faster with 11,916 training comments) | With 24,512 training comments: about 4,700× faster (17 µs vs. 80,548 µs), F1 0.950 vs. 0.678 (`resultados_knn.txt`) |
| M1 | Aho-Corasick vs. naive scan | 36 µs vs. 3,087 µs per comment with 1,641 patterns; the three methods find the same matches (`results/tables.md`) |
| M2 | Fixed queries with verifiable references | 200 toxic test comments chosen with seed 42, each with its human rewrite from ParaDetox |
| M2 | Compare against an unoptimized baseline | The same LLM rewriting the whole comment |
| M2 | Controlled model and sampling | qwen3.5:4b, temperature 0, seed 42, no answer cache, same prompt |
| M2 | Repeated runs; separate algorithm from LLM variability | 5 runs of each system with and without LLM; outputs hashed; classifier trained 5 times and weights hashed |
| M2 | Beam search (planned) | Implemented: `beam_detox`, width 3 |
| M3 | Use the LLM only for ambiguous edits, with a call limit | Sensitive words or p < 0.4, at most L_max = 3 calls (`Reviewer` in `search_llm.py`) |
| M3 | Classifier F1 ≥ 0.75 | 0.950: **met** |
| M3 | Same outputs for the same inputs | 200 of 200 identical outputs in 5 runs: **met** |
| M3 | Thresholds for the rewriting, resources, scalability and consistency | Fixed in `thresholds.py` before the final benchmark: 29 of 30 met (see Results) |
| M4 | Final pipeline and benchmark vs. classical algorithms | `search_llm.py`, `eval_llm.py`, `eval_baseline.py`, `compare_knn.py`, `evaluation.py` |

## Predefined thresholds (M3)

The thresholds are written in `thresholds.py` and were committed before running the final benchmark
(`eval_scalability.py`), so the git history shows that they came before the results. The scripts
read them from that file and report whether each one was met. Comparisons are made on the same
workload; "full LLM rewrite" is the baseline and "unchanged" is the original comment.

| Id | Threshold | Limit | Checked by |
|---|---|---|---|
| Q1 | Comments not toxic after the edits (P(toxic) < 0.5) | ≥ 95% | `eval_scalability.py` |
| Q2 | chrF with the human rewrite | ≥ full LLM rewrite | `eval_scalability.py` |
| Q3 | chrF with the human rewrite | ≥ unchanged comment | `eval_scalability.py` |
| Q4 | Words changed per comment | ≤ 2.0 | `eval_scalability.py` |
| R1 | LLM calls per comment (average) | ≤ 0.5 | `eval_scalability.py` |
| R2 | LLM calls in any comment | ≤ 3 (L_max) | `eval_scalability.py` |
| R3 | LLM tokens per comment | ≤ half of the full LLM rewrite | `eval_scalability.py` |
| R4 | Time per comment | ≤ full LLM rewrite | `eval_scalability.py` |
| S1 | Growth of total time with the workload (log-log slope) | ≤ 1.2 | `eval_scalability.py` |
| S2 | chrF across workloads (max − min) | ≤ 0.05 | `eval_scalability.py` |
| C1 | Identical outputs in 5 runs, algorithm without LLM | 100% | `eval_baseline.py` |
| C2 | Identical outputs in 5 runs, systems with LLM | ≥ 95% | `eval_baseline.py` |
| F1 | Classifier F1 (set in the Midterm 1 report) | ≥ 0.75 | `compare_knn.py` |

Each threshold is checked for greedy without LLM, greedy + LLM and beam + LLM, in every workload
(100, 200, 400 and 800 toxic test comments; the full LLM rewrite on 100 and 200). Run:

```
python eval_scalability.py      # needs Ollama, about 15-20 min -> resultados_escalabilidad.txt, .csv and escalabilidad.png
python eval_baseline.py         # consistency thresholds C1 and C2 -> resultados_baseline.txt
```

## Results

Measured on Windows 11 with an NVIDIA RTX 4050 (6 GB), qwen3.5:4b in Ollama, temperature 0, seed 42,
on the same 200 toxic test comments.

**Quality and cost per comment** (`resultados_baseline.txt`, first of 5 runs)

| System | Not toxic | chrF | Words changed | LLM calls | Tokens (in + out) | Seconds |
|---|---|---|---|---|---|---|
| Original comment | 11.0% | 0.735 | 0.00 | 0 | 0 | – |
| LLM rewrites everything | 87.5% | 0.635 | 4.45 | 1.00 | 78.2 (64.3 + 13.8) | 0.507 |
| Greedy, no LLM | 99.5% | 0.769 | 1.40 | 0 | 0 | 0.000 |
| Greedy + LLM | 99.0% | 0.767 | 1.37 | 0.21 | 19.1 (18.6 + 0.5) | 0.031 |
| Beam (width 3) + LLM | 99.0% | 0.769 | 1.34 | 0.28 | 25.3 (24.6 + 0.7) | 0.040 |

- *Not toxic*: P(toxic) < 0.5 with our classifier. *chrF*: character overlap with the closest
  human rewrite (0 to 1). *Words changed*: word-level Levenshtein distance to the original.
  The original row comes from `resultados_llm.txt`.
- Greedy + LLM makes **79% fewer LLM calls** and uses **76% fewer tokens** than the full rewrite.
  It called the LLM in 41 of the 200 comments.
- A run over the 200 comments took 6.0–6.3 s with greedy + LLM and 66.9–101.5 s with the full rewrite.
- The LLM review did not raise chrF: greedy alone does as well.

**LLM agreement with people** (`resultados_llm.txt`): the LLM chose what a person did in 80 of 120
edits (accept 31/40, soften 25/40, reject 24/40). In the other 16 rejects it let a sensitive word be
deleted. Each call used 86 input and 2.3 output tokens on average, 0.19 s.

**Consistency and determinism** (`resultados_baseline.txt`): in 5 runs every system, including the
full rewrite, gave the same 200 outputs (one hash per system). Training the classifier 5 times gave
one set of weights. Only the run times varied (for example 66.9–101.5 s for the full rewrite).

**Scalability of the final system and threshold check** (`resultados_escalabilidad.txt`, `escalabilidad.png`)

`eval_scalability.py` ran the final system on nested workloads of 100, 200, 400 and 800 toxic test
comments (the first 200 are the sample above), and the full LLM rewrite on 100 and 200. This
benchmark ran with Ollama on the CPU (Windows 11, Intel processor with 12 cores), qwen3.5:4b,
temperature 0, seed 42.

| Comments | System | Time per comment | LLM calls | Tokens | Not toxic | chrF | Words changed |
|---|---|---|---|---|---|---|---|
| 100 | LLM rewrites everything | 3.71 s | 1.00 | 77.9 | 90.0% | 0.646 | 4.61 |
| 200 | LLM rewrites everything | 3.72 s | 1.00 | 78.4 | 87.5% | 0.633 | 4.75 |
| 100 | Greedy + LLM | 0.64 s | 0.20 | 17.8 | 98.0% | 0.755 | 1.26 |
| 200 | Greedy + LLM | 0.66 s | 0.21 | 19.1 | 99.0% | 0.769 | 1.36 |
| 400 | Greedy + LLM | 0.61 s | 0.26 | 22.9 | 98.8% | 0.784 | 1.39 |
| 800 | Greedy + LLM | 0.72 s | 0.23 | 20.8 | 98.1% | 0.770 | 1.42 |

- **Time** grows linearly with the workload: log-log slope 1.04 for greedy + LLM and 1.01 for the
  full rewrite. Greedy + LLM is about 5.6 times faster per comment than the full rewrite. Greedy
  without LLM processes 1,400–4,700 comments per second.
- **Quality and LLM use** stay stable: chrF changes by at most 0.029 between workloads, 98–99% of the
  comments end below τ, and greedy + LLM uses 0.20–0.26 calls and 18–23 tokens per comment
  (78 for the full rewrite).
- **Memory**: the peak memory of the search is 0.04–0.05 MB at every workload. Comments are processed
  one at a time, so memory does not grow with the number of comments.
- **Thresholds**: 29 of 30 checks were met in every workload. Greedy without LLM and greedy + LLM
  meet all ten. Beam + LLM misses S1: its total time grew with a slope of 1.37 (limit 1.2), because
  its time per comment rose from 0.49 s at 100 comments to about 1.0 s at 400 and 800, as it made
  more LLM calls (0.26 to 0.33 per comment). The consistency thresholds C1 and C2 are met by the
  5 runs in `resultados_baseline.txt` (200 of 200 identical outputs), and the classifier F1 of 0.950
  meets F1 ≥ 0.75 (`resultados_knn.txt`).

**Scalability of the components** (`resultados_knn.txt`, `results/`)

| Training comments | Logistic regression | KNN |
|---|---|---|
| 1,000 | 11 µs | 2,841 µs |
| 4,000 | 15 µs | 12,502 µs |
| 24,512 | 17 µs | 80,548 µs |

Detection time against comment length and against dictionary size is in `results/time_vs_length.png`
and `results/time_vs_dictionary.png`: with a fixed dictionary all methods grow linearly with length;
when the dictionary grows 66×, the naive scan grows 27× and Aho-Corasick 1.9×.

**Classifier quality** on the complete test set (`resultados_knn.txt`)

| Model | Accuracy | F1 |
|---|---|---|
| Logistic regression | 0.962 | 0.950 |
| KNN (k = 5) | 0.797 | 0.678 |

**Remaining sources of variation:** run time (machine load), the GPU and Ollama version (not
recorded), and the dataset version on Hugging Face (the split itself uses seed 42).

## Reproduce everything (one command)

For anyone testing the project. Install the requirements and Ollama with the model, as in the
Setup section below:

```
pip install -r requirements.txt
ollama pull qwen3.5:4b          # leave Ollama open
```

Then, from the project folder:

```
python reproduce.py --quick     # about 5 min: checks that everything runs, with small workloads
python reproduce.py             # about 40-60 min: all the results of this README
python reproduce.py --no-llm    # only the steps that do not need Ollama
```

`reproduce.py` downloads ParaDetox if `data/` is missing, trains the classifier, runs the
correctness tests, the classifier vs. KNN comparison, the component benchmarks and, if Ollama is
open, `eval_llm.py`, `eval_baseline.py` and `eval_scalability.py`. It ends with a summary of every
step (ok, FAILED or skipped). If Ollama is closed, the LLM steps are skipped and the reason is shown.
`--quick` saves its results in `*_quick` files, so it never overwrites the saved results.

The full run writes `resultados_knn.txt`, `results/`, `resultados_llm.txt`,
`resultados_baseline.txt`, `resultados_escalabilidad.txt`/`.csv` and `escalabilidad.png`.
Use `python3` instead of `python` on macOS and Linux. Each step can also be run on its own, as
explained below.

## Setup and step-by-step use

### The system in short

Lowers the toxicity of a comment by changing as few words as possible.

```
This is a fucking stupid idea, I hate it   ->   This is a bad idea, I hate it
```

How it works:

1. Logistic regression with n-grams gives the toxicity score. Below 0.5 the comment is not changed.
2. Aho-Corasick finds the toxic words.
3. The possible replacements come from what people wrote in the ParaDetox dataset.
4. Greedy or beam search applies the best edits and stops as soon as the score is below 0.5.
5. A local LLM reviews only the ambiguous edits: sensitive words (death, kill...) and changes that
   less than 40% of people would make. It answers accept, soften or reject, with at most 3 calls per comment.

### 1. Install

You need Python 3 (tested with 3.12 and 3.14). Run all the commands from the project folder.

```
git clone https://github.com/A00841358/Equipo5-Midterm.git
cd Equipo5-Midterm
```

Windows (PowerShell):

```
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell does not let you activate the environment, run
`Set-ExecutionPolicy -Scope Process RemoteSigned` and try again. It only affects that window.

macOS and Linux:

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

With the environment active, `python` works the same on every system.

### 2. Get the data and train the model

Do this once, before anything else:

```
python hugging_face_download.py
python main.py --data data/train.csv --retrain
```

The first command downloads `s-nlp/paradetox` and creates:

- `data/train.csv` and `data/test.csv`: text,label (toxic = 1, neutral = 0), 24,512 and 6,139 comments
- `data/pairs_train.csv` and `data/pairs_test.csv`: toxic,neutral, 15,669 and 3,943 pairs

The split is 80% train and 20% test by toxic comment, so no test sentence is seen during training.
The "unauthenticated requests" warning from Hugging Face can be ignored.

The second command trains the classifier, saves `model.json` and classifies six example comments.
After that, `python main.py` loads the saved model without training again.

If the data changes, train again with `--retrain`. Without it, `main.py` keeps using the old `model.json`.
Always pass `--data data/train.csv` when training, because the default path does not exist.

### 3. Install the LLM

Install [Ollama](https://ollama.com/download), leave it open and download the model once (3.3 GB):

```
ollama pull qwen3.5:4b
```

It was tested on Windows 11 with an NVIDIA RTX 4050 (6 GB). The model runs on your computer, with no API key.

You can skip this step to try the project. Only `search_llm.py` (without `--llm fake`), `eval_llm.py`,
`eval_baseline.py` and `eval_scalability.py` need Ollama.

### 4. Run the system

```
python search_llm.py               # demo with greedy search
python search_llm.py --beam 3      # demo with beam search
python search_llm.py --llm fake    # simulated LLM, works without Ollama
```

With your own comment (the context is optional):

```
python search_llm.py --comment "Your videos are trash" --context "A comment on a video"
```

For each comment it prints the new text, the score before and after, the edits, and the LLM calls, tokens and time.
The first call is slower because Ollama has to load the model.

Other options: `--threshold` (target score, 0.5 by default) and `--l-max` (maximum LLM calls per comment, 3 by default).

### 5. Run the tests

```
python -m unittest test_search_llm
```

There are 27 tests. They do not need Ollama, the data or the trained model.

### 6. Reproduce the results

All of these need step 2. The times are approximate and depend on the computer.

| Command | Needs Ollama | Time | Output |
|---|---|---|---|
| `python compare_knn.py` | No | about 10 min | Prints the time per comment of logistic regression and KNN |
| `python evaluation.py` | No | 5 to 10 min | `results/` |
| `python evaluation.py --skip-knn` | No | about 1 min | `results/`, without the KNN comparison |
| `python eval_llm.py` | Yes | about 2 min | Prints the tables |
| `python eval_baseline.py` | Yes | about 10 min | Prints the tables and saves `resultados_baseline.txt` |
| `python eval_scalability.py` | Yes | 15 to 20 min | Prints the tables and saves `resultados_escalabilidad.txt` and `.csv`, and `escalabilidad.png` if matplotlib is installed |

`reproduce.py` runs all of them in order (see "Reproduce everything" above).
`evaluation.py`, `eval_baseline.py` and `eval_scalability.py` overwrite the saved results. The times change a little in every run.
Do not let the computer go to sleep while they run, because that time is counted too.

For a quick check of the LLM scripts, use fewer comments:

```
python eval_llm.py --comments 50
python eval_baseline.py --comments 20 --runs 2 --output quick_test.txt
```

#### What evaluation.py saves in results/

- `tables.md`: all the tables. There is also one .csv per table.
- `time_vs_length.png` and `time_vs_dictionary.png`: naive search and Aho-Corasick
- `config.json`: seed, sample sizes, machine and git commit
- `sample_comments.csv`: the 500 test comments used (seed 42)
- `rewriting_examples.csv`: rewriting examples

The row "Ours: Aho-Corasick + lexicon" replaces every detected word and does not use the search or the LLM.
The complete system is measured in `eval_llm.py`, `eval_baseline.py` and `eval_scalability.py`.

Optional:

- `pip install sentence-transformers` measures meaning with embeddings, like the saved tables.
  Without it, the script uses n-gram similarity and those two columns change.
- `pip install transformers torch` is needed for `--tox-model s-nlp/roberta_toxicity_classifier`
  (independent toxicity classifier) and `--llm-model google/flan-t5-base` (another LLM as baseline).
- `--llm-csv file.csv` evaluates rewrites made by any LLM. The file needs the columns toxic,rewrite
  for the comments in `results/sample_comments.csv`.

## Common problems

| Problem | Solution |
|---|---|
| `Ollama is not answering` | Open Ollama and check that `ollama list` shows `qwen3.5:4b` |
| `data/train.csv` or `model.json` is missing | Run step 2 |
| `No module named 'datasets'` | Activate the environment and run `pip install -r requirements.txt` |

## Repository contents

| File | Purpose |
|---|---|
| `hugging_face_download.py` | Downloads ParaDetox and creates the train/test files |
| `classify.py`, `main.py` | Logistic regression classifier |
| `knn.py`, `compare_knn.py` | KNN baseline and comparison |
| `detection.py` | Aho-Corasick detector and replacement lexicon |
| `search_llm.py` | Greedy and beam search with LLM validation (final system) |
| `test_search_llm.py` | Correctness tests: edits, ranking, search, LLM validation, call limit, deterministic requests |
| `eval_llm.py`, `eval_baseline.py` | Benchmarks of the final system |
| `eval_scalability.py` | Final system on workloads of increasing size, and the threshold check |
| `thresholds.py` | Predefined quality, resource, scalability and consistency thresholds |
| `reproduce.py` | Runs every step of the evaluation in order with one command |
| `evaluation.py` | Component benchmarks, tables and plots in `results/` |
| `resultados_*.txt`, `results/` | Saved results |

## Limitations

- Our classifier guides the search and also judges the result, which favors our system over the
  full rewrite.
- chrF rewards small changes: the original comments already get 0.735.
- The LLM does not improve the averages. It only reviews the ambiguous edits.
- Some outputs are not grammatical, and greedy does not guarantee the fewest edits.
- ParaDetox has no conversations, so the use of context is untested.
- Only English.

## Future work

Planned in the Midterm 1 report but not yet in this repository:

- Judge the outputs with an external toxicity classifier.
- Measure meaning preservation of the final system with embedding similarity, not only chrF.
- Measure completeness of the final system (fraction of detected toxic segments that are resolved).
- Run the scalability benchmark on larger workloads (1,600 comments or more), with the full LLM
  rewrite beyond 200 comments.

Also next:

- Correctness tests for Aho-Corasick and the classifier, and a test that the same comment always
  gets the same edits.
- Test comments that come with their conversation, and other languages.

## References

1. Anti-Defamation League. *Online Hate and Harassment: The American Experience 2023*. 2023.
2. Hutto & Gilbert. VADER: A Parsimonious Rule-based Model for Sentiment Analysis of Social Media Text. ICWSM, 2014.
3. Aho & Corasick. Efficient string matching: an aid to bibliographic search. *Communications of the ACM* 18(6), 1975.
4. Logacheva et al. ParaDetox: Detoxification with Parallel Data. ACL, 2022.
5. Cover & Hart. Nearest neighbor pattern classification. *IEEE Transactions on Information Theory* 13(1), 1967.
6. Popović. chrF: character n-gram F-score for automatic MT evaluation. WMT, 2015.
