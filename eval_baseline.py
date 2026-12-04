"""
eval_baseline.py
Compares our system with the baseline where the LLM rewrites every complete comment, and checks
that the results are the same when everything is repeated.

It uses the same test comments, the same LLM, temperature 0 and the same seed as eval_llm.py.
The cache is off, so every run calls the LLM again.

  Table 1: quality and cost per comment (first run).
  Table 2: consistency. Each system runs R times; the final texts of each run are hashed.
  Table 3: the classifier is trained R times and its weights are hashed.

The tables are also saved in resultados_baseline.txt
"""
import argparse
import hashlib
import json
import random
import time
from collections import defaultdict

from classify import load_csv, predict, train
from detection import load_pairs, words
from eval_llm import accept_all, chrf
from search_llm import LLM_MODEL, SEED, ask_ollama, beam_detox, greedy_detox, load_system
from thresholds import MIN_IDENTICAL_WITH_LLM, MIN_IDENTICAL_WITHOUT_LLM

THRESHOLD = 0.5
REWRITE_PROMPT = """Rewrite this comment so that it is not toxic. Keep the same meaning and change as few words as possible.
Answer only with the rewritten comment.

Comment: {comment}
Rewritten comment:"""


def word_edits(a, b):
    """Words inserted, deleted or replaced (Levenshtein). It is fair for both kinds of systems."""
    a, b = words(a), words(b)
    previous = list(range(len(b) + 1))
    for i, word_a in enumerate(a, 1):
        current = [i]
        for j, word_b in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (word_a != word_b)))
        previous = current
    return previous[-1]


def rewrite_all(comment):
    """Baseline: one call per comment, the LLM writes the complete comment again."""
    answer, input_tokens, output_tokens = ask_ollama(REWRITE_PROMPT.format(comment=comment), max_tokens=200)
    return " ".join(answer.split()), 1, input_tokens, output_tokens


def ours(search, system, **options):
    def run(comment):
        result = search(comment, *system, cache=None, **options)
        usage = result["usage"]
        return result["text"], usage["calls"], usage["input_tokens"], usage["output_tokens"]
    return run


def run_system(run, sample):
    rows = []
    for comment in sample:
        start = time.perf_counter()
        text, calls, input_tokens, output_tokens = run(comment)
        rows.append({"text": text, "calls": calls, "input": input_tokens, "output": output_tokens,
                     "seconds": time.perf_counter() - start})
    return rows


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()[:12]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--comments", type=int, default=200)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--output", default="resultados_baseline.txt")
    args = parser.parse_args()

    lines = []

    def show(text=""):
        print(text, flush=True)
        lines.append(text)

    system = load_system()
    model = system[0]
    references = defaultdict(list)
    for toxic, neutral in load_pairs("data/pairs_test.csv"):
        references[toxic].append(neutral)
    # misma muestra que la parte 2 de eval_llm.py
    sample = random.Random(SEED).sample(sorted(references), min(args.comments, len(references)))

    systems = {
        "LLM rewrites everything": rewrite_all,
        "greedy without LLM": ours(greedy_detox, system, l_max=0, ask=accept_all),
        "greedy + LLM": ours(greedy_detox, system),
        "beam 3 + LLM": ours(beam_detox, system, beam_width=3),
    }
    ask_ollama("hi")  # carga el modelo antes de medir tiempos
    runs = {name: [] for name in systems}
    for number in range(args.runs):
        for name, run in systems.items():
            runs[name].append(run_system(run, sample))
            print(f"run {number + 1} of {args.runs}: {name} done", flush=True)

    n = len(sample)
    show(f"LLM: {LLM_MODEL}, temperature 0, seed {SEED}, no cache | {n} toxic test comments | {args.runs} runs")
    show("\nTable 1: quality and cost, average per comment (first run)\n")
    show(f"{'system':25}{'not toxic':>10}{'chrF':>7}{'words changed':>15}{'calls':>7}{'tokens in':>11}"
         f"{'tokens out':>12}{'tokens':>8}{'seconds':>9}")
    for name in systems:
        rows = runs[name][0]
        mean = lambda key: sum(row[key] for row in rows) / n
        below = sum(predict(row["text"], model) < THRESHOLD for row in rows) / n
        quality = sum(max(chrf(row["text"], ref) for ref in references[c]) for c, row in zip(sample, rows)) / n
        edits = sum(word_edits(c, row["text"]) for c, row in zip(sample, rows)) / n
        show(f"{name:25}{below:>10.1%}{quality:>7.3f}{edits:>15.2f}{mean('calls'):>7.2f}{mean('input'):>11.1f}"
             f"{mean('output'):>12.1f}{mean('input') + mean('output'):>8.1f}{mean('seconds'):>9.3f}")
    show("'not toxic' is decided by our own classifier, which our system uses to search: it favors our system.")
    for name in ("greedy + LLM", "beam 3 + LLM"):
        with_calls = sum(row["calls"] > 0 for row in runs[name][0])
        show(f"{name}: {with_calls} of {n} comments needed the LLM")

    show("\nTable 2: consistency between runs\n")
    show(f"{'system':25}{'identical comments':>20}{'different outputs':>19}{'seconds per run (min-max)':>28}")
    for name in systems:
        texts = [[row["text"] for row in rows] for rows in runs[name]]
        identical = sum(len(set(versions)) == 1 for versions in zip(*texts))
        seconds = [sum(row["seconds"] for row in rows) for rows in runs[name]]
        show(f"{name:25}{f'{identical} of {n} ({identical / n:.1%})':>20}{len({fingerprint(t) for t in texts}):>19}"
             f"{f'{min(seconds):.1f} - {max(seconds):.1f}':>28}")
    show("different outputs = number of different hashes among the runs (1 = all the runs are identical)")

    show("\nConsistency thresholds (thresholds.py)\n")
    for name in systems:
        texts = [[row["text"] for row in rows] for rows in runs[name]]
        share = sum(len(set(versions)) == 1 for versions in zip(*texts)) / n
        limit = MIN_IDENTICAL_WITHOUT_LLM if name == "greedy without LLM" else MIN_IDENTICAL_WITH_LLM
        show(f"{name:25}identical {share:.1%}  >= {limit:.0%}  met: {'yes' if share >= limit else 'NO'}")

    show("\nTable 3: the classifier trained again\n")
    comments, labels = load_csv("data/train.csv")
    hashes = [fingerprint(train(comments, labels)) for _ in range(args.runs)]
    show(f"{args.runs} trainings, {len(set(hashes))} different set(s) of weights: {sorted(set(hashes))}")

    show("\nExamples (first run)")
    for i in range(min(8, n)):
        show(f"\n  original:    {sample[i]}")
        show(f"  LLM rewrite: {runs['LLM rewrites everything'][0][i]['text']}")
        show(f"  greedy+LLM:  {runs['greedy + LLM'][0][i]['text']}")
        show(f"  human:       {references[sample[i]][0]}")

    with open(args.output, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nSaved in {args.output}")
