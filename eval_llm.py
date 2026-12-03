"""
eval_llm.py
Evaluates search_llm.py with ParaDetox test comments that were not used for training or tuning.

  Part 1: does the LLM answer accept, soften or reject like the people of ParaDetox?
          The expected answer comes from the dataset, nothing is labeled by hand:
            accept  a person made exactly the proposed edit
            soften  the edit deletes a word that a person replaced with another one
            reject  the edit deletes a sensitive word that a person kept
                    (the LLM only has this option for sensitive words)
  Part 2: complete system (greedy and beam) against the human rewrites.

Before:  python hugging_face_download.py  and  python main.py --data data/train.csv --retrain
Usage:   python eval_llm.py                # needs Ollama running, takes a few minutes
         python eval_llm.py --comments 50  # shorter
"""
import argparse
import random
from collections import Counter, defaultdict
from difflib import SequenceMatcher

from detection import load_pairs, words
from search_llm import (LLM_MODEL, SEED, SENSITIVE_WORDS, ask_ollama, beam_detox, greedy_detox,
                        llm_validate, load_system, new_usage, softer_edit, split_words)

ANSWERS = ("accept", "soften", "reject")


def make_edit(comment, old, new):
    position = [word for _, _, word in split_words(comment)].index(old)
    return {"position": position, "length": 1, "old": old, "new": new, "probability": 0.0}


def build_cases(pairs, model, per_answer):
    """Uses only pairs where the person changed a single word, so the expected answer is clear."""
    deleted, replaced, soften, reject, seen = [], [], [], [], set()
    for toxic, neutral in pairs:
        a, b = words(toxic), words(neutral)
        if not 4 <= len(a) <= 20:
            continue
        changes = [c for c in SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if c[0] != "equal"]
        if len(changes) == 1:
            tag, i, j, k, l = changes[0]
            old, new = a[i] if i < len(a) else "", " ".join(b[k:l])
            if j - i == 1 and model["weights"].get(old, 0) >= 1 and a.count(old) == 1 and (toxic, old) not in seen:
                seen.add((toxic, old))
                if tag == "delete":
                    deleted.append(("accept", toxic, old, ""))
                elif l - k <= 2 and len(replaced) <= len(soften):
                    replaced.append(("accept", toxic, old, new))
                elif l - k <= 2:
                    soften.append(("soften", toxic, old, ""))
        for old in sorted(set(a) & set(b) & SENSITIVE_WORDS):
            if a.count(old) == 1 and (toxic, old) not in seen:
                seen.add((toxic, old))
                reject.append(("reject", toxic, old, ""))
    cases, rng = [], random.Random(SEED)
    half = per_answer // 2
    for group, size in ((deleted, half), (replaced, per_answer - half), (soften, per_answer), (reject, per_answer)):
        cases += rng.sample(sorted(group), min(size, len(group)))
    return cases


def chrf(output, reference, max_n=6, beta=2):
    """Character overlap with the human rewrite (0 to 1), the metric of the report."""
    output, reference = output.lower().replace(" ", ""), reference.lower().replace(" ", "")
    precisions, recalls = [], []
    for n in range(1, max_n + 1):
        a = Counter(output[i:i + n] for i in range(len(output) - n + 1))
        b = Counter(reference[i:i + n] for i in range(len(reference) - n + 1))
        if a and b:
            common = sum((a & b).values())
            precisions.append(common / sum(a.values()))
            recalls.append(common / sum(b.values()))
    if not precisions or not sum(precisions):
        return 0.0
    p, r = sum(precisions) / len(precisions), sum(recalls) / len(recalls)
    return (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


def accept_all(prompt):
    return "accept", 0, 0


def evaluate_answers(cases, lexicon):
    usage, table = new_usage(), Counter()
    for expected, comment, old, new in cases:
        edit = make_edit(comment, old, new)
        table[expected, llm_validate(comment, edit, softer_edit(edit, lexicon), usage=usage)] += 1
    print(f"{'expected':10}" + "".join(f"{answer:>9}" for answer in ANSWERS) + f"{'correct':>14}")
    for expected in ANSWERS:
        row = [table[expected, answer] for answer in ANSWERS]
        print(f"{expected:10}" + "".join(f"{n:>9}" for n in row) + f"{table[expected, expected]:>8} of {sum(row)}")
    print(f"total correct: {sum(table[a, a] for a in ANSWERS)} of {len(cases)}")
    print(f"per call: {usage['input_tokens'] / usage['calls']:.0f} input tokens, "
          f"{usage['output_tokens'] / usage['calls']:.1f} output tokens, {usage['seconds'] / usage['calls']:.2f} s")


def evaluate_system(name, run, sample, references):
    results = [(run(comment), references[comment]) for comment in sample]
    n = len(results)
    below = sum(r["score_after"] < 0.5 for r, _ in results) / n
    quality = sum(max(chrf(r["text"], ref) for ref in refs) for r, refs in results) / n
    mean = lambda key: sum(r["usage"][key] for r, _ in results) / n
    print(f"{name:22}{below:>10.1%}{quality:>8.3f}{sum(len(r['edits']) for r, _ in results) / n:>8.2f}"
          f"{mean('calls'):>8.2f}{mean('input_tokens') + mean('output_tokens'):>8.0f}{mean('seconds'):>8.2f}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--comments", type=int, default=200, help="comments for part 2")
    parser.add_argument("--per-answer", type=int, default=40, help="cases per answer for part 1")
    args = parser.parse_args()

    system = load_system()
    pairs = load_pairs("data/pairs_test.csv")
    ask_ollama("hi")  # carga el modelo antes de medir tiempos

    print(f"Part 1: answers of {LLM_MODEL}\n")
    evaluate_answers(build_cases(pairs, system[0], args.per_answer), system[2])

    references = defaultdict(list)
    for toxic, neutral in pairs:
        references[toxic].append(neutral)
    sample = random.Random(SEED).sample(sorted(references), min(args.comments, len(references)))
    print(f"\nPart 2: {len(sample)} toxic comments (averages per comment)\n")
    print(f"{'system':22}{'not toxic':>10}{'chrF':>8}{'edits':>8}{'calls':>8}{'tokens':>8}{'s LLM':>8}")
    evaluate_system("original comment", lambda c: greedy_detox(c, *system, threshold=1.1), sample, references)
    evaluate_system("greedy without LLM", lambda c: greedy_detox(c, *system, l_max=0, ask=accept_all), sample, references)
    greedy = evaluate_system("greedy + LLM", lambda c: greedy_detox(c, *system), sample, references)
    evaluate_system("beam 3 + LLM", lambda c: beam_detox(c, *system, beam_width=3), sample, references)

    print("\nExamples (greedy + LLM)")
    for result, refs in greedy[:8]:
        print(f"\n  original: {result['original']}\n  ours:     {result['text']}\n  human:    {refs[0]}")
