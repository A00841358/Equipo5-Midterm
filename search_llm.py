"""
search_llm.py
Turns the detected toxic words into the smallest set of edits that lowers the toxicity score.

  greedy_detox  applies the most valuable edits first
  beam_detox    keeps the best B partial solutions instead of only one
  llm_validate  asks a local LLM (Ollama) about ambiguous edits only: accept, soften or reject

It uses the trained classifier (model.json), the Aho-Corasick detector (detection.py) and the
replacements that people wrote in ParaDetox (data/pairs_train.csv).

Before the first run:
    python hugging_face_download.py
    python main.py --data data/train.csv --retrain

Usage:
    python search_llm.py                        # demo, needs Ollama running
    python search_llm.py --comment "Your videos are trash" --context "A comment on a video"
    python search_llm.py --beam 3               # beam search
    python search_llm.py --llm fake             # simulated LLM, to try it without Ollama
"""
import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from collections import Counter

from classify import TOKEN_PATTERN, PUNCTUATION, load_model, mark_negation, predict, tokenize
from detection import build_detector, detect_toxic_words, load_pairs, mine_lexicon

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"  # con "localhost" Windows tarda ~2 s más por llamada
LLM_MODEL = "qwen3.5:4b"
SEED = 42

MIN_WEIGHT = 1.0         # peso mínimo para que el detector marque una palabra
MEANING_WEIGHT = 2.0     # cuánto importa que la gente sí use ese reemplazo, además de bajar el score
CLEAR_PROBABILITY = 0.4  # si menos del 40% de la gente haría ese cambio, la edición es ambigua
BACKOFF = 5              # qué tanto se usan los reemplazos generales cuando hay pocos ejemplos
MAX_PHRASE = 3           # frases como "piece of shit" se cambian completas

# Palabras delicadas: quitarlas puede borrar información importante del comentario,
# así que siempre se le pregunta al LLM.
SENSITIVE_WORDS = {
    "death", "deaths", "dead", "die", "died", "dies", "dying",
    "kill", "killed", "killing", "killer", "murder", "murdered", "murderer",
    "suicide", "rape", "raped", "rapist", "abuse", "abused", "war", "terrorist",
    "black", "white", "gay", "lesbian", "trans", "jew", "jewish", "muslim",
    "christian", "immigrant", "immigrants", "woman", "women",
}

# Borrar una palabra entre una de estas y el final de la idea deja la frase incompleta ("You are an").
NEEDS_NEXT_WORD = {
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "been", "being", "i'm", "you're", "he's",
    "she's", "it's", "they're", "we're", "of", "to", "my", "your", "his", "her", "their", "our", "its",
    "this", "that", "these", "those", "such", "like", "with", "for", "some", "any", "no", "very", "so",
}
JOINS_IDEAS = {"and", "or", "but", "because", "so", "when", "if", "who", "that", "which"}

# Qué palabra se usa cuando el LLM contesta "soften". Así el LLM solo responde una palabra.
SOFTER_WORDS = {
    "death": "passing", "deaths": "losses", "dead": "deceased",
    "die": "pass away", "died": "passed away", "dies": "passes away", "dying": "passing away",
    "kill": "hurt", "killed": "hurt", "killing": "hurting",
    "murder": "killing", "murdered": "killed",
}

# ---------------------------------------------------------------- texto y ediciones

def split_words(comment):
    """Same tokens as classify.tokenize, but with their position in the original comment."""
    lowered = "".join(c.lower() if len(c.lower()) == 1 else c for c in comment).replace("’", "'")
    return [(m.start(), m.end(), m.group()) for m in TOKEN_PATTERN.finditer(lowered)]


def match_case(old, new):
    if len(old) > 1 and old.isupper():
        return new.upper()
    if old[0].isupper():
        return new[:1].upper() + new[1:]
    return new


def apply_edits(comment, edits):
    """edits: {token position: new word}. Everything else in the comment stays untouched."""
    tokens = split_words(comment)
    words, gaps, last_end = [], [], 0
    for start, end, _ in tokens:
        gaps.append(comment[last_end:start])
        words.append(comment[start:end])
        last_end = end
    gaps.append(comment[last_end:])

    for position, new in edits.items():
        words[position] = match_case(words[position], new)
        if not new:
            # al borrar una palabra también se quita un espacio, para no dejar dos seguidos
            at_start = not "".join(gaps[:position + 1] + words[:position]).strip()
            gaps[position + 1 if at_start else position] = ""

    # "an idiot" -> "a person": solo se corrige el artículo que está justo antes de una edición
    for position in edits:
        before = position - 1
        while before in edits and not edits[before]:
            before -= 1
        following = next((w for w in words[position:] if w), "")
        if before >= 0 and words[before].lower() in ("a", "an") and following[:1].isalpha():
            article = "an" if following[0].lower() in "aeiou" else "a"
            words[before] = match_case(words[before], article)

    return "".join(gap + word for gap, word in zip(gaps, words + [""]))


def to_changes(edits):
    """{token position: new word}. In a phrase, the first word changes and the others are deleted."""
    changes = {}
    for edit in edits:
        changes[edit["position"]] = edit["new"]
        for position in range(edit["position"] + 1, edit["position"] + edit["length"]):
            changes[position] = ""
    return changes


def overlap(a, b):
    return a["position"] < b["position"] + b["length"] and b["position"] < a["position"] + a["length"]


def prepare_lexicon(mined):
    """
    mined: {old: {new: times}} from detection.mine_lexicon.
    "common" is how often each replacement is used for any word. It helps with words that have few
    examples: "trash" appears only 7 times, but "bad" is a usual replacement in general.
    """
    common = Counter()
    for replacements in mined.values():
        common.update(replacements)
    total = sum(common.values())
    top = {new: times / total for new, times in common.most_common(10)}
    return {"counts": mined, "common": top}


def leaves_gap(words, position, length):
    """True if deleting these words leaves an incomplete sentence."""
    before = words[position - 1] if position else ""
    after = words[position + length] if position + length < len(words) else ""
    return before in NEEDS_NEXT_WORD and (not after or after in PUNCTUATION or after in JOINS_IDEAS)


def candidates_for(phrase, lexicon, k):
    """The k most usual replacements, as (new, probability that a person makes that change)."""
    counts = lexicon["counts"].get(phrase, {})
    common = lexicon["common"]
    total = sum(counts.values())
    if " " in phrase:  # para frases solo se usan reemplazos que se repiten en el dataset
        options = {new: times / total for new, times in counts.items() if times >= 2}
        return sorted(options.items(), key=lambda o: (-o[1], o[0]))[:k]
    options = {
        new: (counts.get(new, 0) + BACKOFF * common.get(new, 0.0)) / (total + BACKOFF)
        for new in set(counts) | set(common) if new != phrase}
    return sorted(options.items(), key=lambda o: (-o[1], o[0]))[:k]


def toxic_spans(comment, words, model, detector, lexicon):
    """(position, length) of each detected word, plus the known phrases that contain it."""
    tokens = split_words(comment)
    spans = set()
    for match in detect_toxic_words(comment, model, detector):
        inside = [i for i, (start, end, _) in enumerate(tokens) if start >= match["start"] and end <= match["end"]]
        if len(inside) != 1:
            continue  # los bigramas se cubren con las frases de abajo
        spans.add((inside[0], 1))
        for length in range(2, MAX_PHRASE + 1):
            for first in range(max(0, inside[0] - length + 1), min(inside[0], len(words) - length) + 1):
                phrase = " ".join(words[first:first + length])
                if words[first] in ("a", "an"):
                    continue  # el artículo se ajusta solo en apply_edits
                if sum(lexicon["counts"].get(phrase, {}).values()) >= 3:
                    spans.add((first, length))
    return sorted(spans)


def generate_edits(comment, model, detector, lexicon, k=5):
    """
    Every possible edit, sorted by value: O(nk log nk).
      gain  = w[old] - w[new]: estimated reduction of the toxicity score
      value = gain + MEANING_WEIGHT * log(probability that a person makes that change)
    """
    words = [word for _, _, word in split_words(comment)]
    features = mark_negation(words)
    weights = model["weights"]
    edits = []
    for position, length in toxic_spans(comment, words, model, detector, lexicon):
        old = " ".join(words[position:position + length])
        old_weight = sum(weights.get(f, 0.0) for f in features[position:position + length])
        prefix = "NOT_" if features[position].startswith("NOT_") else ""
        for new, probability in candidates_for(old, lexicon, k):
            if not new and leaves_gap(words, position, length):
                continue
            gain = old_weight - sum(weights.get(prefix + token, 0.0) for token in tokenize(new))
            if gain > 0:
                edits.append({"position": position, "length": length, "old": old, "new": new, "gain": gain,
                              "probability": probability,
                              "value": gain + MEANING_WEIGHT * math.log(probability)})
    # los empates se rompen por posición para que el resultado siempre sea el mismo
    edits.sort(key=lambda e: (-e["value"], e["position"], e["length"], e["new"]))
    return edits


def is_sensitive(edit):
    return any(word in SENSITIVE_WORDS for word in edit["old"].split())


def is_ambiguous(edit):
    """The LLM is only asked about sensitive words and about changes that few people would make."""
    return is_sensitive(edit) or edit["probability"] < CLEAR_PROBABILITY


def softer_edit(edit, lexicon):
    """The same edit with a milder word instead of the proposed change, or None if there is none."""
    if is_sensitive(edit):
        return {**edit, "new": SOFTER_WORDS[edit["old"]]} if edit["old"] in SOFTER_WORDS else None
    for new, probability in candidates_for(edit["old"], lexicon, 5):
        if new and new != edit["new"]:
            return {**edit, "new": new, "probability": probability}
    return None


# ---------------------------------------------------------------- LLM

def build_prompt(comment, edit, softer, context=""):
    """
    The LLM sees the finished versions and chooses one, so the prompt is short (about 90 tokens).
    Only a sensitive word can be rejected: an insult always has to change.
    """
    options = []
    if is_sensitive(edit):
        options.append(("reject", f'keep "{edit["old"]}", it is a fact or topic and not an insult'))
    if softer:
        options.append(("soften", apply_edits(comment, to_changes([softer]))))
    options.append(("accept", apply_edits(comment, to_changes([edit]))))
    return "\n".join(
        ["Which version keeps the meaning of the original and is a complete sentence?"]
        + ([f"Context: {context}"] if context else [])
        + [f"Original: {comment}"]
        + [f"{name}: {text}" for name, text in options]
        + [f"Answer with one word: {', '.join(name for name, _ in options)}."])


def new_usage():
    return {"calls": 0, "cache_hits": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0}


def ask_ollama(prompt, max_tokens=8):
    """Returns (answer, input tokens, output tokens)."""
    body = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,  # sin esto el modelo gasta cientos de tokens "pensando"
        "options": {"temperature": 0, "seed": SEED, "num_predict": max_tokens, "num_ctx": 2048},
    }
    request = urllib.request.Request(
        OLLAMA_URL, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            data = json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Ollama error: {error.read().decode('utf-8', 'replace')}") from error
    except urllib.error.URLError as error:
        raise RuntimeError("Ollama is not answering. Is it open?") from error
    return data["message"]["content"], data.get("prompt_eval_count", 0), data.get("eval_count", 0)


def fake_llm(prompt):
    """Simulated LLM for tests and demos: always softens. It does not measure anything real."""
    return "soften", 0, 0


def parse_answer(answer):
    words = tokenize(answer)
    # si contesta algo raro se rechaza: es preferible no editar que borrar información
    return words[0] if words and words[0] in ("accept", "soften", "reject") else "reject"


def llm_validate(comment, edit, softer=None, context="", usage=None, cache=None, ask=ask_ollama):
    """Returns accept, soften or reject. cache: a dict, or None to always call the LLM."""
    usage = new_usage() if usage is None else usage
    prompt = build_prompt(comment, edit, softer, context)
    key = f"{ask.__name__}|{LLM_MODEL}|{prompt}"
    if cache is not None and key in cache:
        usage["cache_hits"] += 1
        return cache[key]

    start = time.perf_counter()
    answer, input_tokens, output_tokens = ask(prompt)
    usage["seconds"] += time.perf_counter() - start
    usage["calls"] += 1
    usage["input_tokens"] += input_tokens
    usage["output_tokens"] += output_tokens

    decision = parse_answer(answer)
    if cache is not None:
        cache[key] = decision
    return decision


def load_cache(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as cache_file:
        return json.load(cache_file)


def save_cache(cache, path):
    with open(path, "w", encoding="utf-8") as cache_file:
        json.dump(cache, cache_file, indent=1)


class Reviewer:
    """Decides which edits can be applied. Each decision is remembered, so nothing is asked twice."""

    def __init__(self, comment, lexicon, context, l_max, usage, cache, ask):
        self.comment, self.lexicon, self.context = comment, lexicon, context
        self.l_max, self.usage, self.cache, self.ask = l_max, usage, cache, ask
        self.decisions = {}
        self.rejected = []

    @staticmethod
    def key(edit):
        return edit["position"], edit["length"], edit["new"]

    def is_pending(self, edit):
        return is_ambiguous(edit) and self.key(edit) not in self.decisions

    def known(self, edit):
        """The edit to apply with what is known so far (None = do not apply). Never calls the LLM."""
        if any(overlap(edit, other) for other in self.rejected):
            return None
        return self.decisions.get(self.key(edit), edit)

    def review(self, edit):
        """Same as known, but asks the LLM if the edit is ambiguous and there are calls left."""
        if self.known(edit) is None or not self.is_pending(edit):
            return self.known(edit)
        softer = softer_edit(edit, self.lexicon)
        if self.usage["calls"] >= self.l_max:
            # sin llamadas disponibles: una palabra delicada no se toca, un insulto sí se cambia
            decision = "reject" if is_sensitive(edit) else "accept"
        elif softer is None and not is_sensitive(edit):
            decision = "accept"  # solo hay una opción, no hay nada que preguntar
        else:
            decision = llm_validate(self.comment, edit, softer, self.context, self.usage, self.cache, self.ask)
            if decision == "reject" and not is_sensitive(edit):
                decision = "soften"  # un insulto nunca se queda
        if decision == "accept":
            self.decisions[self.key(edit)] = edit
        elif decision == "soften" and softer:
            self.decisions[self.key(edit)] = self.decisions[self.key(softer)] = softer
        else:
            self.decisions[self.key(edit)] = None
            self.rejected.append(edit)
        return self.decisions[self.key(edit)]


# ---------------------------------------------------------------- búsqueda

def make_result(comment, edits, score_before, score_after, threshold, usage):
    return {
        "original": comment,
        "text": apply_edits(comment, to_changes(edits)),
        "edits": sorted(edits, key=lambda e: e["position"]),
        "score_before": score_before,
        "score_after": score_after,
        "success": score_after < threshold,
        "usage": usage,
    }


def score_with(comment, edits, model):
    """Real score after the edits, or None if they would leave the comment without words."""
    text = apply_edits(comment, to_changes(edits))
    if all(token in PUNCTUATION for token in tokenize(text)):
        return None
    return predict(text, model)


def greedy_detox(comment, model, detector, lexicon, context="", threshold=0.5, l_max=3,
                 cache=None, ask=ask_ollama):
    usage = new_usage()
    score_before = score = predict(comment, model)
    applied = []
    if score >= threshold:
        candidates = generate_edits(comment, model, detector, lexicon)
        reviewer = Reviewer(comment, lexicon, context, l_max, usage, cache, ask)
        for candidate in candidates:
            if any(overlap(candidate, other) for other in applied):
                continue
            edit = reviewer.review(candidate)
            if edit is None:
                continue
            # la ganancia es una estimación por palabra; el score real también incluye los bigramas
            new_score = score_with(comment, applied + [edit], model)
            if new_score is None or new_score >= score:
                continue
            applied.append(edit)
            score = new_score
            if score < threshold:
                break
    return make_result(comment, applied, score_before, score, threshold, usage)


def beam_value(score, edits):
    """Same idea as the value of one edit, but with the real score of the whole comment."""
    score = min(max(score, 1e-12), 1 - 1e-12)
    return -math.log(score / (1 - score)) + MEANING_WEIGHT * sum(math.log(e["probability"]) for e in edits)


def beam_search(comment, model, candidates, reviewer, score_before, threshold, beam_width):
    """
    Returns (score, edits) of the best solution, without calling the LLM.
    Level d of the search holds solutions with d edits, so the first level that goes below the
    threshold has the fewest edits among the solutions that the beam kept.
    Candidates are ranked by their real score: about B * n * k scorings per level.
    """
    best = (score_before, [])
    beam = [best]
    while beam and best[0] >= threshold:
        options, seen = [], set()
        for score, applied in beam:
            for candidate in candidates:
                edit = reviewer.known(candidate)
                if edit is None or any(overlap(edit, other) for other in applied):
                    continue
                edits = applied + [edit]
                key = frozenset((e["position"], e["length"], e["new"]) for e in edits)
                new_score = None if key in seen else score_with(comment, edits, model)
                if new_score is not None and new_score < score:
                    seen.add(key)
                    options.append((new_score, edits))
        # primero las que ya están bajo el umbral, y entre ellas la de mayor valor
        options.sort(key=lambda o: (-beam_value(*o), [(e["position"], e["new"]) for e in o[1]]))
        beam = sorted(options[:beam_width], key=lambda o: (o[0] >= threshold, -beam_value(*o)))
        if beam and beam[0][0] < best[0]:
            best = beam[0]
    return best


def beam_detox(comment, model, detector, lexicon, context="", threshold=0.5, l_max=3,
               cache=None, ask=ask_ollama, beam_width=3):
    """
    The LLM only reviews the winning solution. If it changes or rejects one of its edits, the search
    runs again with that decision, until every edit of the winning solution is approved.
    """
    usage = new_usage()
    score_before = score = predict(comment, model)
    applied = []
    if score_before >= threshold:
        candidates = generate_edits(comment, model, detector, lexicon)
        reviewer = Reviewer(comment, lexicon, context, l_max, usage, cache, ask)
        while True:
            score, applied = beam_search(comment, model, candidates, reviewer, score_before, threshold, beam_width)
            pending = next((e for e in applied if reviewer.is_pending(e)), None)
            if pending is None:
                break
            reviewer.review(pending)
    return make_result(comment, applied, score_before, score, threshold, usage)


# ---------------------------------------------------------------- demo

def load_system(model_path="model.json", pairs_path="data/pairs_train.csv"):
    """Returns (model, detector, lexicon) built from the files that the rest of the team generates."""
    for path in (model_path, pairs_path):
        if not os.path.exists(path):
            sys.exit(f"Missing {path}. Run first:\n"
                     "  python hugging_face_download.py\n"
                     "  python main.py --data data/train.csv --retrain")
    model = load_model(model_path)
    return model, build_detector(model, MIN_WEIGHT), prepare_lexicon(mine_lexicon(load_pairs(pairs_path)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--comment", help="try your own comment instead of the demo ones")
    parser.add_argument("--context", default="", help="conversation context for --comment")
    parser.add_argument("--llm", choices=["ollama", "fake"], default="ollama")
    parser.add_argument("--beam", type=int, default=0, help="beam width (0 = greedy)")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--l-max", type=int, default=3)
    args = parser.parse_args()

    system = load_system()
    demo = [(args.comment, args.context)] if args.comment else [
        ("You are an idiot", ""),
        ("This is a fucking stupid idea, I hate it", ""),
        ("Your videos are trash and so are you", "A comment on a video."),
        ("This is the dumbest thing I have read", ""),
        ("What a pathetic excuse", ""),
        ("His death was a stupid waste", "People are discussing the death of a politician."),
        ("Thanks for sharing, beautiful video", ""),
    ]
    options = {"threshold": args.threshold, "l_max": args.l_max, "cache": {},
               "ask": ask_ollama if args.llm == "ollama" else fake_llm}
    print("LLM:", LLM_MODEL if args.llm == "ollama" else "simulated", "| search:", f"beam {args.beam}" if args.beam else "greedy")
    for comment, context in demo:
        if args.beam:
            result = beam_detox(comment, *system, context=context, beam_width=args.beam, **options)
        else:
            result = greedy_detox(comment, *system, context=context, **options)
        usage = result["usage"]
        print(f"\n{result['original']}\n-> {result['text']}")
        print(f"   score {result['score_before']:.2f} -> {result['score_after']:.2f} | below threshold: {result['success']}")
        print("   edits:", [(e["old"], e["new"] or "(deleted)") for e in result["edits"]])
        print(f"   LLM: {usage['calls']} calls, {usage['input_tokens']} + {usage['output_tokens']} tokens, {usage['seconds']:.2f} s")
