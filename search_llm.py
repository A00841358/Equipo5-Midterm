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
CLEAR_PROBABILITY = 0.6  # si menos del 60% de la gente haría ese cambio, la edición es ambigua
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
    return is_sensitive(edit) or edit["probability"] < CLEAR_PROBABILITY


# ---------------------------------------------------------------- LLM

# Los ejemplos del prompt son inventados, no vienen de los datos de prueba.
PROMPT = """You check one edit that makes a rude comment less toxic. Look at the comment after the edit.

accept = the edited comment is a complete sentence and still says the same thing
soften = the edit removed an idea the sentence needs; a milder word should be used instead of deleting it
reject = the original word is not an insult, it is a fact or topic and must stay

Original: this is a fucking good song
After deleting "fucking": this is a good song
Answer: accept

Original: your cooking is garbage
After deleting "garbage": your cooking is
Answer: soften

Original: he is an idiot and a liar
After replacing "idiot" with "unwise person": he is an unwise person and a liar
Answer: accept

Original: people died in that damn fire
After deleting "died": people in that damn fire
Answer: reject

Original: what the hell is wrong with you
After deleting "the hell": what is wrong with you
Answer: accept

Original: i don't give a crap about it
After deleting "crap": i don't give a about it
Answer: soften

Original: the gay community deserves better
After deleting "gay": the community deserves better
Answer: reject

{context}Original: {comment}
After {change}: {after}
Answer:"""


def new_usage():
    return {"calls": 0, "cache_hits": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0}


def ask_ollama(prompt):
    """Returns (answer, input tokens, output tokens)."""
    body = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,  # sin esto el modelo gasta cientos de tokens "pensando"
        "options": {"temperature": 0, "seed": SEED, "num_predict": 8, "num_ctx": 2048},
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


def llm_validate(comment, edit, context="", usage=None, cache=None, ask=ask_ollama):
    """Returns accept, soften or reject. cache: a dict, or None to always call the LLM."""
    usage = new_usage() if usage is None else usage
    change = f'replacing "{edit["old"]}" with "{edit["new"]}"' if edit["new"] else f'deleting "{edit["old"]}"'
    prompt = PROMPT.format(context=f"Context: {context}\n" if context else "", comment=comment, change=change,
                           after=apply_edits(comment, to_changes([edit])))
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


def make_reviewer(comment, context, edits, l_max, usage, cache, ask):
    """
    Returns review(edit) -> the edit to apply, or None if it must not be applied.
    Each decision is remembered, so beam search never asks twice about the same edit.
    """
    decisions = {}
    rejected = []

    def softer(edit):
        if edit["old"] in SOFTER_WORDS:
            return {**edit, "new": SOFTER_WORDS[edit["old"]]}
        same_place = [e for e in edits if (e["position"], e["length"]) == (edit["position"], edit["length"])]
        return next((e for e in same_place if e["new"] and e["new"] != edit["new"]), None)

    def review(edit):
        if any(overlap(edit, other) for other in rejected):
            return None
        if not is_ambiguous(edit):
            return edit
        key = (edit["position"], edit["length"], edit["new"])
        if key not in decisions:
            if usage["calls"] >= l_max:
                # sin llamadas disponibles: una palabra delicada no se toca, un insulto sí
                return None if is_sensitive(edit) else edit
            decision = llm_validate(comment, edit, context, usage, cache, ask)
            if decision == "reject" and is_sensitive(edit):
                decisions[key] = None
                rejected.append(edit)
            else:
                # un insulto nunca se queda: si el LLM no acepta este cambio, se usa otro reemplazo
                decisions[key] = edit if decision == "accept" else softer(edit)
        return decisions[key]

    return review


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
        review = make_reviewer(comment, context, candidates, l_max, usage, cache, ask)
        for candidate in candidates:
            if any(overlap(candidate, other) for other in applied):
                continue
            edit = review(candidate)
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


def beam_detox(comment, model, detector, lexicon, context="", threshold=0.5, l_max=3,
               cache=None, ask=ask_ollama, beam_width=3):
    """
    Level d of the search holds solutions with d edits, so the first level that goes below the
    threshold has the fewest edits among the solutions that the beam kept.
    Candidates are ranked by their real score: about B * n * k scorings per level.
    """
    usage = new_usage()
    score_before = predict(comment, model)
    best = beam = [(score_before, [])]
    if score_before >= threshold:
        candidates = generate_edits(comment, model, detector, lexicon)
        review = make_reviewer(comment, context, candidates, l_max, usage, cache, ask)
        while beam and best[0][0] >= threshold:
            options = []
            for score, applied in beam:
                for candidate in candidates:
                    if any(overlap(candidate, other) for other in applied):
                        continue
                    new_score = score_with(comment, applied + [candidate], model)
                    if new_score is not None and new_score < score:
                        options.append((new_score, score, applied, candidate))
            options.sort(key=lambda o: (-beam_value(o[0], o[2] + [o[3]]), o[3]["position"], o[3]["new"]))

            # el LLM solo revisa las opciones que sí entrarían al beam
            beam, seen = [], set()
            for new_score, score, applied, candidate in options:
                if len(beam) == beam_width:
                    break
                edit = review(candidate)
                if edit is None:
                    continue
                if edit is not candidate:  # se suavizó, así que cambia el score
                    new_score = score_with(comment, applied + [edit], model)
                    if new_score >= score:
                        continue
                edits = applied + [edit]
                key = frozenset((e["position"], e["new"]) for e in edits)
                if key not in seen:
                    seen.add(key)
                    beam.append((new_score, edits))
            # primero las que ya están bajo el umbral, y entre ellas la de mayor valor
            beam.sort(key=lambda state: (state[0] >= threshold, -beam_value(*state)))
            if beam and beam[0][0] < best[0][0]:
                best = beam
    score, applied = best[0]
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
