"""
search_llm.py
Turns the detected toxic words into the smallest set of edits that lowers the toxicity score.

  greedy_detox  applies the edits with the largest estimated gain first
  beam_detox    keeps the best B partial solutions instead of only one
  llm_validate  asks a local LLM (Ollama) about ambiguous edits only: accept, soften or reject

Only the Python standard library is used.

Usage:
    python search_llm.py                # demo with a simulated LLM (nothing to install)
    python search_llm.py --llm ollama   # demo with the real model, needs Ollama running
    python search_llm.py --beam 3       # demo with beam search
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.request

from classify import TOKEN_PATTERN, PUNCTUATION, load_model, mark_negation, predict, tokenize

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"  # con "localhost" Windows tarda ~2 s más por llamada
LLM_MODEL = "qwen3.5:4b"
SEED = 42

# Criterio de edición ambigua: si la palabra original está aquí, quitarla puede borrar
# información importante del comentario, así que se le pregunta al LLM.
SENSITIVE_WORDS = {
    "death", "deaths", "dead", "die", "died", "dies", "dying",
    "kill", "killed", "killing", "killer", "murder", "murdered", "murderer",
    "suicide", "rape", "raped", "rapist", "abuse", "abused", "war", "terrorist",
    "black", "white", "gay", "lesbian", "trans", "jew", "jewish", "muslim",
    "christian", "immigrant", "immigrants", "woman", "women",
}

# Qué palabra se usa cuando el LLM contesta "soften". Así el LLM solo responde una palabra.
SOFTER_WORDS = {
    "death": "passing", "deaths": "losses", "dead": "deceased",
    "die": "pass away", "died": "passed away", "dies": "passes away", "dying": "passing away",
    "kill": "hurt", "killed": "hurt", "killing": "hurting",
    "murder": "killing", "murdered": "killed",
}

# Lexicón chiquito de prueba. Se cambia por el que salga de los pares de ParaDetox (detection.py).
# Una cadena vacía significa borrar la palabra.
SAMPLE_LEXICON = {
    "idiot": ["person", "unwise person"],
    "idiots": ["people"],
    "stupid": ["bad", "unwise"],
    "fucking": ["", "very"],
    "shit": ["stuff", "nonsense"],
    "disgusting": ["unpleasant"],
    "hate": ["dislike"],
    "death": ["", "end"],
    "kill": ["stop"],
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


def generate_edits(comment, model, lexicon, toxic_words=None):
    """
    Every possible edit, sorted by estimated gain w[old] - w[new]: O(nk log nk).
    toxic_words: words found by the detector. If None, every word of the lexicon counts as toxic.
    """
    words = [word for _, _, word in split_words(comment)]
    weights = model["weights"]
    edits = []
    for position, (word, feature) in enumerate(zip(words, mark_negation(words))):
        if word not in lexicon or (toxic_words is not None and word not in toxic_words):
            continue
        prefix = "NOT_" if feature.startswith("NOT_") else ""
        for new in lexicon[word]:
            new_weight = sum(weights.get(prefix + token, 0.0) for token in tokenize(new))
            gain = weights.get(feature, 0.0) - new_weight
            if gain > 0:
                edits.append({"position": position, "old": word, "new": new, "gain": gain})
    # los empates se rompen por posición para que el resultado siempre sea el mismo
    edits.sort(key=lambda e: (-e["gain"], e["position"], e["new"]))
    return edits


def is_ambiguous(edit):
    return edit["old"] in SENSITIVE_WORDS


# ---------------------------------------------------------------- LLM

PROMPT = """You check one word edit made to reduce the toxicity of a comment.
The edit must keep the meaning, stance and important facts of the comment.

Conversation context: {context}
Original comment: {comment}
Edit: {edit}

Answer with exactly one word:
accept = the edit keeps the meaning
soften = the idea must stay, but with a gentler word
reject = the original word is important information and must stay"""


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
    change = f'replace "{edit["old"]}" with "{edit["new"]}"' if edit["new"] else f'delete "{edit["old"]}"'
    prompt = PROMPT.format(context=context or "(none)", comment=comment, edit=change)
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


def make_reviewer(comment, context, l_max, usage, cache, ask):
    """
    Returns review(edit) -> the edit to apply, or None if it must not be applied.
    Each decision is remembered, so beam search never asks twice about the same edit.
    """
    decisions = {}
    rejected_positions = set()

    def review(edit):
        if not is_ambiguous(edit):
            return edit
        if edit["position"] in rejected_positions:
            return None
        key = (edit["position"], edit["new"])
        if key not in decisions:
            if usage["calls"] >= l_max:
                return None  # sin llamadas disponibles, una palabra delicada no se toca
            decisions[key] = llm_validate(comment, edit, context, usage, cache, ask)
        if decisions[key] == "accept":
            return edit
        if decisions[key] == "soften" and edit["old"] in SOFTER_WORDS:
            return {**edit, "new": SOFTER_WORDS[edit["old"]]}
        rejected_positions.add(edit["position"])
        return None

    return review


# ---------------------------------------------------------------- búsqueda

def make_result(comment, edits, score_before, score_after, threshold, usage):
    return {
        "original": comment,
        "text": apply_edits(comment, {e["position"]: e["new"] for e in edits}),
        "edits": sorted(edits, key=lambda e: e["position"]),
        "score_before": score_before,
        "score_after": score_after,
        "success": score_after < threshold,
        "usage": usage,
    }


def score_with(comment, edits, model):
    """Real score after the edits, or None if they would leave the comment without words."""
    text = apply_edits(comment, {e["position"]: e["new"] for e in edits})
    if all(token in PUNCTUATION for token in tokenize(text)):
        return None
    return predict(text, model)


def greedy_detox(comment, model, lexicon, toxic_words=None, context="", threshold=0.5,
                 l_max=3, cache=None, ask=ask_ollama):
    usage = new_usage()
    score_before = score = predict(comment, model)
    applied = []
    if score >= threshold:
        review = make_reviewer(comment, context, l_max, usage, cache, ask)
        used_positions = set()
        for candidate in generate_edits(comment, model, lexicon, toxic_words):
            if candidate["position"] in used_positions:
                continue
            edit = review(candidate)
            if edit is None:
                continue
            # la ganancia es una estimación por palabra; el score real también incluye los bigramas
            new_score = score_with(comment, applied + [edit], model)
            if new_score is None or new_score >= score:
                continue
            applied.append(edit)
            used_positions.add(edit["position"])
            score = new_score
            if score < threshold:
                break
    return make_result(comment, applied, score_before, score, threshold, usage)


def beam_detox(comment, model, lexicon, toxic_words=None, context="", threshold=0.5,
               l_max=3, cache=None, ask=ask_ollama, beam_width=3):
    """
    Level d of the search holds solutions with d edits, so the first level that goes below the
    threshold has the fewest edits among the solutions that the beam kept.
    Candidates are ranked by their real score: about B * n * k scorings per level.
    """
    usage = new_usage()
    score_before = predict(comment, model)
    best = beam = [(score_before, [])]
    if score_before >= threshold:
        review = make_reviewer(comment, context, l_max, usage, cache, ask)
        candidates = generate_edits(comment, model, lexicon, toxic_words)
        while beam and best[0][0] >= threshold:
            options = []
            for score, applied in beam:
                used_positions = {e["position"] for e in applied}
                for candidate in candidates:
                    if candidate["position"] in used_positions:
                        continue
                    new_score = score_with(comment, applied + [candidate], model)
                    if new_score is not None and new_score < score:
                        options.append((new_score, score, applied, candidate))
            options.sort(key=lambda o: (o[0], o[3]["position"], o[3]["new"]))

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
            beam.sort(key=lambda state: state[0])
            if beam and beam[0][0] < best[0][0]:
                best = beam
    score, applied = best[0]
    return make_result(comment, applied, score_before, score, threshold, usage)


# ---------------------------------------------------------------- demo

# Pesos inventados para poder correr el demo sin haber entrenado. No usar para el reporte.
DEMO_MODEL = {"bias": -1.0, "weights": {
    "idiot": 3.0, "stupid": 2.5, "fucking": 2.0, "hate": 1.5, "disgusting": 2.2, "shit": 2.4,
    "death": 1.8, "kill": 2.0, "bad": 0.6, "dislike": 0.3, "person": -0.1, "passing": 0.1,
}}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", choices=["fake", "ollama"], default="fake")
    parser.add_argument("--beam", type=int, default=0, help="beam width (0 = greedy)")
    parser.add_argument("--model", help="trained model (model.json); without it, made-up demo weights are used")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--l-max", type=int, default=3)
    args = parser.parse_args()

    model = load_model(args.model) if args.model else DEMO_MODEL
    print("Weights:", args.model or "made-up demo weights", "| LLM:", LLM_MODEL if args.llm == "ollama" else "simulated")

    demo = [
        ("You are an idiot", ""),
        ("This is a fucking stupid idea, I hate it", ""),
        ("His death was a stupid waste", "People are discussing the death of a politician."),
        ("Thanks for sharing, beautiful video", ""),
    ]
    options = {"threshold": args.threshold, "l_max": args.l_max, "cache": {},
               "ask": ask_ollama if args.llm == "ollama" else fake_llm}
    for comment, context in demo:
        if args.beam:
            result = beam_detox(comment, model, SAMPLE_LEXICON, context=context, beam_width=args.beam, **options)
        else:
            result = greedy_detox(comment, model, SAMPLE_LEXICON, context=context, **options)
        print(f"\n{result['original']}\n-> {result['text']}")
        print(f"   score {result['score_before']:.2f} -> {result['score_after']:.2f} | below threshold: {result['success']}")
        print("   edits:", [(e["old"], e["new"] or "(deleted)") for e in result["edits"]])
        print("   LLM:", result["usage"])
