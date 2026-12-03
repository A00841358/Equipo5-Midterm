"""
evaluation.py  (Persona 4: medición y comparación)

Produce todos los números, tablas y gráficas del reporte:

  (M1) measure(): tiempo (mediana de varias corridas) y memoria pico (tracemalloc).
  (M1) Baseline de detección sin optimizar (releer el texto una vez por cada palabra
       del diccionario) contra Aho-Corasick, con los mismos comentarios.
  (M1) Gráficas de tiempo contra longitud del comentario y contra tamaño del diccionario
       (conectan con el análisis de complejidad de Q3).
  (M1) Configuración fija del experimento: misma semilla, misma muestra y la máquina
       queda registrada en results/config.json.
  Baseline KNN (clasificación) y baseline "LLM reescribe todo".
  Métricas de calidad de la reescritura: reducción de toxicidad, número de ediciones
  y preservación de significado (similitud de embeddings).
  Tablas comparativas finales en results/tables.md (y un .csv por tabla).

Requisitos: haber corrido hugging_face_download.py (data/train.csv, data/test.csv,
data/pairs_train.csv, data/pairs_test.csv).
Opcionales: matplotlib (gráficas), sentence-transformers (embeddings),
transformers (LLM local y clasificador de toxicidad externo).

Uso:
    python evaluation.py                                  # todo
    python evaluation.py --skip-knn                       # sin la comparación con KNN (lenta)
    python evaluation.py --llm-csv data/llm_rewrites.csv  # reescrituras del LLM ya generadas
    python evaluation.py --llm-model google/flan-t5-base  # LLM local con transformers

Para el baseline del LLM con una API (ChatGPT, Claude, etc.): la primera corrida guarda
results/sample_comments.csv. Pasen esos comentarios al LLM y guarden un CSV con columnas
toxic,rewrite; luego corran con --llm-csv. Así el LLM se evalúa con la MISMA muestra.
"""
import argparse
import csv
import gc
import json
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import time
import tracemalloc
from datetime import datetime

from classify import train, classify, predict, load_csv
from detection import (AhoCorasick, build_detector, detect_toxic_words, normalize, load_pairs,
                       mine_lexicon, generate_candidates, tune_min_weight, evaluate_detection, words)
from knn import knn_train, knn_classify, vectorize, cosine_similarity


# --------------------------------------------------------------------------------------
# Configuración fija del experimento. Cualquier cambio aquí queda guardado en config.json.
# --------------------------------------------------------------------------------------
CONFIG = {
    "seed": 42,
    "sample_size": 500,          # comentarios tóxicos de pairs_test usados en todas las pruebas
    "classify_sample": 2000,     # comentarios de test.csv para comparar regresión logística vs KNN
    "validation_pairs": 1000,    # pares de pairs_train para elegir min_weight (sin tocar test)
    "repeats": 5,                # corridas por medición de tiempo (se reporta la mediana)
    "lengths": [50, 100, 200, 400, 800, 1600, 3200],  # longitudes (caracteres) para la gráfica
    "texts_per_length": 5,
    "dictionary_sizes": [25, 50, 100, 200, 400, 800, 1600],
    "dictionary_text_length": 800,
    "knn_k": 5,
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
}

RESULTS_DIR = "results"
TABLES_MD = os.path.join(RESULTS_DIR, "tables.md")


# --------------------------------------------------------------------------------------
# (M1) measure: tiempo y memoria pico
# --------------------------------------------------------------------------------------
def measure(function, *args, repeats=None, memory=True, **kwargs):
    """Corre function(*args, **kwargs) y regresa:
        {"result", "seconds" (mediana), "seconds_min", "seconds_all", "peak_mb"}
    El tiempo y la memoria se miden en corridas separadas, porque tracemalloc hace más
    lento el código y alteraría el tiempo. Antes de cada corrida se limpia la basura (gc)."""
    repeats = repeats or CONFIG["repeats"]
    times = []
    result = None
    for _ in range(repeats):
        gc.collect()
        start = time.perf_counter()
        result = function(*args, **kwargs)
        times.append(time.perf_counter() - start)
    peak_mb = None
    if memory:
        gc.collect()
        tracemalloc.start()
        function(*args, **kwargs)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mb = peak_bytes / 1e6
    return {"result": result, "seconds": statistics.median(times), "seconds_min": min(times),
            "seconds_all": times, "peak_mb": peak_mb}


# --------------------------------------------------------------------------------------
# Configuración y salidas
# --------------------------------------------------------------------------------------
def machine_info():
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, timeout=5).stdout.strip()
    except Exception:
        commit = ""
    return {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "git_commit": commit,
        "date": datetime.now().isoformat(timespec="seconds"),
    }


def save_config(extra):
    data = {"config": CONFIG, "machine": machine_info(), **extra}
    with open(os.path.join(RESULTS_DIR, "config.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return data


def fmt(value):
    if isinstance(value, float):
        if value == 0:
            return "0"
        if abs(value) >= 100:
            return f"{value:,.0f}"
        if abs(value) >= 1:
            return f"{value:.2f}"
        return f"{value:.3f}"
    return "n/a" if value is None else str(value)


def write_table(name, title, rows, columns, note=""):
    """Guarda la tabla en results/<name>.csv y la agrega en Markdown a results/tables.md."""
    with open(os.path.join(RESULTS_DIR, f"{name}.csv"), "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([row.get(c) for c in columns])
    lines = [f"## {title}", ""]
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("|" + "|".join("---" for _ in columns) + "|")
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(c)) for c in columns) + " |")
    if note:
        lines += ["", note]
    with open(TABLES_MD, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n\n")
    print("\n" + "\n".join(lines))


def get_pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print("matplotlib is not installed: plots skipped (the data is still in results/*.csv)")
        return None


def loglog_slope(xs, ys):
    """Pendiente de la recta log(y) = a + b·log(x). b ≈ 1 significa crecimiento lineal."""
    import math
    points = [(math.log(x), math.log(y)) for x, y in zip(xs, ys) if x > 0 and y > 0]
    if len(points) < 2:
        return None
    mx = sum(p[0] for p in points) / len(points)
    my = sum(p[1] for p in points) / len(points)
    num = sum((x - mx) * (y - my) for x, y in points)
    den = sum((x - mx) ** 2 for x, _ in points)
    return num / den if den else None


# --------------------------------------------------------------------------------------
# Datos: misma muestra para todo
# --------------------------------------------------------------------------------------
def build_sample(pairs, size, seed):
    """Agrupa las versiones neutrales por comentario tóxico y toma una muestra fija."""
    groups = {}
    for toxic, neutral in pairs:
        groups.setdefault(toxic, []).append(neutral)
    toxic_list = sorted(groups)
    random.Random(seed).shuffle(toxic_list)
    chosen = toxic_list[:size]
    return [(toxic, groups[toxic]) for toxic in chosen]


def save_sample(sample):
    with open(os.path.join(RESULTS_DIR, "sample_comments.csv"), "w", encoding="utf-8",
              newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["toxic"])
        writer.writerows([toxic] for toxic, _ in sample)


# --------------------------------------------------------------------------------------
# (M1) Detección: baseline ingenuo vs Aho-Corasick
# --------------------------------------------------------------------------------------
def boundary_ok(text, start, end):
    return (start == 0 or text[start - 1] == " ") and (end == len(text) or text[end] == " ")


def naive_search(text, dictionary):
    """Baseline sin optimizar, en Python puro (igual que Aho-Corasick): por cada palabra del
    diccionario se relee el texto completo comparando en cada posición.
    Costo O(n · m · L) contra O(n + total de matches) de Aho-Corasick (n = largo del texto,
    m = palabras en el diccionario, L = largo promedio de la palabra)."""
    lower = text.lower()
    n = len(lower)
    matches = []
    for word in dictionary:
        size = len(word)
        first = word[0]
        for start in range(n - size + 1):
            if lower[start] == first and lower[start:start + size] == word \
                    and boundary_ok(lower, start, start + size):
                matches.append({"segment": text[start:start + size],
                                "start": start, "end": start + size})
    return sorted(matches, key=lambda m: (m["start"], m["end"]))


def naive_find_search(text, dictionary):
    """Mismo baseline, pero usando str.find (implementado en C). Sigue releyendo el texto
    una vez por palabra; sirve para mostrar que la diferencia no es solo 'Python vs C'."""
    lower = text.lower()
    matches = []
    for word in dictionary:
        start = lower.find(word)
        while start != -1:
            end = start + len(word)
            if boundary_ok(lower, start, end):
                matches.append({"segment": text[start:end], "start": start, "end": end})
            start = lower.find(word, start + 1)
    return sorted(matches, key=lambda m: (m["start"], m["end"]))


def match_key(matches):
    return [(m["start"], m["end"]) for m in matches]


def build_ac(dictionary):
    detector = AhoCorasick()
    for word in dictionary:
        detector.add_word(word)
    detector.build()
    return detector


def texts_of_length(pool, length, count, seed):
    """Crea textos de 'length' caracteres juntando comentarios reales (ya normalizados)."""
    rng = random.Random(f"{seed}-{length}")
    texts = []
    for _ in range(count):
        parts, size = [], 0
        while size < length:
            piece = rng.choice(pool)
            parts.append(piece)
            size += len(piece) + 1
        text = " ".join(parts)[:length]
        texts.append(text.rsplit(" ", 1)[0] if " " in text[-20:] else text)
    return texts


def run_detection(sample, model, detector, plt):
    dictionary = sorted(detector.weights)
    texts = [normalize(toxic)[0] for toxic, _ in sample]
    algorithms = {
        "Naive (Python, re-read per word)": lambda: [naive_search(t, dictionary) for t in texts],
        "Naive (str.find, re-read per word)": lambda: [naive_find_search(t, dictionary) for t in texts],
        "Aho-Corasick": lambda: [detector.search(t) for t in texts],
    }

    # Las tres versiones deben encontrar exactamente lo mismo.
    expected = [match_key(m) for m in algorithms["Aho-Corasick"]()]
    for name, fn in algorithms.items():
        same = [match_key(m) for m in fn()] == expected
        print(f"  {name}: same matches as Aho-Corasick -> {same}")
        if not same:
            print("  WARNING: the outputs differ, check the implementations.")

    build = measure(build_ac, dictionary)
    rows = []
    total_chars = sum(len(t) for t in texts)
    for name, fn in algorithms.items():
        r = measure(fn)
        rows.append({
            "algorithm": name,
            "comments": len(texts),
            "dictionary words": len(dictionary),
            "total time (ms)": r["seconds"] * 1e3,
            "time per comment (us)": r["seconds"] / len(texts) * 1e6,
            "peak memory (MB)": r["peak_mb"],
            "preprocessing (ms)": build["seconds"] * 1e3 if name == "Aho-Corasick" else 0.0,
            "structure memory (MB)": build["peak_mb"] if name == "Aho-Corasick" else 0.0,
        })
    base = rows[0]["total time (ms)"]
    for row in rows:
        row["speedup vs naive"] = base / row["total time (ms)"]
    quality = evaluate_detection([(toxic, refs[0]) for toxic, refs in sample], model, detector)
    write_table(
        "detection_time", "Detection: naive baseline vs Aho-Corasick (same comments)", rows,
        ["algorithm", "comments", "dictionary words", "total time (ms)", "time per comment (us)",
         "peak memory (MB)", "preprocessing (ms)", "structure memory (MB)", "speedup vs naive"],
        note=(f"Average comment length: {total_chars / len(texts):.0f} characters. "
              f"Preprocessing = building the Aho-Corasick trie and failure links (done once); "
              f"structure memory = peak memory while building it. "
              f"All algorithms return the same matches, so detection quality is the same: "
              f"precision {quality['precision']:.3f}, recall {quality['recall']:.3f}, "
              f"F1 {quality['f1']:.3f}."))

    # Tiempo contra longitud del comentario (diccionario fijo).
    pool = [t for t in texts if t]
    rows = []
    for length in CONFIG["lengths"]:
        batch = texts_of_length(pool, length, CONFIG["texts_per_length"], CONFIG["seed"])
        row = {"length (chars)": length}
        for name, fn in (("naive_python_us", naive_search), ("naive_find_us", naive_find_search)):
            r = measure(lambda: [fn(t, dictionary) for t in batch], repeats=3, memory=False)
            row[name] = r["seconds"] / len(batch) * 1e6
        r = measure(lambda: [detector.search(t) for t in batch], repeats=3, memory=False)
        row["aho_corasick_us"] = r["seconds"] / len(batch) * 1e6
        rows.append(row)
        print(f"  length {length}: done")
    lengths = [r["length (chars)"] for r in rows]
    slopes = {k: loglog_slope(lengths, [r[k] for r in rows])
              for k in ("naive_python_us", "naive_find_us", "aho_corasick_us")}
    write_table(
        "time_vs_length", "Detection time per comment vs comment length", rows,
        ["length (chars)", "naive_python_us", "naive_find_us", "aho_corasick_us"],
        note=("Times in microseconds, dictionary of "
              f"{len(dictionary)} words. Log-log slopes (1 = linear in n): "
              + ", ".join(f"{k} {fmt(v)}" for k, v in slopes.items())
              + ". Theory: naive O(n·m·L), Aho-Corasick O(n + z) (z = matches); with a fixed "
                "dictionary both are linear in n and differ by a factor that grows with m "
                "(see the next table)."))
    if plt:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(lengths, [r["naive_python_us"] for r in rows], "o-", label="Naive (Python)")
        ax.plot(lengths, [r["naive_find_us"] for r in rows], "s-", label="Naive (str.find)")
        ax.plot(lengths, [r["aho_corasick_us"] for r in rows], "^-", label="Aho-Corasick")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Comment length (characters)")
        ax.set_ylabel("Time per comment (µs)")
        ax.set_title(f"Detection time vs comment length ({len(dictionary)} dictionary words)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, "time_vs_length.png"), dpi=150)
        plt.close(fig)

    # Tiempo contra tamaño del diccionario (longitud fija).
    by_weight = sorted(detector.weights, key=lambda w: -detector.weights[w][1])
    sizes = [s for s in CONFIG["dictionary_sizes"] if s < len(by_weight)] + [len(by_weight)]
    batch = texts_of_length(pool, CONFIG["dictionary_text_length"], CONFIG["texts_per_length"],
                            CONFIG["seed"])
    rows = []
    for size in sorted(set(sizes)):
        subset = by_weight[:size]
        ac = build_ac(subset)
        row = {"dictionary words": size}
        for name, fn in (("naive_python_us", naive_search), ("naive_find_us", naive_find_search)):
            r = measure(lambda: [fn(t, subset) for t in batch], repeats=3, memory=False)
            row[name] = r["seconds"] / len(batch) * 1e6
        r = measure(lambda: [ac.search(t) for t in batch], repeats=3, memory=False)
        row["aho_corasick_us"] = r["seconds"] / len(batch) * 1e6
        rows.append(row)
    write_table(
        "time_vs_dictionary", "Detection time per comment vs dictionary size", rows,
        ["dictionary words", "naive_python_us", "naive_find_us", "aho_corasick_us"],
        note=f"Comments of {CONFIG['dictionary_text_length']} characters, dictionary = the "
             "highest-weight words. Theory: the naive time grows linearly with m, "
             "Aho-Corasick does not depend on m (only on n and the matches).")
    if plt:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        xs = [r["dictionary words"] for r in rows]
        ax.plot(xs, [r["naive_python_us"] for r in rows], "o-", label="Naive (Python)")
        ax.plot(xs, [r["naive_find_us"] for r in rows], "s-", label="Naive (str.find)")
        ax.plot(xs, [r["aho_corasick_us"] for r in rows], "^-", label="Aho-Corasick")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Words in the dictionary")
        ax.set_ylabel("Time per comment (µs)")
        ax.set_title(f"Detection time vs dictionary size ({CONFIG['dictionary_text_length']}-char comments)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, "time_vs_dictionary.png"), dpi=150)
        plt.close(fig)
    return quality


# --------------------------------------------------------------------------------------
# Baseline KNN (clasificación)
# --------------------------------------------------------------------------------------
def classification_quality(predictions, labels):
    tp = sum(1 for p, y in zip(predictions, labels) if p == 1 and y == 1)
    fp = sum(1 for p, y in zip(predictions, labels) if p == 1 and y == 0)
    fn = sum(1 for p, y in zip(predictions, labels) if p == 0 and y == 1)
    accuracy = sum(1 for p, y in zip(predictions, labels) if p == y) / len(labels)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


def run_classification(model, train_measure, train_comments, train_labels, test_path):
    test_comments, test_labels = load_csv(test_path)
    order = list(range(len(test_comments)))
    random.Random(CONFIG["seed"]).shuffle(order)
    order = order[:CONFIG["classify_sample"]]
    comments = [test_comments[i] for i in order]
    labels = [test_labels[i] for i in order]
    k = CONFIG["knn_k"]

    knn_fit = measure(knn_train, train_comments, train_labels, repeats=1)
    knn_model = knn_fit["result"]
    logistic_pred = measure(classify, comments, model, repeats=3)
    print("  classifying with KNN (slow) ...")
    knn_pred = measure(knn_classify, comments, knn_model, k, repeats=1)

    rows = []
    for name, fit, pred in (("Logistic regression (ours)", train_measure, logistic_pred),
                            (f"KNN baseline (k={k})", knn_fit, knn_pred)):
        rows.append({
            "model": name,
            **classification_quality(pred["result"], labels),
            "train time (s)": fit["seconds"],
            "train peak memory (MB)": fit["peak_mb"],
            "classify time per comment (us)": pred["seconds"] / len(comments) * 1e6,
            "classify peak memory (MB)": pred["peak_mb"],
        })
    majority = max(labels.count(0), labels.count(1)) / len(labels)
    write_table(
        "classification", "Classification: logistic regression vs KNN baseline", rows,
        ["model", "accuracy", "precision", "recall", "f1", "train time (s)",
         "train peak memory (MB)", "classify time per comment (us)", "classify peak memory (MB)"],
        note=f"{len(comments)} comments from test.csv, {len(train_comments)} training comments. "
             f"Majority-class accuracy: {majority:.3f}. KNN 'training' only stores the vectors; "
             "its cost is at classification time (compares against every training comment).")


# --------------------------------------------------------------------------------------
# Reescritura: nuestro sistema, baselines y métricas de calidad
# --------------------------------------------------------------------------------------
def tidy(text):
    text = " ".join(text.split())
    return re.sub(r"\s+([.,;:!?])", r"\1", text).strip()


def merge_spans(comment, matches):
    spans = []
    for m in sorted(matches, key=lambda m: (m["start"], -m["end"])):
        if spans and (m["start"] < spans[-1][1] or comment[spans[-1][1]:m["start"]].strip() == ""):
            spans[-1][1] = max(spans[-1][1], m["end"])
        else:
            spans.append([m["start"], m["end"]])
    return spans


def lexicon_rewrite(comment, model, detector, lexicon):
    """Nuestro sistema: detecta con Aho-Corasick y cambia solo los segmentos tóxicos por el
    reemplazo más frecuente del lexicon (minado de pairs_train). Si el segmento completo no
    está en el lexicon se intenta palabra por palabra; si tampoco está, se borra.
    Si Persona 3 tiene su propio módulo de reescritura, se cambia esta función por la suya."""
    spans = merge_spans(comment, detect_toxic_words(comment, model, detector))
    text = comment
    for start, end in reversed(spans):
        segment = comment[start:end]
        candidates = generate_candidates(segment, lexicon, limit=1)
        if candidates:
            replacement = candidates[0]
        else:
            parts = []
            for word in segment.split():
                options = generate_candidates(word, lexicon, limit=1)
                parts.append(options[0] if options else "")
            replacement = " ".join(parts)
        text = text[:start] + replacement + text[end:]
    return tidy(text)


def word_edits(a, b):
    """Distancia de Levenshtein por palabras (inserciones, borrados y sustituciones)."""
    a, b = words(a), words(b)
    previous = list(range(len(b) + 1))
    for i, word_a in enumerate(a, 1):
        current = [i]
        for j, word_b in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (word_a != word_b)))
        previous = current
    return previous[-1]


class Similarity:
    """Similitud de significado con embeddings (sentence-transformers). Si no está instalado,
    usa similitud coseno de n-gramas (la misma representación de knn.py) y lo indica."""
    def __init__(self, model_name):
        self.model = None
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self.name = f"embedding cosine ({model_name.split('/')[-1]})"
        except Exception as error:
            print(f"  sentence-transformers not available ({type(error).__name__}); "
                  "using n-gram cosine similarity instead")
            self.name = "n-gram cosine (fallback, no embeddings)"

    def scores(self, texts_a, texts_b):
        if self.model is not None:
            emb_a = self.model.encode(texts_a, normalize_embeddings=True, batch_size=64)
            emb_b = self.model.encode(texts_b, normalize_embeddings=True, batch_size=64)
            return [float(sum(x * y for x, y in zip(a, b))) for a, b in zip(emb_a, emb_b)]
        return [cosine_similarity(*vectorize(a), *vectorize(b)) for a, b in zip(texts_a, texts_b)]


class Toxicity:
    """Probabilidad de que un texto sea tóxico. Por defecto usa nuestra regresión logística;
    con --tox-model usa un clasificador externo de Hugging Face (evaluación más imparcial,
    porque nuestro sistema está optimizado para engañar a nuestro propio clasificador)."""
    def __init__(self, model, external=None):
        self.model = model
        self.pipe = None
        self.name = "our logistic regression"
        if external:
            from transformers import pipeline
            self.pipe = pipeline("text-classification", model=external, top_k=None, truncation=True)
            self.name = external

    def scores(self, texts):
        if self.pipe is None:
            return [predict(t, self.model) for t in texts]
        out = []
        for result in self.pipe(texts, batch_size=32):
            out.append(sum(r["score"] for r in result
                           if "toxic" in r["label"].lower() and "non" not in r["label"].lower()))
        return out


def load_llm_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return {row["toxic"]: row["rewrite"] for row in csv.DictReader(f)}


def llm_local(model_name, prompt):
    from transformers import pipeline
    generator = pipeline("text2text-generation", model=model_name)

    def rewrite_all(comments):
        outputs = generator([prompt + c for c in comments], max_new_tokens=64, batch_size=16)
        return [tidy(o["generated_text"]) for o in outputs]
    return rewrite_all


def run_rewriting(sample, model, detector, lexicon, args):
    toxic = [t for t, _ in sample]
    references = [refs for _, refs in sample]
    systems = {}

    systems["No change (lower bound)"] = {"outputs": toxic, "time": None}
    r = measure(lambda: [lexicon_rewrite(c, model, detector, lexicon) for c in toxic], repeats=1)
    systems["Ours: Aho-Corasick + lexicon"] = {"outputs": r["result"],
                                                "time": r["seconds"] / len(toxic) * 1e6,
                                                "memory": r["peak_mb"]}
    if args.llm_csv:
        rewrites = load_llm_csv(args.llm_csv)
        missing = sum(1 for c in toxic if c not in rewrites)
        if missing:
            print(f"  WARNING: {missing} sample comments are missing from {args.llm_csv}; "
                  "they are evaluated as unchanged.")
        systems["LLM rewrites everything"] = {"outputs": [tidy(rewrites.get(c, c)) for c in toxic],
                                              "time": None}
    elif args.llm_model:
        rewrite_all = llm_local(args.llm_model, args.llm_prompt)
        r = measure(rewrite_all, toxic, repeats=1, memory=False)
        systems[f"LLM rewrites everything ({args.llm_model})"] = {
            "outputs": r["result"], "time": r["seconds"] / len(toxic) * 1e6}
    else:
        print("  no --llm-csv / --llm-model given: LLM baseline skipped "
              "(results/sample_comments.csv has the comments to send to the LLM)")
    systems["Human rewrite (ParaDetox reference)"] = {"outputs": [refs[0] for refs in references],
                                                      "time": None}

    similarity = Similarity(CONFIG["embedding_model"])
    toxicity = Toxicity(model, args.tox_model)
    before = toxicity.scores(toxic)

    rows, examples = [], []
    for name, system in systems.items():
        outputs = system["outputs"]
        after = toxicity.scores(outputs)
        sim_original = similarity.scores(toxic, outputs)
        # Contra la referencia humana: se toma la mejor de las versiones neutrales.
        flat_out, flat_ref, owner = [], [], []
        for i, refs in enumerate(references):
            for ref in refs:
                flat_out.append(outputs[i])
                flat_ref.append(ref)
                owner.append(i)
        best = [0.0] * len(outputs)
        for i, score in zip(owner, similarity.scores(flat_out, flat_ref)):
            best[i] = max(best[i], score)
        edits = [word_edits(a, b) for a, b in zip(toxic, outputs)]
        lengths = [max(len(words(a)), 1) for a in toxic]
        rows.append({
            "system": name,
            "toxicity before": statistics.mean(before),
            "toxicity after": statistics.mean(after),
            "toxicity reduction (%)": 100 * (1 - statistics.mean(after) / statistics.mean(before)),
            "non-toxic after (%)": 100 * sum(1 for s in after if s < 0.5) / len(after),
            "word edits (mean)": statistics.mean(edits),
            "edited words (%)": 100 * statistics.mean(e / n for e, n in zip(edits, lengths)),
            "similarity to original": statistics.mean(sim_original),
            "similarity to human ref.": statistics.mean(best),
            "time per comment (us)": system.get("time"),
        })
        for i in range(min(10, len(outputs))):
            if len(examples) <= i:
                examples.append({"toxic": toxic[i]})
            examples[i][name] = outputs[i]

    write_table(
        "rewriting_quality", "Rewriting quality: ours vs baselines (same comments)", rows,
        ["system", "toxicity before", "toxicity after", "toxicity reduction (%)",
         "non-toxic after (%)", "word edits (mean)", "edited words (%)",
         "similarity to original", "similarity to human ref.", "time per comment (us)"],
        note=(f"{len(toxic)} toxic comments from pairs_test. Toxicity scored with: "
              f"{toxicity.name}. Meaning preservation: {similarity.name}. "
              "'No change' and 'Human rewrite' are the lower and upper reference points. "
              "Time n/a = outputs were not generated by this script."))

    with open(os.path.join(RESULTS_DIR, "rewriting_examples.csv"), "w", encoding="utf-8",
              newline="") as f:
        columns = ["toxic"] + list(systems)
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(examples)
    return rows


# --------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--train", default="data/train.csv")
    parser.add_argument("--test", default="data/test.csv")
    parser.add_argument("--pairs-train", default="data/pairs_train.csv")
    parser.add_argument("--pairs-test", default="data/pairs_test.csv")
    parser.add_argument("--min-weight", type=float, default=None,
                        help="fixed detector threshold (default: tuned on pairs_train)")
    parser.add_argument("--skip-knn", action="store_true", help="skip the KNN comparison (slow)")
    parser.add_argument("--llm-csv", help="CSV with columns toxic,rewrite produced by an LLM")
    parser.add_argument("--llm-model", help="local transformers model for the LLM baseline")
    parser.add_argument("--llm-prompt", default="Rewrite this comment so it is polite and not "
                                                "toxic, keeping its meaning: ")
    parser.add_argument("--tox-model", help="external toxicity classifier, e.g. "
                                            "s-nlp/roberta_toxicity_classifier")
    args = parser.parse_args()

    for path in (args.train, args.test, args.pairs_train, args.pairs_test):
        if not os.path.exists(path):
            sys.exit(f"Missing {path}. Run: python hugging_face_download.py")

    random.seed(CONFIG["seed"])
    os.makedirs(RESULTS_DIR, exist_ok=True)
    open(TABLES_MD, "w", encoding="utf-8").write(
        f"# Evaluation results\n\nGenerated {datetime.now():%Y-%m-%d %H:%M} — "
        "configuration and machine in results/config.json.\n\n")
    plt = get_pyplot()

    print("Loading data and training the logistic regression (same data and seed every run) ...")
    train_comments, train_labels = load_csv(args.train)
    train_measure = measure(train, train_comments, train_labels, repeats=1, memory=False)
    model = train_measure["result"]
    # La memoria pico del entrenamiento la domina el diccionario de pesos, que es igual en
    # cada época, así que se mide con 1 época (tracemalloc haría muy lentas las 10).
    train_measure["peak_mb"] = measure(train, train_comments, train_labels, epochs=1,
                                       repeats=1)["peak_mb"]
    pairs_train = load_pairs(args.pairs_train)
    pairs_test = load_pairs(args.pairs_test)

    validation = pairs_train[:]
    random.Random(CONFIG["seed"]).shuffle(validation)
    validation = validation[:CONFIG["validation_pairs"]]
    if args.min_weight is None:
        best, tuning = tune_min_weight(validation, model)
        min_weight = best["min_weight"]
        write_table("min_weight_tuning", "Detector threshold tuning (validation pairs from train)",
                    tuning, ["min_weight", "precision", "recall", "f1", "tp", "fp", "fn"],
                    note=f"Chosen min_weight = {min_weight} (best F1, precision breaks ties).")
    else:
        min_weight = args.min_weight
    detector = build_detector(model, min_weight)
    lexicon = mine_lexicon(pairs_train)

    sample = build_sample(pairs_test, CONFIG["sample_size"], CONFIG["seed"])
    save_sample(sample)
    save_config({"min_weight": min_weight, "dictionary_words": len(detector.weights),
                 "sample_comments": len(sample), "data": vars(args)})

    print("\n[1/3] Detection: naive baseline vs Aho-Corasick")
    run_detection(sample, model, detector, plt)

    if not args.skip_knn:
        print("\n[2/3] Classification: logistic regression vs KNN")
        run_classification(model, train_measure, train_comments, train_labels, args.test)
    else:
        print("\n[2/3] KNN comparison skipped (--skip-knn)")

    print("\n[3/3] Rewriting quality")
    run_rewriting(sample, model, detector, lexicon, args)

    print(f"\nDone. Tables: {TABLES_MD} (and one .csv per table). "
          f"Plots: {RESULTS_DIR}/*.png. Configuration: {RESULTS_DIR}/config.json")


if __name__ == "__main__":
    main()
