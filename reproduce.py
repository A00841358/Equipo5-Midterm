"""
reproduce.py
Runs the whole evaluation in the right order with one command, so anyone can reproduce our results.

    python reproduce.py            # everything, about 40-60 min (needs Ollama with qwen3.5:4b)
    python reproduce.py --quick    # small workloads, about 5 min, to check that everything runs
    python reproduce.py --no-llm   # only the steps that do not need Ollama
    python reproduce.py --only-llm # only the steps that need Ollama (the others were already run)

Steps: download the data (only if data/ is missing) -> train the classifier -> correctness tests ->
classifier vs. KNN -> component benchmarks -> (Ollama) LLM vs. people -> final system vs. full LLM
rewrite and consistency -> scalability and thresholds.

--quick writes its results to *_quick files, so it never overwrites the saved results.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

from search_llm import LLM_MODEL

DATA_FILES = ["data/train.csv", "data/test.csv", "data/pairs_train.csv", "data/pairs_test.csv"]
PY = sys.executable


def steps(quick):
    """(name, command, needs Ollama, file that receives the printed output or None)."""
    if quick:
        return [
            ("Correctness tests", [PY, "-m", "unittest", "test_search_llm"], False, None),
            ("LLM vs. people (eval_llm.py)",
             [PY, "eval_llm.py", "--comments", "20", "--per-answer", "5"], True, "resultados_llm_quick.txt"),
            ("Final system vs. full LLM rewrite (eval_baseline.py)",
             [PY, "eval_baseline.py", "--comments", "20", "--runs", "2", "--output", "resultados_baseline_quick.txt"],
             True, None),
            ("Scalability and thresholds (eval_scalability.py)",
             [PY, "eval_scalability.py", "--sizes", "20", "50", "--max-rewrite", "50",
              "--output", "resultados_escalabilidad_quick", "--plot", "escalabilidad_quick.png"], True, None),
        ]
    return [
        ("Correctness tests", [PY, "-m", "unittest", "test_search_llm", "-v"], False, None),
        ("Classifier vs. KNN (compare_knn.py)", [PY, "compare_knn.py"], False, "resultados_knn.txt"),
        ("Component benchmarks (evaluation.py)", [PY, "evaluation.py"], False, None),
        ("LLM vs. people (eval_llm.py)", [PY, "eval_llm.py"], True, "resultados_llm.txt"),
        ("Final system vs. full LLM rewrite (eval_baseline.py)", [PY, "eval_baseline.py"], True, None),
        ("Scalability and thresholds (eval_scalability.py)", [PY, "eval_scalability.py"], True, None),
    ]


def ollama_ready():
    """None if Ollama answers and has the model, otherwise the reason."""
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as response:
            models = [m.get("name", "") for m in json.load(response).get("models", [])]
    except Exception:
        return "Ollama is not answering. Open it (or run: ollama serve)."
    if not any(name == LLM_MODEL or name.startswith(LLM_MODEL + ":") for name in models):
        return f"Ollama is open but the model is missing. Run: ollama pull {LLM_MODEL}"
    return None


def run(name, command, log_path=None):
    """Runs one step, shows its output live and, if log_path is given, also saves it there."""
    print(f"\n{'=' * 80}\n{name}\n$ {' '.join(os.path.basename(c) if c == PY else c for c in command)}\n{'=' * 80}",
          flush=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    start = time.perf_counter()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", env=env)
    lines = []
    for line in process.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    process.wait()
    if log_path and process.returncode == 0:
        with open(log_path, "w", encoding="utf-8") as log:
            log.writelines(lines)
    return process.returncode == 0, time.perf_counter() - start


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reproduce all the results of the project")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="small workloads, about 5 min")
    mode.add_argument("--no-llm", action="store_true", help="only the steps that do not need Ollama")
    mode.add_argument("--only-llm", action="store_true", help="only the steps that need Ollama")
    args = parser.parse_args()

    summary = []

    if not all(os.path.exists(path) for path in DATA_FILES):
        ok, seconds = run("Download ParaDetox (hugging_face_download.py)", [PY, "hugging_face_download.py"])
        summary.append(("Download ParaDetox", ok, seconds))
        if not ok:
            sys.exit("Could not download the data. Install the requirements: pip install -r requirements.txt")

    ok, seconds = run("Train the classifier (main.py --retrain)",
                      [PY, "main.py", "--data", "data/train.csv", "--retrain"])
    summary.append(("Train the classifier", ok, seconds))
    if not ok:
        sys.exit("Training failed; nothing else can run.")

    reason = None if args.no_llm else ollama_ready()
    if args.only_llm and reason:
        sys.exit(f"Nothing to run: {reason}")
    for name, command, needs_llm, log_path in steps(args.quick):
        if args.only_llm and not needs_llm:
            continue
        if needs_llm and (args.no_llm or reason):
            summary.append((name, None, 0.0))
            continue
        ok, seconds = run(name, command, log_path)
        summary.append((name, ok, seconds))

    print(f"\n{'=' * 80}\nSummary\n{'=' * 80}")
    for name, ok, seconds in summary:
        status = "skipped" if ok is None else ("ok" if ok else "FAILED")
        print(f"{status:>8}  {name:58}{seconds:>8.0f} s")
    if reason and not args.no_llm:
        print(f"\nThe LLM steps were skipped: {reason}")
    files = ("resultados_llm_quick.txt, resultados_baseline_quick.txt, resultados_escalabilidad_quick.txt/.csv, "
             "escalabilidad_quick.png" if args.quick else
             "resultados_knn.txt, results/, resultados_llm.txt, resultados_baseline.txt, "
             "resultados_escalabilidad.txt/.csv, escalabilidad.png")
    print(f"\nResults: {files}")
    sys.exit(0 if all(ok is not False for _, ok, _ in summary) else 1)
