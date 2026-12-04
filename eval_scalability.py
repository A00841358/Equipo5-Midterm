"""
eval_scalability.py
Scalability of the final system: the same systems as eval_baseline.py on workloads of increasing
size (number of toxic test comments). For each size it measures resources and quality:

  Table 1: time, throughput, LLM calls and tokens, and quality (not toxic, chrF, words changed).
  Table 2: peak memory of the search itself (greedy and beam, without LLM; the LLM runs in
           Ollama's own process, so its memory is not included).
  Table 3: how the total time grows (log-log slope: 1 = linear in the number of comments).
  Table 4: the predefined thresholds of thresholds.py, met or not, in every workload.

"""
import argparse
import csv
import math
import random
import time
import tracemalloc
from collections import defaultdict

from classify import predict
from detection import load_pairs
from eval_baseline import ours, rewrite_all, run_system, word_edits
from eval_llm import accept_all, chrf
from search_llm import LLM_MODEL, SEED, ask_ollama, beam_detox, fake_llm, greedy_detox, load_system
from thresholds import (BASELINE, MAX_CHRF_RANGE, MAX_TIME_SLOPE, OURS, TAU, THRESHOLDS)

BASE_SAMPLE = 200  # tamaño de la muestra de eval_baseline.py y eval_llm.py


def workload(references, size):
    """The first 200 are the sample of eval_baseline.py; the rest are added in a fixed order."""
    toxic = sorted(references)
    first = random.Random(SEED).sample(toxic, min(BASE_SAMPLE, len(toxic)))
    chosen = set(first)
    rest = [comment for comment in toxic if comment not in chosen]
    random.Random(SEED + 1).shuffle(rest)
    return (first + rest)[:size]


def fake_rewrite(comment):
    """Simulated full rewrite for a quick check without Ollama: returns the comment unchanged."""
    return comment, 1, 0, 0


def peak_memory_mb(search, system, comments, **options):
    """Peak memory (MB) allocated by Python while the search processes all the comments."""
    tracemalloc.start()
    for comment in comments:
        search(comment, *system, cache=None, l_max=0, ask=accept_all, **options)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1e6


def loglog_slope(xs, ys):
    points = [(math.log(x), math.log(y)) for x, y in zip(xs, ys) if x > 0 and y > 0]
    if len(points) < 2:
        return None
    mx = sum(p[0] for p in points) / len(points)
    my = sum(p[1] for p in points) / len(points)
    den = sum((x - mx) ** 2 for x, _ in points)
    return sum((x - mx) * (y - my) for x, y in points) / den if den else None


def save_plot(rows, path, llm_name):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed: no plot (the numbers are in the .csv)")
        return
    by_system = defaultdict(list)
    for row in rows:
        by_system[row["system"]].append(row)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for name, points in by_system.items():
        xs = [p["comments"] for p in points]
        axes[0].plot(xs, [p["total_s"] for p in points], "o-", label=name)
        axes[1].plot(xs, [p["tokens_per_comment"] for p in points], "o-", label=name)
        axes[2].plot(xs, [p["chrf"] for p in points], "o-", label=name)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Total time (s)")
    axes[0].set_title("Time")
    axes[1].set_ylabel("LLM tokens per comment")
    axes[1].set_title("LLM tokens")
    axes[2].set_ylabel("chrF with the human rewrite")
    axes[2].set_title("Quality")
    for ax in axes:
        ax.set_xlabel("Toxic comments in the workload")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Scalability of the final system ({llm_name}, temperature 0, seed {SEED})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 200, 400, 800, 1600])
    parser.add_argument("--max-rewrite", type=int, default=800,
                        help="largest workload for the full LLM rewrite (about 0.5 s per comment)")
    parser.add_argument("--llm", choices=["ollama", "fake"], default="ollama")
    parser.add_argument("--output", default="resultados_escalabilidad")
    parser.add_argument("--plot", default="escalabilidad.png")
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
    sizes = sorted({min(size, len(references)) for size in args.sizes})

    ask = ask_ollama if args.llm == "ollama" else fake_llm
    systems = {
        "LLM rewrites everything": rewrite_all if args.llm == "ollama" else fake_rewrite,
        "greedy without LLM": ours(greedy_detox, system, l_max=0, ask=accept_all),
        "greedy + LLM": ours(greedy_detox, system, ask=ask),
        "beam 3 + LLM": ours(beam_detox, system, beam_width=3, ask=ask),
    }
    if args.llm == "ollama":
        ask_ollama("hi")  # carga el modelo antes de medir tiempos

    rows, memory, unchanged = [], [], {}
    for size in sizes:
        sample = workload(references, size)
        unchanged[size] = sum(max(chrf(c, ref) for ref in references[c]) for c in sample) / size
        for name, run in systems.items():
            if name == "LLM rewrites everything" and size > args.max_rewrite:
                continue
            start = time.perf_counter()
            results = run_system(run, sample)
            total = time.perf_counter() - start
            mean = lambda key: sum(r[key] for r in results) / size
            rows.append({
                "system": name, "comments": size,
                "total_s": total,
                "ms_per_comment": 1000 * total / size,
                "comments_per_s": size / total if total else None,
                "llm_calls_per_comment": mean("calls"),
                "max_llm_calls": max(r["calls"] for r in results),
                "tokens_per_comment": mean("input") + mean("output"),
                "not_toxic": sum(predict(r["text"], model) < TAU for r in results) / size,
                "chrf": sum(max(chrf(r["text"], ref) for ref in references[c])
                            for c, r in zip(sample, results)) / size,
                "words_changed": sum(word_edits(c, r["text"]) for c, r in zip(sample, results)) / size,
            })
            print(f"{size} comments: {name} done ({total:.1f} s)", flush=True)
        memory.append({"comments": size,
                       "greedy_mb": peak_memory_mb(greedy_detox, system, sample),
                       "beam_mb": peak_memory_mb(beam_detox, system, sample, beam_width=3)})

    show(f"LLM: {LLM_MODEL if args.llm == 'ollama' else 'simulated (fake)'}, temperature 0, seed {SEED}, "
         f"no cache | workloads: {', '.join(map(str, sizes))} toxic test comments (nested)")
    show(f"The full LLM rewrite was run up to {args.max_rewrite} comments.")

    show("\nTable 1: resources and quality as the workload grows\n")
    show(f"{'system':25}{'comments':>9}{'total s':>9}{'ms/comment':>12}{'comments/s':>12}{'calls':>7}"
         f"{'tokens':>8}{'not toxic':>11}{'chrF':>7}{'words changed':>15}")
    for name in systems:
        for row in (r for r in rows if r["system"] == name):
            throughput = f"{row['comments_per_s']:.1f}" if row["comments_per_s"] else "-"
            show(f"{name:25}{row['comments']:>9}{row['total_s']:>9.2f}{row['ms_per_comment']:>12.2f}"
                 f"{throughput:>12}{row['llm_calls_per_comment']:>7.2f}{row['tokens_per_comment']:>8.1f}"
                 f"{row['not_toxic']:>11.1%}{row['chrf']:>7.3f}{row['words_changed']:>15.2f}")
    show("'not toxic' is decided by our own classifier, which our system uses to search: it favors our system.")

    show("\nTable 2: peak memory of the search (Python, without LLM)\n")
    show(f"{'comments':>9}{'greedy MB':>11}{'beam 3 MB':>11}")
    for row in memory:
        show(f"{row['comments']:>9}{row['greedy_mb']:>11.2f}{row['beam_mb']:>11.2f}")
    show("Measured with tracemalloc in a separate pass, so it does not slow down the times of Table 1.")
    show("The model and the detector are loaded once before (not included); the LLM runs in Ollama's process.")

    show("\nTable 3: growth of the total time (log-log slope, 1 = linear)\n")
    slopes = {}
    for name in systems:
        points = [r for r in rows if r["system"] == name]
        slopes[name] = loglog_slope([p["comments"] for p in points], [p["total_s"] for p in points])
        show(f"{name:25}{'-' if slopes[name] is None else f'{slopes[name]:.2f}':>6}")
    show("chrF of the unchanged comment per workload: "
         + ", ".join(f"{size}: {value:.3f}" for size, value in unchanged.items()))

    show("\nTable 4: predefined thresholds (thresholds.py), checked in every workload\n")
    by = {(r["system"], r["comments"]): r for r in rows}
    checks = []
    for name in OURS:
        for label, metric, op, limit in THRESHOLDS:
            results_per_size = []
            for size in sizes:
                row = by.get((name, size))
                if row is None:
                    continue
                if limit == "unchanged":
                    bound = unchanged[size]
                elif limit == "baseline" or isinstance(limit, tuple):
                    base = by.get((BASELINE, size))
                    if base is None:
                        continue  # la reescritura completa no se corrió en esta carga
                    bound = base[metric] * (limit[1] if isinstance(limit, tuple) else 1)
                else:
                    bound = limit
                value = row[metric]
                results_per_size.append((size, value, bound, value >= bound if op == ">=" else value <= bound))
            if results_per_size:
                checks.append((name, label, op, results_per_size))
        points = [r for r in rows if r["system"] == name]
        if slopes.get(name) is not None:
            checks.append((name, "S1 time grows at most linearly (log-log slope)", "<=",
                           [(sizes[-1], slopes[name], MAX_TIME_SLOPE, slopes[name] <= MAX_TIME_SLOPE)]))
        chrfs = [p["chrf"] for p in points]
        spread = max(chrfs) - min(chrfs)
        checks.append((name, "S2 chrF stable across workloads (max - min)", "<=",
                       [(sizes[-1], spread, MAX_CHRF_RANGE, spread <= MAX_CHRF_RANGE)]))
    show(f"{'system':20}{'threshold':58}{'worst value':>12}{'limit':>10}{'met':>12}")
    met_total = 0
    for name, label, op, results_per_size in checks:
        worst = (min if op == ">=" else max)(results_per_size, key=lambda r: r[1] - r[2])
        met = sum(r[3] for r in results_per_size)
        met_total += met == len(results_per_size)
        verdict = "yes" if met == len(results_per_size) else f"NO ({met}/{len(results_per_size)})"
        show(f"{name:20}{label:58}{worst[1]:>12.3f}{op + ' ' + f'{worst[2]:.3f}':>10}{verdict:>12}")
    show(f"\n{met_total} of {len(checks)} thresholds met in every workload. "
         "'worst value' is the value furthest from its limit among the workloads;")
    show("thresholds that compare with the full LLM rewrite are only checked where it was run (--max-rewrite).")

    with open(f"{args.output}.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(f"{args.output}.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) + ["peak_mb_search"])
        writer.writeheader()
        peak = {m["comments"]: m for m in memory}
        for row in rows:
            key = "beam_mb" if row["system"].startswith("beam") else "greedy_mb"
            writer.writerow({**row, "peak_mb_search": None if row["system"].startswith("LLM")
                             else peak[row["comments"]][key]})
    save_plot(rows, args.plot, LLM_MODEL if args.llm == "ollama" else "simulated LLM")
    print(f"\nSaved in {args.output}.txt, {args.output}.csv and {args.plot}")
