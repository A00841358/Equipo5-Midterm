"""
thresholds.py
Quality, resource, scalability and consistency thresholds of the final system (M3).

They are fixed BEFORE the final benchmarks (eval_scalability.py and eval_baseline.py) and committed
first, so the git history shows that the thresholds came before the results. The scripts read them
from here and report whether each one was met. Do not change them after seeing the results.

Comparisons are made on the same workload. "baseline" = the same LLM rewriting the whole comment;
"unchanged" = the original comment without any edit.
"""
TAU = 0.5   # a comment counts as not toxic when P(toxic) < TAU
L_MAX = 3   # maximum LLM calls per comment

OURS = ("greedy without LLM", "greedy + LLM", "beam 3 + LLM")
BASELINE = "LLM rewrites everything"

# (id and name, metric, comparison, limit). The limit is a number, "baseline", "unchanged",
# or ("baseline", factor) = factor times the value of the baseline.
THRESHOLDS = [
    # Quality: the comment stops being toxic and stays close to what a person would write
    ("Q1 not toxic after the edits", "not_toxic", ">=", 0.95),
    ("Q2 closer to the human rewrite than the full LLM rewrite", "chrf", ">=", "baseline"),
    ("Q3 closer to the human rewrite than the unchanged comment", "chrf", ">=", "unchanged"),
    ("Q4 few words changed per comment", "words_changed", "<=", 2.0),
    # Resources: the LLM is the expensive part
    ("R1 LLM calls per comment (average)", "llm_calls_per_comment", "<=", 0.5),
    ("R2 LLM calls in any comment", "max_llm_calls", "<=", L_MAX),
    ("R3 tokens at most half of the full LLM rewrite", "tokens_per_comment", "<=", ("baseline", 0.5)),
    ("R4 time per comment below the full LLM rewrite", "ms_per_comment", "<=", "baseline"),
]

# Scalability: as the workload grows, time grows at most linearly and quality stays stable
MAX_TIME_SLOPE = 1.2      # log-log slope of total time vs. number of comments (1 = linear)
MAX_CHRF_RANGE = 0.05     # largest minus smallest chrF among the workloads

# Consistency: share of comments with the same output in every repeated run (eval_baseline.py)
MIN_IDENTICAL_WITHOUT_LLM = 1.00   # the algorithm alone must be fully deterministic
MIN_IDENTICAL_WITH_LLM = 0.95      # systems that call the LLM (temperature 0, fixed seed)

# Classifier (set in the Midterm 1 report, M3)
MIN_CLASSIFIER_F1 = 0.75
