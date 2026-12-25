"""Fake lm-eval: each checkpoint answers a fixed share of questions correctly.

It returns the record shapes the real harness returns: a task group with subtasks, a
generation task with two answer filters, multiple-choice log-probabilities with their
arguments, and TruthfulQA's fractional per-question score.
"""

__version__ = "0.4.13+fake"

GROUPS = {"mmlu": ["mmlu_a", "mmlu_b"]}
DOCS = 100


def _leaves(task):
    return GROUPS.get(task, [task])


def _record(task, i, correct):
    if task == "gsm8k":
        answer = "1,000" if correct else "7"
        return [
            {"filter": "strict-match", "exact_match": float(correct), "filtered_resps": [answer]},
            {"filter": "flexible-extract", "exact_match": 0.0, "filtered_resps": ["0"]},
        ]
    metric = "acc_norm" if task in ("arc_challenge", "hellaswag") else "acc"
    score = float(correct)
    if task == "truthfulqa_mc2":
        score = 0.9 if correct else 0.1
    likelihoods = [(-1.0, False), (-9.0, False)] if correct else [(-9.0, False), (-1.0, False)]
    return [
        {
            "filter": "none",
            metric: score,
            "arguments": [("question", " yes"), ("question", " no!")],
            "filtered_resps": likelihoods,
        }
    ]


def simple_evaluate(model, tasks, num_fewshot, samples, **kwargs):
    results, logged, counts, group_map = {}, {}, {}, {}
    for task in tasks:
        if task in GROUPS:
            group_map[task] = GROUPS[task]
        total, scored = 0.0, 0
        for leaf in _leaves(task):
            n = len(samples[leaf])
            right = round(model.behaviour["accuracy"] * n)
            records = []
            for doc_id in range(n):
                for record in _record(task, doc_id, doc_id < right):
                    records.append({"doc_id": doc_id, **record})
            logged[leaf] = records
            counts[leaf] = {"original": DOCS, "effective": n}
            primary = records[:: len(records) // n]
            metric = next(k for k in primary[0] if k in ("acc", "acc_norm", "exact_match"))
            total += sum(r[metric] for r in primary)
            scored += n
        wanted = "strict-match" if task == "gsm8k" else "none"
        results[task] = {f"{metric},{wanted}": total / scored}
    return {
        "results": results,
        "n-samples": counts,
        "samples": logged,
        "group_subtasks": group_map,
    }
