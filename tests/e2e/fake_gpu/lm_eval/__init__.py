"""Fake lm-eval: each checkpoint answers a fixed share of questions correctly."""

__version__ = "0.4.13+fake"


def simple_evaluate(model, tasks, num_fewshot, limit, **kwargs):
    n = min(limit or 100, 100)
    right = round(model.behaviour["accuracy"] * n)
    results, samples, counts = {}, {}, {}
    for task in tasks:
        metric = {"gsm8k": "exact_match", "arc_challenge": "acc_norm", "hellaswag": "acc_norm"}
        name = metric.get(task, "acc")
        wanted = "strict-match" if task == "gsm8k" else "none"
        results[task] = {f"{name},{wanted}": right / n}
        counts[task] = {"original": n, "effective": n}
        samples[task] = [
            {
                "doc_id": i,
                "filter": wanted,
                name: 1.0 if i < right else 0.0,
                "filtered_resps": ["right" if i < right else "wrong"],
            }
            for i in range(n)
        ]
    return {"results": results, "n-samples": counts, "samples": samples, "group_subtasks": {}}
