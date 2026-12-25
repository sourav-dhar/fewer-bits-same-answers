"""Run the evaluation suite on a checkpoint with lm-evaluation-harness.

The accuracy side of the gate. We instantiate one vLLM-backed model in lm-eval and run
each task with its own few-shot count and sample limit, then read the metric named for
that task in ``configs/eval_suite.yaml``. Tasks that share a few-shot count and limit are
run in one call so the model is not reloaded between them.

Scores are returned in percentage points (0 to 100), which is what the gate compares
against its point-based thresholds.

lm_eval and vLLM are imported inside the function; the config layer imports this module
without them.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field

from .registry import EvalSuite, EvalTask


@dataclass
class EvalScores:
    """Per-task scores from one evaluation run."""

    # task id -> score in percentage points (0..100)
    scores: dict[str, float] = field(default_factory=dict)
    # task id -> the metric key that produced the score
    metrics: dict[str, str] = field(default_factory=dict)
    # task id -> number of documents evaluated
    n_docs: dict[str, int] = field(default_factory=dict)
    harness_version: str = ""
    # task id -> per-question outcomes, for the paired comparison
    outcomes: dict[str, dict[str, tuple[float, str]]] = field(default_factory=dict)


def _pick_metric(task_result: dict, metric_spec: str) -> tuple[str, float]:
    """Return (metric_key, value) for a task, given the metric spec from the suite.

    lm-eval keys look like ``acc,none`` or ``exact_match,strict-match``. The suite may
    name either the bare metric (``acc``) or the full key (``exact_match,strict-match``).
    We try the full spec first, then the bare metric with any filter.
    """

    if metric_spec in task_result:
        return metric_spec, float(task_result[metric_spec])

    bare = metric_spec.split(",")[0]
    # Prefer an exact "<bare>,none", then any key starting with the bare metric.
    if f"{bare},none" in task_result:
        return f"{bare},none", float(task_result[f"{bare},none"])
    for key, value in task_result.items():
        if key.startswith(f"{bare},") and not key.startswith(f"{bare}_stderr"):
            return key, float(value)
    raise KeyError(f"metric {metric_spec!r} not found; available: {sorted(task_result)}")


def per_subtask_limit(limit: int | None, subtasks: int) -> int | None:
    """Turn a whole-task document limit into the per-subtask limit lm-eval applies.

    lm-eval applies ``limit`` to each subtask of a group, so MMLU's 57 subjects with a
    limit of 1000 would score up to 57,000 documents.
    """

    if limit is None:
        return None
    return max(1, -(-limit // max(1, subtasks)))


def sample_indices(task: str, size: int, limit: int | None, seed: int) -> list[int]:
    """Choose which documents of a task to score.

    A seeded random sample, not the first ``limit`` rows: MMLU-Pro is ordered by subject
    and HellaSwag by source, so the first rows cover only a few of each. The choice
    depends on the seed and the task name, so baseline and candidate get the same rows.
    """

    if limit is None or limit >= size:
        return list(range(size))
    return sorted(random.Random(f"{seed}:{task}").sample(range(size), limit))


def normalise_answer(text: str) -> str:
    """Treat ``1,000``, ``$1000`` and ``1000.`` as the same generated answer."""

    return text.strip().replace(",", "").replace("$", "").rstrip(".").strip()


def leaf_tasks(result: dict, task_id: str) -> list[str]:
    """The tasks that actually hold documents: the task itself, or a group's members."""

    members = result.get("group_subtasks", {}).get(task_id)
    if not members:
        return [task_id]
    return [leaf for member in members for leaf in leaf_tasks(result, member)]


def _doc_count(result: dict, task_id: str) -> int:
    """Documents actually scored for a task, summing subtasks for a group."""

    counts = result.get("n-samples", {})
    return sum(int(counts.get(n, {}).get("effective", 0)) for n in leaf_tasks(result, task_id))


def _answer(sample: dict, metric: str) -> str:
    """The answer a model gave: the generated text, or the index of the chosen option."""

    responses = sample["filtered_resps"]
    if not isinstance(responses[0], (tuple, list)):
        return normalise_answer(str(responses[0]))
    scores = [float(r[0]) for r in responses]
    if metric.startswith("acc_norm"):
        lengths = [max(1, len(args[1].strip())) for args in sample["arguments"]]
        scores = [s / n for s, n in zip(scores, lengths, strict=True)]
    return str(max(range(len(scores)), key=scores.__getitem__))


def outcomes_from_result(result: dict, task_id: str, metric: str) -> dict[str, tuple[float, str]]:
    """Per-question ``(score, answer)`` for one task, keyed by ``leaf/doc_id``."""

    bare, _, wanted = metric.partition(",")
    out: dict[str, tuple[float, str]] = {}
    for leaf in leaf_tasks(result, task_id):
        for sample in result.get("samples", {}).get(leaf, []):
            # Tasks with several answer filters log one record per filter.
            if wanted and wanted != "none" and sample.get("filter") != wanted:
                continue
            if bare in sample:
                out[f"{leaf}/{sample['doc_id']}"] = (float(sample[bare]), _answer(sample, bare))
    return out


def evaluate_checkpoint(
    checkpoint: str,
    suite: EvalSuite,
    tasks: list[EvalTask] | None = None,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.9,
    max_model_len: int = 4096,
    limit_override: int | None = None,
    batch_size: str | int = "auto",
) -> EvalScores:
    """Evaluate ``checkpoint`` on the suite and return per-task scores.

    Parameters
    ----------
    checkpoint:
        Hugging Face id or local path to the checkpoint to score.
    suite:
        The full suite, for defaults and metric lookup.
    tasks:
        Subset of tasks to run. Defaults to every task in the suite.
    limit_override:
        If set, samples this many documents per task, overriding per-task limits. Used
        by the smoke path to run a 50-sample gate. The scorecard records the limit used.
    """

    import lm_eval
    from lm_eval.models.vllm_causallms import VLLM
    from lm_eval.tasks import TaskManager

    tasks = list(tasks if tasks is not None else suite.tasks)

    lm = VLLM(
        pretrained=checkpoint,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        dtype="auto",
        batch_size=batch_size,
    )

    out = EvalScores(harness_version=getattr(lm_eval, "__version__", "unknown"))

    # Group tasks that share (num_fewshot, limit) so the harness runs them together.
    groups: dict[tuple[int, int | None], list[EvalTask]] = defaultdict(list)
    for t in tasks:
        limit = limit_override if limit_override is not None else t.limit
        groups[(t.num_fewshot, per_subtask_limit(limit, t.subtasks))].append(t)

    task_manager = TaskManager()
    for (num_fewshot, limit), group in groups.items():
        names = [t.id for t in group]
        loaded = task_manager.load(names)
        leaves = [
            leaf
            for name in names
            for leaf in leaf_tasks({"group_subtasks": loaded["group_map"]}, name)
        ]
        samples = {
            leaf: sample_indices(
                leaf, len(loaded["tasks"][leaf].eval_docs), limit, suite.sample_seed
            )
            for leaf in leaves
        }
        result = lm_eval.simple_evaluate(
            model=lm,
            tasks=names,
            num_fewshot=num_fewshot,
            samples=samples,
            batch_size=batch_size,
            bootstrap_iters=0,
            log_samples=True,
            task_manager=task_manager,
        )
        results = result.get("results", {})
        for t in group:
            if t.id not in results:
                raise KeyError(f"task {t.id!r} missing from lm-eval results")
            metric_key, value = _pick_metric(results[t.id], t.metric)
            # lm-eval reports accuracy in 0..1; the gate works in points.
            out.scores[t.id] = value * 100.0
            out.metrics[t.id] = metric_key
            out.n_docs[t.id] = _doc_count(result, t.id)
            out.outcomes[t.id] = outcomes_from_result(result, t.id, metric_key)

    return out
