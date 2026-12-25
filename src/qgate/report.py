"""Assemble the scorecard: one object per candidate, every cell labelled.

The scorecard is the product. It carries three blocks: ``accuracy`` (per-task baseline,
quant, and delta), ``efficiency`` (throughput, peak VRAM, and dollars per million tokens,
each as baseline / quant / ratio), and ``verdict`` (SHIP, BLOCK, or UNSUPPORTED, plus the
binding constraint). Every numeric cell is a small object with a ``value`` and a ``kind``,
where ``kind`` is one of ``measured``, ``reference``, ``unsupported``, ``policy``, or
``not_measured``. No reader can mistake a published precedent for this run's result,
because the label travels with the number.

This module builds the dict, validates it against ``results/scorecard.schema.json``, and
renders a Markdown table and a self-contained HTML card from the same object.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .gate import GateResult
from .registry import EvalSuite

SCHEMA_VERSION = "1.0"

# Cell kinds.
MEASURED = "measured"
REFERENCE = "reference"
UNSUPPORTED = "unsupported"
POLICY = "policy"
NOT_MEASURED = "not_measured"


def cell(value: float | None, kind: str) -> dict[str, Any]:
    """A single scorecard cell: a value plus the label that says what kind it is."""

    if kind not in (MEASURED, REFERENCE, UNSUPPORTED, POLICY, NOT_MEASURED):
        raise ValueError(f"unknown cell kind {kind!r}")
    # NaN and infinity are not valid JSON and are not measurements.
    if value is not None and not math.isfinite(value):
        return {"value": None, "kind": NOT_MEASURED}
    return {"value": value, "kind": kind}


@dataclass
class CandidateInputs:
    """Everything the reporter needs to build one candidate's scorecard."""

    candidate: str
    model: str
    suite: EvalSuite
    eval_limit: int | None
    gate: GateResult
    # task id -> (baseline_points, quant_points, metric_key)
    accuracy: dict[str, tuple[float, float, str]]
    # efficiency, each None when not measured
    baseline_tok_s: float | None = None
    quant_tok_s: float | None = None
    baseline_vram_gb: float | None = None
    quant_vram_gb: float | None = None
    baseline_cost: float | None = None
    quant_cost: float | None = None
    supported: bool = True
    stack: dict[str, str] | None = None
    host: dict[str, Any] | None = None
    # task id -> paired comparison (see qgate.stats.Paired)
    paired: dict[str, dict[str, Any]] | None = None
    # task id -> documents actually scored
    n_docs: dict[str, int] | None = None
    # task id -> percent of answers the full model changed between two runs of itself
    noise: dict[str, float] | None = None


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    ratio = numerator / denominator
    values = (numerator, denominator, ratio)
    return ratio if all(math.isfinite(v) for v in values) else None


def build_scorecard(inp: CandidateInputs) -> dict[str, Any]:
    """Build the scorecard dict for one candidate."""

    eff_kind = MEASURED if inp.supported else UNSUPPORTED

    tasks_block = []
    for task in inp.suite.tasks:
        if task.id not in inp.accuracy:
            continue
        baseline, quant, metric_key = inp.accuracy[task.id]
        acc_kind = MEASURED if inp.supported else UNSUPPORTED
        entry = {
            "task": task.id,
            "class": task.task_class,
            "metric": metric_key,
            "baseline": cell(baseline, acc_kind),
            "quant": cell(quant, acc_kind),
            "delta": (
                round(baseline - quant, 4)
                if inp.supported and math.isfinite(baseline - quant)
                else None
            ),
        }
        if inp.paired and task.id in inp.paired:
            entry["paired"] = inp.paired[task.id]
        if inp.n_docs and task.id in inp.n_docs:
            entry["n_docs"] = inp.n_docs[task.id]
        if inp.noise and task.id in inp.noise:
            entry["noise_flip_rate"] = inp.noise[task.id]
        tasks_block.append(entry)

    def eff_row(baseline: float | None, quant: float | None, ratio_hi_is_good: bool):
        ratio = _ratio(quant, baseline) if ratio_hi_is_good else _ratio(baseline, quant)
        b_kind = eff_kind if baseline is not None else NOT_MEASURED
        q_kind = eff_kind if quant is not None else NOT_MEASURED
        return {
            "baseline": cell(baseline, b_kind),
            "quant": cell(quant, q_kind),
            "ratio": ratio,
        }

    scorecard = {
        "schema_version": SCHEMA_VERSION,
        "candidate": inp.candidate,
        "model": inp.model,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "stack": inp.stack or {},
        "host": inp.host or {},
        "eval_suite": {"name": inp.suite.name, "limit": inp.eval_limit},
        "accuracy": {
            "tasks": tasks_block,
            "average_drop": (
                round(inp.gate.average_drop, 4) if inp.gate.average_drop is not None else None
            ),
        },
        "efficiency": {
            # throughput: quant / baseline (higher is better)
            "throughput_tok_s": eff_row(inp.baseline_tok_s, inp.quant_tok_s, ratio_hi_is_good=True),
            # peak VRAM: baseline / quant (higher means the quant uses less)
            "peak_vram_gb": eff_row(
                inp.baseline_vram_gb, inp.quant_vram_gb, ratio_hi_is_good=False
            ),
            # cost: baseline / quant (higher means the quant is cheaper)
            "cost_per_1m_tokens_usd": eff_row(
                inp.baseline_cost, inp.quant_cost, ratio_hi_is_good=False
            ),
        },
        "verdict": {
            "decision": inp.gate.verdict,
            "binding_constraint": inp.gate.binding_constraint,
            "accuracy_pass": inp.gate.accuracy_pass,
            "throughput_pass": inp.gate.throughput_pass,
            "vram_pass": inp.gate.vram_pass,
            "failures": list(inp.gate.failures),
        },
        "references": _reference_rows(inp.candidate),
    }
    return scorecard


def _reference_rows(candidate: str) -> list[dict[str, Any]]:
    """Published reference rows relevant to a candidate (FACTS.md section 5).

    These are other people's runs on their hardware, carried with a source. They set
    expectations; they are not this run's results. Every value here is a ``reference``
    cell, and the source string is required.
    """

    if candidate.startswith("fp8"):
        return [
            {
                "label": "Llama-3.1-405B-Instruct-FP8-dynamic OpenLLM avg recovery",
                "value": cell(99.91, REFERENCE),
                "unit": "percent of BF16",
                "source": "huggingface.co/neuralmagic/Meta-Llama-3.1-405B-FP8",
            }
        ]
    if candidate.startswith("int4"):
        return [
            {
                "label": "AWQ/GPTQ max degradation on reasoning-planning (Llama-3)",
                "value": cell(32.39, REFERENCE),
                "unit": "percent accuracy drop",
                "source": "arxiv.org/html/2505.11574v4",
            },
            {
                "label": "3-bit AWQ MATH-500 (from 85.6 to 47.0)",
                "value": cell(47.0, REFERENCE),
                "unit": "percent accuracy",
                "source": "arxiv.org/html/2505.11574v4",
            },
        ]
    if candidate.startswith("nvfp4"):
        return [
            {
                "label": "NVFP4 vs FP8 on DeepSeek-R1-0528 (MMLU-PRO 84 vs 85)",
                "value": cell(84.0, REFERENCE),
                "unit": "percent accuracy (NVFP4)",
                "source": "developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/",
            }
        ]
    return []


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------


def validate_scorecard(scorecard: dict[str, Any], schema_path: str | Path) -> None:
    """Validate a scorecard against the JSON schema. Raises on any violation."""

    import jsonschema

    with Path(schema_path).open("r", encoding="utf-8") as fh:
        schema = json.load(fh)
    jsonschema.validate(instance=scorecard, schema=schema)


# --------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------


def _fmt(value: float | None, digits: int = 2) -> str:
    return "run the harness" if value is None else f"{value:.{digits}f}"


def _fmt_ratio(ratio: float | None) -> str:
    return "run the harness" if ratio is None else f"{ratio:.2f}x"


def to_markdown(scorecard: dict[str, Any]) -> str:
    """Render the scorecard as a Markdown scorecard."""

    lines: list[str] = []
    v = scorecard["verdict"]
    lines.append(f"## Scorecard: {scorecard['candidate']} on {scorecard['model']}")
    lines.append("")
    lines.append(f"**Verdict: {v['decision']}** ({v['binding_constraint']})")
    lines.append("")
    lines.append(
        f"Eval suite: {scorecard['eval_suite']['name']} (limit {scorecard['eval_suite']['limit']})"
    )
    if scorecard.get("host"):
        lines.append(f"Host: {scorecard['host'].get('detected', 'unknown')}")
    lines.append("")

    # Accuracy table.
    lines.append("### Accuracy (percentage points)")
    lines.append("")
    lines.append("| Task | Class | Baseline | Quant | Drop | 95% interval | Answers changed |")
    lines.append("|---|---|---|---|---|---|---|")
    for t in scorecard["accuracy"]["tasks"]:
        drop = "" if t["delta"] is None else f"{t['delta']:.2f}"
        p = t.get("paired")
        interval = f"{p['ci_low']:.2f} to {p['ci_high']:.2f}" if p else ""
        flipped = f"{p['flip_rate']:.1f}% of {p['n']}" if p else ""
        lines.append(
            f"| {t['task']} | {t['class']} | "
            f"{_fmt(t['baseline']['value'])} | {_fmt(t['quant']['value'])} | {drop} | "
            f"{interval} | {flipped} |"
        )
    avg = scorecard["accuracy"]["average_drop"]
    lines.append(f"\nAverage drop: {'' if avg is None else f'{avg:.2f} pt'}")
    lines.append("")

    # Efficiency table.
    eff = scorecard["efficiency"]
    lines.append("### Efficiency")
    lines.append("")
    lines.append("| Metric | Baseline | Quant | Ratio |")
    lines.append("|---|---|---|---|")
    lines.append(
        f"| throughput (tok/s) | {_fmt(eff['throughput_tok_s']['baseline']['value'])} "
        f"| {_fmt(eff['throughput_tok_s']['quant']['value'])} "
        f"| {_fmt_ratio(eff['throughput_tok_s']['ratio'])} |"
    )
    lines.append(
        f"| peak VRAM (GB) | {_fmt(eff['peak_vram_gb']['baseline']['value'])} "
        f"| {_fmt(eff['peak_vram_gb']['quant']['value'])} "
        f"| {_fmt_ratio(eff['peak_vram_gb']['ratio'])} |"
    )
    lines.append(
        f"| cost ($/1M tok) | {_fmt(eff['cost_per_1m_tokens_usd']['baseline']['value'], 4)} "
        f"| {_fmt(eff['cost_per_1m_tokens_usd']['quant']['value'], 4)} "
        f"| {_fmt_ratio(eff['cost_per_1m_tokens_usd']['ratio'])} |"
    )
    lines.append("")

    # References.
    if scorecard.get("references"):
        lines.append("### Published references (not this run)")
        lines.append("")
        for r in scorecard["references"]:
            lines.append(
                f"- {r['label']}: {r['value']['value']} {r['unit']} [reference] ({r['source']})"
            )
        lines.append("")

    return "\n".join(lines)


def to_html_card(scorecard: dict[str, Any]) -> str:
    """Render a self-contained HTML card (inline styles, no external assets)."""

    v = scorecard["verdict"]
    color = {"SHIP": "#0f8f68", "BLOCK": "#c0392b", "UNSUPPORTED": "#8a8a8a"}.get(
        v["decision"], "#333"
    )
    rows = []
    for t in scorecard["accuracy"]["tasks"]:
        drop = "" if t["delta"] is None else f"{t['delta']:.2f}"
        rows.append(
            f"<tr><td>{t['task']}</td><td>{t['class']}</td>"
            f"<td>{_fmt(t['baseline']['value'])}</td>"
            f"<td>{_fmt(t['quant']['value'])}</td><td>{drop}</td></tr>"
        )
    eff = scorecard["efficiency"]

    def eff_tr(name: str, block: dict, digits: int = 2) -> str:
        return (
            f"<tr><td>{name}</td>"
            f"<td>{_fmt(block['baseline']['value'], digits)}</td>"
            f"<td>{_fmt(block['quant']['value'], digits)}</td>"
            f"<td>{_fmt_ratio(block['ratio'])}</td></tr>"
        )

    return f"""<div style="font-family:system-ui,sans-serif;max-width:640px;border:1px solid #ddd;border-radius:12px;padding:20px;">
  <div style="font:600 12px/1 'JetBrains Mono',monospace;letter-spacing:.08em;text-transform:uppercase;color:#888;">Scorecard</div>
  <h2 style="margin:6px 0 2px;">{scorecard["candidate"]} on {scorecard["model"]}</h2>
  <div style="display:inline-block;background:{color};color:#fff;border-radius:999px;padding:3px 12px;font-weight:600;">{v["decision"]}</div>
  <p style="color:#555;">{v["binding_constraint"]}</p>
  <h3 style="margin-bottom:4px;">Accuracy (points)</h3>
  <table style="border-collapse:collapse;width:100%;font-size:14px;">
    <tr style="text-align:left;color:#666;"><th>Task</th><th>Class</th><th>Baseline</th><th>Quant</th><th>Drop</th></tr>
    {"".join(rows)}
  </table>
  <h3 style="margin-bottom:4px;">Efficiency</h3>
  <table style="border-collapse:collapse;width:100%;font-size:14px;">
    <tr style="text-align:left;color:#666;"><th>Metric</th><th>Baseline</th><th>Quant</th><th>Ratio</th></tr>
    {eff_tr("throughput (tok/s)", eff["throughput_tok_s"])}
    {eff_tr("peak VRAM (GB)", eff["peak_vram_gb"])}
    {eff_tr("cost ($/1M tok)", eff["cost_per_1m_tokens_usd"], 4)}
  </table>
  <p style="color:#888;font-size:12px;">Cells marked "run the harness" are not yet measured. Reference numbers are published precedents, not this run.</p>
</div>"""


def write_scorecard(
    scorecard: dict[str, Any],
    out_dir: str | Path,
    stem: str,
) -> dict[str, str]:
    """Write the scorecard as JSON, Markdown, and HTML. Returns the written paths."""

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": out_dir / f"{stem}.json",
        "md": out_dir / f"{stem}.md",
        "html": out_dir / f"{stem}.html",
    }
    paths["json"].write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    paths["md"].write_text(to_markdown(scorecard), encoding="utf-8")
    paths["html"].write_text(to_html_card(scorecard), encoding="utf-8")
    return {k: str(p) for k, p in paths.items()}
