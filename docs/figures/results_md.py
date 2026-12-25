"""Write the result tables from ``results/measured`` into the README and docs/RESULTS.md.

    python docs/figures/results_md.py          # rewrite
    python docs/figures/results_md.py --check  # fail if the pages are out of date

No result in either page is typed by hand, and a test runs ``--check``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MEASURED = ROOT / "results" / "measured"
REHEARSAL = ROOT / "results" / "rehearsal"

ORDER = ["fp8_w8a8", "int4_awq_w4a16", "int4_gptq_w4a16", "nvfp4"]
LABELS = {
    "fp8_w8a8": "FP8",
    "int4_awq_w4a16": "INT4 AWQ",
    "int4_gptq_w4a16": "INT4 GPTQ",
    "nvfp4": "NVFP4",
}
MARK = {"SHIP": "🟢 **SHIP**", "BLOCK": "🔴 **BLOCK**", "UNSUPPORTED": "⚪ UNSUPPORTED"}


def load_cards(folder: Path = MEASURED) -> list[dict]:
    cards = {}
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text())
        if "verdict" in data:
            cards[data["candidate"]] = data
    return [cards[name] for name in ORDER if name in cards]


def _num(value: float | None, spec: str, suffix: str = "") -> str:
    return "not measured" if value is None else format(value, spec) + suffix


def _change(drop: float | None) -> str:
    return "not measured" if drop is None else f"{-drop + 0.0:+.2f} pt"


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summary_table(cards: list[dict]) -> str:
    lines = [
        "| Recipe | Verdict | Accuracy change | Answers changed | Speed | Memory saved | Deciding constraint |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for card in cards:
        tasks = card["accuracy"]["tasks"]
        flips = _mean([t["paired"]["flip_rate"] for t in tasks if "paired" in t])
        eff = card["efficiency"]
        lines.append(
            f"| {LABELS[card['candidate']]} "
            f"| {MARK[card['verdict']['decision']]} "
            f"| {_change(card['accuracy']['average_drop'])} "
            f"| {_num(flips, '.1f', '%')} "
            f"| {_num(eff['throughput_tok_s']['ratio'], '.2f', 'x')} "
            f"| {_num(eff['peak_vram_gb']['ratio'], '.2f', 'x')} "
            f"| {card['verdict']['binding_constraint']} |"
        )
    return "\n".join(lines)


def provenance(cards: list[dict]) -> str:
    card = cards[0]
    stack, run = card["stack"], card["run"]
    sha = run["git_sha"]
    return (
        f"Model `{run['hf_id']}` on {card['host']['detected']}. "
        f"vllm {stack['vllm']}, llmcompressor {stack['llmcompressor']}, "
        f"lm-eval {stack['lm_eval']}, torch {stack['torch']}. "
        f"Commit [`{sha[:7]}`](https://github.com/sourav-dhar/fewer-bits-same-answers/commit/{sha}), "
        f"run on {card['generated_at'][:10]}."
    )


def detail(cards: list[dict]) -> str:
    out = []
    for card in cards:
        verdict = card["verdict"]
        out.append(f"## {LABELS[card['candidate']]}: {MARK[verdict['decision']]}\n")
        out.append(
            "| Task | Class | Full model | Quantized | Drop (pt) | 95% interval | "
            "Answers changed | Full vs itself | Right→wrong | Wrong→right | Questions |"
        )
        out.append("|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|")
        for t in card["accuracy"]["tasks"]:
            p = t.get("paired", {})
            interval = f"{p['ci_low']:.2f} to {p['ci_high']:.2f}" if p else ""
            out.append(
                f"| {t['task']} | {t['class']} "
                f"| {_num(t['baseline']['value'], '.2f')} | {_num(t['quant']['value'], '.2f')} "
                f"| {_num(t['delta'], '.2f')} | {interval} "
                f"| {_num(p.get('flip_rate'), '.1f', '%')} "
                f"| {_num(t.get('noise_flip_rate'), '.1f', '%')} "
                f"| {p.get('worse', '')} | {p.get('better', '')} | {t.get('n_docs', '')} |"
            )
        eff = card["efficiency"]
        out.append("\n| Efficiency | Full model | Quantized | Ratio |")
        out.append("|---|---:|---:|---:|")
        for name, key, spec in [
            ("Output tokens per second", "throughput_tok_s", ",.0f"),
            ("Peak device memory (GB)", "peak_vram_gb", ".2f"),
            ("Dollars per million output tokens", "cost_per_1m_tokens_usd", ".4f"),
        ]:
            row = eff[key]
            out.append(
                f"| {name} | {_num(row['baseline']['value'], spec)} "
                f"| {_num(row['quant']['value'], spec)} | {_num(row['ratio'], '.2f', 'x')} |"
            )
        if verdict["failures"]:
            out.append("\nWhy it was blocked:\n")
            out += [f"- {failure}" for failure in verdict["failures"]]
        if card.get("warnings"):
            out.append("\n**Consistency warnings:**\n")
            out += [f"- {warning}" for warning in card["warnings"]]
        out.append("")
    return "\n".join(out)


def _between(text: str, name: str, body: str) -> str:
    """Replace whatever sits between the ``name`` markers, which may be nothing."""

    pattern = re.compile(rf"(<!-- {name}:start -->\n)(?:.*?\n)??(<!-- {name}:end -->)", re.S)
    if not pattern.search(text):
        raise SystemExit(f"README.md is missing the {name} markers")
    return pattern.sub(lambda m: m.group(1) + (body + "\n" if body else "") + m.group(2), text)


def charts(cards: list[dict]) -> str:
    """The result figures, shown only once there are results to show."""

    return (
        '<p align="center"><img src="docs/assets/verdicts.svg" alt="Verdict for each recipe" width="100%"></p>\n'
        '<p align="center"><img src="docs/assets/answers.svg" alt="Share of answers changed, by task and recipe" width="100%"></p>\n'
        '<p align="center"><img src="docs/assets/efficiency.svg" alt="Peak memory and throughput by recipe" width="100%"></p>\n\n'
        "Task by task, with intervals and the noise floor: **[docs/RESULTS.md](docs/RESULTS.md)**."
    )


def pending(cards: list[dict]) -> str:
    """What the README says while there is no measured run: only the rehearsal's memory."""

    lines = [
        "> [!IMPORTANT]",
        "> **No accuracy result exists yet, so none is shown.** The full run was cancelled when",
        "> the Hugging Face account ran out of job credit. The command that produces the results",
        "> is in [docs/REPRODUCE.md](docs/REPRODUCE.md), tracked in [#20](https://github.com/sourav-dhar/fewer-bits-same-answers/issues/20).",
        "",
        "A rehearsal on the same Blackwell GPU did run all four recipes end to end. With 8",
        "questions per task (57 for MMLU) its accuracy means nothing, but its peak-memory readings are real",
        "([cards and caveats](results/rehearsal)):",
        "",
        "| Recipe | Peak memory, full model | Peak memory, quantized | Saved | Gate asks for |",
        "|---|---:|---:|---:|---:|",
    ]
    for card in cards:
        row = card["efficiency"]["peak_vram_gb"]
        lines.append(
            f"| {LABELS[card['candidate']]} | {_num(row['baseline']['value'], '.1f', ' GB')} "
            f"| {_num(row['quant']['value'], '.1f', ' GB')} "
            f"| {_num(row['ratio'], '.2f', 'x')} | 1.30x |"
        )
    return "\n".join(lines)


def render() -> dict[Path, str]:
    cards = load_cards()
    readme = ROOT / "README.md"
    if not cards:
        text = _between(readme.read_text(), "status", pending(load_cards(REHEARSAL)))
        return {readme: text}
    text = _between(readme.read_text(), "status", "")
    text = _between(text, "results", summary_table(cards))
    text = _between(text, "provenance", provenance(cards))
    text = _between(text, "charts", charts(cards))
    results = (
        "# Measured results\n\n"
        "<!-- Generated by docs/figures/results_md.py. Do not edit by hand. -->\n\n"
        f"{provenance(cards)}\n\n{summary_table(cards)}\n\n{detail(cards)}"
        "\nRaw scorecards and per-question outcomes are in "
        "[`results/measured`](../results/measured).\n"
    )
    return {readme: text, ROOT / "docs" / "RESULTS.md": results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    pages = render()
    if args.check:
        stale = [p.name for p, t in pages.items() if not p.exists() or p.read_text() != t]
        if stale:
            print("out of date: " + ", ".join(stale))
        return 1 if stale else 0
    for path, text in pages.items():
        path.write_text(text)
        print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
