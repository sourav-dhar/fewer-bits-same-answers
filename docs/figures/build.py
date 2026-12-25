"""Build every figure in ``docs/assets``.

    python docs/figures/build.py

Result figures are drawn only from the scorecards in ``results/measured``. If there are
none, they are not drawn: there is no placeholder data.
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

from type import Typesetter

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "docs" / "assets"
MEASURED = ROOT / "results" / "measured"
ICON_DIR = Path(__file__).parent / ".icons"

PAPER, CARD, INK, INK2, SOFT, RULE = (
    "#FAF9EC",
    "#FFFFFF",
    "#14140F",
    "#45443B",
    "#66655A",
    "#E2DFC9",
)
BLUE, ORANGE, GREEN, PURPLE, RED = "#1F4FA3", "#C2571A", "#0F8F68", "#8E3FC4", "#B3261E"
GREY = "#8C8B7E"

# Fixed order: a recipe keeps its colour in every figure.
RECIPES = [
    ("fp8_w8a8", "FP8", BLUE),
    ("int4_awq_w4a16", "INT4 AWQ", ORANGE),
    ("int4_gptq_w4a16", "INT4 GPTQ", GREEN),
    ("nvfp4", "NVFP4", PURPLE),
]

TASK_LABELS = {
    "gsm8k": "GSM8K",
    "leaderboard_mmlu_pro": "MMLU-Pro",
    "mmlu": "MMLU",
    "arc_challenge": "ARC",
    "winogrande": "Winogrande",
    "hellaswag": "HellaSwag",
    "truthfulqa_mc2": "TruthfulQA",
    "gpqa_main_zeroshot": "GPQA",
}


def document(t: Typesetter, width: int, height: int, title: str, body: str, style: str = "") -> str:
    motion = "@media (prefers-reduced-motion: reduce){*{animation:none!important}}"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{title}">'
        f"<title>{title}</title><style>{style}{motion}</style><defs>{t.defs()}</defs>"
        f'<rect width="{width}" height="{height}" fill="{PAPER}"/>{body}</svg>\n'
    )


def kicker(t: Typesetter, x: float, y: float, text: str, fill: str = PURPLE, **kw) -> str:
    return t.text(x, y, text.upper(), "mono-bold", 13, fill, tracking=2.2, **kw)


def rule(x1: float, y1: float, x2: float, y2: float, colour: str = INK, w: float = 1) -> str:
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{colour}" stroke-width="{w}"/>'


# --------------------------------------------------------------------------------------


def masthead() -> str:
    t = Typesetter()
    w, h = 1280, 540
    parts = [f'<rect width="{w}" height="10" fill="{BLUE}"/>']
    parts.append(kicker(t, 56, 56, "The Quantization Review"))
    parts.append(
        t.text(w - 56, 56, "ISSUE 01  ·  PROOF BEFORE RELEASE", "mono", 13, SOFT, "end", 1.6)
    )
    parts.append(rule(56, 74, w - 56, 74, INK, 2))
    parts.append(rule(56, 79, w - 56, 79, INK, 0.75))
    parts.append(f'<g class="rise a">{t.text(50, 215, "Fewer bits,", "display", 132)}</g>')
    parts.append(
        f'<g class="rise b">{t.text(50, 345, "same answers?", "display-italic", 132, PURPLE)}</g>'
    )
    deck = [
        "A release gate for quantized language models. It ships a smaller",
        "model only when a real run shows that the answers held and the",
        "memory and speed gains were worth it.",
    ]
    for i, line in enumerate(deck):
        parts.append(t.text(56, 410 + 30 * i, line, "body", 20, INK2))

    # Right column: one weight, at three precisions.
    x0 = 840
    parts.append(rule(x0 - 32, 110, x0 - 32, h - 40, RULE))
    for row, (label, bits, colour) in enumerate(
        [("FP16", 16, GREY), ("FP8", 8, BLUE), ("INT4 / NVFP4", 4, PURPLE)]
    ):
        y = 140 + row * 115
        parts.append(kicker(t, x0, y, label, colour))
        parts.append(t.text(w - 56, y, f"{bits} bits", "head-italic", 22, INK2, "end"))
        for i in range(16):
            on = i < bits
            parts.append(
                f'<rect class="bit" style="animation-delay:{0.9 + row * 0.35 + i * 0.035:.2f}s" '
                f'x="{x0 + i * 24}" y="{y + 18}" width="20" height="46" rx="3" '
                f'fill="{colour if on else "none"}" stroke="{colour if on else RULE}" '
                f'stroke-width="1.5"/>'
            )
    parts.append(
        t.text(x0, 490, "Each step halves the memory per weight.", "head-italic", 19, SOFT)
    )
    parts.append(rule(56, h - 28, w - 56, h - 28, INK, 0.75))
    style = (
        ".rise{animation:rise .9s cubic-bezier(.2,.7,.2,1) both}.b{animation-delay:.25s}"
        "@keyframes rise{from{opacity:0;transform:translateY(22px)}to{opacity:1;transform:none}}"
        ".bit{animation:pop .4s ease-out both}@keyframes pop{from{opacity:0}to{opacity:1}}"
    )
    return document(
        t, w, h, "Fewer bits, same answers? A quantization release gate", "".join(parts), style
    )


def pipeline() -> str:
    t = Typesetter()
    w, h = 1280, 420
    parts = [
        kicker(t, 48, 48, "The method"),
        t.text(48, 92, "One sequence, no shortcuts", "head", 34),
    ]
    stages = [
        ("01", "Baseline", "Score and time", "the full model", INK),
        ("02", "Quantize", "llm-compressor", "writes a smaller one", BLUE),
        ("03", "Evaluate", "lm-eval asks both", "the same questions", GREEN),
        ("04", "Benchmark", "vLLM: tokens/s", "and peak memory", ORANGE),
        ("05", "Gate", "Pure function of", "the evidence", PURPLE),
        ("06", "Scorecard", "SHIP or BLOCK,", "every cell labelled", RED),
    ]
    bw, gap, y = 180, 21, 150
    parts.append(f'<line class="flow" x1="48" y1="{y + 75}" x2="{w - 48}" y2="{y + 75}"/>')
    for i, (num, name, a, b, colour) in enumerate(stages):
        x = 48 + i * (bw + gap)
        parts.append(
            f'<g class="card" style="animation-delay:{i * 0.18:.2f}s">'
            f'<rect x="{x}" y="{y}" width="{bw}" height="150" fill="{CARD}" stroke="{INK}"/>'
            f'<rect x="{x}" y="{y}" width="{bw}" height="6" fill="{colour}"/>'
            f"{t.text(x + 14, y + 42, num, 'mono-bold', 14, colour)}"
            f"{t.text(x + 14, y + 80, name, 'head', 25)}"
            f"{t.text(x + 14, y + 110, a, 'body', 14, INK2)}"
            f"{t.text(x + 14, y + 130, b, 'body', 14, INK2)}</g>"
        )
    notes = [
        "Each stage runs in its own process, so none measures another's leftovers.",
        "The KV cache is pinned to one size for both models, so weights explain the memory gap.",
        "A missing or non-finite number is a BLOCK. The gate never ships what it did not measure.",
    ]
    for i, note in enumerate(notes):
        yy = 340 + i * 26
        parts.append(f'<rect x="48" y="{yy - 9}" width="9" height="9" fill="{PURPLE}"/>')
        parts.append(t.text(70, yy, note, "body", 16, INK2))
    style = (
        f".flow{{stroke:{INK};stroke-width:2;stroke-dasharray:7 9;animation:run 1.1s linear infinite}}"
        "@keyframes run{to{stroke-dashoffset:-32}}"
        ".card{animation:in .6s ease-out both}"
        "@keyframes in{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}"
    )
    return document(
        t,
        w,
        h,
        "The pipeline: baseline, quantize, evaluate, benchmark, gate, scorecard",
        "".join(parts),
        style,
    )


def formats() -> str:
    t = Typesetter()
    w, h = 1280, 560
    parts = [
        kicker(t, 48, 48, "Field guide"),
        t.text(48, 92, "Where the bits go", "head", 34),
    ]
    rows = [
        (
            "BF16",
            "The baseline",
            [(1, "sign", INK), (8, "exponent", GREY), (7, "mantissa", SOFT)],
            "16 bits for every weight and activation.",
        ),
        (
            "FP8 E4M3",
            "Weights and activations",
            [(1, "s", INK), (4, "exponent", BLUE), (3, "mantissa", "#5B7FC0")],
            "A float with its own exponent, so it keeps range as well as detail.",
        ),
        (
            "INT4",
            "AWQ and GPTQ, weights only",
            [(4, "integer 0-15", ORANGE)],
            "16 levels; one scale per 128 weights. Activations stay at 16 bits.",
        ),
        (
            "NVFP4",
            "Blackwell only",
            [(1, "s", INK), (2, "exp", PURPLE), (1, "m", "#B07BD8")],
            "An E2M1 float; one FP8 scale per 16 values, about 4.5 bits each.",
        ),
    ]
    cell = 34
    for r, (name, sub, fields, note) in enumerate(rows):
        y = 130 + r * 102
        parts.append(rule(48, y - 6, w - 48, y - 6, RULE))
        parts.append(t.text(48, y + 34, name, "head", 26))
        parts.append(t.text(48, y + 58, sub, "body", 13, SOFT))
        x, index = 270, 0
        for bits, label, colour in fields:
            for _ in range(bits):
                parts.append(
                    f'<rect class="b" style="animation-delay:{r * 0.25 + index * 0.05:.2f}s" '
                    f'x="{x}" y="{y + 10}" width="{cell - 4}" height="40" rx="3" fill="{colour}"/>'
                )
                x, index = x + cell, index + 1
            start = x - bits * cell
            parts.append(
                t.text(start + (bits * cell - 4) / 2, y + 70, label, "mono", 11, INK2, "middle")
            )
        parts.append(
            t.text(
                850 if name == "BF16" else 620,
                y + 36,
                note if name != "BF16" else "16 bits each.",
                "body",
                15,
                INK2,
            )
        )
    style = ".b{animation:pop .35s ease-out both}@keyframes pop{from{opacity:0;transform:translateY(-8px)}to{opacity:1;transform:none}}"
    return document(t, w, h, "Bit layouts of BF16, FP8, INT4 and NVFP4", "".join(parts), style)


def lifecycle() -> str:
    t = Typesetter()
    w, h = 1280, 430
    parts = [
        kicker(t, 48, 48, "How this repository is built"),
        t.text(48, 92, "The path of a change", "head", 34),
    ]
    steps = [
        ("Issue", "the fault, reproduced", PURPLE),
        ("Branch", "one concern", INK),
        ("Failing test", "red first", RED),
        ("Fix", "until green", GREEN),
        ("Pull request", "what and why", BLUE),
        ("CI + review", "six checks, AI review", ORANGE),
        ("Merge", "history kept", INK),
    ]
    r, gap, y = 62, 176, 230
    parts.append(f'<path class="flow" d="M110 {y} H{110 + gap * 6}" fill="none"/>')
    parts.append(
        f'<path class="flow back" d="M{110 + gap * 6} {y + r} C {110 + gap * 6} {y + 170}, 110 {y + 170}, 110 {y + r}" fill="none"/>'
    )
    for i, (name, sub, colour) in enumerate(steps):
        x = 110 + i * gap
        parts.append(
            f'<circle cx="{x}" cy="{y}" r="{r}" fill="{CARD}" stroke="{colour}" stroke-width="2.5"/>'
        )
        parts.append(
            f'<circle class="ring" style="animation-delay:{i * 0.6:.1f}s" cx="{x}" cy="{y}" r="{r + 7}" fill="none" stroke="{colour}" stroke-width="2"/>'
        )
        parts.append(t.text(x, y - 2, str(i + 1), "display-italic", 34, colour, "middle"))
        parts.append(t.text(x, y + 28, name, "bold", 13, INK, "middle"))
        parts.append(t.text(x, y - r - 18, sub, "body", 13, SOFT, "middle"))
    parts.append(
        t.text(
            w / 2,
            y + 160,
            "review findings and new measurements open the next issue",
            "head-italic",
            17,
            INK2,
            "middle",
        )
    )
    style = (
        f".flow{{stroke:{INK};stroke-width:1.6;stroke-dasharray:6 8;animation:run 1.2s linear infinite}}"
        "@keyframes run{to{stroke-dashoffset:-28}}"
        ".ring{opacity:0;animation:pulse 4.2s ease-in-out infinite}"
        "@keyframes pulse{0%,100%{opacity:0}6%,14%{opacity:.9}22%{opacity:0}}"
    )
    return document(
        t,
        w,
        h,
        "Lifecycle: issue, branch, failing test, fix, pull request, CI and review, merge",
        "".join(parts),
        style,
    )


def gate() -> str:
    """The decision as four questions; any "no" leaves by the bottom."""

    t = Typesetter()
    w, h = 1280, 430
    parts = [
        kicker(t, 48, 48, "The rule"),
        t.text(48, 92, "Four questions before a release", "head", 34),
    ]
    questions = [
        (["Can this GPU", "run the format?"], "UNSUPPORTED", GREY),
        (["Every task scored,", "every number finite?"], "BLOCK", RED),
        (["Average drop ≤ 1 pt,", "reasoning ≤ 1, general ≤ 2?"], "BLOCK", RED),
        (["Speed ≥ 1.3x and", "memory saved ≥ 1.3x?"], "BLOCK", RED),
    ]
    bw, step, y = 228, 272, 140
    parts.append(f'<line class="flow" x1="48" y1="{y + 52}" x2="1130" y2="{y + 52}"/>')
    for i, (lines, verdict, tone) in enumerate(questions):
        x = 48 + i * step
        cx = x + bw / 2
        parts.append(
            f'<rect x="{x}" y="{y}" width="{bw}" height="104" fill="{CARD}" stroke="{INK}"/>'
        )
        parts.append(t.text(cx, y + 30, str(i + 1), "display-italic", 26, PURPLE, "middle"))
        for j, line in enumerate(lines):
            parts.append(t.text(cx, y + 62 + j * 22, line, "bold", 15, INK, "middle"))
        if i < 3:
            parts.append(t.text(x + bw + 22, y + 42, "yes", "mono", 12, GREEN, "middle"))
        parts.append(rule(cx, y + 104, cx, y + 190, tone, 2))
        parts.append(t.text(cx + 10, y + 152, "no", "mono", 12, tone))
        parts.append(
            f'<rect x="{cx - 82}" y="{y + 190}" width="164" height="44" rx="6" fill="{tone}"/>'
        )
        parts.append(t.text(cx, y + 218, verdict, "mono-bold", 17, CARD, "middle", 1.5))
    parts.append(f'<circle cx="1180" cy="{y + 52}" r="52" fill="{GREEN}"/>')
    parts.append(t.text(1180, y + 60, "SHIP", "mono-bold", 22, CARD, "middle", 2))
    parts.append(
        t.text(
            48,
            h - 24,
            "The thresholds are policy, set in configs/gate.yaml.",
            "head-italic",
            16,
            SOFT,
        )
    )
    style = (
        f".flow{{stroke:{INK};stroke-width:2;stroke-dasharray:7 9;animation:run 1.1s linear infinite}}"
        "@keyframes run{to{stroke-dashoffset:-32}}"
    )
    title = "Gate: GPU support, complete evidence, accuracy, then speed and memory"
    return document(t, w, h, title, "".join(parts), style)


def _icon(name: str) -> str:
    """The path of a Simple Icons logo (CC0), cached locally."""

    ICON_DIR.mkdir(exist_ok=True)
    path = ICON_DIR / f"{name}.svg"
    if not path.exists():
        url = f"https://cdn.jsdelivr.net/npm/simple-icons@13/icons/{name}.svg"
        urllib.request.urlretrieve(url, path)
    return re.search(r'<path d="([^"]+)"', path.read_text()).group(1)


def stack() -> str:
    t = Typesetter()
    w, h = 1280, 400
    parts = [kicker(t, 48, 48, "Colophon"), t.text(48, 92, "Set in these tools", "head", 34)]
    tools = [
        ("python", "Python 3.10+", "the package", "#3776AB"),
        ("pytorch", "PyTorch 2.14", "tensors", "#EE4C2C"),
        ("huggingface", "Hugging Face", "models and GPU jobs", "#B8860B"),
        ("nvidia", "NVIDIA Blackwell", "RTX PRO 6000", "#5A8F00"),
        (None, "vLLM 0.36", "serving and timing", PURPLE),
        (None, "llm-compressor", "quantization", BLUE),
        (None, "lm-eval 0.4.13", "accuracy", GREEN),
        ("pytest", "pytest", "four test layers", "#0A9EDC"),
        ("ruff", "Ruff", "lint and format", "#6340AC"),
        ("githubactions", "GitHub Actions", "CI and Pages", "#2088FF"),
        ("docker", "Docker", "container image", "#2496ED"),
        ("json", "JSON Schema", "scorecard contract", INK),
    ]
    for i, (icon, name, role, colour) in enumerate(tools):
        col, row = i % 4, i // 4
        x, y = 48 + col * 300, 128 + row * 86
        parts.append(rule(x, y, x + 280, y, INK, 0.75))
        if icon:
            parts.append(
                f'<path transform="translate({x} {y + 20}) scale(1.5)" fill="{colour}" d="{_icon(icon)}"/>'
            )
        else:
            parts.append(
                f'<rect x="{x}" y="{y + 20}" width="36" height="36" rx="7" fill="{colour}"/>'
            )
            initials = {"vLLM 0.36": "vL", "llm-compressor": "lc", "lm-eval 0.4.13": "ev"}[name]
            parts.append(t.text(x + 18, y + 44, initials, "mono-bold", 15, CARD, "middle"))
        parts.append(t.text(x + 54, y + 37, name, "head", 20))
        parts.append(t.text(x + 54, y + 58, role, "body", 13, SOFT))
    return document(t, w, h, "Technology stack", "".join(parts))


# --------------------------------------------------------------------------------------
# Results: drawn only from measured scorecards.
# --------------------------------------------------------------------------------------


def load_cards() -> dict[str, dict]:
    cards = {}
    for path in sorted(MEASURED.glob("*.json")):
        data = json.loads(path.read_text())
        if "verdict" in data:
            cards[data["candidate"]] = data
    return cards


def _bar(x: float, y: float, w: float, h: float, colour: str, delay: float) -> str:
    """A horizontal bar, square at the baseline and rounded at the data end."""

    w = max(w, 2.0)
    r = min(4.0, w, h / 2)
    d = f"M{x} {y}h{w - r}q{r} 0 {r} {r}v{h - 2 * r}q0 {r} {-r} {r}h{-(w - r)}z"
    return f'<path class="bar" style="animation-delay:{delay:.2f}s;transform-origin:{x}px {y}px" d="{d}" fill="{colour}"/>'


BAR_STYLE = ".bar{animation:grow .8s cubic-bezier(.2,.7,.2,1) both}@keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}"


def verdicts(cards: dict[str, dict]) -> str:
    t = Typesetter()
    present = [(key, label, colour) for key, label, colour in RECIPES if key in cards]
    w, h = 1280, 440
    model = cards[present[0][0]]["run"]["hf_id"]
    parts = [
        kicker(t, 48, 48, "The verdicts"),
        t.text(48, 92, f"{model.split('/')[-1]} on one Blackwell GPU", "head", 34),
    ]
    cw = (w - 96 - 24 * (len(present) - 1)) / len(present)
    for i, (key, label, colour) in enumerate(present):
        card, x, y = cards[key], 48 + i * (cw + 24), 124
        decision = card["verdict"]["decision"]
        tone = {"SHIP": GREEN, "BLOCK": RED}.get(decision, GREY)
        parts.append(
            f'<rect x="{x}" y="{y}" width="{cw}" height="280" fill="{CARD}" stroke="{INK}"/>'
        )
        parts.append(f'<rect x="{x}" y="{y}" width="{cw}" height="7" fill="{colour}"/>')
        parts.append(t.text(x + 20, y + 46, label, "head", 27))
        cx, cy = x + cw / 2, y + 108
        parts.append(
            f'<g class="stamp" style="animation-delay:{0.3 + i * 0.3:.1f}s;transform-origin:{cx}px {cy}px">'
            f'<rect x="{cx - 82}" y="{cy - 30}" width="164" height="60" rx="6" fill="none" stroke="{tone}" stroke-width="4"/>'
            f"{t.text(cx, cy + 12, decision, 'mono-bold', 32, tone, 'middle', 3)}</g>"
        )
        eff = card["efficiency"]
        drop = card["accuracy"]["average_drop"]
        rows = [
            ("accuracy change", change(drop)),
            ("speed", _times(eff["throughput_tok_s"]["ratio"])),
            ("memory saved", _times(eff["peak_vram_gb"]["ratio"])),
        ]
        for j, (name, value) in enumerate(rows):
            yy = y + 182 + j * 30
            parts.append(rule(x + 20, yy - 20, x + cw - 20, yy - 20, RULE))
            parts.append(t.text(x + 20, yy, name, "body", 14, SOFT))
            parts.append(t.text(x + cw - 20, yy, value, "mono-bold", 15, INK, "end"))
    style = ".stamp{animation:stamp .45s cubic-bezier(.3,1.4,.5,1) both}@keyframes stamp{from{opacity:0;transform:scale(2) rotate(-12deg)}to{opacity:1;transform:none}}"
    return document(t, w, h, "Verdict for each recipe", "".join(parts), style)


def change(drop: float | None) -> str:
    """The average drop as a signed change: negative means the quantized model is worse."""

    return "not measured" if drop is None else f"{-drop + 0.0:+.2f} pt"


def _times(ratio: float | None) -> str:
    return "not measured" if ratio is None else f"{ratio:.2f}x"


def efficiency(cards: dict[str, dict]) -> str:
    """Speed and memory: two panels, one axis each."""

    t = Typesetter()
    w = 1280
    present = [r for r in RECIPES if r[0] in cards]
    base = cards[present[0][0]]["efficiency"]
    panels = [
        ("Peak device memory, GB", "peak_vram_gb", "{:.1f}", "lower is better"),
        ("Output tokens per second", "throughput_tok_s", "{:,.0f}", "higher is better"),
    ]
    rows = len(present) + 1
    h = 190 + rows * 46
    parts = [
        kicker(t, 48, 48, "Efficiency"),
        t.text(48, 92, "What the smaller model buys", "head", 34),
    ]
    for p, (title, field, fmt, hint) in enumerate(panels):
        x = 48 + p * 612
        series = [("Baseline BF16", base[field]["baseline"]["value"], GREY)]
        series += [
            (label, cards[key]["efficiency"][field]["quant"]["value"], colour)
            for key, label, colour in present
        ]
        top = max((v for _, v, _ in series if v), default=1.0)
        parts.append(t.text(x, 138, title, "bold", 16))
        parts.append(t.text(x + 572, 138, hint, "head-italic", 15, SOFT, "end"))
        for i, (label, value, colour) in enumerate(series):
            y = 160 + i * 46
            parts.append(t.text(x, y + 19, label, "body", 14, INK2))
            if value is None:
                parts.append(t.text(x + 130, y + 19, "not measured", "mono", 13, SOFT))
                continue
            bar = 360 * value / top
            parts.append(_bar(x + 130, y + 4, bar, 22, colour, i * 0.12))
            parts.append(t.text(x + 138 + bar, y + 20, fmt.format(value), "mono-bold", 14))
        parts.append(rule(x + 130, 156, x + 130, 160 + rows * 46 - 10, INK, 1.2))
    return document(t, w, h, "Peak memory and throughput by recipe", "".join(parts), BAR_STYLE)


def answers(cards: dict[str, dict]) -> str:
    """Share of answers that changed, per task and recipe."""

    t = Typesetter()
    present = [r for r in RECIPES if r[0] in cards and cards[r[0]]["accuracy"]["tasks"]]
    tasks = [e["task"] for e in cards[present[0][0]]["accuracy"]["tasks"]]
    values = {
        (key, e["task"]): e["paired"]["flip_rate"]
        for key, _, _ in present
        for e in cards[key]["accuracy"]["tasks"]
        if "paired" in e
    }
    top = max(values.values(), default=1.0)
    w, block = 1280, 17 * len(present) + 20
    h = 176 + block * len(tasks) + 30
    parts = [
        kicker(t, 48, 48, "The question in the title"),
        t.text(48, 92, "How many answers changed", "head", 34),
        t.text(
            48,
            120,
            "Share of questions where the quantized model gave a different answer from the full model.",
            "body",
            15,
            INK2,
        ),
    ]
    x = 232
    for i, (_, label, colour) in enumerate(present):
        parts.append(
            f'<rect x="{x + i * 150}" y="138" width="13" height="13" rx="3" fill="{colour}"/>'
        )
        parts.append(t.text(x + 20 + i * 150, 150, label, "body", 14, INK2))
    for j, task in enumerate(tasks):
        y0 = 176 + j * block
        parts.append(rule(48, y0 - 8, w - 48, y0 - 8, RULE))
        parts.append(t.text(48, y0 + block / 2 - 8, TASK_LABELS.get(task, task), "head", 19))
        for i, (key, _, colour) in enumerate(present):
            v = values.get((key, task))
            y = y0 + i * 17
            if v is None:
                continue
            bar = 940 * v / top
            parts.append(_bar(x, y, bar, 14, colour, j * 0.08 + i * 0.04))
            parts.append(t.text(x + bar + 8, y + 11, f"{v:.1f}%", "mono", 12, INK2))
    parts.append(rule(x, 170, x, h - 30, INK, 1.2))
    return document(
        t, w, h, "Share of answers changed by task and recipe", "".join(parts), BAR_STYLE
    )


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    figures = {
        "masthead": masthead(),
        "pipeline": pipeline(),
        "formats": formats(),
        "gate": gate(),
        "lifecycle": lifecycle(),
        "stack": stack(),
    }
    cards = load_cards()
    if cards:
        figures |= {
            "verdicts": verdicts(cards),
            "efficiency": efficiency(cards),
            "answers": answers(cards),
        }
    for name, svg in figures.items():
        path = ASSETS / f"{name}.svg"
        path.write_text(svg, encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)} ({len(svg) // 1024} KB)")


if __name__ == "__main__":
    main()
