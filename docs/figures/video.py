"""Render the explainer as ``docs/assets/explainer.mp4`` and ``explainer.gif``.

    python docs/figures/video.py        # needs ffmpeg and resvg-py

Each frame is an SVG drawn for one moment in time, so the film uses the same type and
colours as the figures. The result scenes read ``results/measured``; without scorecards
they are left out, because there is nothing truthful to show in them.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import build as b
import resvg_py
from type import Typesetter

W, H, FPS = 1280, 720, 15


def ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def appear(body: str, t: float, start: float, rise: float = 18) -> str:
    """Fade and lift ``body`` in, beginning at ``start`` seconds into the scene."""

    k = ease((t - start) / 0.6)
    if k <= 0:
        return ""
    return f'<g opacity="{k:.3f}" transform="translate(0 {(1 - k) * rise:.1f})">{body}</g>'


def chrome(t: Typesetter, section: str, page: int, pages: int) -> str:
    return (
        f'<rect width="{W}" height="10" fill="{b.BLUE}"/>'
        + b.kicker(t, 64, 58, section)
        + t.text(W - 64, 58, f"{page} / {pages}", "mono", 13, b.SOFT, "end")
        + b.rule(64, 76, W - 64, 76, b.INK, 1.5)
    )


def scene_title(t: Typesetter, s: float, cards: dict) -> str:
    out = appear(t.text(60, 300, "Fewer bits,", "display", 150), s, 0.1)
    out += appear(t.text(60, 450, "same answers?", "display-italic", 150, b.PURPLE), s, 0.6)
    out += appear(
        t.text(66, 540, "A release gate for quantized language models.", "body", 28, b.INK2), s, 1.4
    )
    return out


def scene_problem(t: Typesetter, s: float, cards: dict) -> str:
    out = appear(t.text(64, 170, "A smaller model is not free.", "head", 58), s, 0.1)
    for i, (label, bits, colour) in enumerate(
        [("Full model", 16, b.GREY), ("8-bit", 8, b.BLUE), ("4-bit", 4, b.PURPLE)]
    ):
        y = 250 + i * 100
        row = t.text(64, y + 40, label, "head-italic", 28, colour)
        for j in range(16):
            fill = colour if j < bits else "none"
            row += (
                f'<rect x="{300 + j * 56}" y="{y}" width="46" height="60" rx="5" fill="{fill}" '
                f'stroke="{colour if j < bits else b.RULE}" stroke-width="2"/>'
            )
        out += appear(row, s, 0.7 + i * 0.7)
    out += appear(
        t.text(
            64, 610, "It can be faster and lighter, and quietly answer differently.", "body", 28
        ),
        s,
        3.2,
    )
    return out


def scene_method(t: Typesetter, s: float, cards: dict) -> str:
    out = appear(t.text(64, 170, "So the gate asks for proof.", "head", 58), s, 0.1)
    steps = [
        ("1", "Ask the full model", "thousands of questions", b.INK),
        ("2", "Quantize it", "FP8, AWQ, GPTQ, NVFP4", b.BLUE),
        ("3", "Ask the same again", "question by question", b.GREEN),
        ("4", "Time it", "tokens per second, memory", b.ORANGE),
        ("5", "Decide", "SHIP or BLOCK", b.PURPLE),
    ]
    for i, (num, head, sub, colour) in enumerate(steps):
        y = 240 + i * 82
        row = f'<circle cx="94" cy="{y}" r="28" fill="{colour}"/>'
        row += t.text(94, y + 11, num, "mono-bold", 28, b.CARD, "middle")
        row += t.text(150, y + 11, head, "head", 34)
        row += t.text(620, y + 11, sub, "head-italic", 26, b.SOFT)
        out += appear(row, s, 0.6 + i * 0.7)
    return out


def scene_verdicts(t: Typesetter, s: float, cards: dict) -> str:
    present = [r for r in b.RECIPES if r[0] in cards]
    model = cards[present[0][0]]["run"]["hf_id"].split("/")[-1]
    out = appear(t.text(64, 170, "The verdicts, measured.", "head", 58), s, 0.1)
    out += appear(
        t.text(64, 215, f"{model} on one NVIDIA Blackwell GPU", "head-italic", 26, b.SOFT), s, 0.4
    )
    cw = (W - 128 - 20 * (len(present) - 1)) / len(present)
    for i, (key, label, colour) in enumerate(present):
        card, x = cards[key], 64 + i * (cw + 20)
        decision = card["verdict"]["decision"]
        tone = {"SHIP": b.GREEN, "BLOCK": b.RED}.get(decision, b.GREY)
        panel = (
            f'<rect x="{x}" y="260" width="{cw}" height="370" fill="{b.CARD}" stroke="{b.INK}"/>'
        )
        panel += f'<rect x="{x}" y="260" width="{cw}" height="8" fill="{colour}"/>'
        panel += t.text(x + cw / 2, 320, label, "head", 30, b.INK, "middle")
        eff = card["efficiency"]
        drop = card["accuracy"]["average_drop"]
        rows = [
            ("accuracy change", b.change(drop)),
            ("speed", b._times(eff["throughput_tok_s"]["ratio"])),
            ("memory saved", b._times(eff["peak_vram_gb"]["ratio"])),
        ]
        for j, (name, value) in enumerate(rows):
            y = 470 + j * 56
            panel += b.rule(x + 20, y - 24, x + cw - 20, y - 24, b.RULE)
            panel += t.text(x + 20, y, name, "body", 16, b.SOFT)
            panel += t.text(x + cw - 20, y + 24, value, "mono-bold", 22, b.INK, "end")
        out += appear(panel, s, 0.8 + i * 0.35)
        cx, cy = x + cw / 2, 390
        k = ease((s - 2.8 - i * 0.6) / 0.35)
        if k > 0:
            scale = 2 - k
            out += (
                f'<g opacity="{k:.3f}" transform="translate({cx} {cy}) scale({scale:.3f}) '
                f'rotate({-6 * k:.1f})"><rect x="-95" y="-34" width="190" height="68" rx="8" '
                f'fill="{b.CARD}" stroke="{tone}" stroke-width="5"/>'
                f"{t.text(0, 13, decision, 'mono-bold', 36, tone, 'middle', 3)}</g>"
            )
    return out


def scene_answers(t: Typesetter, s: float, cards: dict) -> str:
    present = [r for r in b.RECIPES if r[0] in cards and cards[r[0]]["accuracy"]["tasks"]]
    out = appear(t.text(64, 170, "And the answers themselves?", "head", 58), s, 0.1)
    out += appear(
        t.text(
            64, 215, "Average share of questions answered differently", "head-italic", 26, b.SOFT
        ),
        s,
        0.4,
    )
    rows = []
    for key, label, colour in present:
        rates = [e["paired"]["flip_rate"] for e in cards[key]["accuracy"]["tasks"] if "paired" in e]
        rows.append((label, sum(rates) / len(rates), colour))
    top = max(v for _, v, _ in rows) or 1.0
    for i, (label, value, colour) in enumerate(rows):
        y = 280 + i * 90
        grow = ease((s - 0.9 - i * 0.3) / 1.0)
        row = t.text(64, y + 36, label, "head", 30)
        row += f'<rect x="300" y="{y}" width="{max(2, 800 * value / top * grow):.1f}" height="52" rx="4" fill="{colour}"/>'
        row += t.text(
            316 + 800 * value / top * grow, y + 37, f"{value * grow:.1f}%", "mono-bold", 26
        )
        out += appear(row, s, 0.7 + i * 0.3, 0)
    return out


def scene_close(t: Typesetter, s: float, cards: dict) -> str:
    out = appear(t.text(64, 230, "Measure it yourself.", "display", 90), s, 0.1)
    for i, line in enumerate(
        [
            "make test && make smoke        # no GPU needed",
            "scripts/submit_hf_job.sh <model> <recipes>",
        ]
    ):
        box = f'<rect x="64" y="{300 + i * 92}" width="1152" height="70" rx="8" fill="#17160F"/>'
        box += t.text(92, 344 + i * 92, line, "mono", 24, "#EDEBDD")
        out += appear(box, s, 0.8 + i * 0.6)
    out += appear(
        t.text(
            64, 560, "github.com/sourav-dhar/fewer-bits-same-answers", "head-italic", 34, b.PURPLE
        ),
        s,
        2.2,
    )
    return out


def scene_corrections(t: Typesetter, s: float, cards: dict) -> str:
    out = appear(t.text(64, 170, "What had to be fixed first.", "head", 58), s, 0.1)
    items = [
        ("The gate said SHIP with no scores at all.", "Now: no evidence, no release."),
        ("Memory could not be compared.", "Now: one pinned cache for both models."),
        (
            '"First 2000 rows" skipped maths and physics.',
            "Now: a random sample across all subjects.",
        ),
        ("Stages shared one process.", "Now: each one starts clean."),
    ]
    for i, (before, after) in enumerate(items):
        y = 260 + i * 100
        row = f'<rect x="64" y="{y - 30}" width="9" height="70" fill="{b.RED}"/>'
        row += t.text(96, y, before, "head", 30)
        row += t.text(96, y + 32, after, "head-italic", 24, b.GREEN)
        out += appear(row, s, 0.7 + i * 0.8)
    return out


def scenes(cards: dict) -> list:
    """The film's running order. Result scenes exist only when there are results."""

    opening = [
        ("The question", scene_title, 5.0),
        ("The problem", scene_problem, 6.0),
        ("The method", scene_method, 6.5),
    ]
    middle = (
        [("The result", scene_verdicts, 9.0), ("The evidence", scene_answers, 7.0)]
        if cards
        else [("Corrections", scene_corrections, 7.5)]
    )
    return [*opening, *middle, ("Reproduce", scene_close, 5.5)]


def frame(cards: dict, index: int, seconds: float) -> str:
    running = scenes(cards)
    section, draw, length = running[index]
    t = Typesetter()
    body = chrome(t, section, index + 1, len(running)) + draw(t, seconds, cards)
    fade = min(1.0, (length - seconds) / 0.35)
    body = f'<g opacity="{max(0.0, fade):.3f}">{body}</g>'
    return b.document(t, W, H, "Explainer", body)


def main() -> None:
    cards = b.load_cards()
    b.ASSETS.mkdir(parents=True, exist_ok=True)
    mp4, gif = b.ASSETS / "explainer.mp4", b.ASSETS / "explainer.gif"
    with tempfile.TemporaryDirectory() as tmp:
        number = 0
        for index, (_, _, length) in enumerate(scenes(cards)):
            for i in range(int(length * FPS)):
                png = resvg_py.svg_to_bytes(svg_string=frame(cards, index, i / FPS))
                (Path(tmp) / f"{number:05d}.png").write_bytes(bytes(png))
                number += 1
        source = ["-framerate", str(FPS), "-i", f"{tmp}/%05d.png"]
        ffmpeg = ["ffmpeg", "-y", "-loglevel", "error"]
        subprocess.run(
            [*ffmpeg, *source, "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(mp4)],
            check=True,
        )  # fmt: skip
        palette = "fps=10,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p]"
        subprocess.run(
            [*ffmpeg, *source, "-vf", f"{palette};[b][p]paletteuse=dither=bayer", str(gif)],
            check=True,
        )
    for path in (mp4, gif):
        print(f"wrote {path.name} ({path.stat().st_size / 1e6:.1f} MB, {number / FPS:.0f} s)")


if __name__ == "__main__":
    main()
