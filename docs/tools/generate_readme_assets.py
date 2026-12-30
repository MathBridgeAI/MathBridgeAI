"""Generate the README visuals in docs/assets/.

Every visual is written in three versions: ``name.svg`` (dark), ``name-light.svg`` and ``name-mobile.svg``, which
switches its own colours. The README selects one with ``<picture>``. When a reader has chosen a GitHub theme, GitHub
makes every ``<source>`` for that theme match and ignores its other conditions, so only one source may name a theme.
The monogram and the social preview have one version.

Requirements: Python 3.9 or newer, standard library only. Usage, from the repository root:

    python docs/tools/generate_readme_assets.py                # write docs/assets/*.svg
    python docs/tools/generate_readme_assets.py --check        # are the committed files up to date?
    python docs/tools/generate_readme_assets.py --check-tests  # do COUNTS match the collected tests? (needs pytest)
    python docs/tools/generate_readme_assets.py --png CHROME   # social-preview.png, with a Chrome/Chromium binary

The PNG stores the SHA-256 of the SVG it was made from, so --check notices when it is out of date.

COUNTS holds measured and independently reviewed results. Change it only after a complete run and its review.
"""
import argparse
import hashlib
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "docs" / "assets"

# ---------------------------------------------------------------------------
# Measured data
# ---------------------------------------------------------------------------

DATE = "31 December 2026"
COUNTS = {"application": 2812, "parser": 4503, "execution": 1650}   # collected test cases
SKIPPED_ON_MACOS = 14  # Linux-only checks of the execution suite
TOTAL = sum(COUNTS.values())
GROWTH = f"{(TOTAL / COUNTS['application'] - 1) * 100:.1f}%"  # of the test inventory, over the original baseline
TEST_FILES = {"parser": "tests/test_parser_", "execution": "tests/test_execution_"}  # everything else: application

# ---------------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------------

DARK = {
    "bg": "#0B1220", "panel": "#111C30", "line": "#27364F", "ink": "#F3F6FB", "muted": "#A3B2C8",
    "blue": "#3B82F6", "blue_ink": "#8AB8FF", "teal": "#0D9488", "teal_ink": "#4FD1C0",
    "amber": "#C08A2E", "amber_ink": "#E8BE6A", "dash": "#6B7D97",
}
LIGHT = {
    "bg": "#F6F8FC", "panel": "#FFFFFF", "line": "#CFD9E6", "ink": "#0E1A2B", "muted": "#4B5C73",
    "blue": "#2563EB", "blue_ink": "#1D4ED8", "teal": "#008A7A", "teal_ink": "#0B6B61",
    "amber": "#B45309", "amber_ink": "#8F4208", "dash": "#7A8AA0",
}
SANS = "Inter,'SF Pro Display','Segoe UI','Helvetica Neue',Arial,sans-serif"
MONO = "'JetBrains Mono','SF Mono',Menlo,Consolas,'Liberation Mono',monospace"
SERIF = "'STIX Two Text','Cambria Math',Cambria,Georgia,'Times New Roman',serif"


def num(value):
    return f"{value:.1f}".rstrip("0").rstrip(".")


def esc(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def text(x, y, content, size, fill, weight=400, anchor="start", family=None, spacing=None):
    extra = f' font-family="{family}"' if family else ""
    extra += f' letter-spacing="{spacing}"' if spacing else ""
    extra += f' text-anchor="{anchor}"' if anchor != "start" else ""
    extra += f' font-weight="{weight}"' if weight != 400 else ""
    return f'<text x="{num(x)}" y="{num(y)}" font-size="{size}" fill="{fill}"{extra}>{esc(content)}</text>'


def rect(x, y, w, h, radius, fill, stroke="none", width=1.5, dashed=False):
    dash = ' stroke-dasharray="6 5"' if dashed else ""
    return (f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}" rx="{radius}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{width}"{dash}/>')


def line(points, stroke, width=1.5, opacity=1.0, extra=""):
    d = "M" + " L".join(f"{num(x)} {num(y)}" for x, y in points)
    return f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{width}" stroke-opacity="{opacity}"{extra}/>'


def svg(w, h, title, desc, body, theme):
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="t d">
<title id="t">{esc(title)}</title>
<desc id="d">{esc(desc)}</desc>
{rect(0.75, 0.75, w - 1.5, h - 1.5, 18, theme["bg"], theme["line"])}
<g font-family="{SANS}">
{body}
</g>
</svg>
"""


# ---------------------------------------------------------------------------
# Identity: tangent lines and their envelope
# ---------------------------------------------------------------------------


def monogram(x, y, size, theme):
    """An M: two pylons, the cable y = u^2/4 between them, and a deck."""
    k = size / 96
    cable = [(x + (48 + u * 6) * k, y + (62 - u * u * 2.3) * k) for u in (i / 5 - 4 for i in range(41))]
    parts = [rect(x + 1, y + 1, size - 2, size - 2, num(22 * k), theme["panel"], theme["line"], num(max(1.5 * k, 1)))]
    for px in (24, 72):
        parts.append(line([(x + px * k, y + 73 * k), (x + px * k, y + 24 * k)], theme["ink"], num(5 * k),
                          extra=' stroke-linecap="round"'))
    parts.append(line(cable, theme["blue"], num(5 * k), extra=' stroke-linecap="round" stroke-linejoin="round"'))
    parts.append(line([(x + 15 * k, y + 73 * k), (x + 81 * k, y + 73 * k)], theme["teal"], num(3.4 * k),
                      extra=' stroke-linecap="round"'))
    return "".join(parts)


def envelope(x, y, w, h, theme, clip):
    """Lines v = c*u - c^2 (solutions of v = u*v' - (v')^2) and their envelope v = u^2/4, |u| <= 4.4."""
    low, high = -2.1, 5.0
    sx, sy = w / 8.8, h / (high - low)

    def at(u, v):
        return x + (u + 4.4) * sx, y + (high - v) * sy

    parts = [f'<clipPath id="{clip}"><rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}"/></clipPath>',
             f'<g clip-path="url(#{clip})">']
    for i in range(-22, 23):
        c = i / 10
        strong = i % 11 == 0 and i != 0
        parts.append(line([at(-4.4, -4.4 * c - c * c), at(4.4, 4.4 * c - c * c)],
                          theme["teal_ink" if strong else "blue_ink"], 1.6 if strong else 1, 0.85 if strong else 0.28))
    curve = [at(u / 10, u * u / 400) for u in range(-44, 45)]
    parts.append(line(curve, theme["blue"], 4.5, extra=' stroke-linecap="round" stroke-linejoin="round"'))
    parts.append("</g>")
    for c in (-1.1, 1.1):
        cx, cy = at(2 * c, c * c)
        parts.append(f'<circle cx="{num(cx)}" cy="{num(cy)}" r="6" fill="{theme["teal"]}" stroke="{theme["bg"]}" stroke-width="2"/>')
    return "".join(parts)


TAGLINE = "Verified Mathematical Intelligence"
HERO_DESC = ("The name MathBridge with the direction Verified Mathematical Intelligence. Straight lines y = Cx - C squared "
             "form a net; the curve they touch, y = x squared over 4, has the shape of a suspension bridge cable. The "
             "lines and the curve all solve the same differential equation, y = x y' - (y') squared.")


def hero(theme, mobile):
    if mobile:
        w, h = 640, 600
        body = [
            envelope(32, 286, 576, 226, theme, "net"), monogram(32, 36, 64, theme),
            text(31, 164, "MathBridge", 66, theme["ink"], 700, spacing="-1.5"),
            text(33, 206, TAGLINE, 28, theme["blue_ink"], 600),
            text(33, 246, "Symbolic mathematics in Python,", 21, theme["muted"]),
            text(33, 274, "with answers checked independently.", 21, theme["muted"]),
            text(320, 560, "y = x·y′ − (y′)²", 24, theme["ink"], anchor="middle", family=SERIF),
        ]
    else:
        w, h = 1280, 440
        body = [
            envelope(690, 44, 534, 300, theme, "net"), monogram(64, 60, 76, theme),
            text(61, 226, "MathBridge", 88, theme["ink"], 700, spacing="-2.5"),
            text(64, 280, TAGLINE, 33, theme["blue_ink"], 600),
            text(64, 332, "Symbolic mathematics in Python, with answers", 21, theme["muted"]),
            text(64, 362, "checked independently and doubt stated openly.", 21, theme["muted"]),
            text(957, 384, "y = x·y′ − (y′)²", 25, theme["ink"], anchor="middle", family=SERIF),
            text(957, 412, "Every line solves it. So does the curve, which the family y = Cx − C² misses.", 16,
                 theme["muted"], anchor="middle"),
        ]
    return svg(w, h, f"MathBridge: {TAGLINE}", HERO_DESC, "\n".join(body), theme)


def social_preview():
    theme = DARK
    body = [
        envelope(748, 84, 484, 380, theme, "net"), monogram(72, 92, 92, theme),
        text(68, 306, "MathBridge", 100, theme["ink"], 700, spacing="-3"),
        text(72, 368, TAGLINE, 38, theme["blue_ink"], 600),
        text(72, 432, "Equations, calculus, matrices and ODEs", 27, theme["muted"]),
        text(72, 470, "in Python, checked independently.", 27, theme["muted"]),
        text(990, 520, "y = x·y′ − (y′)²", 32, theme["ink"], anchor="middle", family=SERIF),
        text(72, 572, "Python  ·  SymPy  ·  LaTeX", 22, theme["teal_ink"], 600, family=MONO),
    ]
    return svg(1280, 640, f"MathBridge: {TAGLINE}", HERO_DESC, "\n".join(body), theme)


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

SUITES = (("application", "Application", "blue"), ("parser", "Safe parser", "teal"),
          ("execution", "Execution, verification, reasoning", "amber"))
PLATFORMS = (
    ("Application", "macOS", COUNTS["application"], 0),
    ("Safe parser", "macOS", COUNTS["parser"], 0),
    ("Execution and reasoning", "macOS", COUNTS["execution"] - SKIPPED_ON_MACOS, SKIPPED_ON_MACOS),
    ("Execution and reasoning", "hardened Linux ARM64", COUNTS["execution"], 0),
)
CHECKED = ("Equations and systems", "Matrix operations", "Antiderivatives", "Definite integrals", "Limits", "ODE solutions")
UNCHECKED = ("Derivatives",)
DASHBOARD_DESC = (
    f"Collected test cases, {DATE}. Original baseline: {COUNTS['application']:,}. Independently reviewed inventory, "
    f"approved with no remaining findings: {TOTAL:,}, made of {COUNTS['application']:,} application, "
    f"{COUNTS['parser']:,} safe parser and {COUNTS['execution']:,} execution, verification and reasoning tests, 0 failures. "
    f"That is {TOTAL - COUNTS['application']:,} more than the baseline, a growth of {GROWTH}. "
    f"On macOS {TOTAL - SKIPPED_ON_MACOS:,} tests passed and {SKIPPED_ON_MACOS} were skipped. On hardened Linux ARM64 only the execution suite was "
    "run in full, without skips. In the new engine, exact checks exist for equations and systems, matrix operations, "
    "antiderivatives, definite integrals, limits and ODE solutions, not yet for derivatives. Test counts do not measure accuracy or code coverage.")


def bar(x, y, w, h, counts, scale, theme):
    parts, at = [], x
    for key, _, colour in SUITES:
        width = counts.get(key, 0) / scale * w
        if width:
            parts.append(rect(at, y, width - 2, h, 4, theme[colour]))
            at += width
    return "".join(parts)


def dashboard(theme, mobile):
    w, pad = (640, 32) if mobile else (1200, 48)
    inner = w - 2 * pad
    small, label = (19, 21) if mobile else (16, 18)
    body = [text(pad, 58, "Engineering status", 30 if mobile else 28, theme["ink"], 700)]
    y = 90
    if mobile:
        body.append(text(pad, y, f"Test cases, {DATE}", small, theme["muted"]))
    else:
        body.append(text(w - pad, 58, f"collected test cases, {DATE}", small, theme["muted"], anchor="end"))
        y = 58

    # Three figures: baseline, reviewed, added
    tiles = ((f"{COUNTS['application']:,}", "Original baseline", "application regression suite", "muted"),
             (f"{TOTAL:,}", "Independently reviewed", "approved, no open findings", "teal_ink"),
             (f"{TOTAL - COUNTS['application']:,}", "Added since the baseline", f"inventory growth of {GROWTH}", "muted"))
    y += 30
    for i, (figure, name, note, ink) in enumerate(tiles):
        tw = inner if mobile else (inner - 40) / 3
        tx, ty, th = (pad, y + i * 112, 100) if mobile else (pad + i * (tw + 20), y, 132)
        body.append(rect(tx, ty, tw, th, 12, theme["panel"], theme["line"]))
        if mobile:
            body += [text(tx + 22, ty + 64, figure, 44, theme["ink"], 700),
                     text(tx + 210, ty + 44, name, label, theme["ink"], 600),
                     text(tx + 210, ty + 73, note, small, theme[ink])]
        else:
            body += [text(tx + 24, ty + 62, figure, 48, theme["ink"], 700, spacing="-1"),
                     text(tx + 24, ty + 92, name, label, theme["ink"], 600),
                     text(tx + 24, ty + 115, note, small, theme[ink])]
    y += 3 * 112 + 28 if mobile else 132 + 44

    # Composition: one stacked bar per inventory
    column = inner if mobile else 640
    body.append(text(pad, y, "Test inventory", label + 1, theme["ink"], 600))
    y += 34
    top = y
    for name, counts in (("Baseline", {"application": COUNTS["application"]}), ("Reviewed", COUNTS)):
        body.append(text(pad, y + 21, name, small, theme["muted"]))
        body.append(bar(pad + 96, y, column - 176, 28, counts, TOTAL, theme))
        end = pad + 96 + (column - 176) * sum(counts.values()) / TOTAL
        body.append(text(end + 10, y + 21, f"{sum(counts.values()):,}", small + 1, theme["ink"], 600))
        y += 44
    y += 10
    for key, name, colour in SUITES:
        body.append(rect(pad, y, 14, 14, 3, theme[colour]))
        body.append(text(pad + 26, y + 13, f"{name}: {COUNTS[key]:,}", small, theme["muted"]))
        y += 28

    # Verification coverage
    vx, vy = (pad, y + 42) if mobile else (pad + column + 56, top - 34)
    body.append(text(vx, vy, "Exact checks in the new engine", label + 1, theme["ink"], 600))
    vy += 34
    for name in CHECKED:
        body.append(f'<path d="M{num(vx + 1)} {num(vy - 6)} l5 5 l9 -11" fill="none" stroke="{theme["teal_ink"]}" stroke-width="2.6"/>')
        body.append(text(vx + 30, vy, name, small + 1, theme["ink"]))
        vy += 31
    for name in UNCHECKED:
        body.append(f'<path d="M{num(vx + 1)} {num(vy - 6)} h14" fill="none" stroke="{theme["dash"]}" stroke-width="2.6"/>')
        body.append(text(vx + 30, vy, f"{name}: no check yet", small + 1, theme["muted"]))
        vy += 31
    y = max(y, vy) + 26

    # Platforms
    body.append(text(pad, y, "Where the latest run passed", label + 1, theme["ink"], 600))
    y += 16
    for suite, platform, passed, skipped in PLATFORMS:
        result = f"{passed:,} passed" + (f", {skipped} skipped" if skipped else "")
        body.append(line([(pad, y), (w - pad, y)], theme["line"]))
        if mobile:
            body += [text(pad, y + 30, suite, small, theme["ink"], 600), text(w - pad, y + 30, result, small, theme["ink"], anchor="end"),
                     text(pad, y + 55, platform, small - 1, theme["muted"])]
            y += 72
        else:
            body += [text(pad, y + 27, suite, small + 1, theme["ink"], 600), text(pad + 300, y + 27, platform, small + 1, theme["muted"]),
                     text(w - pad, y + 27, result, small + 1, theme["ink"], anchor="end")]
            y += 42
    body.append(line([(pad, y), (w - pad, y)], theme["line"]))
    notes = (("Counts of tests, not accuracy or code coverage.",) if mobile else
             ("Counts of tests. They do not measure mathematical accuracy or code coverage.",))
    for note in notes:
        y += 34
        body.append(text(pad, y, note, small, theme["muted"]))
    return svg(w, int(y + 32), "MathBridge engineering status", DASHBOARD_DESC, "\n".join(body), theme)


# ---------------------------------------------------------------------------
# Diagrams: lanes of steps
# ---------------------------------------------------------------------------
# A step is (title, detail, state). Lanes run left to right, or top to bottom on small screens.

APP, NEW, PLAN, IO = "application", "separate", "planned", "io"
STATES = {
    APP: ("blue", "existing application code"), NEW: ("teal", "new engine, not connected to the application yet"),
    PLAN: ("dash", "planned"), IO: ("line", None),
}


class Lane:
    def __init__(self, name, steps, flow=True, feeds_next=False):
        self.name, self.steps, self.flow, self.feeds_next = name, steps, flow, feeds_next


def arrow(points, theme):
    (x0, y0), (x1, y1) = points[-2:]
    size = 7
    if x1 != x0:
        s = 1 if x1 > x0 else -1
        head = [(x1 - s * size, y1 - 5), (x1, y1), (x1 - s * size, y1 + 5)]
    else:
        head = [(x1 - 5, y1 - size), (x1, y1), (x1 + 5, y1 - size)]
    join = ' stroke-linejoin="round" stroke-linecap="round"'
    return line(points, theme["dash"], 2, extra=join) + line(head, theme["dash"], 2, extra=join)


def step(x, y, w, h, title, detail, state, theme, sizes):
    colour = theme[STATES[state][0]]
    body = [rect(x, y, w, h, 10, theme["panel"] if state != PLAN else theme["bg"], colour, 2 if state != IO else 1.5, state == PLAN)]
    lines = detail.split("\n") if detail else []
    ty = y + h / 2 - (len(lines) * (sizes[1] + 5)) / 2 + sizes[0] * 0.36
    body.append(text(x + w / 2, ty, title, sizes[0], theme["ink"], 600, "middle"))
    for i, row in enumerate(lines):
        body.append(text(x + w / 2, ty + (i + 1) * (sizes[1] + 5) + 1, row, sizes[1], theme["muted"], anchor="middle"))
    return "".join(body)


def legend(x, y, states, theme, size, stacked):
    parts = []
    for state in states:
        name = STATES[state][1]
        parts.append(rect(x, y - 13, 20, 14, 4, theme["panel"] if state != PLAN else theme["bg"], theme[STATES[state][0]], 2, state == PLAN))
        parts.append(text(x + 30, y, name, size, theme["muted"]))
        if stacked:
            y += 28
        else:
            x += 30 + len(name) * size * 0.53 + 26
    return "".join(parts), y


def diagram(title, desc, lanes, note, theme, mobile):
    states = [s for s in (APP, NEW, PLAN) if any(item[2] == s for lane in lanes for item in lane.steps)]
    if mobile:
        w, pad, gap, bw, bh, sizes = 480, 28, 24, 424, 74, (20, 17)
        body = [text(pad, 50, title, 25, theme["ink"], 700)]
        keys, y = legend(pad, 86, states, theme, 17, True)
        body.append(keys)
        for lane in lanes:
            y += 22
            body.append(text(pad, y, lane.name, 18, theme["blue_ink"], 600))
            y += 14
            for i, item in enumerate(lane.steps):
                if i and lane.flow:
                    body.append(arrow([(w / 2, y - gap + 3), (w / 2, y - 4)], theme))
                title_, detail, state = item
                body.append(step(pad, y, bw, bh, title_, detail.replace("\n", " "), state, theme, sizes))
                y += bh + (gap if lane.flow else 10)
            y -= gap if lane.flow else 10
            y += 26
        y += 6
        words, row = note.split(), ""
        for word in words + [None]:
            if word is None or len(row) + len(word) > 49:
                body.append(text(pad, y, row.strip(), 17, theme["muted"]))
                y, row = y + 24, ""
            row += f"{word} "
        return svg(w, int(y + 8), title, desc, "\n".join(body), theme)

    w, pad, gap, bh, sizes = 1200, 40, 30, 104, (18, 15.5)
    body = [text(pad, 56, title, 26, theme["ink"], 700)]
    y = 90
    body.append(legend(pad, y, states, theme, 16, False)[0])
    y += 18
    previous = None
    for lane in lanes:
        y += 38
        bw = (w - 2 * pad - gap * (len(lane.steps) - 1)) / len(lane.steps)
        if previous is not None:  # from the last step of the lane above to the first one here
            middle = y - 30
            body.append(arrow([(previous[0], previous[1] + 3), (previous[0], middle), (pad + bw / 2, middle), (pad + bw / 2, y + 12)], theme))
        name_x = pad if previous is None else pad + bw / 2 + 18
        body.append(text(name_x, y, lane.name, 16, theme["blue_ink"], 600))
        y += 16
        for i, (title_, detail, state) in enumerate(lane.steps):
            x = pad + i * (bw + gap)
            body.append(step(x, y, bw, bh, title_, detail, state, theme, sizes))
            if i and lane.flow:
                body.append(arrow([(x - gap + 4, y + bh / 2), (x - 5, y + bh / 2)], theme))
        y += bh
        previous = (w - pad - bw / 2, y) if lane.feeds_next else None
        y += 18 if lane.feeds_next else 6
    y += 32
    body.append(text(pad, y, note, 16, theme["muted"]))
    return svg(w, int(y + 28), title, desc, "\n".join(body), theme)


DIAGRAMS = {
    "architecture-current": (
        "What runs today",
        "Current application: typed command, legacy parser based on parse_expr, classifier, SymPy solver, step generator, "
        "legacy verifier, answer. The solver also feeds Matplotlib graphs. Image clean-up and the LaTeX translator are "
        "library modules outside the command loop. The safe parser, isolated solver, verification and structured reasoning are built but "
        "not connected to the application.",
        [Lane("Application: python -m mathbridge.main", [
            ("Command", "typed text", IO), ("Legacy parser", "parse_expr,\nnot safe", APP), ("Classifier", "problem type", APP),
            ("Solver", "SymPy,\nin process", APP), ("Steps", "method and\nexplanation", APP), ("Verifier", "legacy checks,\npartly numeric", APP),
            ("Answer", "text and\nPNG graphs", IO)]),
         Lane("Library modules, outside the command loop", [
             ("Image clean-up", "OpenCV", APP), ("LaTeX translator", "LaTeX to command text", APP)], flow=False),
         Lane("New engine, callable from Python", [
             ("Safe parser", "allowlist grammar", NEW), ("Isolated solver", "one process per job", NEW),
             ("Verification", "exact checks", NEW), ("Reasoning", "certified steps", NEW),
             ("Bounded result", "text and verdict", NEW)])],
        "Moving the application to the new engine is the next integration step. Until then it is not protected by it."),
    "architecture-safe-parser": (
        "Safe mathematical parser",
        "Five entry points (expressions and equations, commands, ODEs, matrices, LaTeX) lead into one pipeline: tokenizer "
        "with allowlists, Pratt grammar, immutable syntax tree, size limits, allowlisted SymPy builder, typed object with "
        "domain restrictions. Every stage can reject the input with a typed error. No fallback to the legacy parser.",
        [Lane("One entry point per kind of input", [
            ("Expressions", "and equations", NEW), ("Commands", "solve, integrate, …", NEW), ("ODEs", "y′, dy/dx, y(0) = 1", NEW),
            ("Matrices", "det, inv, A x = b", NEW), ("LaTeX", "checked twice", NEW)], flow=False),
         Lane("The same pipeline for every input", [
             ("Tokenizer", "allowlists only", NEW), ("Pratt grammar", "depth limit", NEW), ("Syntax tree", "immutable data", NEW),
             ("Size limits", "before computing", NEW), ("Builder", "allowlisted SymPy", NEW),
             ("Typed object", "and its domain", IO)]),
         Lane("Every stage can refuse the input", [
             ("Syntax error", "position and hint", IO), ("Ambiguous", "asks, never guesses", IO),
             ("Limit exceeded", "9^9^9 is not computed", IO), ("Undefined", "1/0", IO)], flow=False)],
        "User text is never executed: no eval, no parse_expr, no attribute access. There is no fallback to the legacy parser."),
    "architecture-execution": (
        "Isolated solver execution",
        "The calling process admits at most two workers, starts a new Python process with a clean environment, and enforces "
        "a wall-clock deadline of 10 seconds. The worker sets CPU and memory limits, parses, solves and verifies, adds "
        "structured reasoning for the explain jobs, and returns at most 256 KiB. The caller validates the response and returns a result or a typed error.",
        [Lane("Calling process", [
            ("Request", "one text, up to 4 KiB", IO), ("Admission", "2 workers per process,\notherwise busy", NEW),
            ("Start", "new process,\nclean environment", NEW)], feeds_next=True),
         Lane("Worker process, one job, then exit", [
             ("Limits", "8 s CPU, 512 MiB\n(memory: Linux only)", NEW), ("Safe parser", "no legacy import", NEW),
             ("Fixed solver job", "one of four,\nSymPy", NEW), ("Verification", "up to 2 s,\nexact arithmetic", NEW),
             ("Reasoning", "explain jobs only,\nup to 1 s", NEW)], feeds_next=True),
         Lane("Calling process", [
             ("Bounded read", "10 s deadline,\nup to 256 KiB", NEW), ("Validation", "strict protocol", NEW),
             ("Result or typed error", "never a traceback", IO)])],
        "Not a complete sandbox: a process started by a job could escape clean-up with setsid. Trusted internal use only."),
    "architecture-verification": (
        "Mathematical verification",
        "The check receives the problem as parsed, the raw answer and its conditions. It reads the domain as written, "
        "computes an exact residual, and looks for a separate completeness certificate. The verdict is verified, "
        "inconclusive, disproven or unsupported. Disproven answers are withheld. The explain jobs add steps that are certified "
        "one by one, end at the verified answer, and show recorded evidence only if the verifier reproduces it.",
        [Lane("What the solver claims", [
            ("Problem as written", "before SymPy cancels", NEW), ("Raw answer", "not the printed text", NEW),
            ("Conditions", "for example a ≠ 0", NEW)], flow=False, feeds_next=True),
         Lane("What is checked, without the solver", [
             ("Domain", "poles, logarithms,\nsymbolic powers", NEW), ("Exact residual", "substitute, differentiate,\nrecompute", NEW),
             ("Certificate", "are these all solutions?\nseparate from the check", NEW)], feeds_next=True),
         Lane("What is reported", [
             ("Verified", "exact, with assumptions", IO), ("Inconclusive", "answer kept,\nreason given", IO),
             ("Disproven", "answer withheld", IO), ("Unsupported", "no check exists yet", IO)], flow=False),
         Lane("What the explain jobs add to a verified answer", [
             ("Certified steps", "each one checked,\nwith its conditions", NEW), ("Same answer", "or no steps are shown", NEW),
             ("Confirmed evidence", "the verifier must\nreproduce its record", NEW)], flow=False)],
        "Numerical agreement never counts as proof. “Exact” means exact within SymPy; it is not a formal proof."),
    "architecture-target": (
        "Target architecture for V1.0",
        "Planned inputs on any device: mathematical keyboard, handwriting with finger or stylus, notebook camera, image "
        "upload. Planned recognition with editable confirmation. Existing safe parser, isolated solver, "
        "verification and structured reasoning. Planned API, browser workspace and native apps.",
        [Lane("Input on any device", [
            ("Maths keyboard", "typed or LaTeX", PLAN), ("Handwriting", "finger or stylus", PLAN),
            ("Notebook camera", "phone or tablet", PLAN), ("Image upload", "photo or scan", PLAN)], flow=False, feeds_next=True),
         Lane("Recognition, confirmed by the user", [
             ("Image clean-up", "OpenCV module", APP), ("Recognition model", "handwriting to LaTeX", PLAN),
             ("Editable preview", "nothing is solved\nunconfirmed", PLAN)], feeds_next=True),
         Lane("Mathematical core", [
             ("Safe parser", "", NEW), ("Isolated solver", "", NEW), ("Verification", "", NEW),
             ("Structured reasoning", "", NEW)], feeds_next=True),
         Lane("Delivery", [
             ("API", "authentication, quotas", PLAN), ("Browser workspace", "phone to desktop", PLAN),
             ("Native apps", "and sharing workflows", PLAN)], flow=False)],
        "Dashed parts do not exist yet. Engineering modules build on the same core and are planned as well."),
    "roadmap": (
        "Mission May 2027",
        "Roadmap. Built: mathematics application, safe parser, isolated execution, exact verification, structured "
        "reasoning. January 2027 target: controlled MVP, after a mandatory full engineering and security audit. Then more "
        "reasoning and engineering mathematics, recognition and apps, hardening and "
        "benchmarks. Target for V1.0: 31 May 2027.",
        [Lane("Built", [
            ("Application", "solve, explain, plot", APP), ("Safe parser", "text and LaTeX", NEW),
            ("Isolated execution", "bounded workers", NEW), ("Verification", "equations, matrices,\nintegrals, limits, ODEs", NEW),
            ("Reasoning", "certified steps", NEW)], flow=False),
         Lane("January 2027: controlled MVP (target)", [
             ("Full audit", "engineering and security,\nmandatory first", PLAN), ("Integration", "application on\nthe new engine", PLAN),
             ("Controlled access", "trusted users only", PLAN)]),
         Lane("After the MVP: planned order", [
             ("More reasoning", "derivatives, new steps", PLAN), ("Constants, units", "formulas", PLAN), ("Engineering", "one field at a time", PLAN),
             ("Recognition", "handwriting", PLAN), ("Applications", "browser, then native", PLAN)]),
         Lane("31 May 2027: V1.0 (target)", [
             ("Hardening", "containers, quotas", PLAN), ("Benchmarks", "published by topic", PLAN), ("V1.0", "public release", PLAN)])],
        "Dates are targets, not promises. The order may change with what verification shows."),
}

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def assets():
    """file name -> SVG text"""
    files = {"mathbridge-mark.svg": '<svg xmlns="http://www.w3.org/2000/svg" width="96" height="96" viewBox="0 0 96 96" role="img" '
                                    f'aria-labelledby="t">\n<title id="t">MathBridge monogram</title>\n{monogram(0, 0, 96, DARK)}\n</svg>\n',
             "social-preview.svg": social_preview()}
    visuals = {"mathbridge-hero": hero, "engineering-dashboard": dashboard}
    for name, (title, desc, lanes, note) in DIAGRAMS.items():
        visuals[name] = lambda theme, mobile, args=(title, desc, lanes, note): diagram(*args, theme, mobile)
    for name, draw in visuals.items():
        files[f"{name}.svg"], files[f"{name}-light.svg"] = draw(DARK, False), draw(LIGHT, False)
        files[f"{name}-mobile.svg"] = adaptive(draw(DARK, True))
    return files


def adaptive(dark):
    """Add a light version to a dark SVG: one rule per colour, applied when the reader prefers light."""
    rules = "".join(f'[{kind}="{colour}"]{{{kind}:{LIGHT[key]}}}' for key, colour in DARK.items()
                    for kind in ("fill", "stroke") if f'{kind}="{colour}"' in dark)
    return dark.replace("<title", f"<style>@media (prefers-color-scheme:light){{{rules}}}</style>\n<title", 1)


def digest(name):
    return hashlib.sha256((ASSETS / name).read_bytes()).hexdigest()


def write_png(chrome):
    """Render social-preview.svg at 1280x640 and store the hash of the SVG in the file."""
    with tempfile.TemporaryDirectory() as folder:
        shot = Path(folder) / "shot.png"
        page = Path(folder) / "page.html"
        page.write_text(f'<body style="margin:0;background:{DARK["bg"]}"><img src="{(ASSETS / "social-preview.svg").as_uri()}">',
                        encoding="utf-8")
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--window-size=1280,640",
                        f"--user-data-dir={folder}/profile", f"--screenshot={shot}", page.as_uri()],
                       check=True, timeout=60, stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        data = shot.read_bytes()
    chunk = b"tEXt" + b"Source\0" + digest("social-preview.svg").encode()
    end = data.rindex(b"IEND") - 4
    stamped = struct.pack(">I", len(chunk) - 4) + chunk + struct.pack(">I", zlib.crc32(chunk))
    (ASSETS / "social-preview.png").write_bytes(data[:end] + stamped + data[end:])


def check():
    stale = [name for name, content in assets().items()
             if not (ASSETS / name).is_file() or (ASSETS / name).read_text(encoding="utf-8") != content]
    png = ASSETS / "social-preview.png"
    if not png.is_file() or digest("social-preview.svg").encode() not in png.read_bytes():
        stale.append(png.name)
    return stale


def collected():
    """Test cases per suite, as pytest collects them now."""
    run = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
                         cwd=ROOT, capture_output=True, text=True, check=True)
    found = dict.fromkeys(COUNTS, 0)
    for row in run.stdout.splitlines():
        if "::" in row:
            found[next((k for k, prefix in TEST_FILES.items() if row.startswith(prefix)), "application")] += 1
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="compare docs/assets with a fresh build")
    group.add_argument("--check-tests", action="store_true", help="compare COUNTS with the collected tests")
    group.add_argument("--png", metavar="CHROME", help="render social-preview.png with this Chrome or Chromium binary")
    options = parser.parse_args()
    if options.check:
        stale = check()
        sys.exit(f"Out of date: {', '.join(stale)}" if stale else print("docs/assets is up to date."))
    if options.check_tests:
        found = collected()
        sys.exit(f"Collected {found}, documented {COUNTS}" if found != COUNTS else print(f"{TOTAL:,} tests, as documented."))
    if options.png:
        write_png(options.png)
        return
    ASSETS.mkdir(parents=True, exist_ok=True)
    files = assets()
    for name, content in files.items():
        (ASSETS / name).write_text(content, encoding="utf-8", newline="\n")
    print(f"Wrote {len(files)} files to {ASSETS}")


if __name__ == "__main__":
    main()
