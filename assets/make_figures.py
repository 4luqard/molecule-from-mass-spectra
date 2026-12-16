#!/usr/bin/env python3
"""Draws the documentation's figures: assets/pipeline.png (README) and assets/msms.png (docs/data.md).

    python3 assets/make_figures.py [--fonts DIR]

Text is set in Inter (the static TTFs of github.com/rsms/inter, SIL OFL) when they are in DIR or installed, else in
DejaVu Sans, which matplotlib ships. The pipeline figure follows the stages of casmi26/pipeline.py's docstring, and
its numbers are the README's.
"""
import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402

HERE = Path(__file__).resolve().parent
DPI = 200  # about 2,400 px wide: sharp at GitHub's ~850 px README width and when zoomed in

INK, TEXT, MUTED, FAINT = "#0F172A", "#334155", "#64748B", "#94A3B8"
CANVAS, CARD, BORDER = "#F8FAFC", "#FFFFFF", "#E2E8F0"
SLATE, TEAL, INDIGO, AMBER, VIOLET, ROSE, EMERALD, GREY, BRONZE = (
    "#475569", "#0D9488", "#4F46E5", "#D97706", "#7C3AED", "#E11D48", "#059669", "#94A3B8", "#B87333")
TINT = {SLATE: "#F1F5F9", TEAL: "#F0FDFA", INDIGO: "#EEF2FF", AMBER: "#FFFBEB", VIOLET: "#F5F3FF",
        ROSE: "#FFF1F2", EMERALD: "#ECFDF5", GREY: "#F1F5F9", BRONZE: "#FBF1E8"}
DEEP = {SLATE: "#334155", TEAL: "#0F766E", INDIGO: "#4338CA", AMBER: "#B45309", VIOLET: "#6D28D9",
        ROSE: "#BE123C", EMERALD: "#047857", GREY: "#475569", BRONZE: "#8C5523"}
STYLES = {"regular": "Regular", "medium": "Medium", "semibold": "SemiBold", "bold": "Bold"}


def load_fonts(directory: Path | None) -> tuple[dict[str, FontProperties], float]:
    """Inter's four weights, from `directory` or the installed fonts, and the text scale the layout needs with them:
    DejaVu Sans at 0.9 when any of them is missing (it sets about 10% wider)."""
    paths = [Path(font.fname) for font in font_manager.fontManager.ttflist]
    if directory:
        paths = sorted(directory.glob("*.ttf")) + paths
    inter = {key: next((path for path in paths if path.name == f"Inter-{style}.ttf"), None)
             for key, style in STYLES.items()}
    if all(inter.values()):
        return {key: FontProperties(fname=path) for key, path in inter.items()}, 1.0
    weights = {"regular": "normal", "medium": "normal", "semibold": "bold", "bold": "bold"}
    return {key: FontProperties(family="DejaVu Sans", weight=weight) for key, weight in weights.items()}, 0.9


class Canvas:
    """A figure measured in inches, x from the left and y from the bottom, with the figures' building blocks."""

    def __init__(self, width: float, height: float, fonts: dict[str, FontProperties], scale: float = 1.0):
        self.figure = plt.figure(figsize=(width, height), dpi=DPI)
        self.ax = self.figure.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(0, height)
        self.ax.axis("off")
        self.fonts, self.scale = fonts, scale
        self.ax.add_patch(Rectangle((0, 0), width, height, facecolor=CANVAS, edgecolor=BORDER, linewidth=2, zorder=0))

    def save(self, path: Path) -> None:
        self.figure.savefig(path, dpi=DPI, facecolor=CANVAS)
        plt.close(self.figure)

    def text(self, x, y, s, size=10.5, weight="regular", color=TEXT, **kwargs):
        kwargs.setdefault("va", "baseline")
        kwargs.setdefault("zorder", 6)
        return self.ax.text(x, y, s, fontproperties=self.fonts[weight], fontsize=size * self.scale, color=color,
                            **kwargs)

    def width(self, s, size=10.5, weight="regular") -> float:
        return TextPath((0, 0), s, size=size * self.scale, prop=self.fonts[weight]).get_extents().width / 72

    def lines(self, x, top, rows, size=10.5, leading=1.5, **kwargs) -> float:
        """Rows of text below `top`, each a string or (string, weight, color); returns the last row's baseline."""
        y = top - size * 0.8 / 72
        for row in rows:
            text, weight, color = (row, kwargs.get("weight", "regular"), kwargs.get("color", TEXT)) \
                if isinstance(row, str) else row
            self.text(x, y, text, size=size, weight=weight, color=color, ha=kwargs.get("ha", "left"))
            y -= size * leading / 72
        return y + size * leading / 72

    def card(self, x, y, w, h, accent=None, fill=CARD, edge=BORDER, radius=0.1):
        style = f"round,pad=0,rounding_size={radius}"
        self.ax.add_patch(FancyBboxPatch((x + 0.015, y - 0.03), w, h, boxstyle=style, facecolor=INK, alpha=0.05,
                                         edgecolor="none", zorder=1))
        box = FancyBboxPatch((x, y), w, h, boxstyle=style, facecolor=fill, edgecolor=edge, linewidth=1.1, zorder=2)
        self.ax.add_patch(box)
        if accent:
            band = Rectangle((x, y + h - 0.055), w, 0.055, facecolor=accent, edgecolor="none", zorder=3)
            self.ax.add_patch(band)
            band.set_clip_path(box)
        return box

    def badge(self, x, y, label, color, radius=0.13, size=9.5):
        self.ax.add_patch(Circle((x, y), radius, facecolor=color, edgecolor="none", zorder=5))
        self.text(x, y, label, size=size, weight="bold", color="white", ha="center", va="center_baseline")

    def heading(self, x, top, label, title, color, size=13.0):
        """A numbered badge and a title along a card's top edge."""
        self.badge(x + 0.3, top - 0.3, label, color)
        self.text(x + 0.52, top - 0.3, title, size=size, weight="semibold", color=INK, va="center_baseline")

    def chip(self, x, y, s, color, size=9.0, align="left", height=0.25) -> float:
        """A pill of `color` holding `s`, its left (or right) end at x and its middle at y; returns its width."""
        w = self.width(s, size, "semibold") + 0.24
        x0 = x - w if align == "right" else x
        self.ax.add_patch(FancyBboxPatch((x0, y - height / 2), w, height, facecolor=TINT[color], edgecolor=color,
                                         boxstyle=f"round,pad=0,rounding_size={height / 2}", linewidth=0.8, zorder=5))
        self.text(x0 + w / 2, y, s, size=size, weight="semibold", color=DEEP[color], ha="center", va="center_baseline")
        return w

    def arrow(self, points, color=FAINT, width=1.6, head=0.09, dashed=False):
        """A polyline through `points` ending in a filled head."""
        (x0, y0), (x1, y1) = points[-2], points[-1]
        length = math.hypot(x1 - x0, y1 - y0)
        ux, uy = (x1 - x0) / length, (y1 - y0) / length
        bx, by = x1 - ux * head, y1 - uy * head
        self.ax.plot([p[0] for p in points[:-1]] + [bx], [p[1] for p in points[:-1]] + [by], color=color,
                     linewidth=width, linestyle=(0, (3, 2.5)) if dashed else "-", solid_joinstyle="round",
                     solid_capstyle="butt", zorder=4)
        nx, ny = -uy * head * 0.6, ux * head * 0.6
        self.ax.add_patch(Polygon([(x1, y1), (bx + nx, by + ny), (bx - nx, by - ny)], closed=True, facecolor=color,
                                  edgecolor="none", zorder=4))

    def label(self, x, y, s, size=9.0, color=MUTED, **kwargs):
        """Text on a connector, cutting it with the canvas colour."""
        self.text(x, y, s, size=size, weight="medium", color=color, va="center_baseline",
                  bbox={"boxstyle": "round,pad=0.3", "facecolor": CANVAS, "edgecolor": "none"}, **kwargs)

    def sticks(self, x, y, w, h, peaks, color, width=1.8, down=False, axis=FAINT):
        """A stick spectrum: (position 0-1, height 0-1) peaks above (or below) a baseline at y."""
        sign = -1 if down else 1
        for position, height in peaks:
            self.ax.plot([x + position * w] * 2, [y, y + sign * height * h], color=color, linewidth=width,
                         solid_capstyle="butt", zorder=5)
        if axis:
            self.ax.plot([x - 0.03, x + w + 0.03], [y, y], color=axis, linewidth=1.0, zorder=5)

    def ring(self, cx, cy, r, color, sides=6, rotation=90.0, width=1.7, inner=False):
        """A regular ring (rotation 90: a vertex on top); returns its vertices."""
        points = [(cx + r * math.cos(math.radians(rotation + 360 * k / sides)),
                   cy + r * math.sin(math.radians(rotation + 360 * k / sides))) for k in range(sides)]
        self.ax.add_patch(Polygon(points, closed=True, facecolor="none", edgecolor=color, linewidth=width,
                                  joinstyle="round", zorder=5))
        if inner:
            self.ax.add_patch(Circle((cx, cy), r * 0.55, facecolor="none", edgecolor=color, linewidth=width * 0.8,
                                     zorder=5))
        return points

    def bonds(self, points, color, width=1.7):
        self.ax.plot([p[0] for p in points], [p[1] for p in points], color=color, linewidth=width,
                     solid_capstyle="round", solid_joinstyle="round", zorder=5)


QUERY = [(0.06, 0.25), (0.15, 0.55), (0.24, 0.18), (0.33, 0.8), (0.41, 0.35), (0.5, 1.0), (0.58, 0.28),
         (0.67, 0.62), (0.76, 0.2), (0.85, 0.45), (0.94, 0.3)]
SIMULATED = [(0.06, 0.15), (0.15, 0.6), (0.24, 0.1), (0.33, 0.7), (0.5, 0.9), (0.67, 0.5), (0.76, 0.32),
             (0.85, 0.4), (0.94, 0.18)]


def molecules(c: Canvas, x: float, y: float, color: str) -> None:
    """Two same-mass skeletons: a substituted benzene and a fused 6-5 ring system."""
    top = c.ring(x, y, 0.15, color, inner=True)[0]
    c.bonds([top, (top[0], top[1] + 0.1)], color)
    hexagon = c.ring(x + 0.52, y, 0.15, color)
    radius = 0.15 / (2 * math.sin(math.radians(36)))  # a pentagon sharing the hexagon's right edge
    c.ring(hexagon[5][0] + radius * math.cos(math.radians(36)), y, radius, color, sides=5, rotation=144)


def pipeline(fonts: dict[str, FontProperties], scale: float) -> Canvas:
    head, body, note, small = 14.0, 11.0, 10.5, 10.0  # sized for GitHub's ~840 px README width
    margin, gap = 0.35, 0.35
    left = (margin, 3.2)  # columns: x and width
    mid = (left[0] + left[1] + gap, 3.15)
    right = (mid[0] + mid[1] + gap, 4.7)
    width, height = right[0] + right[1] + margin, 8.7
    c = Canvas(width, height, fonts, scale)
    centre = {name: x + w / 2 for name, (x, w) in {"left": left, "mid": mid, "right": right}.items()}
    query_y, query_h = 7.2, 1.2
    row2_y, row3_y, row_h = 4.8, 2.35, 1.95
    out_y, out_h = 0.75, 1.15

    # the query (a stack of spectra) and the hidden test's mix of molecule classes
    c.card(margin, query_y, width - 2 * margin, query_h)
    for dx, dy in [(0.24, 0.2), (0.12, 0.1), (0.0, 0.0)]:
        c.card(0.6 + dx, query_y + 0.18 + dy, 1.3, 0.62, radius=0.06)
    c.sticks(0.72, query_y + 0.3, 1.06, 0.42, QUERY, SLATE, width=1.6, axis=FAINT)
    c.text(2.45, query_y + 0.85, "Query", size=head, weight="semibold", color=INK)
    c.text(2.45, query_y + 0.54, "1–16 timsTOF MS/MS spectra per molecule", size=body)
    c.text(2.45, query_y + 0.27, "400 hidden molecules · 25 guesses each", size=note, color=MUTED)
    bar_w, bar_y, bar_h = 4.9, query_y + 0.4, 0.28
    bar_x = width - margin - 0.25 - bar_w
    c.ax.plot([bar_x - 0.25] * 2, [query_y + 0.2, query_y + 1.0], color=BORDER, linewidth=1.2, zorder=5)
    c.text(bar_x, query_y + 0.85, "Hidden test mix", size=body, weight="semibold", color=INK)
    c.text(bar_x + c.width("Hidden test mix ", body, "semibold") + 0.05, query_y + 0.85, "(leaderboard probes)",
           size=note, color=MUTED)
    bar = FancyBboxPatch((bar_x, bar_y), bar_w, bar_h, boxstyle=f"round,pad=0,rounding_size={bar_h / 2}",
                         facecolor="none", edgecolor="none", zorder=5)
    c.ax.add_patch(bar)
    x = bar_x
    for share, name, color in [(0.19, "library match", TEAL), (0.40, "candidate pool", INDIGO),
                               (0.26, "PubChem only", AMBER), (0.15, "no database", GREY)]:
        segment = Rectangle((x, bar_y), share * bar_w, bar_h, facecolor=color, edgecolor=CARD, linewidth=1.5,
                            zorder=5)
        c.ax.add_patch(segment)
        segment.set_clip_path(bar)
        middle = x + share * bar_w / 2
        c.text(middle, bar_y + bar_h / 2, f"{share:.0%}", size=small, weight="semibold", color="white",
               ha="center", va="center_baseline")
        c.text(middle, query_y + 0.14, name, size=small, color=MUTED, ha="center")
        x += share * bar_w

    # 1: library match, which bypasses the candidate path
    x, w = left
    top = row2_y + row_h
    c.card(x, row2_y, w, row_h, accent=TEAL)
    c.heading(x, top, "1", "Library match", TEAL, size=head)
    c.chip(x + w - 0.15, top - 0.3, "19% of test", TEAL, size=small, align="right")
    c.lines(x + 0.22, top - 0.62, ["cosine vs 2.5M training spectra", "and a public spectral library"], size=body)
    for k in range(3):
        tx, hit = x + (w - 2 * 0.88 - 0.72) / 2 + k * 0.88, k == 1
        c.card(tx, row2_y + 0.2, 0.72, 0.45, edge=TEAL if hit else BORDER, fill=TINT[TEAL] if hit else CARD,
               radius=0.05)
        c.sticks(tx + 0.1, row2_y + 0.29, 0.52, 0.27, QUERY[::2] if hit else QUERY[k::3], TEAL if hit else "#CBD5E1",
                 width=1.3, axis=None)

    # 2: candidates by mass
    x, w = mid
    c.card(x, row2_y, w, row_h, accent=INDIGO)
    c.heading(x, top, "2", "Candidates by mass", INDIGO, size=head)
    c.lines(x + 0.22, top - 0.62, ["same-mass structures from", "PubChem and the candidate pool"], size=body)
    molecules(c, x + 0.42, row2_y + 0.44, INDIGO)
    c.chip(x + w - 0.15, row2_y + 0.62, "40% in pool", INDIGO, size=small, align="right")
    c.chip(x + w - 0.15, row2_y + 0.3, "26% PubChem only", AMBER, size=small, align="right")

    # 3: scoring into four ranked lists
    x, w = right
    c.card(x, row2_y, w, row_h, accent=INDIGO)
    c.heading(x, top, "3", "Score: four ranked lists", INDIGO, size=head)
    for k, bit in enumerate("101100101001"):
        c.ax.add_patch(Rectangle((x + w - 0.2 - (12 - k) * 0.105, top - 0.345), 0.085, 0.085,
                                 facecolor=INDIGO if bit == "1" else TINT[INDIGO],
                                 edgecolor=INDIGO if bit == "1" else "#C7D2FE", linewidth=0.6, zorder=5))
    c.lines(x + 0.22, top - 0.62, ["FPNet predicts a fingerprint from the spectrum;",
                                   "a learned prior weighs documentation, analogs, fragments"], size=note,
            color=MUTED)
    for k, (name, how, color) in enumerate([("Pool list", "FPNet + prior", INDIGO),
                                            ("PubChem tier", "FPNet", AMBER),
                                            ("Documented", "popularity", AMBER),
                                            ("v4b engine", "public ranker", GREY)]):
        mx, my = x + 0.22 + (k % 2) * 2.2, row2_y + 0.53 - (k // 2) * 0.39
        box = c.card(mx, my, 2.05, 0.32, radius=0.05)
        stripe = Rectangle((mx, my), 0.06, 0.32, facecolor=color, edgecolor="none", zorder=3)
        c.ax.add_patch(stripe)
        stripe.set_clip_path(box)
        c.text(mx + 0.17, my + 0.16, name, size=note, weight="semibold", color=INK, va="center_baseline")
        c.text(mx + 0.17 + c.width(name, note, "semibold") + 0.1, my + 0.16, how, size=small, color=MUTED,
               va="center_baseline")

    # 4: reciprocal-rank fusion
    x, w = mid
    top = row3_y + row_h
    c.card(x, row3_y, w, row_h, accent=VIOLET)
    c.heading(x, top, "4", "Rank fusion", VIOLET, size=head)
    c.ax.text(x + w / 2, row3_y + 0.93, r"$s(c)\;=\;\sum_{\ell}\;\frac{w_\ell}{k\,+\,r_\ell(c)}$", fontsize=18,
              color=INK, ha="center", va="center", math_fontfamily="cm", zorder=6)
    c.text(x + w / 2, row3_y + 0.22, "weighted reciprocal ranks of the 4 lists", size=note, color=MUTED,
           ha="center")

    # 5: isomer re-rank, the largest single gain
    x, w = right
    c.card(x, row3_y, w, row_h, accent=ROSE)
    c.heading(x, top, "5", "Isomer re-rank", ROSE, size=head)
    c.chip(x + w - 0.15, top - 0.3, "largest gain: +0.030 public", ROSE, size=small, align="right")
    c.text(x + 0.22, top - 0.72, "same-formula candidates reordered by z-scored evidence", size=note, color=MUTED)
    base = row3_y + 0.6
    c.sticks(x + 0.3, base, 1.3, 0.33, QUERY, SLATE, width=1.5, axis=FAINT)
    c.sticks(x + 0.3, base, 1.3, 0.33, SIMULATED, ROSE, width=1.5, down=True, axis=None)
    c.text(x + 0.3, base + 0.4, "measured", size=9.5, color=MUTED)
    c.text(x + 0.3, base - 0.5, "simulated", size=9.5, color=DEEP[ROSE])
    c.lines(x + 1.92, top - 0.88, [("Simulated vs measured spectra", "semibold", INK),
                                   ("ICEBERG and GLACIER", "regular", MUTED),
                                   ("Fragment explainability", "regular", TEXT),
                                   ("Fragmentation-chain consistency", "regular", TEXT),
                                   ("Chemistry vetoes", "regular", TEXT)], size=note, leading=1.38)

    # 6: placement, and the submitted top 25
    x, w = margin, right[0] + 0.5 - margin
    top = out_y + out_h
    c.card(x, out_y, w, out_h, accent=SLATE)
    c.heading(x, top, "6", "Placement", SLATE, size=head)
    cx = x + 0.22
    for text, color in [("confident library matches lead", TEAL), ("mass-error band filter", SLATE),
                        ("duplicate leads resolved by margin", SLATE)]:
        cx += c.chip(cx, out_y + 0.33, text, color, size=small, height=0.27) + 0.12
    ox = right[0] + 0.9
    ow = right[0] + right[1] - ox
    c.card(ox, out_y, ow, out_h, accent=EMERALD, fill=TINT[EMERALD], edge="#A7F3D0")
    c.text(ox + 0.22, top - 0.37, "Top 25 structures", size=head, weight="semibold", color=INK)
    c.chip(ox + ow - 0.15, top - 0.31, "Bronze medal", BRONZE, size=small, align="right")
    c.text(ox + 0.22, out_y + 0.19, "0.374", size=26, weight="bold", color=DEEP[EMERALD])
    nx = ox + 0.22 + c.width("0.374", 26, "bold") + 0.14
    c.text(nx, out_y + 0.44, "private MRR@25", size=body, weight="semibold", color=TEXT)
    c.text(nx, out_y + 0.19, "0.428 public · rank 714 of 7,275", size=note, color=MUTED)

    # connectors
    seam = mid[0] + mid[1]
    c.arrow([(centre["left"], query_y), (centre["left"], row2_y + row_h)])
    c.arrow([(centre["mid"], query_y), (centre["mid"], row2_y + row_h)])
    c.arrow([(seam, row2_y + row_h / 2), (right[0], row2_y + row_h / 2)])
    turn = row2_y - 0.25
    c.arrow([(centre["right"], row2_y), (centre["right"], turn), (centre["mid"], turn), (centre["mid"], row3_y + row_h)])
    c.label((centre["mid"] + centre["right"]) / 2, turn, "four ranked lists", size=small, ha="center")
    c.arrow([(seam, row3_y + row_h / 2), (right[0], row3_y + row_h / 2)])
    c.arrow([(right[0] + 0.25, row3_y), (right[0] + 0.25, out_y + out_h)])
    c.arrow([(centre["left"], row2_y), (centre["left"], out_y + out_h)])
    c.lines(centre["left"] + 0.2, row3_y + 1.12, ["a confident match", "leads the final list"], size=note,
            color=MUTED)
    c.arrow([(right[0] + 0.5, out_y + out_h / 2), (ox, out_y + out_h / 2)])

    # how each change was judged
    pills = ["per-class verification sets", "answers withheld by identity group", "paired bootstrap verdicts",
             "exact replay: 1,927 of 1,927"]
    title = "Judged offline:"
    total = c.width(title, note, "semibold") + 0.15 + sum(c.width(p, small, "semibold") + 0.24 + 0.12 for p in pills)
    x = (width - total) / 2
    c.text(x, 0.33, title, size=note, weight="semibold", color=MUTED, va="center_baseline")
    x += c.width(title, note, "semibold") + 0.15
    for pill in pills:
        x += c.chip(x, 0.33, pill, GREY, size=small, height=0.27) + 0.12
    return c


def lc(c: Canvas, x: float, y: float, color: str) -> None:
    xs = [x - 0.6 + 1.2 * k / 200 for k in range(201)]
    peaks = [(-0.33, 0.22, 0.05), (0.0, 0.48, 0.06), (0.3, 0.32, 0.055)]
    ys = [y + sum(h * math.exp(-((value - x - m) ** 2) / (2 * s * s)) for m, h, s in peaks) for value in xs]
    c.ax.fill_between(xs, y, ys, color=color, alpha=0.15, linewidth=0, zorder=5)
    c.ax.plot(xs, ys, color=color, linewidth=1.8, zorder=5)
    c.ax.plot([x - 0.63, x + 0.63], [y, y], color=FAINT, linewidth=1.0, zorder=5)


def ionize(c: Canvas, x: float, y: float, color: str) -> None:
    ring = c.ring(x - 0.08, y + 0.2, 0.17, color, inner=True)
    c.bonds([ring[4], (ring[4][0] + 0.12, ring[4][1] - 0.07)], color)
    c.ax.add_patch(Circle((x + 0.25, y + 0.42), 0.1, facecolor=color, edgecolor="none", zorder=6))
    c.text(x + 0.25, y + 0.42, "+", size=10, weight="bold", color="white", ha="center", va="center_baseline")


def select(c: Canvas, x: float, y: float, color: str) -> None:
    peaks = [(0.08, 0.35), (0.22, 0.6), (0.36, 0.25), (0.55, 1.0), (0.72, 0.45), (0.88, 0.3)]
    c.sticks(x - 0.6, y, 1.2, 0.48, [p for p in peaks if p[0] != 0.55], "#CBD5E1", width=1.8)
    c.sticks(x - 0.6, y, 1.2, 0.48, [(0.55, 1.0)], color, width=2.2, axis=None)
    c.ax.add_patch(FancyBboxPatch((x - 0.6 + 0.55 * 1.2 - 0.09, y - 0.03), 0.18, 0.6, facecolor="none",
                                  edgecolor=color, linewidth=1.2, linestyle=(0, (3, 2)),
                                  boxstyle="round,pad=0,rounding_size=0.04", zorder=6))


def fragment(c: Canvas, x: float, y: float, color: str) -> None:
    c.ring(x - 0.3, y + 0.2, 0.16, color, inner=True)
    pentagon = c.ring(x + 0.33, y + 0.26, 0.13, color, sides=5, rotation=18)
    c.bonds([pentagon[3], (pentagon[3][0] - 0.06, pentagon[3][1] - 0.12)], color)
    for angle in range(0, 360, 60):
        a = math.radians(angle + 15)
        c.bonds([(x + 0.02 + 0.05 * math.cos(a), y + 0.22 + 0.05 * math.sin(a)),
                 (x + 0.02 + 0.11 * math.cos(a), y + 0.22 + 0.11 * math.sin(a))], color, width=1.3)


def spectrum(c: Canvas, x: float, y: float, color: str) -> None:
    c.sticks(x - 0.6, y, 1.2, 0.5, QUERY, color, width=1.8)


def msms(fonts: dict[str, FontProperties], scale: float) -> Canvas:
    width, height = 12.2, 2.75
    c = Canvas(width, height, fonts, scale)
    steps = [("Separate", "the mixture", "Liquid chromatography", TEAL, lc),
             ("Make charged", "particles", "Ionization", INDIGO, ionize),
             ("Select an ion", "to investigate", "Precursor selection", AMBER, select),
             ("Make it", "break apart", "Fragmentation", ROSE, fragment),
             ("Measure the", "resulting ions", "MS/MS spectrum", EMERALD, spectrum)]
    gap = 0.38
    w = (width - 0.7 - gap * (len(steps) - 1)) / len(steps)
    y, h = 0.3, 2.15
    for k, (first, second, term, color, icon) in enumerate(steps):
        x = 0.35 + k * (w + gap)
        c.card(x, y, w, h, accent=color)
        c.badge(x + 0.27, y + h - 0.27, str(k + 1), color)
        icon(c, x + w / 2, y + h - 0.95, color)
        c.text(x + w / 2, y + 0.84, first, size=12, weight="semibold", color=INK, ha="center")
        c.text(x + w / 2, y + 0.61, second, size=12, weight="semibold", color=INK, ha="center")
        c.text(x + w / 2, y + 0.25, term, size=10.5, color=DEEP[color], weight="medium", ha="center")
        if k:
            c.arrow([(x - gap + 0.07, y + h / 2), (x - 0.07, y + h / 2)])
    return c


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fonts", type=Path, help="a directory holding Inter's static TTFs")
    fonts, scale = load_fonts(parser.parse_args().fonts)
    pipeline(fonts, scale).save(HERE / "pipeline.png")
    msms(fonts, scale).save(HERE / "msms.png")


if __name__ == "__main__":
    main()
