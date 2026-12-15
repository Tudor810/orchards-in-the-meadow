"""Figures for the paper: pipeline (Fig. 1), data flow and use of labels (Fig. 2) and rotation gains (Fig. 4).

Writes a vector PDF (LaTeX) and a 400 dpi PNG (Word) of each. Run from the repo root: python paper/figures.py paper
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(sys.argv[1])
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, RED = "#2a78d6", "#eb6834", "#1baf7a", "#c8322b"
MINUS = "−"
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 7.5, "axes.edgecolor": BASE, "pdf.fonttype": 42,
                     "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": INK2})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=400, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)


def canvas(width, height):
    """Axes in units of 0.01 in, so that box sizes and text sizes relate directly."""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100 * width)
    ax.set_ylim(0, 100 * height)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, body=(), edge=BASE, lw=0.9, fill="#fcfcfb", title_size=8.0, body_size=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=4", fc=fill, ec=edge, lw=lw))
    step_t, step_b = title_size * 1.25 / 0.72, body_size * 1.25 / 0.72
    titles = title.split("\n")
    total = step_t * len(titles) + step_b * len(body)
    top = y + h / 2 + total / 2
    for line in titles:
        ax.text(x + w / 2, top - step_t / 2, line, ha="center", va="center", fontsize=title_size, fontweight="bold", color=INK)
        top -= step_t
    for line in body:
        ax.text(x + w / 2, top - step_b / 2, line, ha="center", va="center", fontsize=body_size, color=INK2)
        top -= step_b


def arrow(ax, p, q, color=INK2, ls="-", lw=0.9, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=lw, color=color, ls=ls, shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}"))


def elbow(ax, pts, color=INK2, ls="-", lw=0.9):
    xs, ys = zip(*pts[:-1])
    ax.plot(xs, ys, color=color, ls=ls, lw=lw, solid_capstyle="butt")
    arrow(ax, pts[-2], pts[-1], color, ls, lw)


# ---------------- Fig. 1: pipeline -----------------------------------------------------------
fig, ax = canvas(6.4, 2.95)
ax.text(87, 287, "per-parcel Sentinel-2 time series", ha="center", va="center", fontsize=7.2, color=INK2)
inputs = [
    ("Parcel metadata (8)", ["area, latitude, NDVI peak", "and timing, date count"]),
    ("Phenology (15)", ["seasonal NDVI, NDRE, NDMI,", "mowing-like NDVI drops"]),
    ("Pretrained L1C networks (19)", ["MSResNet and Transformer", "logits, eight views"]),
    ("L2A network (9)", ["MSResNet logits, clear dates,", "three seeds, eight views"]),
]
mid = 155
for i, (t, b) in enumerate(inputs):
    y = 217 - i * 69
    box(ax, 2, y, 170, 60, t, b)
    arrow(ax, (174, y + 30), (203, mid + 18 - 12 * i))
box(ax, 205, 103, 130, 104, "Meta-classifier", ["XGBoost + CatBoost", "on 51 features;", "orchard weight m,", "orchard / meadow biases", "(294 settings)"])
arrow(ax, (337, mid), (355, mid))
box(ax, 357, 103, 122, 104, "Candidates", ["meta orchard score", "above a threshold that", "keeps 90% of the", "training orchards", "(out-of-fold scores)"])
arrow(ax, (481, mid), (499, mid))
box(ax, 501, 103, 136, 104, "Orchard verifier", ["binary XGBoost on", "meta scores, phenology,", "monthly means, geometry,", "neighbor predictions"], edge=ORANGE, lw=1.6)
arrow(ax, (270, 101), (270, 80))
arrow(ax, (569, 101), (569, 80))
for x, lines in ((270, ["Output 1: nine-class label", "at a chosen operating point"]),
                 (548, ["Output 2: orchard if the verifier score", "passes a threshold, otherwise the", "best non-orchard class of stage 1"])):
    for j, line in enumerate(lines):
        ax.text(x, 70 - 12.5 * j, line, ha="center", va="center", fontsize=7.2, color=INK, fontweight="bold" if j < 0 else "normal")
save(fig, "fig1_pipeline")

# ---------------- Fig. 2: data flow and use of labels ------------------------------------------
fig, ax = canvas(6.4, 4.75)
LX, LW, RX, RW = 8, 288, 358, 268
for x, w, t, s in ((LX - 6, LW + 12, "Training regions frh01–frh03", "labels used to fit every model"),
                   (RX - 6, RW + 12, "Test region frh04", "no model is fitted here")):
    ax.add_patch(FancyBboxPatch((x, 70), w, 368, boxstyle="round,pad=0,rounding_size=6", fc="#f5f5f2", ec="none"))
    ax.text(x + w / 2, 462, t, ha="center", va="center", fontsize=8.5, fontweight="bold", color=INK)
    ax.text(x + w / 2, 447, s, ha="center", va="center", fontsize=7.2, color=INK2)
rows = [382, 306, 230, 154, 78]
H = 50
left = [
    ("Series and labels", ["485,781 parcels; fixed feature formulas"]),
    ("Networks", ["pretrained L1C (BreizhCrops); L2A MSResNet,", "ten epochs, nothing selected on frh04"]),
    ("Meta-classifier", ["XGBoost + CatBoost on 51 features; network", "outputs are in-sample (tested in Section 4.6)"]),
    ("Out-of-fold meta scores → threshold τ", ["each region scored by a model of the other two;", "τ keeps 90% of the training orchards"]),
    ("Orchard verifier", ["fitted on the training candidates only", "(out-of-fold score at or above τ)"]),
]
right = [
    ("Series", ["122,708 parcels,", "same formulas"]),
    ("Network outputs", ["eight views"]),
    ("Class probabilities", ["294 decoding settings"]),
    ("Candidates", ["meta orchard score at or above τ"]),
    ("Verifier scores", ["predicted scores of neighbors, no labels"]),
]
for y, (t, b) in zip(rows, left):
    box(ax, LX, y, LW, H, t, b)
for y, (t, b) in zip(rows, right):
    box(ax, RX, y, 150, H, t, b if len(b) > 1 or len(b[0]) < 28 else [b[0][:b[0].rfind(" ", 0, 24)], b[0][b[0].rfind(" ", 0, 24) + 1:]])
for a, b in zip(rows[:-1], rows[1:]):
    arrow(ax, (LX + LW / 2, a - 1), (LX + LW / 2, b + H + 1))
    arrow(ax, (RX + 75, a - 1), (RX + 75, b + H + 1), BLUE)
for y in rows[1:]:
    arrow(ax, (LX + LW + 1, y + H / 2), (RX - 1, y + H / 2), BLUE)
ax.text((LX + LW + RX) / 2, rows[1] + H / 2 + 10, "applied", ha="center", va="center", fontsize=7.2, color=BLUE)
SX = RX + 172
box(ax, SX, rows[1], 88, H, "frh04 labels", ["kept apart"], edge=RED, lw=1.5, fill="#fdf1f0")
box(ax, SX, 192, 88, 80, "Operating\npoint", ["fold k: chosen on", "the other four", "spatial folds"])
box(ax, SX, rows[4], 88, 72, "Evaluation", ["fold k scored;", "five folds joined;", "block bootstrap"])
arrow(ax, (SX + 44, rows[1] - 1), (SX + 44, 273), RED, "--")
arrow(ax, (SX + 44, 191), (SX + 44, rows[4] + 73), BLUE)
elbow(ax, [(SX + 89, rows[1] + 25), (SX + 97, rows[1] + 25), (SX + 97, rows[4] + 36), (SX + 89, rows[4] + 36)], RED, "--")
arrow(ax, (RX + 151, rows[2] + 25), (SX - 1, rows[2] + 25), BLUE)
elbow(ax, [(RX + 151, rows[4] + 25), (RX + 161, rows[4] + 25), (RX + 161, 208), (SX - 1, 208)], BLUE)
ax.text(320, 47, "The design itself was chosen on frh04 results; it was then frozen and the whole diagram repeated with each region as\n"
        "the test region (Section 4.7), with an L1C network trained per fold in place of the pretrained ones.",
        ha="center", va="center", fontsize=7.2, color=INK2, linespacing=1.3)
ax.legend(handles=[Line2D([], [], color=INK2, lw=1.1, label="fitting, training regions only"), Line2D([], [], color=BLUE, lw=1.1, label="applied, no fitting"),
                   Line2D([], [], color=RED, lw=1.1, ls="--", label="labels of the test region")],
          loc="lower center", bbox_to_anchor=(0.5, -0.012), ncol=3, frameon=False, fontsize=7.2, handlelength=2.2)
save(fig, "fig2_dataflow")

# ---------------- Fig. 4: rotation gains (seed 42, paired block bootstrap) ----------------------
regions = ["frh01", "frh02", "frh03", "frh04"]
checks = [  # (label, colour, [(estimate, lo, hi) per region])
    (f"L2A network (B {MINUS} A)", BLUE,
     [(13.09, 9.61, 16.85), (5.04, 2.23, 8.19), (14.87, 12.45, 17.58), (11.35, 8.19, 14.62)]),
    (f"Phenology (B {MINUS} D)", AQUA,
     [(3.68, 2.64, 4.61), (2.95, 1.58, 4.51), (5.63, 4.20, 7.01), (3.73, 2.60, 4.94)]),
    (f"Verifier (C {MINUS} B)", ORANGE,
     [(4.03, 2.19, 5.86), (4.23, 0.65, 8.18), (-1.14, -3.44, 1.25), (4.01, 2.33, 5.71)]),
]
fig, ax = plt.subplots(figsize=(3.45, 2.9))
y, ticks, labels = 0.0, [], []
for name, col, rows in checks:
    ax.text(-4.6, y - 0.28, name, fontsize=7.5, fontweight="bold", color=INK, va="bottom")
    y -= 0.75
    for reg, (est, lo, hi) in zip(regions, rows):
        ax.plot([lo, hi], [y, y], color=col, lw=1.6, solid_capstyle="round", zorder=2)
        ax.plot(est, y, "o", ms=4.5, color=col, mec="white", mew=0.8, zorder=3)
        ax.text(hi + 0.35, y, f"{est:+.1f}".replace("-", MINUS), va="center", fontsize=7, color=INK2)
        ticks.append(y)
        labels.append(reg)
        y -= 0.62
    y -= 0.35
ax.axvline(0, color=INK2, lw=0.8, zorder=1)
ax.set_yticks(ticks, labels)
ax.tick_params(axis="y", length=0, labelsize=7)
ax.tick_params(axis="x", labelsize=7, length=2)
ax.set_xlim(-4.6, 20.5)
ax.set_xlabel("Gain in orchard AP (points), 95% block-bootstrap interval", fontsize=7)
ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
save(fig, "fig4_rotation")
print("ok")
