"""Draw the three figures of the paper as PDF files (IEEE column width, readable in grey).

Run:  ../.venv/bin/python -I make_figures.py   (from the paper folder)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
WIDTH = 3.45  # inches, one IEEE column
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def board():
    """Lichess puzzle 0KIHp after the opponent's move: 1. Qd3+ Kg7 2. Qxa6."""
    placement = "8/p4p2/r4nkp/8/P2Q1R2/6P1/q5PK/8"
    glyph = dict(zip("KQRBNPkqrbnp", "♔♕♖♗♘♙♚♛♜♝♞♟"))
    fig, ax = plt.subplots(figsize=(WIDTH * 0.82, WIDTH * 0.82))
    for file in range(8):
        for rank in range(8):
            if (file + rank) % 2 == 0:
                ax.add_patch(Rectangle((file, rank), 1, 1, color="0.82", lw=0))
    for row, text in enumerate(placement.split("/")):
        file = 0
        for char in text:
            if char.isdigit():
                file += int(char)
            else:
                ax.text(file + 0.5, 7 - row + 0.47, glyph[char], ha="center", va="center",
                        fontsize=19, zorder=3)
                file += 1
    queen, target, king, rook = (3.5, 3.5), (3.5, 2.5), (6.5, 5.5), (0.5, 5.5)
    arrow = {"arrowstyle": "-|>", "color": "0.25", "lw": 1.6, "shrinkA": 9, "shrinkB": 0}
    ax.annotate("", xy=target, xytext=queen, arrowprops=arrow, zorder=2)
    for end in (king, rook):
        short = [target[i] + (end[i] - target[i]) * 0.8 for i in (0, 1)]
        ax.plot([target[0], short[0]], [target[1], short[1]], ls=(0, (3, 2)), color="0.25",
                lw=1.3, zorder=2)
    ax.add_patch(Rectangle((0, 0), 8, 8, fill=False, lw=0.8))
    ax.set(xlim=(0, 8), ylim=(0, 8), aspect="equal")
    ax.set_xticks([i + 0.5 for i in range(8)], list("abcdefgh"))
    ax.set_yticks([i + 0.5 for i in range(8)], [str(i) for i in range(1, 9)])
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    save(fig, "example")


def method():
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    ax.set(xlim=(0, 100), ylim=(0, 84))
    ax.axis("off")

    def box(x, y, w, h, text, strong=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5",
                                    fc="0.88" if strong else "white", ec="0.2", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.6,
                linespacing=1.3)

    def path(points, head=True):
        xs, ys = zip(*points)
        ax.plot(xs[:-1] if head else xs, ys[:-1] if head else ys, color="0.3", lw=0.7)
        if head:
            ax.annotate("", xy=points[-1], xytext=points[-2],
                        arrowprops={"arrowstyle": "-|>", "color": "0.3", "lw": 0.7,
                                    "shrinkA": 0, "shrinkB": 0, "mutation_scale": 6})

    box(14, 75, 72, 8, "Puzzle: position and solution moves")
    box(10, 55, 36, 11, "202 features\n(our own code)")
    box(58, 55, 36, 11, "Board and moves\n(plus the features)")
    box(0, 30, 23, 12, "LightGBM\ntrees, 0.06")
    box(25.7, 30, 23, 12, "Five plain\nnets, 0.08")
    box(51.3, 30, 23, 12, "Two board\nnets, 0.26")
    box(77, 30, 23, 12, "Two graph\nnets, 0.60")
    box(27, 13, 46, 8, "Weighted average", strong=True)
    box(33, 0, 34, 7, "Predicted rating")
    path([(50, 75), (50, 71), (28, 71), (28, 66)])
    path([(50, 71), (76, 71), (76, 66)])
    path([(28, 55), (28, 49), (11.5, 49), (11.5, 42)])
    path([(28, 49), (37.2, 49), (37.2, 42)])
    path([(76, 55), (76, 49), (62.8, 49), (62.8, 42)])
    path([(76, 49), (88.5, 49), (88.5, 42)])
    path([(11.5, 30), (11.5, 26), (88.5, 26), (88.5, 30)], head=False)
    path([(37.2, 30), (37.2, 26)], head=False)
    path([(62.8, 30), (62.8, 26)], head=False)
    path([(50, 26), (50, 21)])
    path([(50, 13), (50, 7)])
    save(fig, "method")


def lengths():
    labels = ["1", "2", "3", "4 or more"]
    hidden, tempting = [1.0, 24.0, 39.7, 41.4], [9.1, 9.6, 7.7, 3.3]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.1))
    for offset, values, color, label in (
            (-0.2, hidden, "0.25", "Later play hidden, length kept"),
            (0.2, tempting, "0.72", "Tempting-move features removed")):
        bars = ax.bar([i + offset for i in range(4)], values, 0.38, color=color, label=label)
        ax.bar_label(bars, fmt="+%.1f", fontsize=6.3, padding=1)
    ax.set_xticks(range(4), labels)
    ax.set_xlabel("Solver moves in the puzzle")
    ax.set_ylabel("Rise in MAE (rating points)")
    ax.set_ylim(0, 62)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "lengths")


if __name__ == "__main__":
    board()
    method()
    lengths()
