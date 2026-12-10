"""Make the table figures used in the report (labelled examples, training log, test predictions).

    python report_figures/make_report_figures.py

Reads data/raw/, data/splits/ and results/, writes PNGs next to this file.
"""
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent

HEADER_BG = "#d9d9d9"
GRID = "#bfbfbf"
GOOD_BG = "#e6f4ea"
BAD_BG = "#fce8e6"
HIGHLIGHT_BG = "#fff2cc"
LINE_H = 0.19  # inches per text line
PAD = 0.08     # inches above and below each cell's text


def draw_table(path, columns, widths, rows, row_colors=None, font=9):
    """Draw a spreadsheet-style table. widths are in characters per column.

    row_colors holds one color per row, or a list with one color per cell.
    """
    wrapped = [[textwrap.wrap(str(cell), w) or [""] for cell, w in zip(row, widths)] for row in rows]
    header = [textwrap.wrap(c, w) for c, w in zip(columns, widths)]
    heights = [max(len(c) for c in header) * LINE_H + 2 * PAD]
    heights += [max(len(c) for c in r) * LINE_H + 2 * PAD for r in wrapped]
    col_in = [w * 0.068 + 0.2 for w in widths]
    fig_w, fig_h = sum(col_in), sum(heights)

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, fig_w)
    ax.set_ylim(fig_h, 0)
    ax.axis("off")

    y = 0
    for r, (h, cells) in enumerate(zip(heights, [header] + wrapped)):
        bg = HEADER_BG if r == 0 else (row_colors[r - 1] if row_colors else "white")
        bgs = bg if isinstance(bg, list) else [bg] * len(cells)
        x = 0
        for cw, lines, bg in zip(col_in, cells, bgs):
            ax.add_patch(plt.Rectangle((x, y), cw, h, facecolor=bg, edgecolor=GRID, linewidth=0.8))
            ax.text(x + 0.1, y + PAD, "\n".join(lines), va="top", ha="left", fontsize=font,
                    fontweight="bold" if r == 0 else "normal", linespacing=1.35)
            x += cw
        y += h
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


def find(df, col, snippet):
    match = df[df[col].str.contains(snippet, regex=False, na=False)]
    assert len(match) == 1, f"{snippet!r} matched {len(match)} rows"
    return match.iloc[0]


def labelled_train_examples():
    df = pd.read_csv(ROOT / "data/raw/sheet_train.csv")
    picks = ["moisturizes your lips and keeps them soft",
             "didn't really notice a difference with this",
             "broke out in sores the morning after",
             "evens out my skin tone and gives me a luminous glow",
             "worried about the scent being to strong"]
    rows = [[r.review_text, r.label] for r in (find(df, "review_text", p) for p in picks)]
    draw_table(OUT / "train_examples.png", ["review_text", "label"], [95, 16], rows)


def labelled_test_examples():
    df = pd.read_csv(ROOT / "data/splits/test.csv")
    picks = ["so far so good! No irritation",
             "it is rich of silicones",
             "It breaks my face out and causes it to red",
             "thin texture but yet very hydrating",
             "never tried retinol so I"]
    rows = []
    for p in picks:
        r = find(df, "text", p)
        site = r.source.split("/")[2].removeprefix("www.")
        rows.append([r.collector, r.text, r.label, site])
    draw_table(OUT / "test_examples.png", ["collector", "review_text", "label", "source"],
               [9, 70, 16, 21], rows)


def baseline_training_log():
    log = pd.read_csv(ROOT / "results/baseline/epoch_log.csv")
    best = log["val_loss"].idxmin()
    cells = [[int(r.epoch), f"{r.train_loss:.4f}", f"{r.val_loss:.4f}", f"{r.val_macro_f1:.3f}",
              f"{r.val_accuracy:.3f}"] for r in log.itertuples()]
    half = (len(cells) + 1) // 2  # epochs 1-15 on the left, 16-30 on the right
    rows = [cells[i] + (cells[i + half] if i + half < len(cells) else [""] * 5) for i in range(half)]
    colors = [[HIGHLIGHT_BG if i == best else "white"] * 5 + [HIGHLIGHT_BG if i + half == best else "white"] * 5
              for i in range(half)]
    columns = ["epoch", "train loss", "val loss", "val macro-F1", "val acc."]
    draw_table(OUT / "baseline_training_log.png", columns * 2, [6, 10, 9, 12, 8] * 2, rows, colors)


def best_model_predictions():
    df = pd.read_csv(ROOT / "results/best_model/predictions.csv")
    picks = ["pigmentation really gotten better",
             "It's ok but didn't do anything on my face",
             "break out in numerous pimples",
             "I used it 4 times",
             "just a basic moisturizer",
             "mild peeling but my skin looks great",
             "got burn on my neck",
             "I am starting this week",
             "Caused pilling under makeup",
             "It stained my pillowcases"]
    rows, colors = [], []
    for p in picks:
        r = find(df, "text", p)
        ok = r.true == r.pred
        rows.append([r.text, r.true, r.pred, f"{r.confidence:.2f}", "correct" if ok else "wrong"])
        colors.append(GOOD_BG if ok else BAD_BG)
    draw_table(OUT / "best_model_test_examples.png",
               ["review (test set)", "true label", "predicted", "confidence", "result"],
               [72, 15, 15, 11, 8], rows, colors)


if __name__ == "__main__":
    labelled_train_examples()
    labelled_test_examples()
    baseline_training_log()
    best_model_predictions()
