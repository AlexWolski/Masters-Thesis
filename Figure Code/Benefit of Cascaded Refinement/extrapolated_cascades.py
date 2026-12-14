import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image


_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_NAME = "Extrapolated Cascades.png"

RESULTS = [
    (1, "Model trained with 1 cascade", 0.6188, 0.5587, 0.5570, 0.5566, 0.5563, 0.5562),
    (2, "Model trained with 2 cascades", 0.6317, 0.6634, 0.6635, 0.6635, 0.6635, 0.6636),
    (3, "Model trained with 3 cascades", 0.6319, 0.6645, 0.6667, 0.6668, 0.6668, 0.6669),
    (4, "Model trained with 4 cascades", 0.6320, 0.6718, 0.6743, 0.6750, 0.6751, 0.6751),
    (5, "Model trained with 5 cascades", 0.6344, 0.6803, 0.6865, 0.6874, 0.6877, 0.6878),
    (6, "Model trained with 6 cascades", 0.6363, 0.6808, 0.6871, 0.6878, 0.6882, 0.6883),
]

MODEL_COLORS = ["#6a4c93", "#1982c4", "#8ac926", "#ffca3a", "#ff924c", "#ff595e"]
MODEL_MARKERS = ["o", "s", "^", "D", "v", "X"]

MAX_CASCADES = 6
IOU_MIN = 0.55
IOU_MAX = 0.695

FIG_WIDTH = 5.0
FIG_HEIGHT = 3.2
DPI = 600

BACKGROUND_COLOR = "#ffffff"
INK_COLOR = "#000000"

LINE_WIDTH = 1.2
UNTRAINED_LINE_STYLE = (0, (2.5, 1.5))
MARKER_SIZE = 3.8
UNTRAINED_MARKER_EDGE_WIDTH = 0.8
AXIS_LINE_WIDTH = 0.6
X_MARGIN = 0.3
TICK_FONT_SIZE = 6
AXIS_FONT_SIZE = 6.5
LEGEND_FONT_SIZE = 6
LEGEND_COLUMNS = 3
LEGEND_HEIGHT_FRACTION = 0.105
LEGEND_HANDLE_LENGTH = 2.4
LEGEND_COLUMN_SPACING = 1.4
LAYOUT_PAD = 0.2


def plot_model(ax, trained_cascades, iou_values, color, marker):
    cascades = list(range(1, MAX_CASCADES + 1))
    ax.plot(cascades[:trained_cascades], iou_values[:trained_cascades], color=color, linewidth=LINE_WIDTH, marker=marker, markersize=MARKER_SIZE, markeredgewidth=0, zorder=3 + trained_cascades)

    if trained_cascades < MAX_CASCADES:
        ax.plot(cascades[trained_cascades - 1:], iou_values[trained_cascades - 1:], color=color, linewidth=LINE_WIDTH, linestyle=UNTRAINED_LINE_STYLE, zorder=2 + trained_cascades)
        ax.plot(cascades[trained_cascades:], iou_values[trained_cascades:], color=color, linestyle="none", marker=marker, markersize=MARKER_SIZE, markerfacecolor=BACKGROUND_COLOR, markeredgecolor=color, markeredgewidth=UNTRAINED_MARKER_EDGE_WIDTH, zorder=3 + trained_cascades)


def order_legend_by_row(handles):
    rows = len(handles) // LEGEND_COLUMNS
    ordered = []
    for column in range(LEGEND_COLUMNS):
        for row in range(rows):
            ordered.append(handles[row * LEGEND_COLUMNS + column])
    return ordered


def main():
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=DPI)
    fig.set_facecolor(BACKGROUND_COLOR)
    ax.set_facecolor(BACKGROUND_COLOR)

    handles = []
    for (trained_cascades, label, *iou_values), color, marker in zip(RESULTS, MODEL_COLORS, MODEL_MARKERS):
        plot_model(ax, trained_cascades, iou_values, color, marker)
        handles.append(Line2D([], [], color=color, linewidth=LINE_WIDTH, marker=marker, markersize=MARKER_SIZE, markeredgewidth=0, label=label))

    ax.set_xlim(1 - X_MARGIN, MAX_CASCADES + X_MARGIN)
    ax.set_ylim(IOU_MIN, IOU_MAX)
    ax.set_xticks(range(1, MAX_CASCADES + 1))
    ax.set_xlabel("Number of Cascades Run", color=INK_COLOR, fontsize=AXIS_FONT_SIZE)
    ax.set_ylabel("IoU", color=INK_COLOR, fontsize=AXIS_FONT_SIZE)
    ax.tick_params(color=INK_COLOR, labelcolor=INK_COLOR, labelsize=TICK_FONT_SIZE, width=AXIS_LINE_WIDTH)

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_COLOR)
        ax.spines[side].set_linewidth(AXIS_LINE_WIDTH)

    fig.tight_layout(pad=LAYOUT_PAD, rect=(0, LEGEND_HEIGHT_FRACTION, 1, 1))
    fig.legend(handles=order_legend_by_row(handles), frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=LEGEND_COLUMNS, fontsize=LEGEND_FONT_SIZE, labelcolor=INK_COLOR, handlelength=LEGEND_HANDLE_LENGTH, columnspacing=LEGEND_COLUMN_SPACING, borderaxespad=0)

    out_path = os.path.join(_THIS_DIR, OUTPUT_NAME)
    fig.canvas.draw()
    Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3]).save(out_path, dpi=(DPI, DPI))
    plt.close(fig)
    print("Wrote: {}".format(out_path))


if __name__ == "__main__":
    main()
