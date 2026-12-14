import os

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_NAME = "IoU by Number of Cascades.png"

RESULTS = [
    (4, (0.5238, 0.5659, 0.5651, 0.5553, 0.5603, 0.5647), (0.5083, 0.5490, 0.5620, 0.5656, 0.5643, 0.5647)),
    (8, (0.5785, 0.6032, 0.6190, 0.6409, 0.6376, 0.6427), (0.5897, 0.6277, 0.6391, 0.6439, 0.6412, 0.6427)),
    (16, (0.6201, 0.6637, 0.6689, 0.6741, 0.6903, 0.6886), (0.6368, 0.6829, 0.6901, 0.6873, 0.6916, 0.6886)),
]

PANEL_TITLE = "{} Primitives per Cascade"

SEPARATE_LABEL = "Separate models trained on each number of cascades"
SEPARATE_COLOR = "#eb6834"
SEPARATE_MARKER = "o"

ONE_MODEL_LABEL = "Single model trained on 6 cascades"
ONE_MODEL_COLOR = "#2a78d6"
ONE_MODEL_MARKER = "X"

MAX_CASCADES = 6

FIG_WIDTH = 6.0
FIG_HEIGHT = 1.8
DPI = 600

BACKGROUND_COLOR = "#ffffff"
INK_COLOR = "#000000"

LINE_WIDTH = 1.2
MARKER_SIZE = 3.5
AXIS_LINE_WIDTH = 0.6
X_MARGIN = 0.3
TICK_FONT_SIZE = 6
AXIS_FONT_SIZE = 6.5
LEGEND_FONT_SIZE = 6
LEGEND_COLUMNS = 2
LEGEND_HEIGHT_FRACTION = 0.105
LEGEND_HANDLE_LENGTH = 2.2
LEGEND_COLUMN_SPACING = 2.0
LAYOUT_PAD = 0.2
PANEL_GAP = 1.0


def plot_panel(ax, prims, separate_iou, one_model_iou):
    cascades = list(range(1, MAX_CASCADES + 1))

    ax.set_facecolor(BACKGROUND_COLOR)
    ax.plot(cascades, separate_iou, color=SEPARATE_COLOR, linewidth=LINE_WIDTH, marker=SEPARATE_MARKER, markersize=MARKER_SIZE, markeredgewidth=0, label=SEPARATE_LABEL, zorder=3)
    ax.plot(cascades, one_model_iou, color=ONE_MODEL_COLOR, linewidth=LINE_WIDTH, marker=ONE_MODEL_MARKER, markersize=MARKER_SIZE, markeredgewidth=0, label=ONE_MODEL_LABEL, zorder=3)

    ax.set_title(PANEL_TITLE.format(prims), color=INK_COLOR, fontsize=AXIS_FONT_SIZE)
    ax.set_xlim(1 - X_MARGIN, MAX_CASCADES + X_MARGIN)
    ax.set_xticks(cascades)
    ax.set_xlabel("Number of Cascades", color=INK_COLOR, fontsize=AXIS_FONT_SIZE)
    ax.tick_params(color=INK_COLOR, labelcolor=INK_COLOR, labelsize=TICK_FONT_SIZE, width=AXIS_LINE_WIDTH)

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_COLOR)
        ax.spines[side].set_linewidth(AXIS_LINE_WIDTH)


def main():
    fig, axes = plt.subplots(1, len(RESULTS), figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=DPI, sharey=True)
    fig.set_facecolor(BACKGROUND_COLOR)

    for ax, (prims, separate_iou, one_model_iou) in zip(axes, RESULTS):
        plot_panel(ax, prims, separate_iou, one_model_iou)

    axes[0].set_ylabel("IoU", color=INK_COLOR, fontsize=AXIS_FONT_SIZE)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(pad=LAYOUT_PAD, w_pad=PANEL_GAP, rect=(0, LEGEND_HEIGHT_FRACTION, 1, 1))
    fig.legend(handles, labels, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=LEGEND_COLUMNS, fontsize=LEGEND_FONT_SIZE, labelcolor=INK_COLOR, handlelength=LEGEND_HANDLE_LENGTH, columnspacing=LEGEND_COLUMN_SPACING, borderaxespad=0)

    out_path = os.path.join(_THIS_DIR, OUTPUT_NAME)
    fig.canvas.draw()
    Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3]).save(out_path, dpi=(DPI, DPI))
    plt.close(fig)
    print("Wrote: {}".format(out_path))


if __name__ == "__main__":
    main()
