"""Common style of the paper figures: IEEE column widths, Helvetica text and math, saturated ("pure") colors.

Color follows the entity in every figure:
    BLUE     event-aware gradients and the designs they lead to (proposed)
    RED      gradients without event terms
    BLACK    finite differences, initial designs and physical references
    GREEN    derivative-free solver, inertia design
    MAGENTA  robust designs (proposed), third category
The five hues differ also in line style and marker, so that no identity rests on color alone (checked for the common forms
of color-vision deficiency).
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, RED, BLACK, GREEN, MAGENTA = "#0000FF", "#FF0000", "#000000", "#009900", "#FF00FF"
GRAY, LIGHT, SHADE = "#555555", "#DDDDDD", "#EEEEEE"
W1, W2 = 3.5, 7.16                       # IEEE single and double column widths (in)

PREAMBLE = (r"\usepackage[T1]{fontenc}\usepackage{amsmath}\usepackage[helvet]{sfmath}\usepackage{textcomp}"
            r"\DeclareMathSizes{7.5}{7.5}{5.6}{4.6}\DeclareMathSizes{6.8}{6.8}{5.2}{4.4}\DeclareMathSizes{6.6}{6.6}{5.2}{4.4}"
            r"\DeclareMathSizes{6}{6}{5}{4.4}\DeclareMathSizes{6.2}{6.2}{5}{4.4}\DeclareMathSizes{6.4}{6.4}{5}{4.4}")


def use(out):
    """Set the style and create the output directory <out>/figs."""
    os.makedirs(f"{out}/figs", exist_ok=True)
    plt.rcParams.update({
        "text.usetex": True, "text.latex.preamble": PREAMBLE, "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica"], "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5,
        "legend.fontsize": 6.8, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
        "axes.linewidth": 0.6, "lines.linewidth": 1.4, "lines.solid_capstyle": "round", "lines.dash_capstyle": "round",
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.direction": "out", "ytick.direction": "out", "axes.labelpad": 2.5, "xtick.major.pad": 2, "ytick.major.pad": 2,
        "axes.grid": True, "grid.color": LIGHT, "grid.linewidth": 0.4, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.handlelength": 2.0, "legend.handletextpad": 0.5, "legend.labelspacing": 0.3,
        "legend.borderaxespad": 0.2, "legend.columnspacing": 1.2,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.01, "figure.dpi": 200,
    })
    return plt


def tag(ax, s, title=None, x=0.0, y=1.03):
    """Panel letter in bold, followed by a short title that says what the panel shows."""
    t = r"\textbf{(%s)}" % s + (r"~~" + title if title else "")
    ax.text(x, y, t, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5)


def note(ax, x, y, s, color=GRAY, **k):
    k.setdefault("fontsize", 6.6)
    return ax.text(x, y, s, color=color, **k)
