"""One look for every chart: House of Commons green, black and grey, one serif typeface."""

import matplotlib

matplotlib.use("Agg")  # write files, no window
import matplotlib.pyplot as plt

GREEN = "#1f5c3d"      # the Commons colour: always the thing being measured
INK, INK_2, RULE = "#111111", "#555555", "#b5b5b5"

# The first typeface installed is used, so charts can differ slightly between computers.
plt.rcParams.update({"font.family": ["Charter", "Georgia", "DejaVu Serif"], "text.color": INK,
                     "axes.edgecolor": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.facecolor": "white"})


def percent(x: float) -> str:
    return f"{x:.0%}"
