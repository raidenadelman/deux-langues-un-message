"""Chart of the four pre-registered results, from outputs/models_holdout.csv.

Usage:  .venv/bin/python -m src.chart_results
Runs no model: it only draws numbers that already exist.

Laid out like a page of Hansard: English in the left column, French in the right.
Each bar points to the language in which MPs do the thing more.
"""

from __future__ import annotations

import pandas as pd

from src.fetch import PROJECT_ROOT
from src.style import GREEN, INK, INK_2, plt

OUTPUTS = PROJECT_ROOT / "outputs"
LABELS = {"quebec": "Mention Quebec", "canadians": "Mention Canadians", "provinces": "Mention provinces",
          "attack": "Attack a rival"}
PREDICTED = {"H1": "more in French", "H2": "less in French", "H3": "more in French", "H4": "no difference"}
VERDICTS = {"supported": "supported", "inconclusive": "unclear", "wrong": "wrong"}


def signed(x: float) -> str:
    """'+8.6' or '−6.2', with a real minus sign."""
    return f"{x:+.1f}".replace("-", "−")


def draw(results: pd.DataFrame):
    """One bar per prediction. Solid = clear result, outline = unclear, thin line = 95% interval."""
    main = results[results.version == "main"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 5.6))
    fig.subplots_adjust(left=0.29, right=0.97, top=0.75, bottom=0.13)
    for i, r in main.iterrows():
        y = len(main) - 1 - i
        clear = r.rule_outcome != "inconclusive"
        ax.barh(y, r.effect, height=0.46, color=GREEN if clear else "white", edgecolor=GREEN, linewidth=1.6)
        # The interval is white where it crosses a solid bar, so both ends can be seen.
        ax.plot([r.low, r.high], [y, y], color=INK, linewidth=1.3, solid_capstyle="butt")
        if clear:
            inner = min(abs(r.low), abs(r.high)) * (1 if r.effect > 0 else -1)
            ax.plot([inner, r.effect], [y, y], color="white", linewidth=1.3, solid_capstyle="butt")
        end, side = (r.high + 0.3, "left") if r.effect > 0 else (r.low - 0.3, "right")
        ax.text(end, y, signed(r.effect), ha=side, va="center", fontsize=17, fontweight="bold")
        ax.text(-0.41, y + 0.11, LABELS[r.measure], transform=ax.get_yaxis_transform(), fontsize=14, va="center")
        ax.text(-0.41, y - 0.2, f"Predicted {PREDICTED[r.hypothesis]}: {VERDICTS[r.rule_outcome]}",
                transform=ax.get_yaxis_transform(), fontsize=9.5, color=INK_2, va="center")
    ax.set_xlim(-13.2, 13.2)
    ax.set_ylim(-0.5, len(main) - 0.4)
    ax.axvline(0, color=INK, linewidth=1)
    ax.axis("off")
    # Column heads and rule, as in the printed record.
    for x, head, sub in ((-6.6, "ENGLISH", "more often in English"), (6.6, "FRANÇAIS", "more often in French")):
        ax.text(x, 1.095, head, transform=ax.get_xaxis_transform(), ha="center", fontsize=12, fontweight="bold")
        ax.text(x, 1.035, sub, transform=ax.get_xaxis_transform(), ha="center", fontsize=9.5, color=INK_2)
    ax.plot([-13.2, 13.2], [1.01, 1.01], transform=ax.get_xaxis_transform(), color=INK, linewidth=1, clip_on=False)
    fig.text(0.012, 0.93, "What changes when the same MP switches to French", fontsize=18, fontweight="bold")
    fig.text(0.012, 0.03, "Difference in percentage points of paragraphs, 44th Parliament, "
             f"{main.mps[0]:.0f} bilingual MPs. Thin lines: 95% intervals.\n"
             "Outline: unclear, because the direction reverses within single speeches. Source: House of Commons Hansard.",
             fontsize=9, color=INK_2, linespacing=1.4)
    return fig


def main() -> None:
    fig = draw(pd.read_csv(OUTPUTS / "models_holdout.csv"))
    fig.savefig(OUTPUTS / "results_44th.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
