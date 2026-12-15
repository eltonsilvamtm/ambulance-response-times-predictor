"""Student B's figures. Reads only outputs/tables written by 03_clean.py.

  fig04_missing_stamps.png   share of calls with no stamp, by stage and year
  fig05_backward_steps.png   backward steps in the time-of-day stamps
  fig1_backward_steps.png    the same evidence at IEEE column width (report Fig. 1)
  fig2_pipeline.png          processing-flow diagram (report Fig. 2)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyBboxPatch

from common import banner, config, finish, log

TABLES_DIR = config.TAB_DIR
COLOURS = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
     "purple": "#CC79A7", "grey": "#666666", "sky": "#56B4E9"}
SCREEN = {"figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False,
          "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
          "font.size": 10, "axes.titlesize": 11}
# IEEE single column: 3.5 inches wide, small serif type
REPORT = {"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
          "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.spines.top": False,
          "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
          "font.family": "DejaVu Serif", "savefig.dpi": 300, "lines.linewidth": 1.1,
          "lines.markersize": 3}
COLUMN_WIDTH_IN = 3.5


def save(fig, name, tight=True):
    """Save a figure to outputs/figures and close it.

    Args:
        fig: matplotlib figure.
        name: file name inside outputs/figures.
        tight: apply tight_layout before saving.

    Returns:
        None.
    """
    if tight:
        fig.tight_layout()
    fig.savefig(config.FIG_DIR / name, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    log(f"Figure saved: outputs/figures/{name}")


def backward_totals():
    """Total backward steps per size band, over all stages.

    Args:
        None. Reads outputs/tables/dq_backward_steps.csv.

    Returns:
        Series indexed by size band ("<3 min" ... "23-24 h") with stamp counts.
    """
    steps = pd.read_csv(TABLES_DIR / "dq_backward_steps.csv")
    return steps.drop(columns=["stage", "stamps_present", "earlier_than_previous_stage"]).sum()


def fig_missing_stamps():
    """Heat map of ambulance calls with no stamp, by stage and year.

    A blank cell means the column was not published that year.

    Args:
        None. Reads outputs/tables/dq_missing_stamps_share_by_year.csv.

    Returns:
        None.

    Writes:
        outputs/figures/fig04_missing_stamps.png.
    """
    missing_share = pd.read_csv(TABLES_DIR / "dq_missing_stamps_share_by_year.csv")
    missing_share = missing_share[missing_share.service == "ambulance"].set_index("year")[
        ["toc", "ord", "mob", "ia", "ls", "ah", "mav", "cd"]]
    missing_share.columns = [column.upper() for column in missing_share.columns]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.heatmap(missing_share * 100, annot=True, fmt=".0f", cmap="Blues",
                cbar_kws={"label": "% of calls with no stamp"}, ax=ax, mask=missing_share.isna())
    ax.set_title("Missing time stamps, ambulance calls (blank = column not published)"); ax.set_ylabel("")
    save(fig, "fig04_missing_stamps.png")


def fig_backward_steps():
    """Bar chart of backward steps in the time-of-day stamps.

    Orange bars are stamps recorded out of order, blue bars are incidents that
    ran past midnight; the dotted line marks the six-hour threshold.

    Args:
        None. Uses backward_totals().

    Returns:
        None.

    Writes:
        outputs/figures/fig05_backward_steps.png.
    """
    totals = backward_totals()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(totals.index, totals.values, color=[COLOURS["orange"]] * 4 + [COLOURS["blue"]] * 5)
    ax.set_yscale("log"); ax.set_ylabel("stamps (log scale)")
    ax.set_xlabel("how much earlier than the previous stage the time of day is")
    ax.set_title("Backward steps in the time-of-day stamps: two separate groups\n"
                 "orange = recorded out of order, blue = incident ran past midnight")
    ax.axvline(3.5, color=COLOURS["grey"], ls=":")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    save(fig, "fig05_backward_steps.png")


def fig_backward_steps_report():
    """The backward-steps chart at IEEE column width (report Fig. 1).

    Args:
        None. Uses backward_totals().

    Returns:
        None.

    Writes:
        outputs/figures/fig1_backward_steps.png.
    """
    totals = backward_totals()
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.1))
    ax.bar(range(len(totals)), totals.values, color=[COLOURS["orange"]] * 4 + [COLOURS["blue"]] * 5)
    ax.set_yscale("log"); ax.set_ylabel("stamps (log scale)")
    ax.set_xticks(range(len(totals))); ax.set_xticklabels(totals.index, rotation=40, ha="right")
    ax.set_xlabel("how far the time of day steps back from the previous stage")
    ax.axvline(3.5, color=COLOURS["grey"], ls=":")
    ax.text(1.5, totals.max() * 0.6, "out of order", ha="center", color=COLOURS["orange"])
    ax.text(5.2, totals.max() * 0.6, "past midnight", ha="center", color=COLOURS["blue"])
    save(fig, "fig1_backward_steps.png", tight=False)


def fig_pipeline():
    """Processing-flow diagram of the whole project (report Fig. 2).

    Shows file names only; what each script does is described in the report text.
    Drawn from fixed coordinates; needs no data.

    Args:
        None.

    Returns:
        None.

    Writes:
        outputs/figures/fig2_pipeline.png.
    """
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 4.6))
    ax.set_xlim(0, 100); ax.set_ylim(-6, 132); ax.axis("off")
    FILL = {"script": "#D6E9F8", "data": "#E3F4E3", "out": "#F3E3F0"}

    def box(left, bottom, width, height, text, kind, font_size=6.2):
        """Draw one rounded, labelled box on the diagram.

        Args:
            left, bottom: lower-left corner.
            width, height: width and height.
            text: label, centred in the box.
            kind: "script", "data" or "out"; sets the fill colour.
            font_size: font size.

        Returns:
            None.
        """
        ax.add_patch(FancyBboxPatch((left, bottom), width, height,
                                    boxstyle="round,pad=0.4,rounding_size=1.5",
                                    fc=FILL[kind], ec="#444444", lw=0.6))
        ax.text(left + width / 2, bottom + height / 2, text, ha="center", va="center",
                fontsize=font_size, family="monospace")

    def arrow(start_x, start_y, end_x, end_y):
        """Draw an arrow on the diagram from (start_x, start_y) to (end_x, end_y).

        Args:
            start_x, start_y: start point.
            end_x, end_y: end point (arrow head).

        Returns:
            None.
        """
        ax.annotate("", xy=(end_x, end_y), xytext=(start_x, start_y),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#333333", shrinkA=0, shrinkB=0))

    box_height = 8
    box(1, 122, 98, box_height, "run.py   (settings: config.py)", "data")
    arrow(30, 121.5, 30, 116)
    box(10, 107, 40, box_height, "01_acquire.py", "script")
    arrow(30, 106.5, 30, 101)
    box(10, 92, 40, box_height, "02_ingest.py", "script")
    arrow(30, 91.5, 30, 86)
    box(10, 77, 40, box_height, "03_clean.py", "script")
    box(58, 77, 41, box_height, "tests/test_rollover.py", "out", 5.6)
    arrow(58, 81, 50.6, 81)
    arrow(30, 76.5, 30, 71)
    box(10, 62, 40, box_height, "04_features.py", "script")
    arrow(22, 61.5, 22, 56); arrow(50.6, 66, 66, 56)
    box(1, 47, 44, box_height, "05_data_analysis.py", "script")
    box(49, 47, 50, box_height, "06_models_evaluation.py", "script")
    arrow(15, 46.5, 15, 41); arrow(85, 46.5, 85, 41)
    box(1, 32, 28.5, box_height, "figures_trends.py", "script", 4.9)
    box(31.5, 32, 37, box_height, "figures_data_quality.py", "script", 4.9)
    box(70.5, 32, 28.5, box_height, "figures_models.py", "script", 4.9)
    arrow(50, 31.5, 50, 26)
    box(1, 17, 98, box_height, "check_consistency.py", "out")
    box(1, 2, 98, box_height, "data/dfb.sqlite   outputs/tables/   outputs/figures/", "data", 5.8)
    for position, (kind, label) in enumerate([("script", "script"), ("out", "test or check"),
                                              ("data", "runner, settings, storage")]):
        ax.add_patch(FancyBboxPatch((2 + position * 30, -5), 4, 2.6, boxstyle="round,pad=0.2",
                                    fc=FILL[kind], ec="#444444", lw=0.5))
        ax.text(8 + position * 30, -3.7, label, va="center", fontsize=5.4)
    save(fig, "fig2_pipeline.png", tight=False)


def main():
    """Draw all four figures, each with its own style set.

    Args:
        None.

    Returns:
        None.

    Writes:
        The four PNG files in outputs/figures.
    """
    banner("STUDENT B - DATA-QUALITY FIGURES")
    with plt.rc_context(SCREEN):
        fig_missing_stamps()
        fig_backward_steps()
    with plt.rc_context(REPORT):
        fig_backward_steps_report()
        fig_pipeline()
    finish("FIGURES COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
