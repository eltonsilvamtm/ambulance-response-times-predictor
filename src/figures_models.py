"""Figures for Student C's results (outputs/figures/c*_*.png).

Reads the CSV tables written by 06_models_evaluation.py and the predictions table in data/dfb.sqlite.
Every figure footer names the run_id it was drawn from.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from model_common import config, engine  # noqa: E402

# categorical slots in fixed order (validated default palette); one series -> slot 1
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY = "#8a8a8a"
INK, INK2 = "#1f1f1f", "#5c5c5c"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 300,
    "lines.linewidth": 2,
})


def tab(name):
    return pd.read_csv(config.TAB_DIR / f"{name}.csv")


def save(fig, name, run_ids):
    ids = sorted(set(map(str, run_ids)))
    label = ids[0] if len(ids) == 1 else f"{ids[0]} … {ids[-1]}"
    fig.text(0.99, -0.02, f"run {label}", ha="right", va="top", fontsize=6, color=INK2)
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIG_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path.relative_to(config.ROOT)}")


def bar_labels(ax, bars, fmt="{:.3f}", horizontal=False):
    for b in bars:
        if horizontal:
            ax.text(b.get_width(), b.get_y() + b.get_height() / 2, " " + fmt.format(b.get_width()),
                    va="center", ha="left", fontsize=7, color=INK)
        else:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(b.get_height()),
                    va="bottom", ha="center", fontsize=7, color=INK)


def fig_roc():
    res = tab("model_results")
    res = res[res["eval_year"] == config.TEST_YEAR]
    preds = pd.read_sql("SELECT run_id, y, score FROM predictions", engine())
    fig, ax = plt.subplots(figsize=(3.5, 3.3))
    for (_, r), color in zip(res.iterrows(), [GREY, ORANGE, BLUE]):
        p = preds[preds["run_id"] == r["run_id"]]
        fpr, tpr, _ = roc_curve(p["y"], p["score"])
        ax.plot(fpr, tpr, color=color, label=f"{r['model'].split(':')[0].split(',')[0]}  AUC {r['auc']:.3f}")
    ax.plot([0, 1], [0, 1], color="#cfcfcf", lw=1, ls="--")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1),
           title=f"ROC on the {config.TEST_YEAR} test year")
    ax.legend(loc="lower right", fontsize=7)
    save(fig, "c1_roc_test", res["run_id"])


def fig_ablation():
    add, drop = tab("ablation_add_group"), tab("ablation_drop_group")
    # one IEEE column wide (3.5 in): the two panels are stacked
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.5, 4.8), sharex=False)
    labels = ["+ " + g if i else g for i, g in enumerate(add["added_group"])]
    y = np.arange(len(add))[::-1]                      # first step at the top
    bars = a1.barh(y, add["auc"] - 0.5, left=0.5, color=BLUE, height=0.65)
    for b, v in zip(bars, add["auc"]):
        a1.text(v, b.get_y() + b.get_height() / 2, f" {v:.3f}", va="center", fontsize=7, color=INK)
    a1.set_yticks(y, labels)
    a1.set(xlim=(0.5, 0.9), xlabel=f"AUC, {config.TEST_YEAR}", title="Adding groups one at a time")
    d = drop.sort_values("auc_loss")
    bars = a2.barh(d["dropped_group"], d["auc_loss"].clip(lower=0), color=BLUE, height=0.65)
    for b, v in zip(bars, d["auc_loss"]):
        a2.text(max(v, 0), b.get_y() + b.get_height() / 2, f" {v:.3f}" if abs(v) >= 0.001 else " <0.001",
                va="center", fontsize=7, color=INK)
    a2.set(xlabel="AUC lost when the group is removed", title="Removing one group from the full set")
    a2.set_xlim(0, max(d["auc_loss"].max() * 1.3, 0.01))
    for ax in (a1, a2):
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    save(fig, "c2_ablation", list(add["run_id"]) + list(drop["run_id"]))


def fig_calibration():
    cal = tab("calibration")
    fig, ax = plt.subplots(figsize=(3.5, 3.3))
    ax.plot([0, 1], [0, 1], color="#cfcfcf", lw=1, ls="--", label="perfect calibration")
    ax.plot(cal["mean_pred"], cal["observed_rate"], color=BLUE, marker="o", ms=5,
            markeredgecolor="white", markeredgewidth=1.5, label="LightGBM")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed share over 60 min",
           xlim=(0, 1), ylim=(0, 1), title=f"Calibration, {config.TEST_YEAR} (10 bins)")
    ax.legend(loc="upper left", fontsize=7)
    save(fig, "c3_calibration", cal["run_id"])


def fig_subgroups():
    sg = tab("subgroups")
    order = ["E", "D", "C", "B", "A", "O", "unknown"]
    # one IEEE column wide: priority and hour side by side on top, stations as horizontal bars below
    fig = plt.figure(figsize=(3.5, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.75], width_ratios=[0.85, 1])
    a_pri, a_hour, a_st = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    sel = lambda gt: sg[(sg["group_type"] == gt) & sg["auc"].notna()].copy()

    d = sel("priority")
    d = d.assign(k=d["group"].map({g: i for i, g in enumerate(order)})).sort_values("k")
    a_pri.bar(range(len(d)), d["auc"], color=BLUE, width=0.7)
    a_pri.set_xticks(range(len(d)), d["group"], fontsize=7)
    a_pri.set(ylim=(0.5, 1.0), title="By priority", ylabel=f"AUC, {config.TEST_YEAR}")

    d = sel("hour (3 h)")
    a_hour.bar(range(len(d)), d["auc"], color=BLUE, width=0.7)
    a_hour.set_xticks(range(len(d)), [g[:2] if k % 2 == 0 else "" for k, g in enumerate(d["group"])], fontsize=7)
    a_hour.set(ylim=(0.5, 1.0), title="By hour (3-hour bands)", xlabel="band starting at")

    d = sel("station").sort_values("auc")
    bars = a_st.barh(d["group"], d["auc"], color=BLUE, height=0.7)
    bar_labels(a_st, bars, "{:.2f}", horizontal=True)
    a_st.set(xlim=(0.5, 0.92), title="By station area", xlabel=f"AUC, {config.TEST_YEAR}")
    a_st.tick_params(axis="y", labelsize=7)
    a_st.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "c4_subgroups", sg["run_id"])


def fig_drift():
    dr = tab("drift_test")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.5, 5.0))
    labels = [w.replace(" (", "\n(") for w in dr["train_window"]]
    bars = a1.bar(range(len(dr)), dr["auc"], color=BLUE, width=0.6)
    bar_labels(a1, bars)
    a1.set_xticks(range(len(dr)), labels, fontsize=7)
    a1.set(ylim=(0.5, 0.9), ylabel=f"AUC, {config.TEST_YEAR}", title="Ranking: AUC by training window")
    x = np.arange(len(dr))
    b1 = a2.bar(x - 0.18, dr["test_mean_pred"], 0.34, color=BLUE, label="mean predicted")
    b2 = a2.bar(x + 0.18, dr["test_pos_rate"], 0.34, color=ORANGE, label="observed")
    bar_labels(a2, b1, "{:.1%}")
    bar_labels(a2, b2, "{:.1%}")
    a2.set_xticks(x, labels, fontsize=7)
    a2.set(ylabel=f"Share over 60 min, {config.TEST_YEAR}", title="Level: predicted against observed")
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a2.set_ylim(0, dr[["test_mean_pred", "test_pos_rate"]].to_numpy().max() * 1.25)
    a2.legend(loc="upper left", fontsize=7, ncol=2)
    fig.tight_layout()
    save(fig, "c5_drift", dr["run_id"])


def fig_shap():
    grp, feat = tab("shap_groups"), tab("shap_features")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.5, 5.6), gridspec_kw={"height_ratios": [0.8, 1.2]})
    g = grp.sort_values("share")
    bars = a1.barh(g["group"], g["share"], color=BLUE, height=0.65)
    bar_labels(a1, bars, "{:.0%}", horizontal=True)
    a1.set(xlabel="Share of mean |SHAP|", title="Contribution by feature group")
    a1.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a1.set_xlim(0, g["share"].max() * 1.25)
    f = feat.head(12).iloc[::-1]
    a2.barh(f["feature"], f["mean_abs_shap"], color=BLUE, height=0.65)
    a2.set(xlabel="Mean |SHAP| (log-odds)", title="Top 12 features")
    a2.tick_params(axis="y", labelsize=7)
    for ax in (a1, a2):
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "c6_shap", grp["run_id"])


def fig_thresholds():
    th = tab("threshold_sensitivity")
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    x = np.arange(len(th))
    b1 = ax.bar(x - 0.18, th["baseline_auc"], 0.34, color=GREY, label="Baseline 1 (priority)")
    b2 = ax.bar(x + 0.18, th["lgbm_auc"], 0.34, color=BLUE, label="LightGBM")
    bar_labels(ax, b1, "{:.2f}")
    bar_labels(ax, b2, "{:.2f}")
    ax.set_xticks(x, [f"> {m} min\n({r:.0%} of calls)" for m, r in zip(th["long_wait_min"], th["test_pos_rate"])],
                  fontsize=7)
    ax.set(ylim=(0.5, 0.95), ylabel=f"AUC, {config.TEST_YEAR}", title="Definition of a long wait")
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    save(fig, "c7_threshold_sensitivity", list(th["run_id"]) + list(th["baseline_run_id"]))


def main():
    for f in [fig_roc, fig_ablation, fig_calibration, fig_subgroups, fig_drift, fig_shap, fig_thresholds]:
        f()


if __name__ == "__main__":
    main()
