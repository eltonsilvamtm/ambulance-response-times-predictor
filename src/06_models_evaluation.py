"""Step 6: baselines, LightGBM and every experiment of the evaluation.

Reads   incidents + incident_features (Student B's hand-over, copied to data/dfb.sqlite)
Writes  tables model_runs, predictions, model_feature_importance in data/dfb.sqlite
        outputs/tables/*.csv (one file per experiment)
        outputs/models/lgbm_main.txt (the final model)

Target: 1 if the wait from call received to arrival at scene is over LONG_WAIT_MIN (60) minutes.
Split by year: train 2016-2023, tune 2024, test 2025. The test year is used only for reporting.
Every number written carries a run_id that is also a row in model_runs.

Usage: python src/06_models_evaluation.py [--quick]   (--quick trains on 20% of the training years, for testing)
"""
import argparse
import json
import time
from datetime import datetime

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, precision_recall_curve,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from model_common import (ALL_FEATURES, CATEGORICAL, FEATURE_GROUPS, config, engine, load_calls,
                    save_table, set_seed, split, target)

BATCH = datetime.now().strftime("%Y%m%d-%H%M")
RUNS = []           # one dict per evaluated model, written to model_runs
PREDICTIONS = []    # test-year scores of the headline models, written to predictions
QUICK = False


# --------------------------------------------------------------------------- helpers
def years_label(years):
    years = sorted(years)
    return f"{years[0]}-{years[-1]}" if len(years) > 1 else str(years[0])


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.nanargmax(f1[:-1])])


def scores(y, p, thr=None):
    out = dict(n=len(y), pos_rate=float(y.mean()), mean_pred=float(p.mean()),
               auc=float(roc_auc_score(y, p)), avg_precision=float(average_precision_score(y, p)),
               brier=float(brier_score_loss(y, p)))
    if thr is not None:
        alert = p >= thr
        tp = int((alert & (y == 1)).sum())
        out.update(threshold=thr, alert_rate=float(alert.mean()),
                   precision=tp / max(int(alert.sum()), 1), recall=tp / max(int(y.sum()), 1))
    # precision among the 10% of calls with the highest score: a fixed alert budget
    top = p >= np.quantile(p, 0.9)
    out["precision_top10"] = float(y[top].mean())
    return out


def record(experiment, model, train_years, eval_year, y, p, *, features, params=None, thr=None,
           n_train=None, target_min=None, cap_min="default", note="", keep=None):
    run_id = f"{BATCH}-{len(RUNS) + 1:03d}"
    s = scores(y, p, thr)
    RUNS.append(dict(
        run_id=run_id, batch=BATCH, created_at=datetime.now().isoformat(timespec="seconds"),
        experiment=experiment, model=model, train_years=years_label(train_years),
        eval_year=eval_year, target_min=target_min or config.LONG_WAIT_MIN,
        cap_min=config.WAIT_CAP_MIN if cap_min == "default" else cap_min,
        n_train=n_train, n_features=len(features), features=",".join(features),
        params=json.dumps(params or {}), quick=int(QUICK), note=note, **s))
    if keep is not None:
        PREDICTIONS.append(pd.DataFrame({"run_id": run_id, "incident_id": keep["incident_id"].to_numpy(),
                                         "y": y, "score": p}))
    print(f"  [{run_id}] {experiment:<22} {model:<34} eval {eval_year}  AUC {s['auc']:.3f}")
    return run_id, s


def fit_lgbm(train, valid, features, params, y_train, y_valid):
    model = lgb.LGBMClassifier(**config.LGBM_BASE, **params)
    model.fit(train[features], y_train, eval_X=(valid[features],), eval_y=(y_valid,), eval_metric="auc",
              categorical_feature=[c for c in CATEGORICAL if c in features],
              callbacks=[lgb.early_stopping(config.EARLY_STOPPING_ROUNDS, verbose=False)])
    return model


def predict(model, df, features):
    return model.predict_proba(df[features], num_iteration=model.best_iteration_)[:, 1]


# --------------------------------------------------------------------------- baselines
class PriorityRate:
    """Baseline 1: the long-wait rate of the call's priority in the training years."""
    def fit(self, df, y):
        self.rates = pd.Series(y, index=df.index).groupby(df["priority_code"]).mean()
        self.overall = float(np.mean(y))
        return self

    def predict(self, df):
        return df["priority_code"].map(self.rates).fillna(self.overall).to_numpy()


def logistic_baseline():
    """Baseline 2: logistic regression on priority, hour and weekday (all one-hot)."""
    return make_pipeline(OneHotEncoder(handle_unknown="ignore"),
                         LogisticRegression(max_iter=2000))


LOGISTIC_FEATURES = ["priority_code", "hour", "weekday"]


# --------------------------------------------------------------------------- experiments
def tune(train, valid, y_tr, y_va):
    print("\n-- tuning on", config.VALID_YEAR)
    rows = []
    for params in config.LGBM_GRID:
        t = time.time()
        m = fit_lgbm(train, valid, ALL_FEATURES, params, y_tr, y_va)
        auc = roc_auc_score(y_va, predict(m, valid, ALL_FEATURES))
        rows.append(dict(**params, best_iteration=m.best_iteration_, valid_auc=auc, seconds=time.time() - t))
        print(f"  {params} -> {m.best_iteration_} trees, AUC {auc:.4f} ({rows[-1]['seconds']:.0f} s)")
    tab = pd.DataFrame(rows).sort_values("valid_auc", ascending=False)
    save_table(tab, "model_tuning")
    best = tab.iloc[0]
    return {k: int(best[k]) for k in config.LGBM_GRID[0]}


def headline(train, valid, test, y_tr, y_va, y_te, params):
    """Both baselines and the main model, on the tune year and the test year."""
    print("\n-- baselines and main model")
    rows = []
    tr_years = sorted(train["year"].unique())

    b1 = PriorityRate().fit(train, y_tr)
    thr = best_f1_threshold(y_va, b1.predict(valid))
    for yr, df, y in [(config.VALID_YEAR, valid, y_va), (config.TEST_YEAR, test, y_te)]:
        rid, s = record("headline", "baseline 1: priority rate", tr_years, yr, y, b1.predict(df),
                        features=["priority_code"], thr=thr, n_train=len(train),
                        keep=df if yr == config.TEST_YEAR else None)
        rows.append(dict(run_id=rid, model="Baseline 1: priority only", eval_year=yr, **s))

    b2 = logistic_baseline().fit(train[LOGISTIC_FEATURES], y_tr)
    thr = best_f1_threshold(y_va, b2.predict_proba(valid[LOGISTIC_FEATURES])[:, 1])
    for yr, df, y in [(config.VALID_YEAR, valid, y_va), (config.TEST_YEAR, test, y_te)]:
        p = b2.predict_proba(df[LOGISTIC_FEATURES])[:, 1]
        rid, s = record("headline", "baseline 2: logistic", tr_years, yr, y, p,
                        features=LOGISTIC_FEATURES, thr=thr, n_train=len(train),
                        keep=df if yr == config.TEST_YEAR else None)
        rows.append(dict(run_id=rid, model="Baseline 2: logistic (priority, hour, weekday)", eval_year=yr, **s))

    main = fit_lgbm(train, valid, ALL_FEATURES, params, y_tr, y_va)
    p_va, p_te = predict(main, valid, ALL_FEATURES), predict(main, test, ALL_FEATURES)
    thr = best_f1_threshold(y_va, p_va)
    used = dict(params, n_trees=main.best_iteration_)
    for yr, df, y, p in [(config.VALID_YEAR, valid, y_va, p_va), (config.TEST_YEAR, test, y_te, p_te)]:
        rid, s = record("headline", "LightGBM: all features", tr_years, yr, y, p, features=ALL_FEATURES,
                        params=used, thr=thr, n_train=len(train),
                        keep=df if yr == config.TEST_YEAR else None)
        rows.append(dict(run_id=rid, model="LightGBM, all 33 features", eval_year=yr, **s))
    save_table(pd.DataFrame(rows), "model_results")

    config.OUT_DIR.joinpath("models").mkdir(parents=True, exist_ok=True)
    main.booster_.save_model(str(config.OUT_DIR / "models" / "lgbm_main.txt"), num_iteration=main.best_iteration_)
    imp = pd.DataFrame({"feature": ALL_FEATURES,
                        "gain": main.booster_.feature_importance("gain", iteration=main.best_iteration_),
                        "splits": main.booster_.feature_importance("split", iteration=main.best_iteration_)})
    imp["run_id"] = rid
    imp = imp.sort_values("gain", ascending=False)
    imp.to_sql("model_feature_importance", engine(), if_exists="replace", index=False)
    save_table(imp, "model_feature_importance")
    return main, p_te, thr, rid


def ablation(train, valid, test, y_tr, y_va, y_te, params):
    """Add one feature group at a time, in the order of FEATURE_GROUPS; then drop one group at a time."""
    print("\n-- ablation (add one group at a time)")
    rows, feats = [], []
    tr_years = sorted(train["year"].unique())
    for group, cols in FEATURE_GROUPS.items():
        feats = feats + cols
        m = fit_lgbm(train, valid, feats, params, y_tr, y_va)
        rid, s = record("ablation add", f"LightGBM + {group}", tr_years, config.TEST_YEAR, y_te,
                        predict(m, test, feats), features=feats, params=dict(params, n_trees=m.best_iteration_),
                        n_train=len(train))
        rows.append(dict(run_id=rid, step=len(rows) + 1, added_group=group, n_features=len(feats),
                         valid_auc=roc_auc_score(y_va, predict(m, valid, feats)), **s))
    tab = pd.DataFrame(rows)
    tab["auc_gain"] = tab["auc"].diff().fillna(tab["auc"] - 0.5)
    save_table(tab, "ablation_add_group")

    print("\n-- ablation (drop one group from the full model)")
    full_auc = tab["auc"].iloc[-1]
    rows = []
    for group, cols in FEATURE_GROUPS.items():
        feats = [c for c in ALL_FEATURES if c not in cols]
        m = fit_lgbm(train, valid, feats, params, y_tr, y_va)
        rid, s = record("ablation drop", f"LightGBM - {group}", tr_years, config.TEST_YEAR, y_te,
                        predict(m, test, feats), features=feats, params=dict(params, n_trees=m.best_iteration_),
                        n_train=len(train))
        rows.append(dict(run_id=rid, dropped_group=group, n_features=len(feats), auc=s["auc"],
                         auc_loss=full_auc - s["auc"], avg_precision=s["avg_precision"]))
    save_table(pd.DataFrame(rows).sort_values("auc_loss", ascending=False), "ablation_drop_group")


def drift(df, valid, test, y_va, y_te, params):
    """Train on different periods, always test on 2025: does an old model still work?"""
    print("\n-- drift test")
    rows = []
    for label, years in config.DRIFT_WINDOWS.items():
        tr = df[df["year"].isin(years)]
        if QUICK:
            tr = tr.sample(frac=0.2, random_state=config.SEED)
        y_tr = target(tr)
        m = fit_lgbm(tr, valid, ALL_FEATURES, params, y_tr, y_va)
        p = predict(m, test, ALL_FEATURES)
        rid, s = record("drift", f"LightGBM trained {label}", years, config.TEST_YEAR, y_te, p,
                        features=ALL_FEATURES, params=dict(params, n_trees=m.best_iteration_), n_train=len(tr))
        rows.append(dict(run_id=rid, train_window=label, n_train=len(tr), train_pos_rate=float(y_tr.mean()),
                         test_pos_rate=s["pos_rate"], test_mean_pred=s["mean_pred"],
                         under_prediction=s["pos_rate"] - s["mean_pred"], auc=s["auc"],
                         avg_precision=s["avg_precision"], brier=s["brier"]))
    save_table(pd.DataFrame(rows), "drift_test")


def subgroups(test, y, p, thr, run_id):
    """Where the main model is weak: by priority, station, hour and weekday against weekend."""
    print("\n-- subgroups")
    stations = pd.read_sql("SELECT station_id, station_name FROM stations", engine())
    names = dict(zip(stations["station_id"], stations["station_name"]))
    d = test.assign(y=y, p=p, alert=p >= thr)
    d["station"] = d["station_id"].map(names).fillna("unknown")
    d["day_type"] = np.where(d["is_weekend"] == 1, "weekend", "weekday")
    d["hour_band"] = (d["hour"] // 3 * 3).map(lambda h: f"{h:02d}-{h + 2:02d}")
    rows = []
    for col, label in [("priority", "priority"), ("station", "station"), ("hour_band", "hour (3 h)"),
                       ("day_type", "weekday/weekend")]:
        for val, g in d.groupby(col):
            both = g["y"].nunique() == 2 and len(g) >= config.SUBGROUP_MIN_N
            tp = int((g["alert"] & (g["y"] == 1)).sum())
            rows.append(dict(run_id=run_id, group_type=label, group=val, n=len(g),
                             long_wait_rate=g["y"].mean(), mean_pred=g["p"].mean(),
                             auc=roc_auc_score(g["y"], g["p"]) if both else np.nan,
                             precision=tp / max(int(g["alert"].sum()), 1) if g["alert"].any() else np.nan,
                             recall=tp / max(int(g["y"].sum()), 1) if g["y"].any() else np.nan))
    save_table(pd.DataFrame(rows), "subgroups")


def calibration(y, p, run_id, name="calibration"):
    bins = np.linspace(0, 1, 11)
    d = pd.DataFrame({"y": y, "p": p, "bin": pd.cut(p, bins, include_lowest=True)})
    tab = d.groupby("bin", observed=True).agg(n=("y", "size"), mean_pred=("p", "mean"),
                                              observed_rate=("y", "mean")).reset_index()
    tab["bin"] = tab["bin"].astype(str)
    tab["run_id"] = run_id
    save_table(tab, name)


def threshold_sensitivity(train, valid, test, params):
    print("\n-- threshold sensitivity (30 / 60 / 90 minutes)")
    rows = []
    tr_years = sorted(train["year"].unique())
    for minutes in sorted(config.THRESHOLD_SENSITIVITY_MIN + [config.LONG_WAIT_MIN]):
        y_tr, y_va, y_te = target(train, minutes), target(valid, minutes), target(test, minutes)
        b1 = PriorityRate().fit(train, y_tr)
        rid_b, sb = record("threshold sensitivity", f"baseline 1, wait > {minutes} min", tr_years,
                           config.TEST_YEAR, y_te, b1.predict(test), features=["priority_code"],
                           n_train=len(train), target_min=minutes)
        m = fit_lgbm(train, valid, ALL_FEATURES, params, y_tr, y_va)
        rid, s = record("threshold sensitivity", f"LightGBM, wait > {minutes} min", tr_years,
                        config.TEST_YEAR, y_te, predict(m, test, ALL_FEATURES), features=ALL_FEATURES,
                        params=dict(params, n_trees=m.best_iteration_), n_train=len(train), target_min=minutes)
        rows.append(dict(run_id=rid, baseline_run_id=rid_b, long_wait_min=minutes, test_pos_rate=s["pos_rate"],
                         baseline_auc=sb["auc"], lgbm_auc=s["auc"], lgbm_avg_precision=s["avg_precision"]))
    save_table(pd.DataFrame(rows), "threshold_sensitivity")


def cap_sensitivity(params):
    print("\n-- cap sensitivity (6 h / 12 h / no cap)")
    every = load_calls(include_over_cap=True)
    rows = []
    for cap in [config.CAP_SENSITIVITY_MIN[0], config.WAIT_CAP_MIN, config.CAP_SENSITIVITY_MIN[1]]:
        d = every if cap is None else every[every["wait_min"] <= cap]
        tr, va, te = split(d)
        if QUICK:
            tr = tr.sample(frac=0.2, random_state=config.SEED)
        y_tr, y_va, y_te = target(tr), target(va), target(te)
        m = fit_lgbm(tr, va, ALL_FEATURES, params, y_tr, y_va)
        rid, s = record("cap sensitivity", f"LightGBM, cap {cap or 'none'}", sorted(tr["year"].unique()),
                        config.TEST_YEAR, y_te, predict(m, te, ALL_FEATURES), features=ALL_FEATURES,
                        params=dict(params, n_trees=m.best_iteration_), n_train=len(tr), cap_min=cap)
        rows.append(dict(run_id=rid, cap_min=cap if cap else "none", n_usable=len(d), n_test=len(te),
                         test_pos_rate=s["pos_rate"], auc=s["auc"], avg_precision=s["avg_precision"]))
    save_table(pd.DataFrame(rows), "cap_sensitivity")


def error_analysis(test, y, p, run_id):
    """The calls the model was most sure about and got wrong, and how they differ from all test calls."""
    print("\n-- error analysis")
    d = test.assign(y=y, p=p)
    n = config.ERROR_TOP_N
    missed = d[d["y"] == 1].nsmallest(n, "p")       # long waits the model called safe
    false_alarm = d[d["y"] == 0].nlargest(n, "p")   # short waits the model called long

    def profile(g):
        out = {"n": len(g), "mean score": g["p"].mean(), "mean wait (min)": g["wait_min"].mean(),
               "median wait (min)": g["wait_min"].median(), "mean q_waiting": g["q_waiting"].mean(),
               "mean q_waiting_same_or_higher": g["q_waiting_same_or_higher"].mean(),
               "mean recent_wait_mean": g["recent_wait_mean"].mean(),
               "share weekend": g["is_weekend"].mean(), "share night (00-06)": (g["hour"] < 6).mean()}
        for pr in ["E", "D", "C", "B", "A", "O", "unknown"]:
            out[f"share priority {pr}"] = (g["priority"] == pr).mean()
        return pd.Series(out)

    tab = pd.DataFrame({"all test calls": profile(d), f"top {n} missed long waits": profile(missed),
                        f"top {n} false alarms": profile(false_alarm)})
    tab.index.name = "characteristic"
    tab["run_id"] = run_id
    save_table(tab.reset_index(), "error_analysis_profile")
    cols = ["incident_id", "received_at", "priority", "station_id", "wait_min", "p", "q_waiting",
            "q_waiting_same_or_higher", "calls_last_hour", "recent_wait_mean"]
    top = pd.concat([missed.head(25)[cols].assign(kind="missed long wait"),
                     false_alarm.head(25)[cols].assign(kind="false alarm")]).rename(columns={"p": "score"})
    save_table(top, "error_analysis_examples")


def contributions(model, test, run_id):
    """Tree SHAP values from LightGBM itself (pred_contrib), on a sample of test calls."""
    print("\n-- feature contributions (Tree SHAP)")
    sample = test.sample(n=min(config.SHAP_SAMPLE, len(test)), random_state=config.SEED)
    contrib = model.predict(sample[ALL_FEATURES], pred_contrib=True, num_iteration=model.best_iteration_)
    contrib = np.asarray(contrib)[:, :-1]       # last column is the bias term
    feat = pd.DataFrame({"feature": ALL_FEATURES, "mean_abs_shap": np.abs(contrib).mean(axis=0)})
    group_of = {c: g for g, cols in FEATURE_GROUPS.items() for c in cols}
    feat["group"] = feat["feature"].map(group_of)
    feat["run_id"] = run_id
    save_table(feat.sort_values("mean_abs_shap", ascending=False), "shap_features")
    grp = pd.DataFrame({g: np.abs(contrib[:, [ALL_FEATURES.index(c) for c in cols]].sum(axis=1)).mean()
                        for g, cols in FEATURE_GROUPS.items()}, index=["mean_abs_shap"]).T
    grp.index.name = "group"
    grp["share"] = grp["mean_abs_shap"] / grp["mean_abs_shap"].sum()
    grp["run_id"] = run_id
    save_table(grp.sort_values("mean_abs_shap", ascending=False).reset_index(), "shap_groups")


def write_runs():
    eng = engine()
    pd.DataFrame(RUNS).to_sql("model_runs", eng, if_exists="replace", index=False)
    if PREDICTIONS:
        pd.concat(PREDICTIONS).to_sql("predictions", eng, if_exists="replace", index=False, chunksize=50000)
    save_table(pd.DataFrame(RUNS).drop(columns=["features"]), "model_runs")


# --------------------------------------------------------------------------- main
def main():
    global QUICK
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="train on 20%% of the training years")
    QUICK = ap.parse_args().quick
    set_seed()
    t0 = time.time()

    df = load_calls()
    train, valid, test = split(df)
    split_tab = pd.DataFrame([dict(split=n, years=years_label(d["year"].unique()), calls=len(d),
                                   long_wait_share=target(d).mean())
                              for n, d in [("train", train), ("tune", valid), ("test", test)]])
    print(split_tab.to_string(index=False))
    assert split_tab["calls"].sum() == len(df), "split does not cover every usable call"
    save_table(split_tab, "split_counts")
    if QUICK:
        train = train.sample(frac=0.2, random_state=config.SEED)
        print(f"QUICK mode: training on {len(train):,} calls")

    y_tr, y_va, y_te = target(train), target(valid), target(test)
    params = tune(train, valid, y_tr, y_va)
    main_model, p_te, thr, main_run = headline(train, valid, test, y_tr, y_va, y_te, params)
    calibration(y_te, p_te, main_run)
    subgroups(test, y_te, p_te, thr, main_run)
    error_analysis(test, y_te, p_te, main_run)
    contributions(main_model, test, main_run)
    ablation(train, valid, test, y_tr, y_va, y_te, params)
    drift(df, valid, test, y_va, y_te, params)
    threshold_sensitivity(train, valid, test, params)
    cap_sensitivity(params)
    write_runs()
    print(f"\nmodels finished in {(time.time() - t0) / 60:.1f} minutes; batch {BATCH}, {len(RUNS)} runs")


if __name__ == "__main__":
    main()
