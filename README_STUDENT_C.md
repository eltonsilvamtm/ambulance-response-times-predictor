# Student C: models and evaluation

This part trains the models and runs every experiment of the evaluation. Its input is
the tables built by Student B's cleaning and feature steps (`README_STUDENT_B.md`); it never changes them.

## 1. Set up and run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # exact versions used: requirements-lock.txt
python run.py                      # whole project; the Student C steps run last
python run.py --student-c          # Student C steps only, on an existing database (about 5 minutes)
python -m pytest tests             # set-up checks and Student B's midnight-rule tests, no database needed
```

`python src/06_models_evaluation.py --quick` trains on 20% of the training years (about 2 minutes), for
checking that everything runs.

| Step | Script | What it does |
|---|---|---|
| Model input check | `src/check_input.py` | stops if a table is missing or empty, a feature column is missing, or feature rows ≠ ambulance calls |
| Models and experiments | `src/06_models_evaluation.py` | baselines, tuning, main model and every experiment (below) |
| Model figures | `src/figures_models.py` | the seven figures `outputs/figures/c*.png` |
| Tests | `tests/test_model_setup.py` | no outcome column is a feature, every feature is in one group, the split is by year, the target is `> 60` |

All settings (years, 60-minute threshold, 12-hour cap, seed, LightGBM grid) are in the Student C
block of `config.py`. Feature groups are defined once, in `FEATURE_GROUPS` in `src/model_common.py`.

## 2. Input

The tables `incidents` (909,717 rows), `incident_features` (799,993) and `stations` (14), built by
the cleaning and feature steps in `data/dfb.sqlite` (`README_STUDENT_B.md`). Layout: `sql/schema_input.sql`.
To run only the model steps from Student B's hand-over file, copy it to `data/dfb.sqlite` and run
`python run.py --student-c`. `python tools/refresh_input.py "<path to B's database>"` copies just
these three tables into `data/input/features_tables.sqlite`.

## 3. Method

* **Target:** 1 if `wait_min` (call received → arrival at scene) is over 60 minutes. Calls without
  an arrival time and waits over 12 hours are excluded (`wait_usable = 1`: 673,212 calls).
* **Split by year, never at random:** train 2016–2023 (528,904), tune 2024 (71,596), test 2025 (72,712).
  The test year is used only for reporting; every choice (hyper-parameters, number of trees, alert
  threshold) is made on 2024.
* **Inputs:** 33 features in seven groups: priority, station, time and calendar (7), live queue (13),
  fire load (3), weather (6), trolleys (2). The call's own `dispatched_at`, `arrived_at`,
  `dispatch_delay_min`, `hospital_min` are never read (they are its outcome: leakage).
  Empty values are left empty (LightGBM handles them); unknown priority and station are their own category.
* **Baseline 1:** the long-wait rate of the call's priority in the training years.
* **Baseline 2:** logistic regression on priority, hour and weekday (one-hot).
* **Main model:** LightGBM, four settings of `num_leaves`/`min_child_samples` compared on 2024,
  early stopping on 2024 AUC.
* **Alert threshold:** the score with the best F1 on 2024, applied unchanged to 2025.
* **Explanation:** Tree SHAP values from LightGBM itself (`pred_contrib=True`) on 20,000 test calls.

## 4. Outputs and how to reproduce each one

Every result row carries a `run_id` (`<batch>-<n>`) that is also a row of the table `model_runs`
in `data/dfb.sqlite` (and `outputs/tables/model_runs.csv`), with its settings, training years and metrics.
All files below are rewritten by `python run.py` (or `python run.py --student-c`); a single step
can be rerun with `python src/06_models_evaluation.py` then `python src/figures_models.py`.

| Output | Answers | Written by |
|---|---|---|
| `split_counts.csv` | calls and long-wait share per split | `06_models_evaluation.py` |
| `model_tuning.csv` | the four LightGBM settings on 2024 | `tune()` |
| `model_results.csv`, fig `c1_roc_test.png` | baselines against main model: AUC, average precision, Brier, precision/recall at the alert threshold, precision in the top 10% | `headline()` |
| `ablation_add_group.csv`, `ablation_drop_group.csv`, fig `c2_ablation.png` | **main question**: which information matters (add one group at a time; remove one group from the full model) | `ablation()` |
| `calibration.csv`, fig `c3_calibration.png` | are the probabilities right? | `calibration()` |
| `subgroups.csv`, fig `c4_subgroups.png` | where the model is weak: priority, station, hour, weekday/weekend | `subgroups()` |
| `drift_test.csv`, fig `c5_drift.png` | does a model trained before 2020 still work in 2025? | `drift()` |
| `shap_features.csv`, `shap_groups.csv`, fig `c6_shap.png` | contribution of each feature and group | `contributions()` |
| `threshold_sensitivity.csv`, fig `c7_threshold_sensitivity.png` | results with 30 and 90 minutes as the long-wait definition | `threshold_sensitivity()` |
| `cap_sensitivity.csv` | results with a 6-hour cap and no cap | `cap_sensitivity()` |
| `error_analysis_profile.csv`, `error_analysis_examples.csv` | what the most confident mistakes share | `error_analysis()` |
| `model_feature_importance.csv` (+ table) | LightGBM gain per feature | `headline()` |
| `outputs/models/lgbm_main.txt` | the final model | `headline()` |
| table `predictions` | 2025 scores of both baselines and the main model, per call | `06_models_evaluation.py` |

## 5. Things to know

* Fire-load features are empty for every 2024 call: no fire file was published for 2024. They are
  not filled with zero. 2024 is the tuning year, so early stopping sees no fire data.
* The long-wait share rises from 16.1% (train) to 25.3% (test). The drift test shows what that does to
  a model trained on old years.
* Early stopping uses 2024 for every training window, including the drift test; it only picks the number of trees.
