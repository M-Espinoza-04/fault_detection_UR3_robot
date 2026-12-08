# AI_AUDIT

**Project:** Grip-loss early warning on a UR3 collaborative robot
**Team:** Quentin Courtois, Mauricio Espinoza, Ivan Devernois – ESILV IRO2, ML 2026

This audit lists the AI outputs that were wrong, how we caught them and how we corrected them. Each item refers to the prompt that produced it in [`PROMPT_LOG.md`](PROMPT_LOG.md) (entry 1–5, or O1–O5 for the other AI uses).

Notebooks referred to:
- **Step 2 notebook:** `step2_notebook_QuentinCOURTOIS_IvanDEVERNOIS_MauricioESPINOZA.ipynb` (git history, commit `7ff0a96`). Its outputs go to `outputs_notebook/`.
- **Lab 6 notebook:** `step2_lab6_notebook_QuentinCOURTOIS_IvanDEVERNOIS_MauricioESPINOZA.ipynb` (current version). Its outputs go to `outputs_notebook_lab6/`. Same tables, same file names.
- The original Step 2 scripts (`01_…`–`05_…`, `src/`) are in the git history, commit `34041c7`.

The guidelines ask for at least 3 concrete instances where AI-generated ML logic was flawed, and for how each was corrected. Each item below was checked on the actual file or the actual outputs.

**The team must re-verify each item before the oral defence.** For the final write-up of each item, use this template: *prompt (entry #) → flawed output (quote) → how we detected it → corrected code (commit hash) → effect on the results.*

Evidence paths are given for `outputs_notebook/`. The Lab 6 notebook writes the same files to `outputs_notebook_lab6/`.

## B.1 Flawed AI outputs caught and corrected – Step 2

| # | Flawed AI output (where, entry) | Why it is wrong | Correction (where) | Evidence |
|---|---|---|---|---|
| B1 | "2 duplicated rows (excluding the row number and the timestamp)" – Step 1 document, data-quality list (entry 3) | The duplicates are **empty rows** that share a cycle number (4 rows in 2 pairs). There is **no duplicated measurement** | The quality report says "0 duplicated measurements, nothing to remove" | notebook §1.1, `tables/s1_quality_report.csv` |
| B2 | "The cycle counter decreases once (232 → 224 at row 6,035)" – Step 1 document (entry 3) | The counter goes **233 → 224, between Num 6033 and Num 6034** | Computed in `clean()` (notebook §1.0) | notebook §1.1, `s1_quality_report.csv` |
| B3 | `df.describe()` / univariate statistics in `step2_benchmark.ipynb` counted 7,363 values of `Current_J0` (O3) | 8 empty rows carry a **placeholder `Current_J0 = 1.0`** (all other sensors NaN). They were treated as real measurements | Set to NaN in `clean()` (notebook §1.0) | `s1_quality_report.csv`, row "Empty sensor rows" |
| B4 | "77 grip-loss events" used to size the splits (entry 3) | 5 events are separated from the previous one by only 1–2 normal rows (label flicker). Counting them as new events creates trivially easy positives (an alert right after a loss) | Debouncing (merge gaps ≤ 2 rows): 72 events | notebook §1.9, `figures/s1_fig07_event_gaps.png` |
| B5 | "TimeSeriesSplit with a gap" recommended for tuning (entry 1) | With equal-row folds, fold 3 (around the lunch break) contains **1 event / 3 positive rows**. Its PR-AUC is meaningless and dominates the variance | Event-balanced expanding-window CV (`event_balanced_cv`, notebook §2.2), 8–9 events per fold | `tables/s2_cv_folds.csv` |
| B6 | One-standard-error rule for choosing C (first version of `03_baseline.py`, entry 4) | With ~8 events per fold, the unpaired SE is larger than the whole validation curve. The rule therefore always picked the strongest penalty (C = 0.001), so the validation PR-AUC equalled the prevalence (no skill) | Paired 1-SE rule on fold differences: C = 0.316 | notebook §3.2, `tables/s3_validation_curve_C.csv` |
| B7 | IQR rule proposed for outlier detection (first version of `01_data_analysis.py`, entry 4) | Speeds are zero ~50 % of the time, so the IQR is ≈ 0 and the rule flagged 31–45 % of the speed values as outliers | Replaced by "beyond 5 sd" + physical limits; no outlier removal | notebook §1.3, `s1_descriptive_stats.csv` |
| B8 | First version of `05_automl.py` (entry 4) refitted the *template* pipeline of the search space in place (`SPACE[fam][0].set_params(...)`) | The ablation then changed the object that also held the final model. The horizon study and the permutation importance silently used the "without position" variant. Detected because the N = 3 s value of the horizon table (0.578) did not match the final validation score (0.604) | `sklearn.base.clone` before every `set_params` (notebook §5.3, §5.5) | git history of `step2_standard_solutions/05_automl.py` (commit `34041c7`) |

## B.2 Flawed AI outputs caught and corrected – Lab 6 (entry 5)

| # | Flawed AI output (where) | Why it is wrong | Correction (where) | Evidence |
|---|---|---|---|---|
| B9 | Baseline classes written as `class PriorBaseline(BaseEstimator, ClassifierMixin)` and `class CyclePositionBaseline(BaseEstimator, ClassifierMixin)` (Step 2 notebook) | With recent scikit-learn, `BaseEstimator` must be the **last** base class. In this order the classes are not recognised as classifiers, so the PR-AUC scorer receives the two probability columns and **every fold fails**. `GridSearchCV` does not stop: all 120 scores are `NaN` and it still returns a `best_params_` (`alpha = 0, cap = 20`, the first configuration). The bug was invisible in Step 2 because B1 never went through a scorer | Detected because `cv_results_` was all `NaN`. A re-run with `error_score="raise"` gave `ValueError: y should be a 1d array, got an array of shape (792, 2)`. Order swapped to `(ClassifierMixin, BaseEstimator)` (Lab 6 notebook §3.1) | `outputs_notebook_lab6/tables/s3_gridsearch_B1.csv` (now 24 finite scores) |
| B10 | First draft of the 5.3b text: "bagging B2 is not useful, the logistic regression is low-variance: training and CV scores are close in 3.2" | True for the Step 2 B2 (balanced weights: 0.162 vs 0.129). **False after the grid search** changed B2 (no weights: train 0.265 vs CV 0.141 at C = 0.316) | Caught when reading the executed outputs. New argument: the average of several logistic regressions is almost the same linear model, and B2 is limited by its bias (it underfits, §2.3), not by its variance | `s3_validation_curve_C.csv` (train and CV columns) |
| B11 | Lab 6 claim reused as an expectation: "the hybrid VotingClassifier is expected to slightly improve the overall accuracy" (Lab 6, Exercise 3) | This holds when the members have similar quality. Here the 3 best families in CV (HGB, RF, ET) include two forests drawn **without** the burst features, which are weak on validation (0.15–0.17). Soft voting scores 0.420 on validation vs 0.604 for HGB alone | Voting reported but **not kept**. The final model stays HGB, and the test set was not used for this choice | `s5_ensembles.csv`, `s5_fig07_ensembles.png` |
| B12 | Step 2 choice of `class_weight="balanced"` for B2 (fixed by hand, defended with the validation PR-AUC 0.060 vs 0.049) | The weight was never compared in CV. The grid search C × class_weight prefers **no weights** in CV (0.143 vs 0.129). CV and validation disagree, and using the validation period for this choice adds to the validation re-use flagged in risk R5 | B2 now uses the grid-search class weight (`None`); C is kept by the paired 1-SE rule (0.316); the calibration section was rewritten. **Team decision needed** (entry 5) | `s3_gridsearch_B2.csv`, `s3_calibration.csv` |
| B13 | Leftover chat-interface text in the 3.2 markdown of the Step 2 notebook: "Make it even shorterExplain paired comparison simplyEmphasize the selection rule FilesFiles" | AI-tool suggestion buttons pasted into the report by mistake | Removed in the Lab 6 notebook and in the corrected Step 2 markdown (O5) | Step 2 notebook, cell "3.2 Choice of C" |
| B18 | Step 2 code (entry 4): `pipe = clone(SPACE[fam][0]).set_params(**params)` to refit each family champion (§5.3) | `set_params` inserts the `StandardScaler()` / `SelectKBest()` *instances* stored in the search space as they are, so several champions share the same object. Fitting the k-NN champion refitted the logistic-regression champion's scaler on 15 features. The 5.3 scores were not affected (each champion is scored right after it is fitted), but any later reuse of a champion fails | Found when the EBM comparison (§5.3c, O6) reused the logistic-regression champion: `ValueError: X has 82 features, but StandardScaler is expecting 15 features`. Fixed with `clone(clone(SPACE[fam][0]).set_params(**params))`, which gives each champion its own copy | Lab 6 notebook §5.3; error kept in the first executed run |

## B.3 Risks of copying the Lab 6 code into the project (avoided)

| # | Lab 6 code / habit | Why it would be wrong on our data | What the Lab 6 notebook does | Evidence |
|---|---|---|---|---|
| B14 | `train_test_split(..., stratify=y)` and `StratifiedKFold(shuffle=True)` | There is one time series, so shuffled folds put neighbouring seconds in train and validation. Measured in Step 2: +22 % PR-AUC | All grid searches use the event-balanced expanding-window folds (`cv`) | `s2_leakage_experiments.csv` |
| B15 | `scoring="accuracy"` | With 2.95 % positives, "always no loss" already reaches 97 % accuracy | `scoring="average_precision"` (PR-AUC) everywhere; bar chart and table in PR-AUC and event recall | §1.4 |
| B16 | `best_score_` printed as the model quality | It is the mean CV score on the training folds, not a test score | Printed as "mean CV PR-AUC, not a test score". Validation and test are evaluated separately, and the test set is still used once (§5.4) | §3.1b, §3.2, §5.3b |
| B17 | Exercise 3 extension: `StackingClassifier` | Its meta-model is trained on `cross_val_predict`, which needs a K-fold partition. Expanding-window folds are refused, and a K-fold would leak the future | Stacking not implemented; the reason is written in §5.3b | reproduced: `ValueError: cross_val_predict only works for partitions` |

## B.4 AI claims checked (no flaw found)

| Claim (where) | How it was checked |
|---|---|
| A full `GridSearchCV` for the AutoML would need about 7,800 configurations / 39,000 fits (~25 h) for gradient boosting alone (§5.1) | 16 feature-block combinations × 3^5 numeric values × 2 class weights = 7,776; × 5 folds = 38,880 fits. In Step 2, 25 configurations × 5 folds took 287 s, i.e. 2.3 s per fit |
| Bagging reduces the variance of the decision tree (§5.3b) | CV 0.136 → 0.221, validation 0.202 → 0.396, and 2 → 5 of 12 validation events caught at ≤ 30 FA/h (`s5_ensembles.csv`) |
| The final model, the test results and the diagnostics are unchanged by the Lab 6 changes | The family champions, the test table (PR-AUC 0.372 [0.080, 0.654], 4 of 9 events) and the ablation are identical to the Step 2 outputs. Only the B1/B2 rows and the Δ vs B2 (0.315 → 0.294) change |
| Inference times and model sizes in the ensemble table | Measured on a 2-core cloud machine: the order of magnitude is reliable, not the exact milliseconds. Re-measure on our machine for the report |
