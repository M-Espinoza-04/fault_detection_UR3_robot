# AI_AUDIT – Lab 6 changes (grid search and ensemble learning)

Scope: **only** the changes made to apply Lab 6 (Part II) to the project, in
`step2_lab6_notebook_QuentinCOURTOIS_IvanDEVERNOIS_MauricioESPINOZA.ipynb`. The Step 2 notebook is not modified and is audited in
`ai-governance/AI_AUDIT_candidates_step2.md`.
The items below were found while the AI (Claude) implemented the Lab 6 changes and ran the notebook. Each one was checked on the actual outputs.
**The team must re-verify each one before copying it into `AI_AUDIT.md`.**

## 1. Flawed AI outputs caught and corrected

| # | Flawed AI output (where) | Why it is wrong | Correction (where) | Evidence |
|---|---|---|---|---|
| 1 | Baseline classes written as `class PriorBaseline(BaseEstimator, ClassifierMixin)` and `class CyclePositionBaseline(BaseEstimator, ClassifierMixin)` (Step 2 notebook, AI-written) | With recent scikit-learn, `BaseEstimator` must be the **last** base class. In this order the classes are not recognised as classifiers, so the PR-AUC scorer receives the two probability columns and **every fold fails**. `GridSearchCV` does not stop: all 120 scores are `NaN` and it still returns a `best_params_` (`alpha = 0, cap = 20`, the first configuration). The bug was invisible in Step 2 because B1 never went through a scorer | Detected because `cv_results_` was all `NaN`; re-run with `error_score="raise"` gave `ValueError: y should be a 1d array, got an array of shape (792, 2)`. Order swapped to `(ClassifierMixin, BaseEstimator)` (section 3.1) | `outputs_notebook_lab6/tables/s3_gridsearch_B1.csv` (now 24 finite scores) |
| 2 | First draft of the 5.3b text (AI-written): "bagging B2 is not useful, the logistic regression is low-variance: training and CV scores are close in 3.2" | True for the Step 2 B2 (balanced weights: 0.162 vs 0.129), **false after the grid search** changed B2 (no weights: train 0.265 vs CV 0.141 at C = 0.316) | Caught when reading the executed outputs; argument rewritten: the average of several logistic regressions is almost the same linear model, and B2 is limited by its bias (it underfits, 2.3), not by its variance | `s3_validation_curve_C.csv` (train and CV columns) |
| 3 | Lab 6 claim reused as an expectation: "the hybrid VotingClassifier is expected to slightly improve the overall accuracy" (Lab 6, Exercise 3) | Holds when the members have similar quality. Here the 3 best families in CV (HGB, RF, ET) include two forests drawn **without** the burst features, weak on validation (0.15–0.17). Soft voting scores 0.420 on validation vs 0.604 for HGB alone | Voting reported but **not kept**; final model stays HGB; test not used for this choice | `s5_ensembles.csv`, `s5_fig07_ensembles.png` |
| 4 | Step 2 choice of `class_weight="balanced"` for B2 (AI-proposed, fixed by hand, defended with the validation PR-AUC 0.060 vs 0.049) | The weight was never compared in CV. The grid search C × class_weight prefers **no weights** in CV (0.143 vs 0.129). CV and validation disagree; using the validation period for this choice also adds to the validation re-use flagged in risk R5 | B2 now uses the grid-search class weight (`None`), C kept by the paired 1-SE rule (0.316); calibration section rewritten. **Team decision needed** (see PROMPT_LOG entry 7) | `s3_gridsearch_B2.csv`, `s3_calibration.csv` |
| 5 | Leftover chat-interface text in the 3.2 markdown of the Step 2 notebook: "Make it even shorterExplain paired comparison simplyEmphasize the selection rule FilesFiles" | AI-tool suggestion buttons pasted into the report by mistake | Removed in the Lab 6 version (the Step 2 notebook is unchanged) | Step 2 notebook, cell "3.2 Choice of C" |

## 2. Risks of copying the Lab 6 code into the project (avoided)

| # | Lab 6 code / habit | Why it would be wrong on our data | What the Lab 6 version does | Evidence |
|---|---|---|---|---|
| 6 | `train_test_split(..., stratify=y)` and `StratifiedKFold(shuffle=True)` | One time series: shuffled folds put neighbouring seconds in train and validation. Measured in Step 2: +22 % PR-AUC | All grid searches use the event-balanced expanding-window folds (`cv`) | `s2_leakage_experiments.csv` |
| 7 | `scoring="accuracy"` | 2.95 % positives: "always no loss" already reaches 97 % accuracy | `scoring="average_precision"` (PR-AUC) everywhere; bar chart and table in PR-AUC and event recall | section 1.4 |
| 8 | `best_score_` printed as the model quality | It is the mean CV score on the training folds, not a test score | Printed as "mean CV PR-AUC, not a test score"; validation and test evaluated separately; test still used once (5.4) | sections 3.1b, 3.2, 5.3b |
| 9 | Exercise 3 extension: `StackingClassifier` | Its meta-model is trained on `cross_val_predict`, which needs a K-fold partition; expanding-window folds are refused and a K-fold would leak the future | Stacking not implemented, reason written in 5.3b | reproduced: `ValueError: cross_val_predict only works for partitions` |

## 3. AI claims checked (no flaw found)

| Claim (where) | How it was checked |
|---|---|
| A full `GridSearchCV` for the AutoML would need about 7,800 configurations / 39,000 fits (~25 h) for gradient boosting alone (5.1) | 16 feature-block combinations × 3^5 numeric values × 2 class weights = 7,776; × 5 folds = 38,880 fits; 287 s for 25 configurations × 5 folds in Step 2 → 2.3 s per fit |
| Bagging reduces the variance of the decision tree (5.3b) | CV 0.136 → 0.221, validation 0.202 → 0.396, 2 → 5 of 12 validation events at ≤ 30 FA/h (`s5_ensembles.csv`) |
| The final model, the test results and the diagnostics are unchanged by the Lab 6 changes | Family champions, test table (PR-AUC 0.372 [0.080, 0.654], 4 of 9 events) and ablation identical to the Step 2 outputs; only the B1/B2 rows and the Δ vs B2 (0.315 → 0.294) change |
| Inference times and model sizes in the ensemble table | Measured on a 2-core cloud machine: the order of magnitude is reliable, not the exact milliseconds; re-measure on our machine for the report |

Template for each entry in `AI_AUDIT.md`: *prompt → flawed output (quote) → how we detected it → corrected code (commit hash) → effect on the results.*
