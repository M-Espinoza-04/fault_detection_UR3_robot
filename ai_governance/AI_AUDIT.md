# AI_AUDIT – "Catch & Correct" report

**Project:** Grip-loss early warning on a UR3 collaborative robot
**Team:** Quentin Courtois, Mauricio Espinoza, Ivan Devernois – ESILV IRO2, ML 2026

This audit keeps the **5 most important cases** where the AI produced flawed machine-learning logic: how we caught each one, how we corrected it, and the code before and after. Each item refers to the prompt that produced it in [`PROMPT_LOG.md`](PROMPT_LOG.md) (entries 1–5, or O1–O9 for the other AI uses). Smaller issues (data-quality counts, wording, a leftover chat text) are not listed here; the full list is in the git history (commit `00dc706`).

Code versions referred to:
- **Step 2 scripts** (`step2_standard_solutions/01_…`–`05_…`): git history, commit `34041c7`.
- **Step 2 notebook** `step2_notebook_QuentinCOURTOIS_IvanDEVERNOIS_MauricioESPINOZA.ipynb`: git history, commit `7ff0a96`.
- **Final notebook** (Step 2 + Lab 6 + EBM) `notebooks/notebook_QuentinCOURTOIS_IvanDEVERNOIS_MauricioESPINOZA.ipynb` (formerly `step2_lab6_notebook_…`, commits `7ff0a96` and `00dc706`). Its tables and figures are in `notebooks/outputs_notebook_lab6/`.

| # | Flawed AI logic | Type of error | Effect if not caught |
|---|---|---|---|
| B1 | Plain `TimeSeriesSplit` for tuning | validation design | one CV fold with a single event dominates model selection |
| B2 | Unpaired one-standard-error rule to choose C | model selection | baseline always at the strongest penalty, i.e. no skill |
| B3 | Search-space template mutated in place | wrong model evaluated | ablation and feature importance computed on the wrong model |
| B4 | Wrong base-class order of the custom baselines | silent failure of the grid search | `GridSearchCV` returns a "best" configuration from all-NaN scores |
| B5 | Scaler / selector objects shared between models | state leaking between pipelines | a fitted model silently changed by fitting another one |

---

## B1 – Plain `TimeSeriesSplit` for hyper-parameter tuning (entry 1)

- **Flawed output:** "use `TimeSeriesSplit` with a gap" for tuning, i.e. folds with an equal number of rows.
- **Why it is wrong:** the positives are rare and clustered in time. With equal-row folds, fold 3 (which spans the lunch break) contains **1 event and 3 positive rows**: its PR-AUC is meaningless and dominates the CV variance, so the model choice depends on noise.
- **How we caught it:** we printed the number of events per fold before trusting the CV scores (`s2_cv_folds.csv`).

| Fold | TimeSeriesSplit (equal rows): validation events | Event-balanced (used): validation events |
|---|---|---|
| 1 | 9 | 8 |
| 2 | 15 | 9 |
| 3 | **1** | 8 |
| 4 | 5 | 8 |
| 5 | 12 | 9 |

- **Versions:**
  ```python
  # before (entry 1)
  cv = TimeSeriesSplit(n_splits=n_splits, gap=gap)
  # after (02_learning_plan.py, commit 34041c7; final notebook §2.2)
  cv = event_balanced_cv(dtr["target_event"])      # expanding window, same number of events per fold, gap kept
  ```
- **Effect:** 8–9 events in every fold; all tuning (B2, AutoML, Lab 6 grid searches, EBM) uses these folds. Evidence: `tables/s2_cv_folds.csv`.

## B2 – Unpaired one-standard-error rule for the baseline C (entry 4)

- **Flawed output:** first version of `03_baseline.py`: pick the smallest C whose mean CV score is within one standard error of the best, with the standard error computed across folds.
- **Why it is wrong:** with ~8 events per fold, the fold-to-fold spread is larger than the whole validation curve. The unpaired SE band therefore contained every C, and the rule **always picked the strongest penalty (C = 0.001)**: a model whose validation PR-AUC equals the prevalence (≈ 0.03), i.e. no skill.
- **How we caught it:** the chosen C sat at the edge of the grid and the baseline was no better than "always predict the prevalence".
- **Versions:** the flawed version was replaced before the first commit; the corrected code is in `03_baseline.py` (commit `34041c7`) and in the final notebook §3.2.
  ```python
  # before (reconstructed: this version was never committed)
  se = cv_scores.std(axis=1, ddof=1) / np.sqrt(n_folds)
  # after: SE of the paired differences to the best C (same folds for every C)
  diff = cv_scores - cv_scores[best]
  se = diff.std(1, ddof=1) / np.sqrt(diff.shape[1])
  ```
- **Effect:** C = 0.316, a baseline with real skill to compare against. Evidence: `tables/s3_validation_curve_C.csv`.

## B3 – Search-space template mutated in place (entry 4)

- **Flawed output:** first version of `05_automl.py` refitted the final model with `SPACE[fam][0].set_params(...)`, directly on the template pipeline of the search space.
- **Why it is wrong:** the ablation study then changed that same object. The final model was overwritten by the last ablation variant ("without position"), so the **horizon study and the permutation importance silently used the wrong model**.
- **How we caught it:** a consistency check between two tables: the N = 3 s row of the horizon study gave 0.578, but the final model's validation PR-AUC was 0.604. Both should be the same model on the same data.
- **Versions:**
  ```python
  # before
  pipe = SPACE[fam][0].set_params(**params)
  # after (05_automl.py, commit 34041c7; final notebook §5.3, §5.5)
  pipe = clone(SPACE[fam][0]).set_params(**params)     # clone: never mutate the template
  ```
- **Effect:** the ablation, the horizon study and the importance now all refer to the final HGB model (validation 0.604). See also B5, a second flaw on the same line.

## B4 – Custom baselines with the wrong base-class order (entry 4, caught in entry 5)

- **Flawed output:** `class PriorBaseline(BaseEstimator, ClassifierMixin)` and `class CyclePositionBaseline(BaseEstimator, ClassifierMixin)` in the Step 2 notebook.
- **Why it is wrong:** with recent scikit-learn, `BaseEstimator` must be the **last** base class. In this order the classes are not recognised as classifiers, so the PR-AUC scorer receives two probability columns and **every fold fails**. `GridSearchCV` does not stop: all 120 scores are `NaN` and it still returns a `best_params_` (the first configuration, `alpha = 0, cap = 20`). The bug was invisible in Step 2 because baseline B1 never went through a scorer.
- **How we caught it:** `cv_results_` of the Lab 6 grid search was all `NaN`. A re-run with `error_score="raise"` gave `ValueError: y should be a 1d array, got an array of shape (792, 2)`.
- **Versions:**
  ```python
  # before (Step 2 notebook, commit 7ff0a96)
  class PriorBaseline(BaseEstimator, ClassifierMixin): ...
  # after (final notebook §3.1, commit 7ff0a96)
  class PriorBaseline(ClassifierMixin, BaseEstimator): ...
  ```
- **Effect:** 24 finite CV scores; the grid search really chooses alpha = 100, cap = 40. Evidence: `tables/s3_gridsearch_B1.csv`. Lesson: we now check `cv_results_` for `NaN` after every search.

## B5 – Scaler and selector objects shared between models (entry 4, caught with O6)

- **Flawed output:** the B3 correction itself, `clone(SPACE[fam][0]).set_params(**params)`, used to refit each family champion (§5.3).
- **Why it is wrong:** `set_params` inserts the `StandardScaler()` / `SelectKBest()` **instances** stored in the search space as they are, so several champions share the same object. Fitting the k-NN champion refitted the logistic-regression champion's scaler on 15 features. The 5.3 scores were not affected (each champion is scored right after it is fitted), but any later reuse of a champion was wrong.
- **How we caught it:** the EBM comparison (§5.3c) reused the logistic-regression champion and crashed: `ValueError: X has 82 features, but StandardScaler is expecting 15 features`.
- **Versions:**
  ```python
  # before (final notebook §5.3, commit 7ff0a96)
  pipe = clone(SPACE[fam][0]).set_params(**params)
  # after (final notebook §5.3, commit 00dc706)
  pipe = clone(clone(SPACE[fam][0]).set_params(**params))   # each champion gets its own scaler / selector
  ```
- **Effect:** the full notebook runs without error (94 min, 08/12/2026); the champions, the test results (PR-AUC 0.372, 4 of 9 events) and the EBM comparison (validation 0.367, 7 of 12 events) are computed on independent models.

---

**Before the oral defence**, each team member must be able to explain each of these 5 items: the flawed logic, how it was detected and the corrected code.
