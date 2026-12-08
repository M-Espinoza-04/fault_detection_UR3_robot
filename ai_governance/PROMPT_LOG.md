# PROMPT_LOG

**Project:** Grip-loss early warning on a UR3 collaborative robot
**Team:** Quentin Courtois, Mauricio Espinoza, Ivan Devernois – ESILV IRO2, ML 2026
**AI tools used:** Claude (Anthropic), chat interface with code execution (entries 1–5, O1–O2); Claude Code (Anthropic), coding agent in VS Code with access to the repository (O3–O8).

This log documents the **5 critical prompts** behind the high-stakes decisions of the project: leakage prevention, target formulation, data quality, the learning plan and baseline, and model selection. The other uses of AI are listed at the end, so that every AI use is disclosed. The flawed AI outputs found in these answers, and their corrections, are in [`AI_AUDIT.md`](AI_AUDIT.md) (5 items, B1–B5).

Prompts written in French are reproduced verbatim, followed by an English translation. Trivial syntax or formatting requests and questions asking only for an explanation are not logged.

Notebooks referred to:
- **Step 2 notebook:** `step2_notebook_QuentinCOURTOIS_IvanDEVERNOIS_MauricioESPINOZA.ipynb` (git history, commit `7ff0a96`). Its outputs go to `outputs_notebook/`.
- **Lab 6 notebook:** `notebooks/notebook_QuentinCOURTOIS_IvanDEVERNOIS_MauricioESPINOZA.ipynb` (current version, formerly `step2_lab6_notebook_…`). Its outputs go to `notebooks/outputs_notebook_lab6/`. Same tables, same file names.
- The original Step 2 scripts (`01_…`–`05_…`, `src/`) are in the git history, commit `34041c7`.

**Before the oral defence, the team must tick every box and fill in every "Decision" field.**

---

## 1. Time-series structure and data leakage prevention

- **Date:** 17/11/2026 · **Tool:** Claude (chat)
- **Decision category:** data splitting, feature engineering, leakage prevention

**Prompts (verbatim):**
> est-ce que le dataset du projet contient des time series?

> Par rapport aux time series, comment ça ce passe, quelles problématiques ça rajoute?

**Translation:**
> Does the project dataset contain time series?

> Regarding time series, how does it work, what issues does it add?

**AI output (summary):** the dataset is a single multivariate time series sampled at about 1 Hz, so rows are not independent. The AI listed these consequences:
- no random split (chronological split instead);
- `TimeSeriesSplit` with a gap instead of a shuffled stratified K-fold;
- no backward fill and no centered rolling windows, because both use future information;
- scaler fitted on the training period only;
- event-level vs. row-level evaluation;
- risks of SMOTE/NearMiss on time-window features;
- drift between periods.

**Human verification:**
- [ ] Check in the scikit-learn documentation that `TimeSeriesSplit` supports the `gap` parameter
- [x] Compare a random split with a chronological split. The random split is optimistic: +22 % PR-AUC (Step 2 notebook §2.4, `s2_leakage_experiments.csv`)

**Decision:** chronological 70/15/15 split and features built from past values only. **Update (entry 4):** the plain `TimeSeriesSplit` was replaced by an event-balanced expanding-window CV (see `AI_AUDIT.md`, B1).

---

## 2. Leakage risk of the target formulation and feasibility

- **Date:** 17/11/2026 · **Tool:** Claude (chat)
- **Decision category:** problem formulation, metric choice, leakage prevention

**Prompts (verbatim):**
> compare le word avec les consignes du pdf sur les étapes concernées

> est-ce que la problématique de prédiction des pannes est faisable avec ce dataset considérant le peu de données?

**Translation:**
> Compare the Word document with the instructions of the PDF for the relevant steps.

> Is the fault prediction problem feasible with this dataset, considering the small amount of data?

**AI output (summary):**
- **Leakage:** the AI flagged that classifying the fault at the same second could be leakage, because the sensor signals reflect the consequence of the fault (for example the joint speeds during a stop). This led to an early-prediction formulation (a fault within the next N seconds) and to removing the rows where the fault is already ongoing.
- **Feasibility:** the relevant quantity is the number of distinct events, not the number of rows. The AI recommended counting events first, using simple regularized models, aggregating results over several folds with confidence intervals, and setting objectives relative to the baseline.

**Human verification:**
- [x] Count the events on the actual file (entry 3, and the debouncing rule of entry 4 for the final count)
- [ ] Check the signals around grip-loss events (before / during / after) to confirm which ones reflect consequences rather than causes

**Decision:** early prediction with a horizon N between 3 and 5 s (N = 3 s chosen in Step 2). Main metrics: event-level recall, warning time and PR-AUC. Accuracy is not used as the main metric.

---

## 3. Exploratory analysis and statistical test between the two labels

- **Date:** 17/11/2026 · **Tool:** Claude (chat)
- **Decision category:** data quality, statistical test selection, class imbalance, feature selection

**Prompt (verbatim):**
> analyse le dataset. Détermine aussi si y'a possibilité de prédire grip_lost avec Robot_predictive_Stop

**Translation:**
> Analyze the dataset. Also determine whether grip_lost can be predicted with Robot_ProtectiveStop.

**AI output (summary):** the analysis was run with code on the actual Excel file.
- **Data:** 7,409 rows over one day, in two sessions separated by a 5 h 13 min gap. 54 rows with missing sensor values, 863 timestamps wrapped in quotes, "2 duplicated rows", a trailing space in a column name, and a cycle counter that "decreases once (232 → 224 at row 6,035)".
- **Target:** `grip_lost` has 243 rows (3.3 %) and 77 events, with a median duration of 2 s. A chronological 70/15/15 split gives 53 / 11 / 13 events.
- **Link between the labels:** only 3 rows carry both labels. `Robot_ProtectiveStop` (current value or past windows) gives an AUC of 0.43–0.49 for `grip_lost`. At cycle level, Fisher's exact test gives p = 0.25, so there is no significant association. Grip losses start later in the cycle (median 18 s) than protective stops (median 5 s).

**Human verification:**
- [x] Re-run the counts in our own notebook. Two statements were wrong (the "duplicated rows" are empty rows; the cycle counter goes 233 → 224, not 232 → 224), one count was inflated by placeholder rows, and the event count was changed by debouncing (77 → 72)
- [ ] Check the choice of Fisher's exact test (2×2 table with small counts) against chi-square (chi-square gave p = 0.31, same conclusion)
- [ ] Check that the position-in-cycle feature uses past information only

**Decision:** `Robot_ProtectiveStop` excluded from the features. Position in the cycle added as a candidate feature. Cleaning steps listed in Step 2.

---

## 4. Step 2 – baseline, learning plan, state of the art and first AutoML

- **Date:** 25/11/2026 · **Tool:** Claude (chat)
- **Decision category:** pre-processing, data splitting and leakage prevention, model calibration, metric choice, model selection and hyper-parameter tuning

**Prompt (verbatim):**
> I was planning to start a project and have a baseline code so we can make it better on the next phases. we have this for the moment, try to read everything in the folder. use the next steps to advance. all the changes or new files put it in a new folder. do the code and an explicative word file. 1. Analyse the raw data (check quality, statistical information, define variables, imbalancing data, correlation analysis, reduction, etc) and propose pre-processing with justifications 2. Define the learning and testing plan: choice of data, construction of sets and evaluation methods for controlling overfitting, underfitting, data leakage 3. Implement your baseline solution, justify the model calibration 4. Identify your benchmark models and their performance from the state-of-the-art 5. Implement your first autoML pipeline, define your evaluation protocol, risks and failure modes, and a prioritized plan for the remaining work

**AI output (summary):** the folder `step2_standard_solutions/` (scripts `01`–`05`, package `src/`, figures and tables in `outputs/`) and the Word report. The team later merged the scripts into the single Step 2 notebook (O4). The AI made these main choices, which the team must be able to defend:
- label debouncing: events separated by ≤ 2 normal rows are merged, so 77 events become 72;
- early-warning target with N = 3 s, ongoing-loss rows removed, causal features only;
- chronological 70/15/15 split cut at cycle starts, with an 8-row embargo;
- *event-balanced* expanding-window CV instead of the plain `TimeSeriesSplit` (one plain fold contained a single event);
- baseline = logistic regression, with C chosen by a *paired* one-standard-error rule;
- two operating points, chosen on validation: F1-optimal and "≤ 30 false alarms per hour";
- AutoML v0.1: a randomized search over 7 scikit-learn families, with the feature blocks as hyper-parameters. The final model is chosen on validation and the test set is used once.

**Human verification:**
- [ ] Re-run the notebook (*Run All*) from a clean environment and compare the tables with the report
- [ ] Check the debouncing rule (≤ 2 rows) against the physical meaning of `grip_lost` (gripper signal? operator label?)
- [ ] Check that `secs_since_last_gl` (burst feature) would be available in real time on the cell (is `grip_lost` known at the second it happens?)
- [ ] Check in the scikit-learn docs that `RandomizedSearchCV` accepts a list of (train, test) index pairs as `cv`
- [ ] Read Liu (2025) to confirm the figures quoted in the literature table (the page could not be reached during the session)
- [ ] Decide whether 30 false alarms per hour is an acceptable alert budget for an operator

Flaws found in this output: `AI_AUDIT.md` B2, B3, B4 and B5.

**Decision:** _to be filled by the team._

---

## 5. Lab 6 – grid search on the baselines and ensemble models

- **Date:** 07/12/2026 · **Tool:** Claude
- **Decision category:** hyper-parameter tuning (baselines), ensemble learning (bagging, voting, stacking), model selection, metric choice

**Prompt (verbatim):**
> I ma currently working in a machine learning project. I am currently i=on the steps of week 3 and 4. but befor ethat we want to implement some notions we had in lab 6. as you see in that doccumet there is a part é that talks about the implementations to do to our code using the things seen in this lab. in the folder you have access, take in reference as the final code the project with our namams in it (notebook) and create a version with the lab 6 changes whre you will say if there is changes you did according to the lab 6 and if you see that it is not necesary you shall explain why not. so the last final version you don't change, yo create a new one.  you have also my answer of the first part of lab 6. try to not do extraordinary things but basic, easy to understand changes, going in line with the things we did in the lab6. then create an ai audit as the same style as the ai governance folder we have, but separately, that talks only about the changes we did here.

**AI output (summary):** the Lab 6 notebook (a copy of the Step 2 notebook, executed). The flaw found while doing it is in `AI_AUDIT.md` (B4). The AI made these main choices, which the team must be able to defend:
- **B1:** `GridSearchCV` over `alpha` × `cap` (24 configurations) replaces the hand-set values. Result: alpha = 100, cap = 40 (flat surface, no practical change).
- **B2:** `GridSearchCV` over `C` × `class_weight` (26 configurations) replaces `validation_curve` over C. Result: **no class weights**; C = 0.316 is kept by the paired 1-SE rule.
- **Bagging:** bagging of the decision-tree champion, with `n_estimators` × `max_samples` chosen by grid search. Result: 100 trees, 70 % of the samples.
- **Soft voting:** soft voting of the 3 best families in CV (HGB + RF + ET). It is worse than HGB alone and is not kept.
- **Not changed** (the reason is written in the notebook): `RandomizedSearchCV` for the AutoML (the grid would be too large), stacking (it needs a K-fold partition), bagging B2 (a linear model limited by bias), and the Lab 6 traps (already avoided).
- The final model, the test results and the diagnostics are unchanged.

**Human verification:**
- [ ] Re-run the Lab 6 notebook on our machine and compare `s3_gridsearch_B1.csv`, `s3_gridsearch_B2.csv`, `s5_gridsearch_bagging.csv` and `s5_ensembles.csv` with the readings
- [ ] Decide the class weight of B2: CV prefers none (0.143 vs 0.129), validation prefers balanced (0.060 vs 0.049). The AI followed the CV
- [ ] Check in the scikit-learn developer guide that mixins must come before `BaseEstimator` (`AI_AUDIT.md`, B4)
- [ ] Check in the scikit-learn docs that `StackingClassifier` only accepts CV splitters that form a partition
- [ ] Re-measure the inference times on our machine before quoting them in the report
- [ ] Decide whether to try, in week 3, a voting of members that share the burst features (e.g. HGB + bagged tree), chosen on CV
- [ ] Put the ensemble table and the figures `s5_fig07_ensembles.png` / `s5_fig08_ensembles_confusion.png` in the final report, and push the code to GitHub (Lab 6, Part II)

**Decision:** _to be filled by the team._

---

## Other AI use (not critical decisions)

| # | Date | Tool | Prompt (summary) | Use of the output |
|---|---|---|---|---|
| O1 | 13/11/2026 | Claude (chat) | Help to choose a robotics classification problem and a dataset with basic cleaning | UR3 CobotOps dataset proposed and kept. Statistics re-computed later (entry 3) |
| O2 | 17/11/2026 | Claude (chat) | Whether we must choose between `grip_lost` and `Robot_ProtectiveStop` as the target | The AI recommended protective stops (108 events vs. 77). **The team chose `grip_lost`, against the AI recommendation**, and accepted fewer events (results with confidence intervals) |
| O3 | 22/11–25/11/2026 | Claude Code | Validation-plan proposals; `.venv`, `requirements.txt` and the exploratory notebook `step2_benchmark.ipynb` | Exploratory figures. The team rewrote the findings in its own words. The placeholder rows (`Current_J0 = 1.0` on empty rows) were found here |
| O4 | 25/11/2026 | Claude Code | Format the Step 2 notebook and move each helper function into its section | Single Step 2 notebook. Code organisation only, no change to the ML logic. A leftover chat text pasted in a markdown cell was found here and removed |
| O5 | 07/12/2026 | Claude Code | To-do list against the guidelines, repository clean-up, update of `PROMPT_LOG.md` and `AI_AUDIT.md` | `README.md`, `requirements.txt`, `.gitignore`, markdown corrections, these two files |
| O6 | 08/12/2026 | Claude Code | "quel modèle hors du cours serait adapté et pas compliqué à expliquer pour ce projet?" then "ajoute l'EBM dans le notebook lab 6" (which model outside the course would suit this project and be easy to explain; add the EBM to the Lab 6 notebook) | The AI proposed the Explainable Boosting Machine (MiniRocket as a second option; LSTM/CNN, Isolation Forest and XGBoost/LightGBM rejected) and added section 5.3c to the Lab 6 notebook: same pipeline, CV and validation rules, test not used, final model unchanged. **To check:** the EBM curves (`s5_fig09_ebm_shape_functions.png`) against the exploratory findings. The comparison of the EBM with the champions revealed the flaw `AI_AUDIT.md` B5 |
| O7 | 08/12/2026 | Claude Code | "mets à jour le prompt log et l'ai audit dans un seu et même fichier md", then "sépare en 2: prompt log et ao audit" and "réduit le prompt log à 3 ou 5 prompts critiques" (merge, then split again, then shorten these two files) | This version of `PROMPT_LOG.md` (5 critical entries + this table) and `AI_AUDIT.md` (references renumbered). No change to the ML logic |
| O8 | 08/12/2026 | Claude Code | "rédige le rapport final en Latex en anglais selon cette structure. Garde une mise en page sobre" (write the final report in LaTeX, in English, with the structure of the course slide) | First draft of `report/main.tex` and `report/figures/`, written from the executed Lab 6 notebook: every number in it comes from `outputs_notebook_lab6/`. **To check:** each number against the notebook tables, the reference "Yaşar Çıklaçandır" (completed from the Crossref record of DOI 10.21205/deufmd.2025278107), and the wording, which the team must rewrite in its own words before submission |
| O9 | 08/12/2026 | Claude Code | "fais une fiche style page html pour la revue du code pour la présentation de demain incluant: un lexique avec le vocabulaire clé, les schémas de chaque section et leur interprétation, un résumé des grandes étapes de ce projet" (an HTML sheet for the code review: glossary, figures of each section with their reading, summary of the steps) | `fiche_revue_code.html` (in French, for the team only: preparation of the oral, not a deliverable). Figures taken from the executed notebook outputs |
