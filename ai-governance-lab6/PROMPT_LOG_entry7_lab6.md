# PROMPT_LOG – entry to append (Lab 6: grid search and ensemble learning)

> Copy this entry at the end of `ai-governance/PROMPT_LOG.md` once the team has checked the boxes.

## 7. Lab 6 – grid search on the baselines and ensemble models

- **Date:** 07/12/2026
- **Decision category:** hyper-parameter tuning (baselines), ensemble learning (bagging, voting, stacking), model selection, metric choice

**Prompt (verbatim):**
> I ma currently working in a machine learning project. I am currently i=on the steps of week 3 and 4. but befor ethat we want to implement some notions we had in lab 6. as you see in that doccumet there is a part é that talks about the implementations to do to our code using the things seen in this lab. in the folder you have access, take in reference as the final code the project with our namams in it (notebook) and create a version with the lab 6 changes whre you will say if there is changes you did according to the lab 6 and if you see that it is not necesary you shall explain why not. so the last final version you don't change, yo create a new one.  you have also my answer of the first part of lab 6. try to not do extraordinary things but basic, easy to understand changes, going in line with the things we did in the lab6. then create an ai audit as the same style as the ai governance folder we have, but separately, that talks only about the changes we did here.

**AI output (summary):** the notebook `step2_lab6_notebook_QuentinCOURTOIS_IvanDEVERNOIS_MauricioESPINOZA.ipynb` (copy of the Step 2 notebook, executed, results in `outputs_notebook_lab6/`) and this folder. Main choices made by the AI and to be defended by the team:
- B1: `GridSearchCV` over `alpha` × `cap` (24 configurations) replaces the hand-set values → alpha = 100, cap = 40 (flat surface, no practical change);
- B2: `GridSearchCV` over `C` × `class_weight` (26 configurations) replaces `validation_curve` over C → **no class weights**, C = 0.316 kept by the paired 1-SE rule;
- bagging of the decision-tree champion, `n_estimators` × `max_samples` by grid search → 100 trees, 70 % samples;
- soft voting of the 3 best families in CV (HGB + RF + ET) → worse than HGB alone, not kept;
- not changed, with the reason written in the notebook: `RandomizedSearchCV` for the AutoML (grid too large), stacking (needs a K-fold partition), bagging B2 (linear model limited by bias), the Lab 6 traps (already avoided);
- final model, test results and diagnostics unchanged.

**Human verification (to tick before the oral defence):**
- [ ] Re-run the Lab 6 notebook on our machine and compare `s3_gridsearch_B1.csv`, `s3_gridsearch_B2.csv`, `s5_gridsearch_bagging.csv` and `s5_ensembles.csv` with the readings
- [ ] Decide the class weight of B2: CV prefers none (0.143 vs 0.129), validation prefers balanced (0.060 vs 0.049); the AI followed the CV
- [ ] Check in the scikit-learn developer guide that mixins must come before `BaseEstimator` (bug #1 of `AI_AUDIT_lab6.md`)
- [ ] Check in the scikit-learn docs that `StackingClassifier` only accepts CV splitters that form a partition
- [ ] Re-measure inference times on our machine before quoting them in the report
- [ ] Decide whether to try, in week 3, a voting of members that share the burst features (e.g. HGB + bagged tree), chosen on CV
- [ ] Put the ensemble table and figures `s5_fig07_ensembles.png` / `s5_fig08_ensembles_confusion.png` in the final report, and push the code to GitHub (Lab 6, Part II)

**Decision:** _to be filled by the team._
