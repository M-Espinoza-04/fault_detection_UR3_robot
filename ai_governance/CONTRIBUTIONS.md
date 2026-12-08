# CONTRIBUTIONS – ownership matrix

**Project:** Grip-loss early warning on a UR3 collaborative robot
**Team:** Quentin Courtois, Mauricio Espinoza, Ivan Devernois – ESILV IRO2, ML 2026

**L** = lead (wrote it and can defend it in detail). 

| Part of the project | Where | Quentin Courtois | Mauricio Espinoza | Ivan Devernois |
|---|---|---|---|---|
| Problem definition (Step 1) | git history | | | L |
| Data analysis and pre-processing | notebook §1 | L | | |
| Learning and testing plan (split, CV, leakage checks) | notebook §2 | L | | |
| Baselines B1 / B2 and calibration | notebook §3 | | L | |
| State of the art and protocol re-run | notebook §4 | | L | |
| AutoML, final model and test evaluation | notebook §5 | | | L |
| Lab 6 changes (grid search, bagging, voting) | notebook §3.1b, §3.2, §5.3b | | | L |
| Explainable Boosting Machine | notebook §5.3c | | | L |
| Final report (LaTeX) | `report/` | L | | |
| AI governance (prompt log, AI audit) | `ai_governance/` | L | | |
| Repository, README, requirements | root | | | L |

**AI assistance:** Claude and Claude Code were used across these parts; each use is disclosed in [`PROMPT_LOG.md`](PROMPT_LOG.md) and the flaws we caught are in [`AI_AUDIT.md`](AI_AUDIT.md).
