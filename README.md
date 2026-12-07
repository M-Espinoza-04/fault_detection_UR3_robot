# Grip-loss early warning on a UR3 cobot

Machine Learning project – ESILV IRO2, 2026–2027 · Quentin Courtois, Mauricio Espinoza, Ivan Devernois

Every second, predict whether a grip loss will start on a UR3 cobot within the next N = 3 seconds, from its joint
currents, temperatures and speeds and its gripper current (UCI *UR3 CobotOps* dataset).

## Repository structure

| Path | Content |
|---|---|
| `problem_definition_ur3_Quentin_Courtois_Mauricio_Espinoza_Ivan_Devernois_ML_project_IRO2.pdf` | Step 1: problem definition |
| `step2_notebook_QuentinCOURTOIS_IvanDEVERNOIS_MauricioESPINOZA.ipynb` | Step 2: data analysis, learning plan, baselines, state of the art, AutoML v0.1 |
| `UR3CobotOps.csv` | dataset (French CSV format: `;` separator, `,` decimal) |
| `ai-governance/` | `PROMPT_LOG.md` (critical prompts) and `AI_AUDIT.md` (flawed AI outputs caught and corrected) |
| `requirements.txt` | Python dependencies |

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Open the notebook with the `.venv` kernel and use *Run All* (about 25 min; about 10 min with `C.FAST = True` in
section 0.2). The notebook must stay in the same folder as `UR3CobotOps.csv` (or in a sub-folder of it).
Figures and tables are written to `outputs_notebook/` (not versioned).
