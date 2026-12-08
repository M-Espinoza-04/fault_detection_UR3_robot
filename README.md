# Grip-loss early warning on a UR3 cobot

Machine Learning project – ESILV IRO2, 2026–2027 · Quentin Courtois, Mauricio Espinoza, Ivan Devernois

Every second, predict whether a grip loss will start on a UR3 cobot within the next N = 3 seconds, from its joint
currents, temperatures and speeds and its gripper current (UCI *UR3 CobotOps* dataset).

## Repository structure

| Path | Content |
|---|---|
| `notebooks/notebook_QuentinCOURTOIS_IvanDEVERNOIS_MauricioESPINOZA.ipynb` | Final notebook: data analysis, learning plan, baselines, state of the art, AutoML, Lab 6 changes (grid search, bagging, voting) and an Explainable Boosting Machine (§5.3c) |
| `notebooks/outputs_notebook_lab6/` | Tables (`tables/`) and figures (`figures/`) written by the notebook |
| `report/` | Final report: PDF, LaTeX source (`main.tex`) and the figures it uses (`figures/`) |
| `report_overleaf.zip` | The same report, ready to import into Overleaf (*New project → Upload project*) |
| `UR3CobotOps.csv` | Dataset (French CSV format: `;` separator, `,` decimal) |
| `ai_governance/` | `PROMPT_LOG.md` (critical prompts and other AI uses), `AI_AUDIT.md` (flawed AI outputs caught and corrected) and `CONTRIBUTIONS.md` (who did what) |
| `requirements.txt` | Python dependencies |

Earlier versions (problem definition, Step 2 scripts and notebook) are in the git history.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Open the notebook with the `.venv` kernel and use *Run All* (about 1 h 35 min on a laptop; faster with
`C.FAST = True` in section 0.2). The notebook finds `UR3CobotOps.csv` in its own folder or in one of its two parent
folders, so keep the repository structure. Figures and tables are written to `notebooks/outputs_notebook_lab6/`, which is versioned.

To compile the report, upload `report_overleaf.zip` to Overleaf, or run `pdflatex main.tex` twice in `report/`.
