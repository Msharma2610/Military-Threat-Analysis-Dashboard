GTD Threat Analysis Dashboard — Enhanced Version

Run locally

Create/activate a Python environment.

Install dependencies:

pip install -r requirements.txt

Start Streamlit:

streamlit run app.py

Upload globalterrorismdb_0718dist.csv in the sidebar.

Open Model comparison and click Run model comparison.

Review the leaderboard, ROC/PR curves and explainability tab.

Open Final report and download the HTML report.

Evaluation design

The application uses a chronological split:

72% training

8% validation

20% final test

The validation period is used for model selection and threshold selection. The final test period is reserved for final reporting.

Models

Logistic Regression

Random Forest

CatBoost (when installed)

Explainability

Global permutation importance on validation data

Local feature-ablation explanation for a selected validation record

Outputs

Model comparison CSV

Local explanation CSV

Filtered incident CSV

Final HTML project report

PowerPoint project presentation

Note

The dashboard is a historical/defensive analytical prototype. Model outputs should not be treated as live threat warnings, attribution decisions, intent assessments, or autonomous operational decisions.