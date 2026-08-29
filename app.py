"""
GTD Threat Analysis Dashboard - Enhanced Project Version
==========================================================

Run:
    streamlit run app_enhanced.py

Upload:
    globalterrorismdb_0718dist.csv

Features:
    * Historical GTD analytics
    * Chronological 72/8/20 train/validation/test evaluation
    * Model comparison: Logistic Regression, Random Forest, CatBoost
    * ROC and precision-recall curves
    * Validation-only threshold selection
    * Global feature analysis using permutation importance
    * Model explainability / local case explanation using permutation ablation
    * Downloadable CSV outputs
    * Downloadable HTML final report
    * Presentation-ready dashboard layout

Scope:
    Historical, defensive, analytical/educational use only.
    Not a live threat-warning, attribution, intent, or operational targeting system.
"""

from __future__ import annotations

import base64
import io
import hashlib
from datetime import datetime
from html import escape
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Optional model
try:
    from catboost import CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="GTD Threat Analysis",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM STYLE
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 85% 0%, #19324a 0%, #0b1622 36%, #08111b 100%);
    }
    [data-testid="stSidebar"] { background: #101f2d; }
    [data-testid="stSidebar"] * { color: #e4edf6; }
    h1 { color: #f4f7fa !important; letter-spacing: .02em; }
    h2, h3 { color: #d8e8f5 !important; }
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #132b3e, #172234);
        border: 1px solid #2e566e;
        border-radius: 12px;
        padding: 14px;
    }
    [data-testid="stMetricLabel"] { color: #9fb6c8 !important; }
    [data-testid="stMetricValue"] { color: #f2c14e !important; }
    .stTabs [data-baseweb="tab-list"] { gap: 10px; }
    .stTabs [data-baseweb="tab"] { border-radius: 7px 7px 0 0; color: #bdd1df; }
    .stTabs [aria-selected="true"] { color: #f2c14e !important; border-bottom-color: #f2c14e !important; }
    .project-card {
        background: rgba(18, 35, 50, 0.82);
        border: 1px solid #2e566e;
        border-radius: 12px;
        padding: 16px;
        min-height: 125px;
    }
    .project-card h4 { color: #f4f7fa; margin: 0 0 8px 0; }
    .project-card p { color: #afc1cf; margin: 0; line-height: 1.45; }
    .small-note { color: #9fb6c8; font-size: 0.9rem; }

    .hero-clean { padding-bottom: 18px; }

.hero {
        background: linear-gradient(135deg, rgba(20,45,65,.95), rgba(11,22,34,.98));
        border: 1px solid #2e566e;
        border-radius: 18px;
        padding: 24px 26px;
        margin: 4px 0 20px 0;
        box-shadow: 0 12px 32px rgba(0,0,0,.18);
    }
    .hero-kicker {
        color: #f2c14e;
        font-size: .78rem;
        font-weight: 700;
        letter-spacing: .14em;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    .hero-title {
        color: #f4f7fa;
        font-size: 2.15rem;
        font-weight: 750;
        line-height: 1.1;
        margin-bottom: 8px;
    }
    .hero-subtitle {
        color: #afc1cf;
        font-size: 1rem;
        line-height: 1.5;
        max-width: 900px;
    }
    .status-pill {
        display: inline-block;
        padding: 5px 10px;
        border-radius: 999px;
        border: 1px solid #2e566e;
        background: rgba(17,35,50,.78);
        color: #cfe0ec;
        font-size: .78rem;
        margin-right: 8px;
        margin-top: 12px;
    }
    .insight-card {
        background: rgba(17,32,45,.88);
        border: 1px solid #2e566e;
        border-left: 4px solid #f2c14e;
        border-radius: 10px;
        padding: 14px 16px;
        margin: 8px 0;
    }
    .section-label {
        color: #8fa9bb;
        font-size: .76rem;
        text-transform: uppercase;
        letter-spacing: .12em;
        font-weight: 700;
        margin: 4px 0 8px 0;
    }
    div[data-testid="stMetric"] {
        min-height: 105px;
    }
    div[data-testid="stMetricValue"] {
        font-variant-numeric: tabular-nums;
    }
    #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# DATA CONFIG
# ============================================================

REQUIRED_COLUMNS = [
    "eventid", "iyear", "imonth", "iday", "country_txt", "region_txt",
    "provstate", "city", "latitude", "longitude", "success", "suicide",
    "attacktype1_txt", "targtype1_txt", "weaptype1_txt", "gname", "nkill",
    "nwound", "property", "ishostkid", "nhostkid", "summary",
]

# Expanded leakage-safe / retrospective model feature set.
# Outcome variables (nkill, nwound, casualties) are intentionally excluded
# because they are used to construct the high_impact label.
MODEL_FEATURES = [
    "iyear",
    "imonth",
    "iday",
    "region_txt",
    "country_txt",
    "provstate",
    "city",
    "attacktype1_txt",
    "targtype1_txt",
    "weaptype1_txt",
    "success",
    "suicide",
    "property",
    "ishostkid",
]

CATEGORICAL_MODEL_FEATURES = [
    "region_txt",
    "country_txt",
    "provstate",
    "city",
    "attacktype1_txt",
    "targtype1_txt",
    "weaptype1_txt",
]

MODEL_ORDER = [
    "Logistic Regression",
    "Random Forest",
    "CatBoost",
]


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data(show_spinner="Loading GTD records...")
def load_gtd(file_bytes: bytes) -> pd.DataFrame:
    header = pd.read_csv(
        io.BytesIO(file_bytes),
        nrows=0,
        encoding="latin1",
    ).columns.tolist()

    available = [c for c in REQUIRED_COLUMNS if c in header]
    if not available:
        raise ValueError(
            "None of the expected GTD columns were found in the uploaded CSV."
        )

    data = pd.read_csv(
        io.BytesIO(file_bytes),
        usecols=available,
        low_memory=False,
        encoding="latin1",
        encoding_errors="replace",
    )

    numeric_columns = [
        "iyear", "imonth", "iday", "latitude", "longitude",
        "success", "suicide", "property", "ishostkid",
        "nhostkid", "nkill", "nwound",
    ]

    for col in numeric_columns:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    if "nkill" not in data.columns:
        data["nkill"] = 0.0
    else:
        data["nkill"] = (
            pd.to_numeric(data["nkill"], errors="coerce")
            .fillna(0)
            .clip(lower=0)
        )

    if "nwound" not in data.columns:
        data["nwound"] = 0.0
    else:
        data["nwound"] = (
            pd.to_numeric(data["nwound"], errors="coerce")
            .fillna(0)
            .clip(lower=0)
        )

    data["casualties"] = data["nkill"] + data["nwound"]

    # Retrospective historical-severity label.
    data["high_impact"] = (
        (data["nkill"] >= 5) | (data["casualties"] >= 20)
    ).astype(int)

    if "iyear" in data.columns:
        month_source = (
            data["imonth"] if "imonth" in data.columns
            else pd.Series(1, index=data.index)
        )
        day_source = (
            data["iday"] if "iday" in data.columns
            else pd.Series(1, index=data.index)
        )
        month = (
            pd.to_numeric(month_source, errors="coerce")
            .fillna(1)
            .clip(1, 12)
        )
        day = (
            pd.to_numeric(day_source, errors="coerce")
            .fillna(1)
            .clip(1, 31)
        )
        data["event_date"] = pd.to_datetime(
            {
                "year": pd.to_numeric(data["iyear"], errors="coerce"),
                "month": month,
                "day": day,
            },
            errors="coerce",
        )
    else:
        data["event_date"] = pd.NaT

    return data


# ============================================================
# GENERIC HELPERS
# ============================================================

def safe_options(frame: pd.DataFrame, column: str) -> list[str]:
    if column not in frame.columns:
        return []
    return sorted(frame[column].dropna().astype(str).unique().tolist())


def file_signature(uploaded_file) -> str:
    return hashlib.sha256(
        uploaded_file.getvalue()[:1_000_000]
    ).hexdigest()


def pct(x: float) -> str:
    return f"{x:.1%}"


def importance_interpretation(value: float) -> str:
    """Convert permutation importance into an easy-to-read interpretation."""
    if value < 0:
        return "Negative / unstable"
    if value < 0.01:
        return "Low / negligible"
    if value < 0.05:
        return "Moderate"
    return "Strong"



def calibration_interpretation(brier: float) -> str:
    """Provide a cautious, descriptive interpretation of the Brier score."""
    if brier < 0.10:
        return "Lower probability error on this test set."
    if brier < 0.20:
        return "Moderate probability error on this test set."
    return "Higher probability error; predicted probabilities may benefit from calibration."


def generate_key_findings(data: pd.DataFrame, filtered: pd.DataFrame, model_results: Optional[dict]) -> list[str]:
    """Generate compact, descriptive findings from the current filtered dataset."""
    findings: list[str] = []
    if filtered.empty:
        return ["No records match the current filters."]

    if "country_txt" in filtered.columns and filtered["country_txt"].notna().any():
        country = filtered["country_txt"].mode().iat[0]
        findings.append(f"Highest incident volume in the current view: {country}.")

    if "attacktype1_txt" in filtered.columns and filtered["attacktype1_txt"].notna().any():
        attack = filtered["attacktype1_txt"].mode().iat[0]
        findings.append(f"Most common recorded attack type: {attack}.")

    if "iyear" in filtered.columns and filtered["iyear"].notna().any():
        peak = int(filtered.groupby("iyear").size().idxmax())
        findings.append(f"Peak incident volume in the selected period: {peak}.")

    if "high_impact" in filtered.columns:
        findings.append(f"Historical high-impact share in the filtered view: {filtered['high_impact'].mean():.1%}.")

    if model_results is not None:
        best = model_results["best_model"]
        row = model_results["comparison"]
        row = row[row["Model"] == best].iloc[0]
        findings.append(f"Best model by validation PR-AUC: {best} (test PR-AUC {row['Test PR-AUC']:.3f}).")

    return findings[:5]


def data_quality_score(quality: pd.DataFrame) -> float:
    """Mean field completeness, expressed as a 0-1 score."""
    if quality is None or quality.empty:
        return 0.0
    return float(quality["Completeness"].mean())


def threshold_metrics(
    y_true: np.ndarray,
    probability: np.ndarray,
    threshold: float,
) -> dict:
    pred = (probability >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "confusion": confusion_matrix(y_true, pred, labels=[0, 1]),
        "alert_rate": float(pred.mean()),
        "predictions": pred,
    }


def best_f1_threshold(
    y_true: np.ndarray,
    probability: np.ndarray,
) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    if len(thresholds) == 0:
        return 0.50
    f1 = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    )
    idx = int(np.nanargmax(f1))
    return float(thresholds[idx])


def threshold_for_precision(
    y_true: np.ndarray,
    probability: np.ndarray,
    target_precision: float,
) -> Optional[float]:
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    if len(thresholds) == 0:
        return None
    df = pd.DataFrame({
        "Threshold": thresholds,
        "Precision": precision[:-1],
        "Recall": recall[:-1],
    })
    candidates = df[df["Precision"] >= target_precision]
    if candidates.empty:
        return None
    return float(
        candidates.sort_values(
            ["Recall", "Threshold"],
            ascending=[False, True],
        ).iloc[0]["Threshold"]
    )


def build_pr_curve(y_true: np.ndarray, probability: np.ndarray) -> pd.DataFrame:
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    return pd.DataFrame({
        "Threshold": np.append(thresholds, 1.0),
        "Precision": precision,
        "Recall": recall,
    }).sort_values("Recall")


def make_preprocessor(categorical: list[str], numeric: list[str]) -> ColumnTransformer:
    transformers = []

    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline([
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    (
                        "encode",
                        OneHotEncoder(
                            handle_unknown="ignore",
                            min_frequency=10,
                        ),
                    ),
                ]),
                categorical,
            )
        )

    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline([
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]),
                numeric,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def model_configurations(categorical: list[str], numeric: list[str]) -> dict:
    configs = {}

    preprocess = make_preprocessor(categorical, numeric)
    configs["Logistic Regression"] = Pipeline([
        ("preprocess", preprocess),
        (
            "model",
            LogisticRegression(
                max_iter=3000,
                solver="lbfgs",
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])

    preprocess_rf = make_preprocessor(categorical, numeric)
    configs["Random Forest"] = Pipeline([
        ("preprocess", preprocess_rf),
        (
            "model",
            RandomForestClassifier(
                n_estimators=150,
                min_samples_leaf=4,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])

    if CATBOOST_AVAILABLE:
        configs["CatBoost"] = CatBoostClassifier(
            iterations=300,
            depth=7,
            learning_rate=0.05,
            l2_leaf_reg=5,
            loss_function="Logloss",
            eval_metric="AUC",
            auto_class_weights="Balanced",
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
        )

    return configs


# ============================================================
# MODEL COMPARISON / TRAINING
# ============================================================

@st.cache_resource(show_spinner="Training and comparing models...")
def run_model_comparison(data: pd.DataFrame):
    usable = (
        data.dropna(subset=["high_impact", "event_date"])
        .copy()
        .sort_values(["event_date"] + (["eventid"] if "eventid" in data.columns else []))
        .reset_index(drop=True)
    )

    if len(usable) < 200:
        raise ValueError(
            "At least 200 usable dated records are recommended for the full comparison."
        )

    features = [c for c in MODEL_FEATURES if c in usable.columns]
    if not features:
        raise ValueError("No configured model features are available in the uploaded dataset.")

    categorical = [c for c in CATEGORICAL_MODEL_FEATURES if c in features]
    numeric = [c for c in features if c not in categorical]

    for c in numeric:
        usable[c] = pd.to_numeric(usable[c], errors="coerce")
    for c in categorical:
        usable[c] = usable[c].fillna("Unknown").astype(str)

    split_at = int(len(usable) * 0.80)
    development = usable.iloc[:split_at].copy()
    test = usable.iloc[split_at:].copy()

    validation_at = int(len(development) * 0.90)
    train = development.iloc[:validation_at].copy()
    validation = development.iloc[validation_at:].copy()

    for name, frame in [("training", train), ("validation", validation), ("test", test)]:
        if frame["high_impact"].nunique() < 2:
            raise ValueError(
                f"The chronological {name} period contains only one target class. "
                "A reliable binary evaluation is not possible with this split."
            )

    X_train = train[features].copy()
    X_val = validation[features].copy()
    X_test = test[features].copy()
    y_train = train["high_impact"].to_numpy()
    y_val = validation["high_impact"].to_numpy()
    y_test = test["high_impact"].to_numpy()

    configs = model_configurations(categorical, numeric)
    outputs = {}

    for model_name, model in configs.items():
        if model_name == "CatBoost":
            model.fit(
                X_train,
                y_train,
                cat_features=categorical,
                eval_set=(X_val, y_val),
                early_stopping_rounds=50,
                verbose=False,
            )
        else:
            model.fit(X_train, y_train)

        val_prob = model.predict_proba(X_val)[:, 1]
        test_prob = model.predict_proba(X_test)[:, 1]

        # Test probability calibration diagnostics. The test set is used only
        # to assess calibration; no calibration parameters are fitted here.
        try:
            frac_pos, mean_pred = calibration_curve(
                y_test, test_prob, n_bins=8, strategy="quantile"
            )
            brier = brier_score_loss(y_test, test_prob)
        except Exception:
            frac_pos, mean_pred = np.array([]), np.array([])
            brier = float("nan")

        threshold = best_f1_threshold(y_val, val_prob)
        val_metrics = threshold_metrics(y_val, val_prob, threshold)
        test_metrics = threshold_metrics(y_test, test_prob, threshold)

        outputs[model_name] = {
            "model": model,
            "validation_probability": val_prob,
            "test_probability": test_prob,
            "calibration_fraction_positive": frac_pos,
            "calibration_mean_predicted": mean_pred,
            "brier_score": brier,
            "validation_threshold": threshold,
            "validation_metrics": val_metrics,
            "test_metrics": test_metrics,
            "validation_pr_curve": build_pr_curve(y_val, val_prob),
            "test_pr_curve": build_pr_curve(y_test, test_prob),
            "test_fpr": None,
            "test_tpr": None,
            "features": features,
            "categorical": categorical,
            "numeric": numeric,
        }

        fpr, tpr, _ = roc_curve(y_test, test_prob)
        outputs[model_name]["test_fpr"] = fpr
        outputs[model_name]["test_tpr"] = tpr

        # Global permutation importance is computed lazily in the Explainability tab.
        # This keeps Model Comparison lightweight enough for Streamlit Community Cloud.
        outputs[model_name]["permutation_importance"] = None

    rows = []
    for model_name in outputs:
        out = outputs[model_name]
        vm = out["validation_metrics"]
        tm = out["test_metrics"]
        rows.append({
            "Model": model_name,
            "Validation ROC-AUC": roc_auc_score(y_val, out["validation_probability"]),
            "Validation PR-AUC": average_precision_score(y_val, out["validation_probability"]),
            "Validation F1": vm["f1"],
            "Validation threshold": out["validation_threshold"],
            "Test ROC-AUC": roc_auc_score(y_test, out["test_probability"]),
            "Test PR-AUC": average_precision_score(y_test, out["test_probability"]),
            "Test Accuracy": tm["accuracy"],
            "Test Precision": tm["precision"],
            "Test Recall": tm["recall"],
            "Test F1": tm["f1"],
            "Test Alert Rate": tm["alert_rate"],
        })

    comparison = (
        pd.DataFrame(rows)
        .sort_values("Test PR-AUC", ascending=False)
        .reset_index(drop=True)
    )

    # Model selection is performed on validation data only.
    # The final test period is reserved for unbiased reporting.
    comparison = comparison.sort_values(
        ["Validation PR-AUC", "Validation ROC-AUC"],
        ascending=False,
    ).reset_index(drop=True)
    comparison["Selection criterion"] = "Validation PR-AUC"

    best_model = comparison.iloc[0]["Model"]

    return {
        "outputs": outputs,
        "comparison": comparison,
        "best_model": best_model,
        "train_records": len(train),
        "validation_records": len(validation),
        "test_records": len(test),
        "development_records": len(development),
        "total_records": len(usable),
        "training_period": f"{int(train['iyear'].min())}–{int(train['iyear'].max())}",
        "validation_period": f"{int(validation['iyear'].min())}–{int(validation['iyear'].max())}",
        "test_period": f"{int(test['iyear'].min())}–{int(test['iyear'].max())}",
        "y_train": y_train,
        "y_validation": y_val,
        "y_test": y_test,
        "X_train": X_train,
        "X_validation": X_val,
        "X_test": X_test,
        "features": features,
        "categorical": categorical,
        "numeric": numeric,
    }


# ============================================================
# FILTERS / TABLES
# ============================================================

def apply_filters(data: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Operational filters")

    years = data["iyear"].dropna() if "iyear" in data.columns else pd.Series(dtype=float)
    if not years.empty:
        year_range = st.sidebar.slider(
            "Incident year",
            int(years.min()),
            int(years.max()),
            (int(years.min()), int(years.max())),
        )
    else:
        year_range = None

    regions = st.sidebar.multiselect("Region", safe_options(data, "region_txt"))
    countries = st.sidebar.multiselect("Country", safe_options(data, "country_txt"))
    attack_types = st.sidebar.multiselect("Attack type", safe_options(data, "attacktype1_txt"))

    filtered = data.copy()
    if year_range is not None:
        filtered = filtered[filtered["iyear"].between(*year_range)]

    for col, values in [
        ("region_txt", regions),
        ("country_txt", countries),
        ("attacktype1_txt", attack_types),
    ]:
        if values and col in filtered.columns:
            filtered = filtered[filtered[col].isin(values)]

    return filtered


def top_table(data: pd.DataFrame, group: str, title: str, count: int = 10) -> None:
    required = [group, "eventid", "nkill", "nwound"]
    if not all(c in data.columns for c in required):
        st.info(f"Insufficient data available for {title}.")
        return

    chart = (
        data.groupby(group, dropna=True)
        .agg(
            Incidents=("eventid", "count"),
            Killed=("nkill", "sum"),
            Wounded=("nwound", "sum"),
        )
        .sort_values("Incidents", ascending=False)
        .head(count)
        .reset_index()
    )

    if chart.empty:
        st.info(f"No records available for {title}.")
        return

    fig = px.bar(
        chart.sort_values("Incidents"),
        x="Incidents",
        y=group,
        orientation="h",
        color="Killed",
        color_continuous_scale="Reds",
        title=title,
    )
    fig.update_layout(height=390, margin=dict(l=10, r=10, t=45, b=10))
    st.plotly_chart(fig, width="stretch")


# ============================================================
# HTML REPORT BUILDER
# ============================================================

def df_to_html(df: pd.DataFrame, max_rows: int = 20) -> str:
    if df is None or df.empty:
        return "<p>No data available.</p>"
    return df.head(max_rows).to_html(index=False, classes="report-table", border=0)


def build_final_report(
    data: pd.DataFrame,
    filtered: pd.DataFrame,
    model_results: Optional[dict],
) -> str:
    generated = datetime.now().strftime("%d %B %Y, %H:%M")

    total = len(data)
    filtered_n = len(filtered)
    fatalities = int(data["nkill"].sum()) if "nkill" in data.columns else 0
    injuries = int(data["nwound"].sum()) if "nwound" in data.columns else 0
    high_rate = float(data["high_impact"].mean()) if total else 0

    quality_fields = {
        "Country": "country_txt",
        "Region": "region_txt",
        "City": "city",
        "Latitude": "latitude",
        "Longitude": "longitude",
        "Attack type": "attacktype1_txt",
        "Target sector": "targtype1_txt",
        "Weapon type": "weaptype1_txt",
        "Attributed group (coded field)": "gname",
        "Summary": "summary",
    }
    quality_rows = []
    for label, col in quality_fields.items():
        if col in data.columns:
            quality_rows.append({
                "Field": label,
                "Completeness": data[col].notna().mean(),
                "Missing": int(data[col].isna().sum()),
            })
    quality_df = pd.DataFrame(quality_rows)
    if not quality_df.empty:
        quality_df["Completeness"] = quality_df["Completeness"].map(lambda x: f"{x:.1%}")

    comparison_html = "<p>Model was not trained in this session.</p>"
    best_model_html = "<p>Run model comparison from the dashboard.</p>"
    feature_html = "<p>No model feature analysis is available yet.</p>"

    if model_results is not None:
        comp = model_results["comparison"].copy()
        for col in [
            "Validation F1", "Validation threshold",
            "Test Accuracy", "Test Precision", "Test Recall",
            "Test F1", "Test Alert Rate"
        ]:
            if col in comp.columns:
                comp[col] = comp[col].map(lambda x: f"{x:.3f}")
        best_model = model_results["best_model"]
        comparison_html = df_to_html(comp, max_rows=10)
        best_model_html = f"<strong>{escape(best_model)}</strong> (selected by validation PR-AUC)."

        imp_obj = model_results["outputs"][best_model].get("permutation_importance")
        imp = imp_obj.copy() if isinstance(imp_obj, pd.DataFrame) else pd.DataFrame()
        if not imp.empty:
            imp["Importance"] = imp["Importance"].map(lambda x: f"{x:.4f}")
            feature_html = df_to_html(imp, max_rows=15)

    return f"""<!DOCTYPE html>
<html lang='en'>
<head>
<meta charset='utf-8'>
<title>GTD Threat Analysis - Final Project Report</title>
<style>
body {{ font-family: Arial, Helvetica, sans-serif; margin: 40px; color: #17202a; line-height: 1.5; }}
h1 {{ color: #0b2a3d; margin-bottom: 4px; }}
h2 {{ color: #0f4c6e; border-bottom: 1px solid #d5dde4; padding-bottom: 5px; }}
.meta {{ color:#64748b; margin-bottom: 25px; }}
.grid {{ display:grid; grid-template-columns: repeat(4, 1fr); gap:12px; }}
.card {{ border:1px solid #d5dde4; border-radius:10px; padding:14px; background:#f7fafc; }}
.card .label {{ color:#64748b; font-size:12px; }}
.card .value {{ font-size:23px; font-weight:700; margin-top:4px; }}
.report-table {{ width:100%; border-collapse:collapse; margin-top:10px; font-size:13px; }}
.report-table th {{ background:#0b2a3d; color:white; text-align:left; padding:8px; }}
.report-table td {{ border-bottom:1px solid #e5e7eb; padding:8px; }}
.note {{ background:#fff8e6; border-left:4px solid #d4a017; padding:12px; }}
.footer {{ margin-top:30px; color:#6b7280; font-size:12px; }}
</style>
</head>
<body>
<h1>GTD Threat Analysis Dashboard — Final Project Report</h1>
<div class='meta'>Generated {generated}</div>

<div class='grid'>
<div class='card'><div class='label'>Source records</div><div class='value'>{total:,}</div></div>
<div class='card'><div class='label'>Filtered records</div><div class='value'>{filtered_n:,}</div></div>
<div class='card'><div class='label'>Fatalities</div><div class='value'>{fatalities:,}</div></div>
<div class='card'><div class='label'>Historical high-impact share</div><div class='value'>{high_rate:.1%}</div></div>
</div>

<h2>1. Project scope</h2>
<p>This dashboard performs historical incident analytics and retrospective incident-severity classification using GTD-style data. The model label is defined from reported fatalities/casualties; it is not a live warning, intent assessment, attribution decision, or operational targeting system.</p>

<h2>2. Data coverage</h2>
<p>The dashboard reads essential GTD fields, performs numeric coercion, derives total casualties and a historical high-impact label, and constructs an event date from year/month/day.</p>
{df_to_html(quality_df, max_rows=20)}

<h2>3. ML evaluation design</h2>
<p>The data are sorted chronologically and divided into 80% development and 20% final test. The 80% development portion is split into 72% training and 8% validation. Threshold selection is performed on validation data; the final 20% is used only for final test evaluation.</p>
<p><strong>Training:</strong> {model_results['training_period'] if model_results else '—'} &nbsp; | &nbsp; <strong>Validation:</strong> {model_results['validation_period'] if model_results else '—'} &nbsp; | &nbsp; <strong>Test:</strong> {model_results['test_period'] if model_results else '—'}</p>

<h2>4. Model comparison</h2>
<p>Best model: {best_model_html}</p>
{comparison_html}

<h2>5. Feature analysis / explainability</h2>
<p>Global feature analysis uses model-agnostic permutation importance computed on the validation period. Larger values indicate a larger drop in validation average-precision when that raw feature is permuted.</p>
{feature_html}

<h2>6. Dashboard capabilities</h2>
<ul>
<li>Executive historical brief</li>
<li>Situation trends and high-volume regions/countries</li>
<li>Geospatial incident visualization</li>
<li>Tactics, targets, weapons and attributed groups</li>
<li>Model comparison and evaluation</li>
<li>ROC and precision-recall analysis</li>
<li>Feature importance and explainability</li>
<li>Data quality monitoring</li>
<li>CSV exports and final HTML report</li>
</ul>

<div class='note'><strong>Interpretation note:</strong> predictive performance on historical data does not imply causality, intent, culpability, or future operational risk. Results should be interpreted alongside validated sources and human review.</div>

<div class='footer'>GTD Threat Analysis Dashboard | Academic/educational analytical prototype</div>
</body>
</html>"""


# ============================================================
# MAIN APP
# ============================================================

# -----------------------------
# Presentation mode control
# -----------------------------

demo_mode = st.sidebar.toggle(
    "🎓 Project presentation mode",
    value=False,
    help="Use a cleaner presentation-oriented view during demonstrations.",
    key="project_presentation_mode",
)

# -----------------------------
# Header
# -----------------------------

if demo_mode:
    st.markdown(
        """
        <div class='hero hero-clean'>
            <div class='hero-kicker'>Historical Intelligence Analytics Platform</div>
            <div class='hero-title'>🛡️ Threat Intelligence Analytics</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <div class='hero'>
            <div class='hero-kicker'>Historical Intelligence Analytics Platform</div>
            <div class='hero-title'>🛡️ Threat Intelligence Analytics</div>
            <div class='hero-subtitle'>
                Historical incident analysis, machine-learning severity assessment,
                model comparison and explainability in a presentation-ready analytical workspace.
            </div>
            <div>
                <span class='status-pill'>Historical dataset</span>
                <span class='status-pill'>Chronological evaluation</span>
                <span class='status-pill'>72 / 8 / 20 split</span>
                <span class='status-pill'>Validation-selected threshold</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.sidebar.markdown("### ANALYSIS CONTROLS")
st.sidebar.caption("Configure the historical analytical workspace.")

upload = st.sidebar.file_uploader(
    "📁 Upload GTD CSV",
    type=["csv"],
    help="Upload globalterrorismdb_0718dist.csv or a compatible GTD export.",
)

if upload is None:
    st.info("Upload the CSV in the sidebar to begin.")
    if not demo_mode:
        st.markdown(
            """
            <div class='project-card'>
            <h4>Project workflow</h4>
            <p>Upload → clean → explore → chronological 72/8/20 split → compare models →
            select validation threshold → evaluate final test → explain features → export report.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.stop()

# Treat a newly uploaded CSV as a new analysis session.
current_signature = file_signature(upload)
if st.session_state.get("dataset_signature") != current_signature:
    st.session_state.pop("model_results", None)
    st.session_state["model_status"] = "Not trained"
    st.session_state["dataset_signature"] = current_signature

try:
    data = load_gtd(upload.getvalue())
except Exception as exc:
    st.error(f"Unable to load CSV: {exc}")
    st.stop()

# Warn about missing columns
missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
if missing and not demo_mode:
    st.warning(
        "Some expected GTD fields are missing: " + ", ".join(missing)
    )

filtered = apply_filters(data)

# ============================================================
# TOP METRICS
# ============================================================

total = len(filtered)
fatalities = int(filtered["nkill"].sum()) if "nkill" in filtered.columns else 0
injuries = int(filtered["nwound"].sum()) if "nwound" in filtered.columns else 0
high_rate = float(filtered["high_impact"].mean()) if total else 0.0

model_status_label = st.session_state.get("model_status")
if model_status_label is None:
    model_status_label = "Trained" if st.session_state.get("model_results") is not None else "Not trained"

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Incidents", f"{total:,}")
c2.metric("Fatalities", f"{fatalities:,}")
c3.metric("Injuries", f"{injuries:,}")
c4.metric("High-impact", f"{high_rate:.1%}")
c5.metric("Model status", model_status_label)


# ============================================================
# TABS
# ============================================================

tabs = st.tabs([
    "Overview",
    "Situation",
    "Geography",
    "Tactics",
    "Model comparison",
    "Model assessment",
    "Explainability",
    "Data quality",
    "Final report",
    "Incident records",
])

(
    tab_brief,
    tab_overview,
    tab_geography,
    tab_tactics,
    tab_model,
    tab_assessment,
    tab_explain,
    tab_quality,
    tab_report,
    tab_records,
) = tabs


# ============================================================
# EXECUTIVE BRIEF
# ============================================================

with tab_brief:
    st.subheader("Executive overview")
    st.markdown(
        """
        <div class='section-label'>Executive situation summary</div>
        """,
        unsafe_allow_html=True,
    )

    if filtered.empty:
        st.warning("No records match the current filters.")
    else:
        top_country = (
            filtered["country_txt"].mode().iat[0]
            if "country_txt" in filtered.columns and filtered["country_txt"].notna().any()
            else "Not recorded"
        )
        top_attack = (
            filtered["attacktype1_txt"].mode().iat[0]
            if "attacktype1_txt" in filtered.columns and filtered["attacktype1_txt"].notna().any()
            else "Not recorded"
        )
        peak_year = (
            int(filtered.groupby("iyear").size().idxmax())
            if "iyear" in filtered.columns and not filtered.empty
            else "N/A"
        )

        a, b, c, d = st.columns(4)
        a.metric("Peak incident year", peak_year)
        b.metric("Highest-volume country", top_country)
        c.metric("Most common attack type", top_attack)
        d.metric("Fatalities per incident", f"{fatalities / total:.2f}" if total else "0.00")

        st.markdown(
            f"""
            **Coverage:** {int(filtered['iyear'].min()) if 'iyear' in filtered.columns else 'N/A'}–
            {int(filtered['iyear'].max()) if 'iyear' in filtered.columns else 'N/A'}  
            **Records:** {total:,}  
            **Fatalities:** {fatalities:,}  
            **Injuries:** {injuries:,}  
            **Historical high-impact share:** {high_rate:.1%}
            """
        )

        if st.session_state.get("model_results") is not None:
            overview_results = st.session_state["model_results"]
            overview_best = overview_results["best_model"]
            overview_row = overview_results["comparison"]
            overview_row = overview_row[overview_row["Model"] == overview_best].iloc[0]
            oa, ob, oc = st.columns(3)
            oa.metric("Best model", overview_best)
            ob.metric("Test ROC-AUC", f"{overview_row['Test ROC-AUC']:.3f}")
            oc.metric("Test PR-AUC", f"{overview_row['Test PR-AUC']:.3f}")

        st.markdown("### Key historical findings")
        findings = generate_key_findings(data, filtered, st.session_state.get("model_results"))
        for i, finding in enumerate(findings, start=1):
            st.markdown(f"**{i:02d}**  {finding}")

        if not demo_mode:
            st.info(
                "This brief describes historical data under the current filters. "
                "It is not a live threat warning, attribution decision, or intent assessment."
            )

            st.markdown(
                f"""
                <div class='insight-card'>
                    <strong>Analyst takeaway:</strong> The current filtered view contains
                    <strong>{total:,}</strong> incidents with a historical high-impact share of
                    <strong>{high_rate:.1%}</strong>. Use the trend, geography and incident-pattern
                    views below to investigate where this historical burden is concentrated.
                </div>
                """,
                unsafe_allow_html=True,
            )


# ============================================================
# SITUATION OVERVIEW
# ============================================================

with tab_overview:
    st.subheader("Situation overview")

    if all(c in filtered.columns for c in ["iyear", "eventid", "nkill"]):
        annual = (
            filtered.groupby("iyear", as_index=False)
            .agg(
                Incidents=("eventid", "count"),
                Fatalities=("nkill", "sum"),
            )
        )

        fig = px.line(
            annual,
            x="iyear",
            y=["Incidents", "Fatalities"],
            markers=True,
            title="Incident and fatality trend",
            template="plotly_dark",
        )
        fig.update_layout(height=430, xaxis_title="Year", yaxis_title="Count")
        st.plotly_chart(fig, width="stretch")

        left, right = st.columns(2)
        with left:
            top_table(filtered, "region_txt", "Highest-volume regions")
        with right:
            top_table(filtered, "country_txt", "Highest-volume countries")
    else:
        st.info("Insufficient fields for the situation overview.")


# ============================================================
# GEOGRAPHY
# ============================================================

with tab_geography:
    st.subheader("Geographic incident picture")

    required_geo = ["latitude", "longitude", "high_impact", "casualties", "country_txt"]
    if not all(c in filtered.columns for c in required_geo):
        st.info("Latitude/longitude or required geographic fields are unavailable.")
    else:
        points = filtered.dropna(subset=["latitude", "longitude"]).copy()
        points = points[
            points["latitude"].between(-90, 90)
            & points["longitude"].between(-180, 180)
        ]
        if len(points) > 30000:
            points = points.sample(30000, random_state=42)

        if points.empty:
            st.info("No valid coordinates are available for the current filters.")
        else:
            hover = {
                "nkill": True,
                "nwound": True,
                "latitude": False,
                "longitude": False,
            }
            if "city" in points.columns:
                hover["city"] = True
            if "attacktype1_txt" in points.columns:
                hover["attacktype1_txt"] = True

            fig = px.scatter_map(
                points,
                lat="latitude",
                lon="longitude",
                color="high_impact",
                size="casualties",
                hover_name="country_txt",
                hover_data=hover,
                color_continuous_scale="YlOrRd",
                size_max=18,
                zoom=1,
                title="Geolocated incidents (marker size = casualties)",
            )
            fig.update_layout(
                map_style="carto-darkmatter",
                height=620,
                margin=dict(l=0, r=0, t=45, b=0),
            )
            st.plotly_chart(fig, width="stretch")


# ============================================================
# TACTICS
# ============================================================

with tab_tactics:
    st.subheader("Tactics & actors")
    left, right = st.columns(2)
    with left:
        top_table(filtered, "attacktype1_txt", "Primary attack methods")
    with right:
        top_table(filtered, "targtype1_txt", "Target sectors")

    left, right = st.columns(2)
    with left:
        top_table(filtered, "weaptype1_txt", "Weapon categories")
    with right:
        top_table(filtered, "gname", "Attributed groups")


# ============================================================
# MODEL COMPARISON
# ============================================================

with tab_model:
    st.subheader("Model comparison & evaluation")

    if not demo_mode:
        st.markdown(
            """
            <div class='project-card'>
            <h4>Evaluation design</h4>
            <p><b>72% training</b> → <b>8% validation</b> → <b>20% final test</b>,
            all in chronological order. The final test period is not used to choose the threshold.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not CATBOOST_AVAILABLE and not demo_mode:
        st.warning(
            "CatBoost is not installed. Comparison will include Logistic Regression and Random Forest. "
            "Install it with: pip install catboost"
        )

    if st.button("🚀 Run model comparison", type="primary"):
        try:
            with st.spinner("Training models on the historical training period..."):
                results = run_model_comparison(data)
            st.session_state["model_results"] = results
            st.session_state["model_status"] = "Trained"
            st.rerun()
        except Exception as exc:
            st.error(f"Model comparison failed: {exc}")

    results = st.session_state.get("model_results")

    if results is None:
        st.info("Run the model comparison to populate evaluation results.")
    else:
        comp = results["comparison"].copy()
        display_comp = comp.copy()
        percent_cols = [
            "Validation F1", "Test Accuracy", "Test Precision", "Test Recall",
            "Test F1", "Test Alert Rate",
        ]
        for col in percent_cols:
            display_comp[col] = display_comp[col].map(lambda x: f"{x:.1%}")
        for col in [
            "Validation ROC-AUC", "Validation PR-AUC",
            "Validation threshold", "Test ROC-AUC", "Test PR-AUC",
        ]:
            display_comp[col] = display_comp[col].map(lambda x: f"{x:.3f}")

        st.markdown("### Model leaderboard")
        st.dataframe(display_comp, width="stretch", hide_index=True)

        best = results["best_model"]
        best_row = comp[comp["Model"] == best].iloc[0]

        a, b, c, d = st.columns(4)
        a.metric("Best model", best)
        b.metric("Test ROC-AUC", f"{best_row['Test ROC-AUC']:.3f}")
        c.metric("Test PR-AUC", f"{best_row['Test PR-AUC']:.3f}")
        d.metric("Validation threshold", f"{best_row['Validation threshold']:.3f}")

        if not demo_mode:
            st.markdown(
                f"""
                <div class='insight-card'>
                    <strong>Selected model:</strong> {best} &nbsp;|&nbsp;
                    <strong>Validation PR-AUC:</strong> {best_row['Validation PR-AUC']:.3f} &nbsp;|&nbsp;
                    <strong>Final-test PR-AUC:</strong> {best_row['Test PR-AUC']:.3f}
                    <br><span class='small-note'>Model selection is based on validation PR-AUC; the final test period remains held out for reporting.</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # ROC curves
        st.markdown("### ROC curves — final test period")
        roc_fig = go.Figure()
        for model_name in results["comparison"]["Model"].tolist():
            out = results["outputs"][model_name]
            auc = roc_auc_score(results["y_test"], out["test_probability"])
            roc_fig.add_trace(
                go.Scatter(
                    x=out["test_fpr"],
                    y=out["test_tpr"],
                    mode="lines",
                    name=f"{model_name} (AUC={auc:.3f})",
                )
            )
        roc_fig.add_trace(
            go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines",
                name="Random baseline", line=dict(dash="dash")
            )
        )
        roc_fig.update_layout(
            template="plotly_dark",
            height=450,
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            title="Receiver operating characteristic",
        )
        st.plotly_chart(roc_fig, width="stretch")

        # PR curves
        st.markdown("### Precision-recall curves — final test period")
        pr_fig = go.Figure()
        for model_name in results["comparison"]["Model"].tolist():
            out = results["outputs"][model_name]
            curve = out["test_pr_curve"]
            pr_fig.add_trace(
                go.Scatter(
                    x=curve["Recall"],
                    y=curve["Precision"],
                    mode="lines",
                    name=model_name,
                )
            )
        baseline = float(results["y_test"].mean())
        pr_fig.add_hline(
            y=baseline,
            line_dash="dash",
            annotation_text=f"Test prevalence={baseline:.1%}",
        )
        pr_fig.update_layout(
            template="plotly_dark",
            height=450,
            xaxis_title="Recall",
            yaxis_title="Precision",
            title="Precision-recall trade-off",
        )
        st.plotly_chart(pr_fig, width="stretch")

        # Threshold view for best model
        best_out = results["outputs"][best]
        selected = best_out["test_metrics"]
        st.markdown("### Final test performance at validation-selected threshold")
        a, b, c, d = st.columns(4)
        a.metric("Accuracy", pct(selected["accuracy"]))
        b.metric("Precision", pct(selected["precision"]))
        c.metric("Recall", pct(selected["recall"]))
        d.metric("F1", pct(selected["f1"]))

        cm = pd.DataFrame(
            selected["confusion"],
            index=["Actual: not high impact", "Actual: high impact"],
            columns=["Predicted: not high impact", "Predicted: high impact"],
        )
        st.dataframe(cm, width="stretch")

        # Download comparison
        st.download_button(
            "⬇️ Download model comparison CSV",
            comp.to_csv(index=False).encode("utf-8"),
            "model_comparison.csv",
            "text/csv",
        )


# ============================================================
# MODEL ASSESSMENT
# ============================================================

with tab_assessment:
    st.subheader("Model assessment")
    results = st.session_state.get("model_results")

    if results is None:
        st.info("Run model comparison first to populate the assessment.")
    else:
        best = results["best_model"]
        out = results["outputs"][best]
        tm = out["test_metrics"]
        comp = results["comparison"]
        best_row = comp[comp["Model"] == best].iloc[0]

        # Headline assessment
        a, b, c, d, e = st.columns(5)
        a.metric("Selected model", best)
        b.metric("ROC-AUC", f"{best_row['Test ROC-AUC']:.3f}")
        c.metric("PR-AUC", f"{best_row['Test PR-AUC']:.3f}")
        d.metric("F1", pct(best_row["Test F1"]))
        e.metric("Recall", pct(best_row["Test Recall"]))

        if not demo_mode:
            st.markdown(
                f"""<div class='insight-card'>
                <strong>Assessment:</strong> {best} was selected using validation PR-AUC.
                The final 20% chronological test period was reserved for final reporting.
                The validation-selected threshold is <strong>{best_row['Validation threshold']:.3f}</strong>.
                </div>""",
                unsafe_allow_html=True,
            )

        # Confusion matrix + classification report
        left, right = st.columns(2)
        with left:
            st.markdown("### Confusion matrix")
            cm = pd.DataFrame(
                tm["confusion"],
                index=["Actual: not high impact", "Actual: high impact"],
                columns=["Predicted: not high impact", "Predicted: high impact"],
            )
            st.dataframe(cm, width="stretch")

        with right:
            st.markdown("### Classification metrics")
            report = classification_report(
                results["y_test"],
                tm["predictions"],
                output_dict=True,
                zero_division=0,
            )
            report_df = pd.DataFrame(report).transpose().round(3)
            st.dataframe(report_df, width="stretch")

        # ROC and PR for selected model only
        left, right = st.columns(2)
        with left:
            roc_fig = go.Figure()
            auc = roc_auc_score(results["y_test"], out["test_probability"])
            roc_fig.add_trace(go.Scatter(
                x=out["test_fpr"], y=out["test_tpr"],
                mode="lines", name=f"{best} (AUC={auc:.3f})"
            ))
            roc_fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines",
                name="Random baseline", line=dict(dash="dash")
            ))
            roc_fig.update_layout(
                template="plotly_dark", height=390,
                title="ROC curve — selected model",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                margin=dict(l=10, r=10, t=50, b=10),
            )
            st.plotly_chart(roc_fig, width="stretch")

        with right:
            curve = out["test_pr_curve"]
            pr_fig = px.line(
                curve, x="Recall", y="Precision",
                title="Precision-recall curve — selected model",
                template="plotly_dark",
            )
            prevalence = float(results["y_test"].mean())
            pr_fig.add_hline(
                y=prevalence,
                line_dash="dash",
                annotation_text=f"Baseline prevalence={prevalence:.1%}",
            )
            pr_fig.update_layout(
                height=390,
                margin=dict(l=10, r=10, t=50, b=10),
            )
            st.plotly_chart(pr_fig, width="stretch")

        # Probability calibration
        st.markdown("### Probability calibration")
        cal_x = out.get("calibration_mean_predicted", np.array([]))
        cal_y = out.get("calibration_fraction_positive", np.array([]))
        brier = out.get("brier_score", float("nan"))

        if len(cal_x) > 0:
            cal_fig = go.Figure()
            cal_fig.add_trace(
                go.Scatter(
                    x=cal_x,
                    y=cal_y,
                    mode="lines+markers",
                    name=best,
                )
            )
            cal_fig.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Perfect calibration",
                    line=dict(dash="dash"),
                )
            )
            cal_fig.update_layout(
                template="plotly_dark",
                height=350,
                xaxis_title="Mean predicted probability",
                yaxis_title="Observed positive rate",
                title="Reliability / calibration curve",
                margin=dict(l=10, r=10, t=50, b=10),
            )
            st.plotly_chart(cal_fig, width="stretch")

            if np.isfinite(brier):
                st.caption(
                    f"Brier score: {brier:.3f} — {calibration_interpretation(brier)} "
                    "Lower is better. This is a test-set diagnostic, not a guarantee of future probability accuracy."
                )
        else:
            st.info("Calibration diagnostics could not be calculated for this test set.")

        # Threshold metrics
        st.markdown("### Validation-selected threshold")
        a, b, c, d = st.columns(4)
        a.metric("Threshold", f"{best_row['Validation threshold']:.3f}")
        b.metric("Precision", pct(tm["precision"]))
        c.metric("Recall", pct(tm["recall"]))
        d.metric("Alert rate", pct(tm["alert_rate"]))

        if not demo_mode:
            st.caption(
                "Precision measures the share of model alerts that were high-impact in the held-out test period; "
                "recall measures the share of high-impact test incidents that were flagged. "
                "These are historical evaluation measures, not forecasts of current risk."
            )

        assessment_export = pd.DataFrame({
            "Metric": [
                "Model", "Validation threshold", "Test ROC-AUC", "Test PR-AUC",
                "Accuracy", "Precision", "Recall", "F1", "Alert rate",
            ],
            "Value": [
                best, best_row["Validation threshold"], best_row["Test ROC-AUC"],
                best_row["Test PR-AUC"], tm["accuracy"], tm["precision"],
                tm["recall"], tm["f1"], tm["alert_rate"],
            ],
        })
        st.download_button(
            "⬇️ Download model assessment CSV",
            assessment_export.to_csv(index=False).encode("utf-8"),
            "model_assessment.csv",
            "text/csv",
        )


# ============================================================
# EXPLAINABILITY
# ============================================================

with tab_explain:
    st.subheader("Feature analysis & model explainability")

    results = st.session_state.get("model_results")

    if results is None:
        st.info("Run model comparison first.")
    else:
        model_names = results["comparison"]["Model"].tolist()
        selected_model = st.selectbox(
            "Select model for explanation",
            model_names,
            index=0,
        )

        out = results["outputs"][selected_model]

        # Compute permutation importance only when the user opens Explainability.
        # Use a deterministic validation sample to keep the interactive dashboard responsive.
        if out.get("permutation_importance") is None:
            X_val_for_perm = results["X_validation"]

            # Align validation labels to X_validation by index before sampling.
            # results["y_validation"] is a NumPy array, so indexing it with
            # original DataFrame labels (e.g. 132885) causes IndexError.
            y_val_series = pd.Series(
                results["y_validation"],
                index=results["X_validation"].index,
                name="high_impact",
            )

            sample_size = min(4000, len(X_val_for_perm))
            if len(X_val_for_perm) > sample_size:
                X_val_for_perm = X_val_for_perm.sample(
                    n=sample_size,
                    random_state=42,
                )

            # Select labels positionally via the aligned DataFrame index.
            y_val_for_perm = y_val_series.loc[
                X_val_for_perm.index
            ].to_numpy()

            with st.spinner("Calculating validation permutation importance..."):
                try:
                    perm = permutation_importance(
                        out["model"],
                        X_val_for_perm,
                        y_val_for_perm,
                        n_repeats=5,
                        random_state=42,
                        scoring="average_precision",
                        n_jobs=-1,
                    )
                    out["permutation_importance"] = pd.DataFrame({
                        "Feature": results["features"],
                        "Importance": perm.importances_mean,
                        "Std": perm.importances_std,
                    }).sort_values("Importance", ascending=False)
                except Exception as exc:
                    out["permutation_importance"] = pd.DataFrame(
                        columns=["Feature", "Importance", "Std"]
                    )
                    st.warning(f"Permutation importance could not be calculated: {exc}")

        importance = out["permutation_importance"].copy()

        st.caption(
            "Permutation importance is computed on the validation period using average precision as the scoring metric. "
            "It measures how much predictive performance changes when one raw feature is permuted."
        )
        st.markdown(
            "<div class='section-label'>Global explainability</div>",
            unsafe_allow_html=True,
        )

        if importance.empty:
            st.info("No feature importance could be calculated for this model.")
        else:
            max_features = len(importance)
            default_features = min(7, max_features)

            top_n = st.slider(
                "Number of features to display",
                min_value=1,
                max_value=max_features,
                value=default_features,
                step=1,
                key=f"global_permutation_feature_count_{selected_model}",
            )

            top_imp = (
                importance
                .head(top_n)
                .sort_values("Importance")
            )

            if not demo_mode:
                st.caption(
                    f"Displaying {top_n} of {max_features} available model features. "
                    "Higher positive importance means that shuffling the feature "
                    "caused a larger drop in validation average precision."
                )

                st.markdown(
                    "**Interpretation:** Positive permutation importance means the model "
                    "loses validation average precision when the feature is shuffled. "
                    "Values close to 0 indicate little measurable independent predictive "
                    "contribution. Negative values mean the validation score was slightly "
                    "better after shuffling the feature; this indicates weak or unstable "
                    "predictive contribution, not that the feature causes a lower threat level."
                )

            # Plain-English insight
            leading_feature = importance.iloc[0]["Feature"]
            leading_importance = float(importance.iloc[0]["Importance"])
            if demo_mode:
                st.metric(
                    "Top predictive feature",
                    leading_feature,
                    help=f"Permutation importance: {leading_importance:.4f}"
                )
            else:
                st.info(
                    f"Top predictive feature in this model: **{leading_feature}** "
                    f"(permutation importance = {leading_importance:.4f}). "
                    "This indicates predictive contribution in the historical dataset, "
                    "not causation or operational significance."
                )

            fig = px.bar(
                top_imp,
                x="Importance",
                y="Feature",
                orientation="h",
                error_x="Std",
                title=f"Global permutation importance — {selected_model} ({top_n} features)",
                template="plotly_dark",
            )
            fig.add_vline(
                x=0,
                line_dash="dash",
                line_color="#9fb6c8",
                annotation_text="0 = no measured performance change",
                annotation_position="top",
            )

            # Keep the zero reference visually clear even when all values are positive.
            x_min = float(top_imp["Importance"].min())
            x_max = float(top_imp["Importance"].max())
            spread = max(x_max - x_min, 0.01)
            fig.update_xaxes(
                range=[
                    min(x_min - 0.10 * spread, -0.01),
                    x_max + 0.10 * spread,
                ],
                zeroline=False,
            )
            fig.update_xaxes(
                zeroline=False,
            )
            fig.update_layout(height=max(420, 55 * top_n))
            st.plotly_chart(fig, width="stretch")

            importance_display = importance.head(max_features).copy()

            importance_display["Interpretation"] = importance_display[
                "Importance"
            ].apply(importance_interpretation)

            importance_display["Importance"] = importance_display[
                "Importance"
            ].map(lambda x: f"{x:.4f}")

            importance_display["Std"] = importance_display[
                "Std"
            ].map(lambda x: f"{x:.4f}")

            st.dataframe(
                importance_display,
                width="stretch",
                hide_index=True,
            )

        # Local explanation through one-feature ablation
        st.markdown("### Local case explanation")
        st.caption(
            "Choose a validation record. Each feature is independently replaced with its training-set typical value, "
            "and the probability change is displayed. This is an ablation-based local explanation, not causal proof."
        )

        X_val = results["X_validation"].copy().reset_index(drop=True)
        y_val = results["y_validation"]
        val_prob = out["validation_probability"]

        if len(X_val) > 0:
            row_index = st.slider(
                "Validation record index",
                0,
                len(X_val) - 1,
                0,
            )

            selected_row = X_val.iloc[row_index].copy()
            base_df = pd.DataFrame([selected_row])
            base_prob = float(out["model"].predict_proba(base_df)[:, 1][0])

            st.write(
                f"Actual historical label: **{int(y_val[row_index])}** | "
                f"Base predicted probability: **{base_prob:.1%}**"
            )

            changes = []
            reference = results["X_train"].copy()

            for feature in results["features"]:
                perturbed = selected_row.copy()
                if feature in results["categorical"]:
                    mode = reference[feature].mode(dropna=True)
                    replacement = mode.iloc[0] if not mode.empty else "Unknown"
                else:
                    replacement = pd.to_numeric(
                        reference[feature], errors="coerce"
                    ).median()
                perturbed[feature] = replacement
                perturbed_df = pd.DataFrame([perturbed])
                p = float(out["model"].predict_proba(perturbed_df)[:, 1][0])
                changes.append({
                    "Feature": feature,
                    "Base probability": base_prob,
                    "Ablated probability": p,
                    "Change": p - base_prob,
                })

            local_df = pd.DataFrame(changes).sort_values(
                "Change",
                key=lambda s: s.abs(),
                ascending=False,
            )

            local_display = local_df.copy()
            for col in ["Base probability", "Ablated probability", "Change"]:
                local_display[col] = local_display[col].map(lambda x: f"{x:+.1%}")

            st.dataframe(
                local_display,
                width="stretch",
                hide_index=True,
            )

            st.download_button(
                "⬇️ Download local explanation CSV",
                local_df.to_csv(index=False).encode("utf-8"),
                f"local_explanation_{selected_model.replace(' ', '_').lower()}.csv",
                "text/csv",
            )


# ============================================================
# DATA QUALITY
# ============================================================

with tab_quality:
    st.subheader("Data quality and coverage")
    st.caption(
        "Completeness measures whether a field is populated in the source data. "
        "It does not indicate that the recorded value is verified, accurate, or known with certainty."
    )

    quality_fields = {
        "Country": "country_txt",
        "Region": "region_txt",
        "City": "city",
        "Coordinates": "latitude",
        "Attack type": "attacktype1_txt",
        "Target sector": "targtype1_txt",
        "Weapon type": "weaptype1_txt",
        "Attributed group (coded field)": "gname",
        "Narrative summary": "summary",
    }

    quality_rows = []
    for label, column in quality_fields.items():
        if column in data.columns:
            quality_rows.append({
                "Field": label,
                "Available records": int(data[column].notna().sum()),
                "Missing records": int(data[column].isna().sum()),
                "Completeness": float(data[column].notna().mean()),
            })

    quality = pd.DataFrame(quality_rows)

    quality_score = data_quality_score(quality) if not quality.empty else 0.0

    a, b, c, d = st.columns(4)
    a.metric("Source records", f"{len(data):,}")

    if "iyear" in data.columns and data["iyear"].notna().any():
        b.metric(
            "Date coverage",
            f"{int(data['iyear'].min())}–{int(data['iyear'].max())}",
        )
    else:
        b.metric("Date coverage", "N/A")

    if "latitude" in data.columns and "longitude" in data.columns:
        geo_valid = data["latitude"].notna() & data["longitude"].notna()
        c.metric("Geolocated records", f"{geo_valid.mean():.1%}")
    else:
        c.metric("Geolocated records", "0.0%")

    d.metric("Data quality", f"{quality_score:.1%}")

    if not quality.empty:
        fig = px.bar(
            quality.sort_values("Completeness"),
            x="Completeness",
            y="Field",
            orientation="h",
            text="Completeness",
            title="Field completeness",
            template="plotly_dark",
        )
        fig.update_traces(texttemplate="%{text:.1%}", textposition="outside")
        fig.update_layout(xaxis_tickformat=".0%", xaxis_range=[0, 1.08], height=420)
        st.plotly_chart(fig, width="stretch")

        # FIXED: no string passed to Series.map.
        quality_display = quality.copy()
        quality_display["Completeness"] = quality_display["Completeness"].apply(
            lambda x: f"{x:.1%}"
        )
        st.dataframe(
            quality_display,
            width="stretch",
            hide_index=True,
        )

        if not demo_mode:
            st.info(
                "**Interpretation note:** 100% completeness for a field means every record contains "
                "a value in that field. For **Attributed group (coded field)**, this does not mean "
                "the responsible group is known or independently verified for every incident; the "
                "field may contain unknown or unidentified source values. Completeness also does not "
                "establish the accuracy of the recorded country, region, attack type, or other field."
            )
    else:
        st.info("No quality fields were found.")


# ============================================================
# FINAL REPORT
# ============================================================

with tab_report:
    st.subheader("Final report & project outputs")

    results = st.session_state.get("model_results")
    report_html = build_final_report(data, filtered, results)

    if not demo_mode:
        st.markdown(
            """
            <div class='project-card'>
            <h4>Project-ready output</h4>
            <p>The downloadable HTML report captures dataset coverage, evaluation design,
            model comparison, feature analysis, and the current dashboard state.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.download_button(
        "⬇️ Download final HTML report",
        report_html.encode("utf-8"),
        "gtd_threat_analysis_final_report.html",
        "text/html",
        type="primary",
    )

    if results is not None:
        comp = results["comparison"].copy()
        best = results["best_model"]
        st.markdown("### Executive project result")
        st.write(
            f"Current best model: **{best}**. "
            f"Its final-test PR-AUC is **{comp.loc[comp['Model'] == best, 'Test PR-AUC'].iloc[0]:.3f}**, "
            f"with a validation-selected threshold of **{comp.loc[comp['Model'] == best, 'Validation threshold'].iloc[0]:.3f}**."
        )
    else:
        st.info("Train the models first to include ML results in the final report.")


# ============================================================
# INCIDENT RECORDS
# ============================================================

with tab_records:
    st.subheader("Incident records")

    display_columns = [
        c for c in [
            "event_date", "country_txt", "region_txt", "city",
            "attacktype1_txt", "targtype1_txt", "weaptype1_txt",
            "gname", "nkill", "nwound", "casualties", "success", "summary",
        ] if c in filtered.columns
    ]

    if not display_columns:
        st.info("No compatible incident fields are available.")
    else:
        display_data = filtered[display_columns].sort_values(
            "event_date", ascending=False
        )
        st.dataframe(
            display_data,
            width="stretch",
            height=540,
        )
        st.download_button(
            "⬇️ Download filtered records (CSV)",
            display_data.to_csv(index=False).encode("utf-8"),
            "filtered_gtd_records.csv",
            "text/csv",
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()
if demo_mode:
    st.caption("GTD Threat Intelligence Analytics")
else:
    st.caption(
        "GTD Threat Analysis Dashboard | Enhanced academic ML prototype | "
        "Historical/defensive analytical use only"
    )
