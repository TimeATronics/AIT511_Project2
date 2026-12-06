"""Streamlit application for breast tumour classification.

Run from the project root:

    streamlit run app/streamlit_app.py
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

BASE_MEASUREMENTS = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension",
]
FEATURE_NAMES = [
    f"{measurement}_{suffix}"
    for suffix in ("mean", "se", "worst")
    for measurement in BASE_MEASUREMENTS
]
FEATURE_GROUPS = {
    suffix: [f"{measurement}_{suffix}" for measurement in BASE_MEASUREMENTS]
    for suffix in ("mean", "se", "worst")
}

MODEL_NAMES = {
    "vote_logreg_svc_rf": "Soft vote: logistic + RBF SVC + random forest",
    "vote_logreg_svc": "Soft vote: logistic + RBF SVC",
    "logreg_best": "Logistic regression",
    "svc_best": "RBF SVC",
    "knn_best": "k-nearest neighbours",
    "ada_best": "AdaBoost",
    "boosting_best": "Gradient boosting",
    "forest_best": "Random forest",
    "mlp_best": "Multi-layer perceptron",
    "bagging_best": "Bagging",
    "tree_best": "Decision tree",
}

st.set_page_config(
    page_title="Breast Tumor Classification",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def load_artifact():
    path = ROOT / "models" / "final_model.joblib"
    if not path.exists():
        st.error("Model artifact not found: models/final_model.joblib")
        st.stop()
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_data():
    path = ROOT / "MT2026012" / "data" / "wdbc.csv"
    if not path.exists():
        st.error("Dataset not found: MT2026012/data/wdbc.csv")
        st.stop()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def class_medians():
    data = load_data()
    return data.groupby("diagnosis")[FEATURE_NAMES].median()


@st.cache_data(show_spinner=False)
def feature_importance():
    path = ROOT / "MT2026012" / "results" / "diagnostics_permutation_importance.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    frame["label"] = frame["feature"].str.replace("_", " ")
    return frame


@st.cache_data(show_spinner=False)
def shortlist():
    path = ROOT / "MT2026012" / "results" / "cv_shortlist.csv"
    frame = pd.read_csv(path)
    frame["model"] = frame["model"].map(MODEL_NAMES).fillna(frame["model"])
    return frame


@st.cache_data(show_spinner=False)
def final_summary():
    return pd.read_csv(ROOT / "MT2026012" / "results" / "final_summary.csv").set_index("item")["value"]


@st.cache_data(show_spinner=False)
def holdout_metrics():
    return pd.read_csv(ROOT / "MT2026012" / "results" / "holdout_metrics.csv").set_index("metric")


@st.cache_data(show_spinner=False)
def report_bytes():
    path = ROOT / "reports" / "report_breast_tumour.pdf"
    return path.read_bytes() if path.exists() else None


def set_inputs(values):
    for feature in FEATURE_NAMES:
        st.session_state[f"in_{feature}"] = float(values[feature])


def measurement_label(feature):
    return feature.rsplit("_", 1)[0].replace("_", " ").capitalize()


def local_contributions(model, row):
    steps = getattr(model, "named_steps", {})
    estimator = steps.get("model")
    preprocessor = steps.get("prep")
    if estimator is None or preprocessor is None or not hasattr(estimator, "coef_"):
        return None
    transformed = preprocessor.transform(row)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    coefficients = np.asarray(estimator.coef_).ravel()
    contribution = np.asarray(transformed).ravel()[: len(coefficients)] * coefficients
    names = list(preprocessor.get_feature_names_out())
    table = pd.DataFrame({"feature": names, "contribution": contribution})
    table["label"] = table["feature"].str.replace("mean_", "").str.replace("_", " ")
    return table.reindex(table["contribution"].abs().sort_values(ascending=False).index)


data = load_data()
artifact = load_artifact()
model = artifact["model"]
feature_names = artifact.get("feature_names", FEATURE_NAMES)
threshold_default = float(artifact.get("threshold", 0.5))
medians = class_medians()
summary = final_summary()
holdout = holdout_metrics()

if "initialised" not in st.session_state:
    set_inputs(medians.loc[0])
    st.session_state["initialised"] = True

st.title("Breast Tumor Classification")
st.caption("Malignant versus benign classification from 30 measurements of cell nuclei.")

with st.sidebar:
    st.subheader("Example cases")
    if st.button("Benign case", width="stretch"):
        set_inputs(medians.loc[0])
        st.rerun()
    if st.button("Malignant case", width="stretch"):
        set_inputs(medians.loc[1])
        st.rerun()

    st.divider()
    threshold = st.slider("Decision threshold", 0.05, 0.95, threshold_default, 0.01)

    st.divider()
    st.caption("Final model")
    st.write(MODEL_NAMES.get(str(summary["final_model"]), str(summary["final_model"])))
    st.caption(
        f"Repeated CV F1 {float(summary['cv_f1']):.3f}. "
        f"Holdout recall {float(holdout.loc['recall', 'tuned_threshold']):.3f}."
    )

prediction_tab, overview_tab = st.tabs(["Prediction", "Project overview"])

with prediction_tab:
    input_column, output_column = st.columns([1.25, 1], gap="large")

    with input_column:
        st.subheader("Case measurements")
        tabs = st.tabs(["Mean", "Standard error", "Worst"])
        for tab, suffix in zip(tabs, ("mean", "se", "worst")):
            with tab:
                columns = st.columns(2)
                for index, feature in enumerate(FEATURE_GROUPS[suffix]):
                    with columns[index % 2]:
                        st.number_input(
                            measurement_label(feature),
                            min_value=0.0,
                            max_value=float(data[feature].max() * 3 + 1),
                            step=float(max(data[feature].std() / 50, 1e-4)),
                            format="%.4f",
                            key=f"in_{feature}",
                        )

    with output_column:
        st.subheader("Model output")
        values = {feature: float(st.session_state[f"in_{feature}"]) for feature in FEATURE_NAMES}
        row = pd.DataFrame([values])[feature_names]

        probability = float(model.predict_proba(row)[0, 1])
        decision = "MALIGNANT" if probability >= threshold else "BENIGN"

        st.metric("P(malignant)", f"{probability:.1%}")
        if decision == "MALIGNANT":
            st.error(decision)
        else:
            st.success(decision)
        st.progress(min(max(probability, 0.0), 1.0))
        st.caption(f"Threshold {threshold:.2f}")

        st.subheader("Feature importance")
        contributions = local_contributions(model, row)
        if contributions is not None:
            top = contributions.head(10).iloc[::-1]
            st.bar_chart(top.set_index("label")["contribution"], horizontal=True, color="#8A5A2B")
            st.caption("Contribution of each measurement to this prediction.")
        else:
            importance = feature_importance()
            if importance is not None:
                top = importance.sort_values("importance", ascending=True).tail(10)
                st.bar_chart(top.set_index("label")["importance"], horizontal=True, color="#8A5A2B")
                st.caption("Permutation importance over the training data.")

with overview_tab:
    st.subheader("Problem")
    st.write(
        "The model predicts whether a breast mass is benign or malignant from 30 numerical "
        "features computed from a digitised fine-needle aspirate image. The malignant class is "
        "the positive class, so recall is the safety metric and false negatives are the costliest error."
    )
    facts = st.columns(3)
    facts[0].metric("Records", "569")
    facts[1].metric("Features", "30")
    facts[2].metric("Malignant share", "37.3%")

    st.subheader("Data and validation")
    st.write(
        "The data are the Wisconsin Diagnostic Breast Cancer (WDBC) dataset from the UCI repository. "
        "The split is stratified: 455 records for training and 114 for the final holdout. Models are "
        "tuned with stratified 5-fold CV, the shortlist is compared with 5x5 repeated CV, and the "
        "holdout is used once. Imputation and scaling sit inside each pipeline, so they are fitted "
        "on training folds only."
    )
    figure_columns = st.columns(2)
    with figure_columns[0]:
        st.image(
            ROOT / "MT2026012" / "figures" / "eda_class_distribution.png",
            caption="Class distribution",
            width="stretch",
        )
    with figure_columns[1]:
        st.image(
            ROOT / "MT2026012" / "figures" / "pca_scatter_diagnosis.png",
            caption="PCA projection of the 30 features",
            width="stretch",
        )

    st.subheader("Models compared")
    st.write(
        "The comparison covers logistic regression, Gaussian naive Bayes, LDA, QDA, decision tree, "
        "random forest, bagging, AdaBoost, gradient boosting, k-nearest neighbours, SVC with linear "
        "and RBF kernels, and an MLP. The selected model is a soft-voting ensemble of logistic "
        "regression, an RBF SVC, and a random forest."
    )
    comparison = shortlist()[["model", "f1", "f1_std", "recall", "precision"]].copy()
    comparison.columns = ["Model", "F1", "F1 std", "Recall", "Precision"]
    st.dataframe(
        comparison.round(4),
        hide_index=True,
        width="stretch",
        column_config={
            "F1": st.column_config.NumberColumn(format="%.4f"),
            "F1 std": st.column_config.NumberColumn(format="%.4f"),
            "Recall": st.column_config.NumberColumn(format="%.4f"),
            "Precision": st.column_config.NumberColumn(format="%.4f"),
        },
    )
    chart_data = shortlist().head(8).iloc[::-1].copy()
    short_names = {
        "Soft vote: logistic + RBF SVC + random forest": "Vote: LR + SVC + RF",
        "Soft vote: logistic + RBF SVC": "Vote: LR + SVC",
        "Logistic regression": "Logistic",
        "RBF SVC": "SVC",
        "k-nearest neighbours": "k-NN",
        "Multi-layer perceptron": "MLP",
    }
    chart_data["short"] = chart_data["model"].map(short_names).fillna(chart_data["model"])

    figure, axis = plt.subplots(figsize=(7.4, 3.9))
    bars = axis.barh(chart_data["short"], chart_data["f1"], color="#1F4E5F", height=0.62)
    axis.set_xlim(0.88, 1.0)
    axis.set_xlabel("F1, 5x5 repeated CV")
    axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=8, color="#1F2933")
    axis.grid(axis="x", color="#DDD8CF", linewidth=0.7)
    axis.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.tick_params(axis="y", length=0, labelsize=9)
    axis.tick_params(axis="x", labelsize=8)
    figure.tight_layout()
    st.pyplot(figure, width="stretch")
    plt.close(figure)

    st.subheader("Final model on the holdout")
    tuned = holdout["tuned_threshold"]
    metric_columns = st.columns(4)
    metric_columns[0].metric("Recall", f"{tuned['recall']:.3f}")
    metric_columns[1].metric("Precision", f"{tuned['precision']:.3f}")
    metric_columns[2].metric("F1", f"{tuned['f1']:.3f}")
    metric_columns[3].metric("Accuracy", f"{tuned['accuracy']:.3f}")
    st.image(
        ROOT / "MT2026012" / "figures" / "holdout_confusion_matrix.png",
        caption=f"Confusion matrix at threshold {threshold_default:.2f}",
        width=430,
    )

    st.subheader("Limitations and future work")
    st.write(
        "Built as a course project rather than a clinical tool, this model relies on a single "
        "historical dataset of 569 records. Because the data lacks patient identifiers, we had to "
        "use record-level splits, and the small holdout set (42 malignant cases) leaves a wide "
        "uncertainty interval around our recall. It also hasn't been tested on external cohorts or "
        "different scanners yet. Next steps would focus on external validation, patient-level "
        "splits, probability calibration, and cost-sensitive thresholds."
    )

    st.subheader("Report and code")
    report = report_bytes()
    if report is not None:
        st.download_button(
            "Download report (PDF)",
            data=report,
            file_name="Carrot_3.4.pdf",
            mime="application/pdf",
        )
    st.link_button("Open GitHub repository", "https://github.com/TimeATronics/AIT511_Project2")
