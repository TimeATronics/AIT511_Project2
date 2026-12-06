"""Generate the LaTeX tables and number macros used by the final report.

Run after the notebook has written MT2026012/results:

    python scripts/make_report_tables.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "MT2026012" / "results"
OUT = ROOT / "reports" / "generated"
OUT.mkdir(parents=True, exist_ok=True)

LABELS = {
    "logreg_best": "Logistic regression (best)",
    "svc_best": "SVC (best)",
    "vote_logreg_svc": "Soft vote: logistic + SVC",
    "vote_logreg_svc_rf": "Soft vote: logistic + SVC + RF",
    "knn_best": "k-NN (best)",
    "tree_best": "Decision tree (best)",
    "forest_best": "Random forest (best)",
    "boosting_best": "Gradient boosting (best)",
    "ada_best": "AdaBoost (best)",
    "bagging_best": "Bagging (best)",
    "mlp_best": "MLP (best)",
    "logistic_l2_C1": "Logistic L2",
    "logistic_l1_C1": "Logistic L1",
    "gaussian_nb": "Gaussian NB",
    "lda": "LDA",
    "qda": "QDA",
    "decision_tree": "Decision tree",
    "random_forest": "Random forest",
    "bagging": "Bagging",
    "adaboost": "AdaBoost",
    "gradient_boosting": "Gradient boosting",
    "knn_k5": "k-NN ($k=5$)",
    "svc_linear_C1": "SVC (linear)",
    "svc_rbf_C1": "SVC (RBF)",
    "mlp_32_relu": "MLP",
    "logreg_base": "Logistic, base",
    "logreg_domain": "Logistic, domain",
    "logreg_log1p": "Logistic, log1p",
    "svc_base": "SVC, base",
    "svc_domain": "SVC, domain",
    "svc_log1p": "SVC, log1p",
    "logreg_quadratic": "Logistic, quadratic",
    "logreg_l2_unweighted": "Logistic, unweighted",
    "logreg_l2_balanced": "Logistic, balanced",
    "svc_rbf_unweighted": "SVC, unweighted",
    "svc_rbf_balanced": "SVC, balanced",
    "forest_unweighted": "Forest, unweighted",
    "forest_balanced": "Forest, balanced",
}


FINAL_LABELS = {
    "vote_logreg_svc_rf": "soft-voting ensemble (logistic + RBF SVM + random forest)",
    "vote_logreg_svc": "soft-voting ensemble (logistic + RBF SVM)",
    "logreg_best": "balanced L2 logistic regression",
    "svc_best": "RBF support vector classifier",
}


def label(name: str) -> str:
    if name in LABELS:
        return LABELS[name]
    return str(name).replace("_", " ")


def esc(text: str) -> str:
    return str(text).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def table(path: Path, caption: str, label_name: str, colspec: str, header: list[str], rows: list[list[str]]) -> None:
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label_name}}}",
        r"\small",
        rf"\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        " & ".join(header) + r" \\",
        r"\midrule",
    ]
    lines += [" & ".join(row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    write(path, "\n".join(lines))


# ---------------------------------------------------------------------------
# Baseline table
# ---------------------------------------------------------------------------
baseline = pd.read_csv(RESULTS / "baseline_models.csv").sort_values("f1", ascending=False)
rows = [
    [esc(label(row["model"])), f"{row['f1']:.4f}", f"{row['recall']:.4f}",
     f"{row['precision']:.4f}", f"{row['roc_auc']:.4f}"]
    for _, row in baseline.iterrows()
]
table(
    OUT / "baseline_table.tex",
    "Baseline comparison of the model families (stratified 5-fold CV).",
    "tab:baseline",
    r"@{}lcccc@{}",
    ["Model", "$F_1$", "Recall", "Precision", "ROC-AUC"],
    rows,
)

# ---------------------------------------------------------------------------
# Tuning table: selected configuration for each family
# ---------------------------------------------------------------------------
tuning_specs = [
    ("logistic", "Logistic regression", ["penalty", "C", "class_weight"]),
    ("svc", "SVC", ["kernel", "C", "gamma"]),
    ("knn", "k-NN", ["n_neighbors", "weights"]),
    ("tree", "Decision tree", ["max_depth", "min_samples_leaf", "criterion"]),
    ("forest", "Random forest", ["n_estimators", "max_depth", "min_samples_leaf", "max_features"]),
    ("boosting", "Gradient boosting", ["n_estimators", "learning_rate", "max_depth"]),
    ("adaboost", "AdaBoost", ["n_estimators", "learning_rate"]),
    ("bagging", "Bagging", ["n_estimators", "max_samples"]),
    ("mlp", "MLP", ["hidden_layer_sizes", "activation", "alpha"]),
]


def is_blank(value) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value))


def config_text(name: str, row: pd.Series) -> str:
    if name == "logistic":
        weight = "unweighted" if is_blank(row["class_weight"]) else str(row["class_weight"])
        return f"{str(row['penalty']).upper()}, $C={row['C']:g}$, {weight}"
    if name == "svc":
        gamma = str(row["gamma"]) if isinstance(row["gamma"], str) else f"{row['gamma']:g}"
        return f"{str(row['kernel']).upper()}, $C={row['C']:g}$, $\\gamma$={gamma}"
    if name == "knn":
        return f"$k={int(row['n_neighbors'])}$, {row['weights']}"
    if name == "tree":
        depth = "unlimited" if is_blank(row["max_depth"]) else str(int(row["max_depth"]))
        return f"depth {depth}, leaf {int(row['min_samples_leaf'])}, {row['criterion']}"
    if name == "forest":
        depth = "unlimited" if is_blank(row["max_depth"]) else str(int(row["max_depth"]))
        return (f"{int(row['n_estimators'])} trees, {depth} depth, "
                f"leaf {int(row['min_samples_leaf'])}, max feat {row['max_features']}")
    if name == "boosting":
        return (f"{int(row['n_estimators'])} trees, learning rate {row['learning_rate']:.2f}, "
                f"depth {int(row['max_depth'])}")
    if name == "adaboost":
        return f"{int(row['n_estimators'])} trees, learning rate {row['learning_rate']:.2f}"
    if name == "bagging":
        return f"{int(row['n_estimators'])} trees, max samples {row['max_samples']:.2f}"
    if name == "mlp":
        _, exponent = f"{float(row['alpha']):.0e}".split("e")
        hidden = str(row["hidden_layer_sizes"]).strip("(),")
        return f"{hidden} hidden, {row['activation']}, $\\alpha=10^{{{int(exponent)}}}$"
    return ""


rows = []
for key, display, _ in tuning_specs:
    frame = pd.read_csv(RESULTS / f"tuning_{key}.csv").sort_values(["f1", "recall"], ascending=False)
    row = frame.iloc[0]
    rows.append([display, esc(config_text(key, row)), f"{row['f1']:.4f}", f"{row['recall']:.4f}"])
table(
    OUT / "tuning_table.tex",
    "Selected configuration for each tuned family (stratified 5-fold CV).",
    "tab:tuning",
    r"@{}lp{7.2cm}cc@{}",
    ["Model", "Configuration", "$F_1$", "Recall"],
    rows,
)

# ---------------------------------------------------------------------------
# Shortlist table
# ---------------------------------------------------------------------------
shortlist = pd.read_csv(RESULTS / "cv_shortlist.csv").sort_values("f1", ascending=False)
rows = [
    [esc(label(row["model"])), f"{row['f1']:.4f} $\\pm$ {row['f1_std']:.4f}",
     f"{row['recall']:.4f}", f"{row['precision']:.4f}", f"{row['roc_auc']:.4f}"]
    for _, row in shortlist.iterrows()
]
table(
    OUT / "shortlist_table.tex",
    "Final shortlist, $5\\times5$ repeated stratified CV (25 folds).",
    "tab:shortlist",
    r"@{}lcccc@{}",
    ["Model", "$F_1$ (mean $\\pm$ std)", "Recall", "Precision", "ROC-AUC"],
    rows,
)

# ---------------------------------------------------------------------------
# Holdout table
# ---------------------------------------------------------------------------
holdout = pd.read_csv(RESULTS / "holdout_metrics.csv").set_index("metric")
keep = ["accuracy", "balanced_accuracy", "precision", "recall", "specificity",
        "f1", "roc_auc", "pr_auc", "fn", "fp"]
names = {
    "accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy",
    "precision": "Precision", "recall": "Recall", "specificity": "Specificity",
    "f1": "$F_1$", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC",
    "fn": "False negatives", "fp": "False positives",
}
rows = []
for metric in keep:
    if metric not in holdout.index:
        continue
    first = holdout.loc[metric, "threshold_0.50"]
    tuned = holdout.loc[metric, "tuned_threshold"]
    if metric in {"fn", "fp"}:
        rows.append([names[metric], f"{int(first)}", f"{int(tuned)}"])
    else:
        rows.append([names[metric], f"{first:.4f}", f"{tuned:.4f}"])
table(
    OUT / "holdout_table.tex",
    "Holdout results at the default and tuned thresholds (114 records).",
    "tab:holdout",
    r"@{}lcc@{}",
    ["Metric", "Threshold 0.50", "Tuned threshold"],
    rows,
)

# ---------------------------------------------------------------------------
# Feature-engineering table
# ---------------------------------------------------------------------------
features = pd.read_csv(RESULTS / "experiment_feature_engineering.csv").sort_values("f1", ascending=False)
rows = [
    [esc(label(row["variant"])), f"{row['f1']:.4f} $\\pm$ {row['f1_std']:.4f}",
     f"{row['recall']:.4f}", f"{row['precision']:.4f}"]
    for _, row in features.iterrows()
]
table(
    OUT / "feature_table.tex",
    "Feature-engineering experiments (stratified 5-fold CV).",
    "tab:features",
    r"@{}lccc@{}",
    ["Variant", "$F_1$ (mean $\\pm$ std)", "Recall", "Precision"],
    rows,
)

# ---------------------------------------------------------------------------
# PCA table
# ---------------------------------------------------------------------------
pca = pd.read_csv(RESULTS / "pca_models.csv").sort_values("f1", ascending=False).head(8)
rows = [
    [str(row["components"]), esc(row["model"]), f"{row['f1']:.4f}", f"{row['recall']:.4f}"]
    for _, row in pca.iterrows()
]
table(
    OUT / "pca_table.tex",
    "Best PCA + classifier combinations (stratified 5-fold CV).",
    "tab:pca",
    r"@{}lccc@{}",
    ["Components", "Classifier", "$F_1$", "Recall"],
    rows,
)

# ---------------------------------------------------------------------------
# Clustering table
# ---------------------------------------------------------------------------
clusters = pd.read_csv(RESULTS / "clustering_scores.csv")
rows = []
for _, row in clusters[clusters["method"] == "kmeans"].iterrows():
    rows.append(["K-Means", str(int(row["k"])), f"{row['silhouette']:.3f}",
                 f"{row['ari']:.3f}", f"{row['nmi']:.3f}"])
for _, row in clusters[clusters["method"] == "gmm"].iterrows():
    rows.append(["GMM", str(int(row["k"])), f"{row['silhouette']:.3f}",
                 f"{row['ari']:.3f}", f"{row['nmi']:.3f}"])
table(
    OUT / "clustering_table.tex",
    "K-Means and Gaussian-mixture agreement with the diagnosis.",
    "tab:clustering",
    r"@{}lcccc@{}",
    ["Method", "$k$", "Silhouette", "ARI", "NMI"],
    rows,
)

# ---------------------------------------------------------------------------
# Number macros
# ---------------------------------------------------------------------------
summary = pd.read_csv(RESULTS / "final_summary.csv").set_index("item")["value"]
first = shortlist.iloc[0]
tuned = holdout["tuned_threshold"]
half = holdout["threshold_0.50"]


def value(key: str) -> str:
    return str(summary.get(key, ""))


macros = [
    rf"\newcommand{{\FinalModel}}{{{FINAL_LABELS.get(value('final_model'), esc(value('final_model').replace('_', ' ')))}}}",
    rf"\newcommand{{\FinalCVFone}}{{{first['f1']:.4f}}}",
    rf"\newcommand{{\FinalCVFoneStd}}{{{first['f1_std']:.4f}}}",
    rf"\newcommand{{\FinalCVRecall}}{{{first['recall']:.4f}}}",
    rf"\newcommand{{\FinalCVPrecision}}{{{first['precision']:.4f}}}",
    rf"\newcommand{{\FinalCVRocAuc}}{{{first['roc_auc']:.4f}}}",
    rf"\newcommand{{\FinalThreshold}}{{{float(summary['threshold']):.2f}}}",
    rf"\newcommand{{\HoldoutRecall}}{{{tuned['recall']:.4f}}}",
    rf"\newcommand{{\HoldoutPrecision}}{{{tuned['precision']:.4f}}}",
    rf"\newcommand{{\HoldoutFone}}{{{tuned['f1']:.4f}}}",
    rf"\newcommand{{\HoldoutAcc}}{{{tuned['accuracy']:.4f}}}",
    rf"\newcommand{{\HoldoutFN}}{{{int(tuned['fn'])}}}",
    rf"\newcommand{{\HoldoutFP}}{{{int(tuned['fp'])}}}",
    rf"\newcommand{{\HoldoutRecallFifty}}{{{half['recall']:.4f}}}",
    rf"\newcommand{{\HoldoutPrecisionFifty}}{{{half['precision']:.4f}}}",
    rf"\newcommand{{\HoldoutFoneFifty}}{{{half['f1']:.4f}}}",
]
write(OUT / "numbers.tex", "\n".join(macros) + "\n")

print(f"wrote report tables and macros to {OUT}")
