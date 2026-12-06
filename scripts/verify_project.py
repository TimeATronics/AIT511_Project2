"""Pre-submission smoke test.

Checks the data, the saved artifact, the prediction path, and the main report
outputs. Run from the project root:

    python scripts/verify_project.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "MT2026012" / "data"
RESULTS = ROOT / "MT2026012" / "results"
FIGURES = ROOT / "MT2026012" / "figures"
MODEL = ROOT / "models" / "final_model.joblib"


def check(condition: bool, message: str) -> bool:
    print(f"[{'OK  ' if condition else 'FAIL'}] {message}")
    return condition


def main() -> int:
    failures = 0

    print("Data")
    data_ok = (DATA / "wdbc.csv").exists()
    failures += not check(data_ok, f"tidy data exists: {DATA / 'wdbc.csv'}")
    data = None
    if data_ok:
        data = pd.read_csv(DATA / "wdbc.csv")
        failures += not check(len(data) == 569, f"569 records (got {len(data)})")
        failures += not check(data.isna().sum().sum() == 0, "no missing values")
        failures += not check(set(data["diagnosis"].unique()) == {0, 1}, "target is 0/1")
    failures += not check((DATA / "train.csv").exists(), "train.csv exists")
    failures += not check((DATA / "test.csv").exists(), "test.csv exists")

    print("\nArtifact")
    artifact_ok = MODEL.exists()
    failures += not check(artifact_ok, f"model artifact exists: {MODEL}")
    if artifact_ok:
        artifact = joblib.load(MODEL)
        failures += not check("model" in artifact, "artifact contains a fitted model")
        feature_names = artifact.get("feature_names", [])
        failures += not check(len(feature_names) == 30, "artifact stores 30 feature names")
        failures += not check(0.0 < float(artifact.get("threshold", -1)) < 1.0,
                              f"threshold in (0, 1): {artifact.get('threshold')}")
        if data is not None and len(feature_names) == 30:
            row = data[feature_names].iloc[[0]]
            probability = artifact["model"].predict_proba(row)[0, 1]
            failures += not check(0.0 <= float(probability) <= 1.0,
                                  f"prediction works (P(malignant)={probability:.3f})")

    print("\nResults and figures")
    for path, label_name in [
        (RESULTS / "baseline_models.csv", "baseline results"),
        (RESULTS / "cv_shortlist.csv", "shortlist results"),
        (RESULTS / "holdout_metrics.csv", "holdout metrics"),
        (RESULTS / "final_summary.csv", "final summary"),
        (FIGURES / "eda_class_distribution.png", "EDA figure"),
        (FIGURES / "holdout_confusion_matrix.png", "holdout confusion matrix"),
        (ROOT / "reports" / "report_breast_tumour.pdf", "report PDF"),
    ]:
        failures += not check(path.exists(), f"{label_name}: {path.relative_to(ROOT)}")

    print("\nResult")
    if failures:
        print(f"{failures} check(s) failed.")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
