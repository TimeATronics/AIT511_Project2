# AIT511 Project-II: Breast Tumor Classification

Team Carrot:

- Aradhya Chakrabarti (MT2026012): problem framing, data cleaning, EDA, preprocessing, logistic and SVM experiments, threshold analysis, final model, report
- Ankit Lamba (MT2026122): tree and forest baselines, feature-engineering experiment, application testing
- Kunal Yadav (MT2026047): k-NN, boosting, AdaBoost, and MLP tuning, PCA/SVD, clustering, diagnostics
- Kshitij Beri (MT2026046): soft-voting ensembles, holdout evaluation, Streamlit application, reproducibility

## Task

Binary classification of breast tumours as benign or malignant from the 30
numeric features of the Wisconsin Diagnostic Breast Cancer (WDBC) dataset. The
positive class is malignant, so recall is treated as the safety-critical metric.

## Deliverables

- [Live Streamlit app](https://ait511project2-carrot.streamlit.app/)
- [Project report (PDF)](reports/report_breast_tumour.pdf)
- [Notebook](notebooks/mt2026012-breast-tumor-classification.ipynb)
- [Streamlit application](app/streamlit_app.py)
- [Data](MT2026012/data/)
- [Figures](MT2026012/figures/)
- [Results](MT2026012/results/)
- [Saved model](models/final_model.joblib)

## Run the app

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Run the notebook

The notebook is self-contained. Run it from the project root or open it in
Jupyter.

## Data

Source: UCI Machine Learning Repository, dataset 17,
<https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic>.
