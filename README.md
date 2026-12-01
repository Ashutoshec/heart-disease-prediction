# Explainable Heart Disease Prediction — Multi-centre ML benchmark

Rebuilt from a college machine learning project. Research and education only; not a diagnostic tool or a prospective clinical risk calculator.

## Reproduce
Python 3.12 or 3.13. From repository root:
```bash
python -m pip install -r requirements.txt
python study.py
python explain.py
python -m pytest -q
```
Open `analysis.ipynb` for a summary of the executed experiment. The default local archive is included. The legacy mode requires the original private CSV (not distributed).

## Data provenance
Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X. CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Uploaded copies of the four processed files are preserved in data/uci; the local ZIP contains those same files. Original documentation and corruption warning are included; raw Cleveland file is not used. Archive SHA-256 is recorded in metrics.json; this identifies the supplied archive, not an independently authenticated upstream checksum. Target 0 versus 1–4. Original investigators: Andras Janosi, William Steinbrunn, Matthias Pfisterer and Robert Detrano.

## Method
303 Cleveland development records; stratified 5-fold grid search by ROC-AUC. Three external centres never used for fitting or model selection. Eleven predictors, excluding ca and thal; nonpositive cholesterol, BP and maximum heart rate treated as missing. Fold-local imputation, encoding and scaling. Exact predictor matches/duplicates excluded conservatively (two external records removed); patient identity cannot be verified. Ten candidates including dummy baseline, XGBoost, LightGBM and stacking (logistic regression and random forest base models, logistic meta-model). Sigmoid calibration fitted on development folds only. Selection CV is not an unbiased internal performance estimate. Bootstrap AUC intervals, exploratory sex subgroups, permutation importance and SHAP (40 development examples, median-filled for explanation only, 30 background examples). SHAP explains model output, not causality.

## Executed results
Stacking selected: CV ROC-AUC 0.8845. External calibrated accuracy / AUC: Hungarian 81.57% / 0.8922 (293); Switzerland 78.05% / 0.7837 (123); VA 75.38% / 0.7395 (199). See reports/uci for complete metrics, calibration comparisons and charts. Five tests passed. CSV/JSON experiment tracking; MLflow not installed. GitHub Actions configuration supplied, remote execution not verified.

## Limitations
Historical referral cohorts, limited development size, missingness, site shift and subgroup uncertainty. Retrospective external evaluation is not prospective clinical validation. Probabilities describe historical dataset labels, not future individual clinical risks. Do not use for medical decisions. Only load trusted locally generated joblib files.
