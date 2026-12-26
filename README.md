# Heart Disease Predictor

End-to-end educational heart disease risk classifier built with a single-source-of-truth scikit-learn `Pipeline` on the UCI Cleveland dataset and served via Flask.

**Live Demo:** https://heart-disease-predictor-b7us.onrender.com

---

## Dataset

- **Source:** UCI Machine Learning Repository — Cleveland Heart Disease Dataset (`data/raw/heart.csv`)
- **Size:** 303 patients, 13 clinical features + binary `target` (`0` = no heart disease: 164; `1` = heart disease: 139)

### Raw Codes vs. Web Form Recoding

The raw CSV uses 1-based Cleveland codes for `cp` and `slope` and `{3, 6, 7}` for `thal`, while the web form in `app/templates/index.html` sends 0-based codes for `cp` and `slope` and `{1, 2, 3}` for `thal`. To guarantee identical encoding at training and inference time, `train.py` recodes those three columns before splitting and asserts exact agreement with the form's allowed categories:

| Column | Raw `heart.csv` Values | Recoding Applied | Form / Pipeline Values | Meaning |
|--------|------------------------|------------------|------------------------|---------|
| `cp` | `1, 2, 3, 4` | `cp - 1` | `0, 1, 2, 3` | 0: Typical Angina, 1: Atypical Angina, 2: Non-Anginal Pain, 3: Asymptomatic |
| `slope` | `1, 2, 3` | `slope - 1` | `0, 1, 2` | 0: Upsloping, 1: Flat, 2: Downsloping |
| `thal` | `3, 6, 7` | `{3: 1, 6: 2, 7: 3}` | `1, 2, 3` | 1: Normal, 2: Fixed Defect, 3: Reversible Defect |

All other features (`age`, `sex` `{0, 1}`, `trestbps`, `chol`, `fbs` `{0, 1}`, `restecg` `{0, 1, 2}`, `thalach`, `exang` `{0, 1}`, `oldpeak`, `ca` `{0, 1, 2, 3}`) already matched between `data/raw/heart.csv` and the web form.

---

## Method

`train.py` implements a leakage-free workflow:

1. **Load & recode:** Load `data/raw/heart.csv`, apply the categorical recoding above, and assert all categorical columns match the form's allowed values.
2. **Hold-out split first:** Perform a stratified 80/20 split (`random_state=42`) into 242 training rows (111 positive) and 61 hold-out rows (28 positive). The hold-out set is untouched until final evaluation.
3. **Leakage-free `Pipeline`:** Wrap `SimpleImputer(strategy="median")` + `StandardScaler()` + classifier inside a scikit-learn `Pipeline` so imputation and scaling parameters are fit only on training folds.
4. **Model selection via CV:** Evaluate six classifiers on the 242-row training split using stratified 5-fold cross-validation (`shuffle=True, random_state=42`) and select the winner strictly by mean training CV ROC-AUC.
5. **Hyperparameter tuning:** Run `GridSearchCV(scoring="roc_auc", cv=5)` only on the CV ROC-AUC winner (`Logistic Regression`, best params: `C=0.1, solver="lbfgs"`), moving 5-fold CV ROC-AUC from `0.8984 ± 0.0169` before tuning to `0.9014` after tuning; this `+0.0030` tuning gain is well within fold-level noise (under 0.2 standard deviations).
6. **Single hold-out evaluation & artifact export:** Evaluate the tuned pipeline once on the 61-row hold-out set and save `models/pipeline.joblib`, `models/metrics.json`, `reports/figures/cv_model_comparison.png`, and `reports/figures/holdout_confusion_matrix.png`.

---

## Results

### Training-Only 5-Fold Stratified Cross-Validation (`n = 242`)

| Model | Accuracy (mean ± std) | Recall (mean ± std) | F1 (mean ± std) | ROC-AUC (mean ± std) |
|-------|-----------------------|---------------------|-----------------|----------------------|
| **Logistic Regression** | 0.8304 ± 0.0248 | 0.7739 ± 0.0660 | 0.8058 ± 0.0349 | **0.8984 ± 0.0169** |
| GaussianNB | 0.8181 ± 0.0307 | 0.7743 ± 0.0655 | 0.7952 ± 0.0375 | 0.8968 ± 0.0236 |
| KNN | 0.8182 ± 0.0200 | 0.7834 ± 0.0459 | 0.7978 ± 0.0234 | 0.8882 ± 0.0230 |
| SVC | 0.8264 ± 0.0311 | 0.7652 ± 0.0980 | 0.7984 ± 0.0501 | 0.8853 ± 0.0260 |
| Random Forest | 0.8058 ± 0.0311 | 0.7470 ± 0.0808 | 0.7781 ± 0.0368 | 0.8799 ± 0.0325 |
| Decision Tree | 0.6981 ± 0.0237 | 0.6842 ± 0.0595 | 0.6744 ± 0.0270 | 0.6967 ± 0.0217 |

### Final Chosen Model on Hold-Out Split (`Logistic Regression`, `n = 61`)

- **5-Fold CV ROC-AUC (before tuning):** `0.8984 ± 0.0169`
- **5-Fold CV ROC-AUC (after tuning):** `0.9014` (`C=0.1`, `solver="lbfgs"`) — the `+0.0030` gain over untuned CV is within noise
- **Hold-Out Accuracy:** `0.8689`
- **Hold-Out Precision:** `0.8125`
- **Hold-Out Recall:** `0.9286`
- **Hold-Out F1:** `0.8667`
- **Hold-Out ROC-AUC:** `0.9578`

**Hold-Out Confusion Matrix** (`rows = actual [0, 1]`, `cols = predicted [0, 1]`):

|  | Predicted 0 (No Disease) | Predicted 1 (Disease) |
|--|--------------------------|-----------------------|
| **Actual 0 (No Disease)** | 27 | 6 |
| **Actual 1 (Disease)** | 2 | 26 |

---

## Limitations

- The dataset has only **303 patients** total (242 train, 61 hold-out).
- With a 61-patient hold-out and 242-patient CV set, differences among the top models (`Logistic Regression` `0.8984 ± 0.0169`, `GaussianNB` `0.8968 ± 0.0236`, `KNN` `0.8882 ± 0.0230`, `SVC` `0.8853 ± 0.0260`, `Random Forest` `0.8799 ± 0.0325`) are well within standard-deviation noise.
- Not clinically validated, not externally tested beyond UCI Cleveland, and **not a medical device or medical advice**.

---

## What I Fixed

An earlier version of this project scaled the entire 303-row dataset before splitting (causing train/test data leakage) and used mismatched categorical encodings between model training and the web form (`cp`, `slope`, `thal`), along with inconsistent reported metrics. `train.py` fixes both issues by recoding `cp`, `slope`, and `thal` to match the form, splitting first, placing `SimpleImputer` and `StandardScaler` inside a `Pipeline`, and exporting a single unified `models/pipeline.joblib` consumed directly by `app/app.py` (with `models/metrics.json` driving the UI stats).

---

## Test the App (Verified Presets)

Both presets in `app/templates/index.html` are real rows from `data/raw/heart.csv` (recoded to form values) verified against `/predict` in `tests/test_app.py` (`26 passed`):

### Example: low-risk patient from dataset
Input:
```json
{
  "age": 41, "sex": 0, "cp": 1, "trestbps": 130, "chol": 204, "fbs": 0,
  "restecg": 2, "thalach": 172, "exang": 0, "oldpeak": 1.4, "slope": 0, "ca": 0, "thal": 1
}
```
Actual `/predict` output:
```json
{
  "probability": 5.4,
  "reference_flags": [],
  "result": "0",
  "risk_level": "Low"
}
```

### Example: high-risk patient from dataset
Input:
```json
{
  "age": 67, "sex": 1, "cp": 3, "trestbps": 160, "chol": 286, "fbs": 0,
  "restecg": 2, "thalach": 108, "exang": 1, "oldpeak": 1.5, "slope": 1, "ca": 3, "thal": 1
}
```
Actual `/predict` output:
```json
{
  "probability": 97.9,
  "reference_flags": [
    "Elevated Resting BP (160 mmHg > 140)",
    "Elevated Cholesterol (286 mg/dL > 240)",
    "Low Max Heart Rate (108 BPM < 120)",
    "Elevated ST Depression (1.5 >= 1.5)"
  ],
  "result": "1",
  "risk_level": "High"
}
```

---

## How to Run

```bash
pip install -r requirements.txt
python train.py
python app/app.py
```

To run the test suite:

```bash
pip install -r requirements-dev.txt
pytest
```

The Flask app serves locally on `http://127.0.0.1:3000`. Set `FLASK_DEBUG=1` only if local debug mode is needed.

---

### Run with Docker

```bash
docker build -t heart-disease-predictor .
docker run --rm -p 8000:8000 heart-disease-predictor
```

Then open http://localhost:8000. The image uses the pinned `requirements.txt` and the saved `models/pipeline.joblib`, so it does not retrain the model.


## Project Structure

```text
Heart-Disease-Predictor/
├── app/
│   ├── app.py
│   └── templates/
│       └── index.html
├── data/
│   └── raw/
│       └── heart.csv
├── models/
│   ├── metrics.json
│   └── pipeline.joblib
├── notebooks/
│   ├── archive_original/
│   │   ├── NOTE.md
│   │   ├── feature_engineering.ipynb
│   │   └── model_building.ipynb
│   └── data_exploration.ipynb
├── reports/
│   └── figures/
│       ├── 01_target_distribution.png
│       ├── 02_age_distribution.png
│       ├── 03_age_vs_target.png
│       ├── 04_chol_vs_target.png
│       ├── 05_correlation_heatmap.png
│       ├── 06_thalach_vs_target.png
│       ├── cv_model_comparison.png
│       └── holdout_confusion_matrix.png
├── tests/
│   └── test_app.py
├── .gitignore
├── Procfile
├── README.md
├── requirements-dev.txt
├── requirements.txt
└── train.py
```

---


