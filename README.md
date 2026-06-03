# Stacking Classification

End-to-end ML stacking classifier project with a Streamlit frontend.

## What is included

- `src/model.py` — loads Iris dataset and builds a stacking classifier pipeline.
- `train.py` — trains the model and saves it to `models/`.
- `app.py` — Streamlit app for interactive prediction.
- `tests/test_model.py` — basic model training and prediction test.

## Setup

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Train the model

```bash
python train.py
```

## Run the app

```bash
streamlit run app.py
```

## Notes

- The app uses the built-in Iris dataset from scikit-learn.
- The stacking classifier combines RandomForest, KNN, and LogisticRegression with a GradientBoosting meta-estimator.
- If the model file is missing, the app trains the model on startup.
