# Handwritten Digit Recognizer
Draw a digit in the browser and a machine learning model predicts it. Compares Logistic Regression, KNN, Random Forest and SVM.

## Run (Python 3.11+, Windows)
    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python -m ml.train
    .venv\Scripts\python -m uvicorn app:app
Open http://127.0.0.1:8000. On Mac/Linux use `.venv/bin/python`.

## Test
    .venv\Scripts\python -m unittest

## Files
`ml/train.py` training and evaluation, `app.py` API, `web/` interface, `tests/`, `docs/` report and screenshot.

## Dataset
scikit-learn `load_digits`: 1,797 images of 8×8 pixels, originally from the UCI repository.

![Screenshot](docs/screenshot.png)
