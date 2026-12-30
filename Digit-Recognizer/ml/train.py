"""Compare four classifiers on the scikit-learn digits dataset and save the best."""
import json
from pathlib import Path
import joblib
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

HERE = Path(__file__).parent

def split():
    X, y = load_digits(return_X_y=True)
    return train_test_split(X / 16, y, test_size=0.2, stratify=y, random_state=42)

def train():
    Xtr, Xte, ytr, yte = split()
    models = {"Logistic Regression": LogisticRegression(max_iter=2000),
              "K-Nearest Neighbours": KNeighborsClassifier(3),
              "Random Forest": RandomForestClassifier(200, random_state=42),
              "SVM (RBF)": SVC(C=10, probability=True, random_state=42)}
    # choose by cross-validation on training data only; the test set stays unseen
    cv = {n: cross_val_score(m, Xtr, ytr, cv=5).mean() for n, m in models.items()}
    results = []
    for name, m in models.items():
        pred = m.fit(Xtr, ytr).predict(Xte)
        results.append({"model": name, "cv": round(cv[name] * 100, 2),
                        "accuracy": round(accuracy_score(yte, pred) * 100, 2),
                        "f1": round(f1_score(yte, pred, average="macro") * 100, 2)})
    best = max(cv, key=cv.get)
    info = {"best": best, "results": results, "train": len(ytr), "test": len(yte),
            "confusion": confusion_matrix(yte, models[best].predict(Xte)).tolist()}
    joblib.dump(models[best], HERE / "model.joblib")
    (HERE / "results.json").write_text(json.dumps(info))
    return info

if __name__ == "__main__":
    print(json.dumps({k: v for k, v in train().items() if k != "confusion"}, indent=2))
