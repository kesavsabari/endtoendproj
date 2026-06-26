"""
Baseline classifier: TF-IDF + Logistic Regression.
Trains on topics.jsonl, prints metrics, saves the model.
"""

import os
import json
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "topics.jsonl")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "baseline.joblib")


def load_data(path):
    texts, labels = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            texts.append(row["text"])
            labels.append(row["label"])
    return texts, labels


def main():
    texts, labels = load_data(DATA_PATH)
    print(f"Loaded {len(texts)} examples across {len(set(labels))} classes")

    # 80/20 split, stratified so every class appears proportionally in both sides
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # TF-IDF turns text into numbers; LogReg learns a weight per word per class
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),   # use single words AND 2-word phrases
            min_df=2,              # ignore words appearing in fewer than 2 docs
            max_df=0.9,            # ignore very common words
        )),
        ("clf", LogisticRegression(max_iter=1000, n_jobs=-1)),
    ])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest accuracy: {acc:.3f}\n")
    print("Per-class report:")
    print(classification_report(y_test, y_pred))

    print("Confusion matrix (rows = true, cols = predicted):")
    labels_sorted = sorted(set(labels))
    cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)
    header = "          " + "  ".join(f"{l[:6]:>6}" for l in labels_sorted)
    print(header)
    for label, row in zip(labels_sorted, cm):
        print(f"{label[:9]:>9} " + "  ".join(f"{v:>6}" for v in row))

    # Save so the FastAPI app can load it for /classify
    joblib.dump(pipe, MODEL_PATH)
    print(f"\nSaved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
