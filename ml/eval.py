"""
Load the trained MLP and print a proper report: accuracy, per-class F1,
and a confusion matrix. Run:  python ml\eval.py
"""

import os
import json
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from tokenizer import encode, load_vocab
from model import TopicMLP

HERE = os.path.dirname(__file__)
DATA_PATH = os.path.join(HERE, "data", "topics.jsonl")
CKPT_DIR = os.path.join(HERE, "checkpoints")


def load_data():
    texts, labels = [], []
    with open(DATA_PATH, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            texts.append(row["text"])
            labels.append(row["label"])
    return texts, labels


def main():
    texts, labels = load_data()
    vocab = load_vocab(os.path.join(CKPT_DIR, "vocab.json"))
    classes = json.load(open(os.path.join(CKPT_DIR, "labels.json")))
    label2id = {c: i for i, c in enumerate(classes)}

    X = torch.tensor([encode(t, vocab) for t in texts])
    y = torch.tensor([label2id[l] for l in labels])

    # IMPORTANT: same split settings as train.py so we test on unseen data
    _, Xte, _, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = TopicMLP(vocab_size=len(vocab), num_classes=len(classes))
    model.load_state_dict(torch.load(os.path.join(CKPT_DIR, "mlp.pt")))
    model.eval()

    with torch.no_grad():
        preds = model(Xte).argmax(dim=1)

    y_true = [classes[i] for i in yte.tolist()]
    y_pred = [classes[i] for i in preds.tolist()]

    print("Per-class report:")
    print(classification_report(y_true, y_pred))

    print("Confusion matrix (rows = true, cols = predicted):")
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    print("          " + "  ".join(f"{c[:6]:>6}" for c in classes))
    for c, row in zip(classes, cm):
        print(f"{c[:9]:>9} " + "  ".join(f"{v:>6}" for v in row))


if __name__ == "__main__":
    main()
