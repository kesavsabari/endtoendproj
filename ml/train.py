"""
Train the MLP on topics.jsonl and save the weights + vocab + label map.
Run:  python ml\train.py
"""

import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

from tokenizer import build_vocab, encode, save_vocab
from model import TopicMLP

HERE = os.path.dirname(__file__)
DATA_PATH = os.path.join(HERE, "data", "topics.jsonl")
CKPT_DIR = os.path.join(HERE, "checkpoints")

EPOCHS = 20
BATCH = 32
LR = 1e-3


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
    print(f"Loaded {len(texts)} examples")

    # map class names <-> integer ids
    classes = sorted(set(labels))
    label2id = {c: i for i, c in enumerate(classes)}

    # build vocab from ALL text (fine for a small project)
    vocab = build_vocab(texts)
    print(f"Vocab size: {len(vocab)}, classes: {len(classes)}")

    # turn everything into tensors
    X = torch.tensor([encode(t, vocab) for t in texts])
    y = torch.tensor([label2id[l] for l in labels])

    # 80/20 split, stratified so each class is represented in both
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=BATCH, shuffle=True)
    test_loader = DataLoader(TensorDataset(Xte, yte), batch_size=BATCH)

    model = TopicMLP(vocab_size=len(vocab), num_classes=len(classes))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in range(1, EPOCHS + 1):
        # ---- train ----
        model.train()
        total_loss = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # ---- check accuracy on the test set ----
        model.eval()
        correct = 0
        with torch.no_grad():
            for xb, yb in test_loader:
                preds = model(xb).argmax(dim=1)
                correct += (preds == yb).sum().item()
        acc = correct / len(yte)

        print(f"epoch {epoch:2d}  loss {total_loss/len(train_loader):.3f}  test_acc {acc:.3f}")

    # save everything we need to use the model later
    os.makedirs(CKPT_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(CKPT_DIR, "mlp.pt"))
    save_vocab(vocab, os.path.join(CKPT_DIR, "vocab.json"))
    with open(os.path.join(CKPT_DIR, "labels.json"), "w") as f:
        json.dump(classes, f)
    print(f"\nSaved model + vocab + labels to {CKPT_DIR}")


if __name__ == "__main__":
    main()
