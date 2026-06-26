"""
Turns topic strings into lists of token ids the model can eat.
Word-level: we build a vocab from the training data, keep the common words,
and map everything else to <UNK>.
"""

import re
import json
import os

PAD = "<PAD>"   # filler so every sequence is the same length
UNK = "<UNK>"   # any word we didn't see during training

MAX_LEN = 24    # topics are short, 24 words is plenty


def tokenize(text):
    # lowercase + grab words/numbers, drop punctuation
    return re.findall(r"[a-z0-9]+", text.lower())


def build_vocab(texts, max_words=5000, min_count=2):
    # count how often each word shows up
    counts = {}
    for t in texts:
        for w in tokenize(t):
            counts[w] = counts.get(w, 0) + 1

    # drop rare words, keep the most common ones
    words = [w for w, c in counts.items() if c >= min_count]
    words.sort(key=lambda w: counts[w], reverse=True)
    words = words[:max_words]

    # PAD must be id 0, UNK id 1, then the real words
    vocab = {PAD: 0, UNK: 1}
    for w in words:
        vocab[w] = len(vocab)
    return vocab


def encode(text, vocab):
    ids = [vocab.get(w, vocab[UNK]) for w in tokenize(text)]

    # cut or pad to exactly MAX_LEN
    ids = ids[:MAX_LEN]
    ids += [vocab[PAD]] * (MAX_LEN - len(ids))
    return ids


def save_vocab(vocab, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(vocab, f)


def load_vocab(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
