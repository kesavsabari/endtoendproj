"""
Embedding + small MLP.
Each word -> a vector, average them for the whole topic, push through a
couple of Linear+ReLU layers to get the 8 class scores.
"""

import torch
import torch.nn as nn


class TopicMLP(nn.Module):
    def __init__(self, vocab_size, num_classes, embed_dim=64, hidden=128, pad_idx=0):
        super().__init__()

        # word id -> vector. padding_idx keeps PAD as zeros.
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.pad_idx = pad_idx

        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden // 2, num_classes),
        )

    def forward(self, x):
        # x: [batch, seq_len] of token ids
        vecs = self.embed(x)                  # [batch, seq_len, embed_dim]

        # average the word vectors, skipping PAD so it doesn't pull the mean down
        mask = (x != self.pad_idx).unsqueeze(-1).float()
        summed = (vecs * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)   # don't divide by zero
        pooled = summed / counts

        return self.net(pooled)               # [batch, num_classes]
