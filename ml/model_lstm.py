"""
LSTM classifier. Reads the topic word by word (unlike the MLP which just
averages), so word order matters. Uses PyTorch's built-in nn.LSTM.
"""

import torch
import torch.nn as nn


class TopicLSTM(nn.Module):
    def __init__(self, vocab_size, num_classes, embed_dim=64, hidden=128, pad_idx=0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        vecs = self.embed(x)            # [batch, seq, embed]
        out, (h, c) = self.lstm(vecs)   # h: [1, batch, hidden] = final hidden state
        return self.fc(h[-1])           # use last hidden state -> [batch, num_classes]
