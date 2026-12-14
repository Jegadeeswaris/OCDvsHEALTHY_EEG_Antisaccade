"""
Compact EEGNet-style encoder for a single (region, phase) combination.

Input:  (batch, 1, n_channels, 350)  -- 700ms @ 500Hz
Output: 128-dim embedding (penultimate layer) + 2-class logits (OCD vs control)
"""
import torch
import torch.nn as nn


class EEGNetEncoder(nn.Module):
    def __init__(self, n_channels, emb_dim=128, F1=8, D=2, F2=16, dropout=0.5, n_times=350):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, 64), padding=(0, 32), bias=False),
            nn.BatchNorm2d(F1),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(F1, F1 * D, kernel_size=(n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, kernel_size=(1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, kernel_size=1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            flat_dim = self._forward_conv(dummy).shape[1]
        self.embed = nn.Sequential(
            nn.Linear(flat_dim, emb_dim),
            nn.ELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(emb_dim, 2)

    def _forward_conv(self, x):
        x = self.temporal(x)
        x = self.spatial(x)
        x = self.separable(x)
        return x.flatten(1)

    def forward(self, x, return_embedding=False):
        # x: (batch, n_channels, 350) -> add channel dim
        x = x.unsqueeze(1)
        feat = self._forward_conv(x)
        emb = self.embed(feat)
        logits = self.classifier(emb)
        if return_embedding:
            return logits, emb
        return logits
