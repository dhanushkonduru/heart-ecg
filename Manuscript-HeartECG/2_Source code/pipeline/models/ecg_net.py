"""12-lead ECG diagnosis network with a Bernoulli output head.

The C-MAPSS model went to some trouble to obtain a well-defined log p(y | x):
a Gaussian head plus beta-NLL weighting, so that unlearning objectives written
for language models would port to regression. Diagnosis is multi-label
classification, so the log-likelihood is there already —

    log p(y | x) = sum_c [ y_c log s_c + (1 - y_c) log (1 - s_c) ]

summed over the diagnostic classes, which is exactly the per-example quantity
gradient ascent, gradient difference and NPO consume. Nothing in unlearn/ or
verify/ changes; only the head does.

The encoder is a 1D residual network rather than an LSTM. A window here is
hundreds of samples of 12-channel waveform instead of thirty cycles of
24 aggregated sensors, and recurrence over that length is both slow and worse
at the morphology (QRS width, ST offset) the labels actually depend on.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .device import pick_device  # noqa: F401  (re-exported for callers)


def _norm(channels: int) -> nn.GroupNorm:
    """Group normalisation, deliberately not batch normalisation.

    Batch norm carries running mean and variance that are updated by a
    non-gradient path every time the module sees data in train mode. The
    unlearning procedures here all run in train mode over the forget set, so a
    batch-normalised model could shift its outputs on the withdrawn data
    without any parameter update having removed the knowledge — and the
    relearning attack would then be probing a model whose apparent forgetting
    lives in two running buffers. Group norm has no such state, so everything
    the verification engine measures is a consequence of the parameters it
    claims to have changed.
    """
    return nn.GroupNorm(min(8, channels), channels)


class ResBlock1d(nn.Module):
    """Two convolutions, group norm, residual connection, then downsample."""

    def __init__(self, c_in: int, c_out: int, kernel: int = 7,
                 stride: int = 2, dropout: float = 0.2):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(c_in, c_out, kernel, stride=stride,
                               padding=pad, bias=False)
        self.bn1 = _norm(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel, padding=pad, bias=False)
        self.bn2 = _norm(c_out)
        self.drop = nn.Dropout(dropout)
        # Projection so the residual matches after the stride change.
        self.skip = (nn.Identity() if (c_in == c_out and stride == 1)
                     else nn.Sequential(
                         nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False),
                         _norm(c_out)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        return F.relu(h + self.skip(x))


class ECGNet(nn.Module):
    """Window of multi-lead waveform -> Bernoulli over diagnostic classes."""

    def __init__(self, n_features: int, n_classes: int, channels=(64, 128, 192, 256),
                 kernel: int = 7, dropout: float = 0.2):
        super().__init__()
        self.n_classes = int(n_classes)
        self.stem = nn.Sequential(
            nn.Conv1d(n_features, channels[0], kernel, padding=kernel // 2,
                      bias=False),
            _norm(channels[0]),
            nn.ReLU(),
        )
        blocks, c_prev = [], channels[0]
        for c in channels:
            blocks.append(ResBlock1d(c_prev, c, kernel, 2, dropout))
            c_prev = c
        self.blocks = nn.Sequential(*blocks)
        # Global pooling, so the window length is a config choice rather than
        # an architectural constant.
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(c_prev * 2, c_prev), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(c_prev, self.n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, window, n_features) -> logits (batch, n_classes)."""
        h = self.blocks(self.stem(x.transpose(1, 2)))   # -> (B, C, T')
        # Mean and max pooling concatenated: mean carries rhythm-level
        # information, max carries transient morphology such as an ectopic
        # beat that a mean over the window would wash out.
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.head(pooled)

    # ------------------------------------------------ likelihood interface
    def nll(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Per-example negative log-likelihood, summed over classes.

        Summed rather than averaged: it is the joint log-likelihood of the
        whole label vector that the unlearning objectives are defined over,
        and dividing by a constant would only rescale every reported error.
        """
        return F.binary_cross_entropy_with_logits(
            self(x), y.float(), reduction="none").sum(dim=-1)

    def train_loss(self, x: torch.Tensor, y: torch.Tensor,
                   beta: float = 0.5) -> torch.Tensor:
        """Identical to `nll` here. The Gaussian head needs beta-weighting to
        stop the variance absorbing the error; a Bernoulli head has no
        variance parameter to absorb it, so the true likelihood trains
        directly. `beta` is accepted and ignored to keep the interface
        uniform."""
        return self.nll(x, y)


def build(adapter, n_features: int) -> ECGNet:
    cfg = adapter.cfg["model"]
    return ECGNet(
        n_features=n_features,
        n_classes=int(adapter.n_classes),
        channels=tuple(cfg.get("channels", (64, 128, 192, 256))),
        kernel=int(cfg.get("kernel", 7)),
        dropout=float(cfg.get("dropout", 0.2)),
    )
