"""PyTorch models: one embedding trunk, three heads (multiclass routing, binary breach, discrete-time hazard)."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn


class Trunk(nn.Module):
    def __init__(self, cards: list[int], n_num: int, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(c, min(16, (c + 1) // 2 + 1)) for c in cards)
        d_in = sum(e.embedding_dim for e in self.embs) + n_num
        self.mlp = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
        )
        self.out_dim = hidden

    def forward(self, xc: torch.Tensor, xn: torch.Tensor) -> torch.Tensor:
        e = [emb(xc[:, i]) for i, emb in enumerate(self.embs)]
        return self.mlp(torch.cat([*e, xn], dim=1))


class Net(nn.Module):
    def __init__(self, cards: list[int], n_num: int, n_out: int):
        super().__init__()
        self.trunk = Trunk(cards, n_num)
        self.head = nn.Linear(self.trunk.out_dim, n_out)

    def forward(self, xc, xn):
        return self.head(self.trunk(xc, xn))


def hazard_loss(logits: torch.Tensor, bin_idx: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """Negative log-likelihood of a discrete-time hazard model.

    logits[:, j] is the logit of h_j = P(resolve in bin j | still open at start of j).
    An event in bin k contributes log h_k + sum_{j<k} log(1 - h_j).
    A censored row in bin k contributes sum_{j<=k} log(1 - h_j).
    """
    n_bins = logits.shape[1]
    j = torch.arange(n_bins, device=logits.device)[None, :]
    k = bin_idx[:, None]
    log_h = nn.functional.logsigmoid(logits)
    log_1mh = nn.functional.logsigmoid(-logits)
    survived = (j < k) | ((j == k) & (event[:, None] == 0))
    hit = (j == k) & (event[:, None] == 1)
    ll = (log_1mh * survived).sum(1) + (log_h * hit).sum(1)
    return -ll.mean()


def survival_curve(logits: torch.Tensor) -> torch.Tensor:
    """S(end of bin j) = prod_{i<=j} (1 - h_i)."""
    return torch.cumprod(torch.sigmoid(-logits), dim=1)


def fit(model: nn.Module, loss_fn, train: tuple, val: tuple, epochs: int = 40, lr: float = 2e-3,
        batch: int = 256, patience: int = 5, seed: int = 0) -> tuple[nn.Module, list[float]]:
    """Adam with early stopping on validation loss. train/val are tuples of tensors: (xc, xn, *targets)."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = train[0].shape[0]
    best, best_state, bad, history = float("inf"), None, 0, []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            xc, xn, *y = (t[idx] for t in train)
            opt.zero_grad()
            loss_fn(model(xc, xn), *y).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(loss_fn(model(val[0], val[1]), *val[2:]))
        history.append(v)
        if v < best - 1e-4:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is None:
        raise RuntimeError(f"validation loss never finite: {history[:3]}")
    model.load_state_dict(best_state)
    return model, history


def fit_temperature(logits: np.ndarray, y_idx: np.ndarray) -> float:
    """Single temperature minimising validation NLL (Guo et al., 2017). Rows with y_idx < 0 are skipped."""
    m = y_idx >= 0
    z = torch.tensor(logits[m], dtype=torch.float64)
    y = torch.tensor(y_idx[m])
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(z / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp())
