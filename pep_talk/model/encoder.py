## Separate PointNet towers for target and binder patches.
## Masked max/mean pooling produces permutation-invariant, L2-normalized embeddings.

from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


EMBED_CONTRACT_VERSION = "embed-v1"


@dataclass(frozen=True)
class EncoderConfig:
    in_channels: int = 20          ## 3 xyz + 3 normal + 14 features
    width: int = 128
    depth: int = 3
    embed_dim: int = 128
    dropout: float = 0.0
    normalise_output: bool = True


class PatchTower(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        layers = []
        c = cfg.in_channels
        for _ in range(cfg.depth):
            layers += [nn.Conv1d(c, cfg.width, 1),
                       nn.BatchNorm1d(cfg.width),
                       nn.GELU()]
            c = cfg.width
        self.point = nn.Sequential(*layers)
        head = [nn.Linear(2 * cfg.width, 2 * cfg.width), nn.GELU()]
        if cfg.dropout:
            head.append(nn.Dropout(cfg.dropout))
        head.append(nn.Linear(2 * cfg.width, cfg.embed_dim))
        self.head = nn.Sequential(*head)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        ## x: (B, P, C)  mask: (B, P) bool
        h = self.point(x.transpose(1, 2))             ## (B, W, P)
        m = mask.unsqueeze(1).to(h.dtype)
        ## masked pooling: a padded point must not win the max or shift the mean
        h_max = (h + (m - 1.0) * 1e4).max(dim=2).values
        denom = m.sum(dim=2).clamp(min=1.0)
        h_mean = (h * m).sum(dim=2) / denom
        z = self.head(torch.cat([h_max, h_mean], dim=1))
        if self.cfg.normalise_output:
            z = F.normalize(z, dim=1)
        return z


class TwoTowerEncoder(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        self.binder = PatchTower(cfg)
        self.target = PatchTower(cfg)
        ## Learn and clamp the InfoNCE temperature.
        self.logit_scale = nn.Parameter(torch.tensor(2.9957))   ## ln(1/0.05)

    def forward(self, xb, mb, xt, mt) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.binder(xb, mb), self.target(xt, mt)

    def scale(self) -> torch.Tensor:
        return self.logit_scale.clamp(max=4.6052)   ## 1/temperature <= 100


def info_nce(zb: torch.Tensor, zt: torch.Tensor, scale: torch.Tensor,
             false_neg: Optional[torch.Tensor] = None) -> torch.Tensor:
    ## Symmetric InfoNCE over in-batch negatives.
    logits = scale.exp() * zb @ zt.t()
    if false_neg is not None:
        logits = logits.masked_fill(false_neg, float("-inf"))
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) +
                  F.cross_entropy(logits.t(), labels))


@torch.no_grad()
def collapse_report(z: torch.Tensor) -> Dict[str, float]:
    ## Check embedding variance and effective rank for collapse.
    zc = z - z.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(zc.float())
    p = s ** 2
    p = p / p.sum().clamp(min=1e-12)
    eff = float(torch.exp(-(p * p.clamp(min=1e-12).log()).sum()))
    sim = z @ z.t()
    n = z.shape[0]
    off = (sim.sum() - sim.diagonal().sum()) / max(1, n * (n - 1))
    return {"mean_cosine": float(off),
            "effective_rank": eff,
            "dim_std_mean": float(z.std(dim=0).mean()),
            "min_dim_std": float(z.std(dim=0).min())}


@torch.no_grad()
def recall_at_k(zb: torch.Tensor, zt: torch.Tensor,
                ks: Tuple[int, ...] = (1, 5, 10, 50)) -> Dict[str, float]:
    ## Retrieval against the whole evaluation set, not a batch.
    n = zb.shape[0]
    sim = zt @ zb.t()
    order = sim.argsort(dim=1, descending=True)
    truth = torch.arange(n, device=zb.device).unsqueeze(1)
    rank = (order == truth).float().argmax(dim=1)
    out: Dict[str, float] = {"n_candidates": float(n),
                             "median_rank": float(rank.median())}
    for k in ks:
        if k < n:
            out[f"recall@{k}"] = float((rank < k).float().mean())
            out[f"chance@{k}"] = k / n
    return out


def save_checkpoint(path: str, model: TwoTowerEncoder, mu, sd,
                    extra: Optional[Dict] = None,
                    train_state: Optional[Dict] = None) -> None:
    torch.save({
        "embed_contract_version": EMBED_CONTRACT_VERSION,
        "config": asdict(model.cfg),
        "embed_dim": model.cfg.embed_dim,
        "dtype": "float32",
        "normalised": model.cfg.normalise_output,
        "feature_mean": mu,
        "feature_std": sd,
        "state_dict": model.state_dict(),
        "extra": extra or {},
        ## Save optimizer, scheduler, epoch and RNG together to resume training.
        "train_state": train_state or {},
    }, _atomic(path))
    os.replace(_atomic(path), path)


def _atomic(path: str) -> str:
    return path + ".tmp"
