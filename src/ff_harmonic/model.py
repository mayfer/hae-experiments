from __future__ import annotations

from dataclasses import dataclass

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .goodness import GoodnessConfig, compute_goodness, ff_local_loss, normalize_goodness_pair


@dataclass
class FFTrainConfig:
    threshold: float = 2.0
    lr: float = 1e-3


class FFHiddenLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, goodness_cfg: GoodnessConfig):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.goodness_cfg = goodness_cfg

        if goodness_cfg.learnable_frequencies:
            # Log-spaced from 55 Hz (A1) to ~7040 Hz (A8), 7 octaves
            log_lo = math.log(55.0)
            log_hi = math.log(7040.0)
            init = torch.linspace(log_lo, log_hi, out_dim)
            self.log_freqs = nn.Parameter(init)
        else:
            self.log_freqs = None

    @property
    def freqs(self) -> torch.Tensor | None:
        if self.log_freqs is None:
            return None
        return self.log_freqs.exp()

    def _energy_cap(self, h: torch.Tensor) -> torch.Tensor:
        max_e = self.goodness_cfg.max_energy
        if max_e == float("inf"):
            return h
        energy = h.pow(2).sum(dim=-1, keepdim=True)
        scale = (max_e / energy.clamp_min(1e-8)).sqrt().clamp_max(1.0)
        return h * scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x / (x.norm(dim=1, keepdim=True).clamp_min(1e-6))
        h = F.relu(self.linear(x))
        return self._energy_cap(h)

    def train_step(
        self,
        x_pos: torch.Tensor,
        x_neg: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        cfg: FFTrainConfig,
    ) -> tuple[float, float, float]:
        self.train()
        h_pos = self.forward(x_pos)
        h_neg = self.forward(x_neg)
        freqs = self.freqs
        g_pos = compute_goodness(h_pos, self.goodness_cfg, learned_freqs=freqs)
        g_neg = compute_goodness(h_neg, self.goodness_cfg, learned_freqs=freqs)
        if self.goodness_cfg.normalize:
            g_pos, g_neg = normalize_goodness_pair(g_pos, g_neg, self.goodness_cfg)
        loss = ff_local_loss(g_pos, g_neg, threshold=cfg.threshold)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        return loss.item(), g_pos.mean().item(), g_neg.mean().item()


class FFNetwork(nn.Module):
    def __init__(
        self,
        dims: list[int],
        goodness_cfg: GoodnessConfig,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [FFHiddenLayer(dims[i], dims[i + 1], goodness_cfg) for i in range(len(dims) - 1)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def forward_activations(self, x: torch.Tensor) -> list[torch.Tensor]:
        activations = []
        h = x
        for layer in self.layers:
            h = layer(h)
            activations.append(h)
        return activations
