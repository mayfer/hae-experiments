from __future__ import annotations

from dataclasses import dataclass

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x / (x.norm(dim=1, keepdim=True).clamp_min(1e-6))
        return F.relu(self.linear(x))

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
        g_pos = compute_goodness(h_pos, self.goodness_cfg)
        g_neg = compute_goodness(h_neg, self.goodness_cfg)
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
