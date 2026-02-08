from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F

GoodnessName = Literal["energy", "ratio_harmony", "plomp_levelt", "spectral", "hybrid"]


@dataclass
class GoodnessConfig:
    name: GoodnessName = "energy"
    ratio_weight: float = 0.3
    plomp_weight: float = 0.3
    spectral_weight: float = 0.4
    top_k: int = 24
    ratio_targets: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5, 3.0)
    normalize: bool = False
    target_mean: float = 2.0
    target_std: float = 1.0
    frequency_mapping: Literal["linear_bin", "log_octave_just"] = "linear_bin"
    base_frequency_hz: float = 55.0
    just_ratios: tuple[float, ...] = (
        1.0,
        16 / 15,
        9 / 8,
        6 / 5,
        5 / 4,
        4 / 3,
        45 / 32,
        3 / 2,
        8 / 5,
        5 / 3,
        9 / 5,
        15 / 8,
    )
    wrap_frequencies: bool = True
    min_frequency_hz: float = 55.0
    max_frequency_hz: float = 20000.0
    learnable_frequencies: bool = False
    max_energy: float = float("inf")
    low_freq_weight: float = 0.0  # weight for low-frequency bias bonus


def energy_goodness(h: torch.Tensor) -> torch.Tensor:
    return h.pow(2).mean(dim=-1)


def _spectrum(h: torch.Tensor) -> torch.Tensor:
    # Treat hidden activations as a 1D signal and map to non-negative amplitudes.
    spec = torch.fft.rfft(h, dim=-1).abs()
    return spec + 1e-8


def _topk_bins(spec: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    k = max(2, min(k, spec.size(-1)))
    amps, idx = torch.topk(spec, k=k, dim=-1)
    return idx.float() + 1.0, amps


def _topk_learned(h: torch.Tensor, freqs: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Select top-k neurons by activation amplitude, return their (learned freqs, amps)."""
    k = max(2, min(k, h.size(-1)))
    amps, idx = torch.topk(h, k=k, dim=-1)  # h is post-ReLU, non-negative
    topk_freqs = freqs[idx]  # (batch, k)
    return topk_freqs, amps


def _bin_indices_to_frequencies(bin_idx: torch.Tensor, cfg: GoodnessConfig) -> torch.Tensor:
    if cfg.frequency_mapping == "linear_bin":
        return bin_idx

    # Log-octave mapping with exact octave doubling and just-ratio anchors in each octave.
    ratios = torch.tensor(cfg.just_ratios, device=bin_idx.device, dtype=bin_idx.dtype)
    steps_per_octave = ratios.numel()
    step = (bin_idx - 1.0).round().clamp_min(0)
    step_i = step.to(torch.long)
    octave = torch.div(step_i, steps_per_octave, rounding_mode="floor")
    degree = torch.remainder(step_i, steps_per_octave)
    return cfg.base_frequency_hz * ratios[degree] * torch.pow(
        torch.tensor(2.0, device=bin_idx.device, dtype=bin_idx.dtype),
        octave.to(bin_idx.dtype),
    )


def bin_indices_to_frequencies(bin_idx: torch.Tensor, cfg: GoodnessConfig) -> torch.Tensor:
    return _bin_indices_to_frequencies(bin_idx, cfg)


def wrap_frequencies_to_audible(
    freqs_hz: torch.Tensor,
    min_hz: float = 55.0,
    max_hz: float = 20000.0,
) -> torch.Tensor:
    wrapped = freqs_hz.clone()
    valid = wrapped > 0
    low = valid & (wrapped < min_hz)
    high = valid & (wrapped > max_hz)
    if low.any():
        k_low = torch.ceil(torch.log2(min_hz / wrapped[low]))
        wrapped[low] = wrapped[low] * torch.pow(
            torch.tensor(2.0, device=wrapped.device, dtype=wrapped.dtype), k_low
        )
    if high.any():
        k_high = torch.ceil(torch.log2(wrapped[high] / max_hz))
        wrapped[high] = wrapped[high] / torch.pow(
            torch.tensor(2.0, device=wrapped.device, dtype=wrapped.dtype), k_high
        )
    wrapped = torch.clamp(wrapped, min=min_hz, max=max_hz)
    return wrapped


def ratio_harmony_goodness(h: torch.Tensor, cfg: GoodnessConfig, learned_freqs: torch.Tensor | None = None) -> torch.Tensor:
    if learned_freqs is not None:
        freqs, amps = _topk_learned(h, learned_freqs, cfg.top_k)
    else:
        spec = _spectrum(h)
        bins, amps = _topk_bins(spec, cfg.top_k)
        freqs = _bin_indices_to_frequencies(bins, cfg)
    targets = torch.tensor(cfg.ratio_targets, device=h.device, dtype=h.dtype)

    f1 = freqs.unsqueeze(2)
    f2 = freqs.unsqueeze(1)
    ratio = torch.maximum(f1, f2) / torch.minimum(f1, f2).clamp_min(1e-6)
    ratio_dist = (ratio.unsqueeze(-1) - targets.view(1, 1, 1, -1)).abs()
    nearest = ratio_dist.min(dim=-1).values

    weights = amps.unsqueeze(2) * amps.unsqueeze(1)
    weighted_dist = (nearest * weights).sum(dim=(1, 2)) / weights.sum(dim=(1, 2)).clamp_min(1e-6)
    return -weighted_dist


def plomp_levelt_goodness(h: torch.Tensor, cfg: GoodnessConfig, learned_freqs: torch.Tensor | None = None) -> torch.Tensor:
    if learned_freqs is not None:
        freqs, amps = _topk_learned(h, learned_freqs, cfg.top_k)
    else:
        spec = _spectrum(h)
        bins, amps = _topk_bins(spec, cfg.top_k)
        freqs = _bin_indices_to_frequencies(bins, cfg)

    f1 = freqs.unsqueeze(2)
    f2 = freqs.unsqueeze(1)
    a1 = amps.unsqueeze(2)
    a2 = amps.unsqueeze(1)

    cb = 1.72 * ((f1 + f2) * 0.5) * 1e-3
    s = (f2 - f1).abs() / cb.clamp_min(1e-6)
    d = torch.exp(-3.5 * s) - torch.exp(-5.75 * s)
    dissonance = d * a1 * a2
    # FF "goodness" should be higher for positive samples.
    return -dissonance.mean(dim=(1, 2))


def spectral_harmony_goodness(h: torch.Tensor, cfg: GoodnessConfig, learned_freqs: torch.Tensor | None = None) -> torch.Tensor:
    if learned_freqs is not None:
        # With learned freqs: find fundamental as freq of strongest neuron,
        # then measure how well other freqs fit integer multiples of it.
        freqs, amps = _topk_learned(h, learned_freqs, cfg.top_k)
        # Fundamental = freq of the loudest component
        max_idx = amps.argmax(dim=-1, keepdim=True)  # (batch, 1)
        f0 = freqs.gather(-1, max_idx).clamp_min(1.0)  # (batch, 1)
        # Harmonic number for each component: round(f / f0), clamp to >= 1
        harmonic_n = (freqs / f0).round().clamp_min(1.0)
        # Template: amplitude falls as 1/n
        template = 1.0 / harmonic_n
        template = template / template.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        amps_norm = amps / amps.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return (amps_norm * template).sum(dim=-1)
    else:
        spec = _spectrum(h)
        bins = torch.arange(spec.size(-1), device=h.device, dtype=h.dtype)
        fundamental = torch.argmax(spec, dim=-1, keepdim=True).float().clamp_min(1.0)
        harmonic_numbers = (bins.view(1, -1) / fundamental).round().clamp_min(1.0)
        harmonic_template = 1.0 / harmonic_numbers
        harmonic_template = harmonic_template / harmonic_template.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        spec_norm = spec / spec.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return (spec_norm * harmonic_template).sum(dim=-1)


def harmonic_hybrid_goodness(h: torch.Tensor, cfg: GoodnessConfig, learned_freqs: torch.Tensor | None = None) -> torch.Tensor:
    ratio = ratio_harmony_goodness(h, cfg, learned_freqs)
    plomp = plomp_levelt_goodness(h, cfg, learned_freqs)
    spectral = spectral_harmony_goodness(h, cfg, learned_freqs)
    return (
        cfg.ratio_weight * ratio
        + cfg.plomp_weight * plomp
        + cfg.spectral_weight * spectral
    )


def normalize_goodness_pair(
    g_pos: torch.Tensor, g_neg: torch.Tensor, cfg: GoodnessConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    all_g = torch.cat([g_pos, g_neg], dim=0)
    mean = all_g.mean()
    std = all_g.std(unbiased=False).clamp_min(1e-6)
    g_pos_n = ((g_pos - mean) / std) * cfg.target_std + cfg.target_mean
    g_neg_n = ((g_neg - mean) / std) * cfg.target_std + cfg.target_mean
    return g_pos_n, g_neg_n


def _low_freq_bonus(
    h: torch.Tensor, cfg: GoodnessConfig, learned_freqs: torch.Tensor | None = None
) -> torch.Tensor:
    """Compute bonus that rewards spectral energy in low FFT bins.

    Works in FFT space: computes |FFT(h)|^2, weights each bin by a
    decay that favors low frequencies (bin 0 = weight 1, last bin = 0),
    and returns the weighted spectral energy. This directly biases the
    network toward producing activations whose dominant frequencies
    are low.
    """
    spec = torch.fft.rfft(h, dim=-1).abs().pow(2)  # (batch, n_bins)
    n_bins = spec.size(-1)
    # Linear decay: w=1.0 at bin 0 (DC/lowest), w=0.0 at last bin
    w = torch.linspace(1.0, 0.0, n_bins, device=h.device, dtype=h.dtype)
    return (w * spec).mean(dim=-1)


def compute_goodness(h: torch.Tensor, cfg: GoodnessConfig, learned_freqs: torch.Tensor | None = None) -> torch.Tensor:
    if cfg.name == "energy":
        g = energy_goodness(h)
    elif cfg.name == "ratio_harmony":
        g = ratio_harmony_goodness(h, cfg, learned_freqs)
    elif cfg.name == "plomp_levelt":
        g = plomp_levelt_goodness(h, cfg, learned_freqs)
    elif cfg.name == "spectral":
        g = spectral_harmony_goodness(h, cfg, learned_freqs)
    elif cfg.name == "hybrid":
        g = harmonic_hybrid_goodness(h, cfg, learned_freqs)
    else:
        raise ValueError(f"Unknown goodness function: {cfg.name}")
    if cfg.low_freq_weight > 0:
        g = g + cfg.low_freq_weight * _low_freq_bonus(h, cfg, learned_freqs)
    return g


def ff_local_loss(
    g_pos: torch.Tensor, g_neg: torch.Tensor, threshold: float
) -> torch.Tensor:
    # Standard FF logistic-style separation objective.
    pos_term = F.softplus(-(g_pos - threshold))
    neg_term = F.softplus(g_neg - threshold)
    return (pos_term + neg_term).mean()
