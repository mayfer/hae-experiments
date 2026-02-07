import torch

from ff_harmonic.goodness import GoodnessConfig, compute_goodness


def test_goodness_shapes_match_batch() -> None:
    x = torch.rand(16, 128)
    for name in ["energy", "ratio_harmony", "plomp_levelt", "spectral", "hybrid"]:
        g = compute_goodness(x, GoodnessConfig(name=name))
        assert g.shape == (16,)
        assert torch.isfinite(g).all()


def test_goodness_with_learned_freqs() -> None:
    """Learned-frequency path should produce finite goodness with correct shape."""
    x = torch.rand(16, 128)  # simulates post-ReLU activations (non-negative)
    freqs = torch.exp(torch.linspace(3.0, 9.0, 128))  # ~20 Hz to ~8100 Hz
    cfg = GoodnessConfig(learnable_frequencies=True)
    for name in ["energy", "ratio_harmony", "plomp_levelt", "spectral", "hybrid"]:
        cfg_named = GoodnessConfig(name=name, learnable_frequencies=True)
        g = compute_goodness(x, cfg_named, learned_freqs=freqs)
        assert g.shape == (16,), f"{name}: expected (16,), got {g.shape}"
        assert torch.isfinite(g).all(), f"{name}: non-finite values"


def test_learned_freqs_are_differentiable() -> None:
    """Gradients should flow back to learned frequency parameters."""
    x = torch.rand(8, 64)
    log_freqs = torch.linspace(3.0, 9.0, 64, requires_grad=True)
    freqs = log_freqs.exp()
    cfg = GoodnessConfig(name="hybrid", learnable_frequencies=True)
    g = compute_goodness(x, cfg, learned_freqs=freqs)
    g.sum().backward()
    assert log_freqs.grad is not None
    assert torch.isfinite(log_freqs.grad).all()


def test_energy_cap() -> None:
    """Energy cap should scale down loud activations but leave quiet ones alone."""
    from ff_harmonic.model import FFHiddenLayer
    cfg = GoodnessConfig(max_energy=10.0)
    layer = FFHiddenLayer(32, 64, cfg)
    x = torch.randn(4, 32) * 10  # large inputs to trigger cap
    h = layer(x)
    energy = h.pow(2).sum(dim=-1)
    assert (energy <= 10.0 + 1e-4).all(), f"energy exceeded cap: {energy}"
