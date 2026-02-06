import torch

from ff_harmonic.goodness import GoodnessConfig, compute_goodness


def test_goodness_shapes_match_batch() -> None:
    x = torch.rand(16, 128)
    for name in ["energy", "ratio_harmony", "plomp_levelt", "spectral", "hybrid"]:
        g = compute_goodness(x, GoodnessConfig(name=name))
        assert g.shape == (16,)
        assert torch.isfinite(g).all()
