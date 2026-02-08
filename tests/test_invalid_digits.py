import torch
from torch.utils.data import TensorDataset

from ff_harmonic.invalid_digits import InvalidDigitGenerator


def _make_fake_dataset(n: int = 100) -> TensorDataset:
    """Create a minimal fake MNIST-like dataset for testing."""
    images = torch.rand(n, 784)
    labels = torch.randint(0, 10, (n,))
    return TensorDataset(images, labels)


def test_generate_batch_shape() -> None:
    ds = _make_fake_dataset()
    gen = InvalidDigitGenerator(ds)
    batch = gen.generate_batch(32, torch.device("cpu"))
    assert batch.shape == (32, 784)


def test_generate_batch_range() -> None:
    ds = _make_fake_dataset()
    gen = InvalidDigitGenerator(ds)
    batch = gen.generate_batch(64, torch.device("cpu"))
    assert batch.min() >= 0.0
    assert batch.max() <= 1.0


def test_generate_batch_by_type_keys() -> None:
    ds = _make_fake_dataset()
    gen = InvalidDigitGenerator(ds)
    by_type = gen.generate_batch_by_type(8, torch.device("cpu"))
    assert set(by_type.keys()) == {"overlap", "flip", "crop_shift", "noise_patch"}
    for name, batch in by_type.items():
        assert batch.shape == (8, 784), f"{name}: expected (8, 784), got {batch.shape}"


def test_overlap_clamps() -> None:
    ds = _make_fake_dataset()
    gen = InvalidDigitGenerator(ds)
    batch = gen._overlap(16, torch.device("cpu"))
    assert batch.min() >= 0.0
    assert batch.max() <= 1.0


def test_flip_shape() -> None:
    ds = _make_fake_dataset()
    gen = InvalidDigitGenerator(ds)
    batch = gen._flip(16, torch.device("cpu"))
    assert batch.shape == (16, 784)


def test_crop_shift_shape_and_range() -> None:
    ds = _make_fake_dataset()
    gen = InvalidDigitGenerator(ds)
    batch = gen._crop_shift(16, torch.device("cpu"))
    assert batch.shape == (16, 784)
    assert batch.min() >= 0.0
    assert batch.max() <= 1.0


def test_noise_patch_shape() -> None:
    ds = _make_fake_dataset()
    gen = InvalidDigitGenerator(ds)
    batch = gen._noise_patch(16, torch.device("cpu"))
    assert batch.shape == (16, 784)


def test_strategy_weights_sum_to_one() -> None:
    assert abs(sum(InvalidDigitGenerator.STRATEGIES.values()) - 1.0) < 1e-6


def test_single_sample_batch() -> None:
    ds = _make_fake_dataset()
    gen = InvalidDigitGenerator(ds)
    batch = gen.generate_batch(1, torch.device("cpu"))
    assert batch.shape == (1, 784)
