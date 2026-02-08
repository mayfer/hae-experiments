"""Export sample valid + invalid digit images as PNGs for visual inspection.

Usage:
    uv run python export_invalid_samples.py --output-dir invalid_samples
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torchvision import datasets, transforms
from torchvision.utils import save_image

from ff_harmonic.invalid_digits import InvalidDigitGenerator


def flatten_tensor(t: torch.Tensor) -> torch.Tensor:
    return t.view(-1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export invalid digit sample images")
    p.add_argument("--output-dir", type=str, default="invalid_samples")
    p.add_argument("--samples-per-type", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose([transforms.ToTensor(), transforms.Lambda(flatten_tensor)])
    train_ds = datasets.MNIST(root="./data", train=True, transform=transform, download=True)

    gen = InvalidDigitGenerator(train_ds)
    device = torch.device("cpu")
    n = args.samples_per_type

    # Export real digits
    real_images = []
    for i in range(n):
        x, _ = train_ds[i]
        real_images.append(x.view(1, 1, 28, 28))
    real_grid = torch.cat(real_images, dim=0)
    save_image(real_grid, out / "real_digits.png", nrow=n, padding=2)

    # Export each corruption type
    by_type = gen.generate_batch_by_type(n, device)
    rows = [real_grid]
    for name, batch in by_type.items():
        imgs = batch.view(-1, 1, 28, 28)
        save_image(imgs, out / f"invalid_{name}.png", nrow=n, padding=2)
        rows.append(imgs)

    # Combined grid: one row per type (real, overlap, flip, crop_shift, noise_patch)
    combined = torch.cat(rows, dim=0)
    save_image(combined, out / "combined_grid.png", nrow=n, padding=2)

    print(f"Saved {len(by_type) + 1} rows x {n} samples to {out}/")
    print(f"  real_digits.png")
    for name in by_type:
        print(f"  invalid_{name}.png")
    print(f"  combined_grid.png")


if __name__ == "__main__":
    main()
