from __future__ import annotations

import torch
from torch.utils.data import Dataset


class InvalidDigitGenerator:
    """Generates corrupted MNIST-like images for invalid-digit training.

    Corruption strategies (weights sum to 1.0):
        overlap (40%):     Sum two random MNIST images, clamp to [0,1]
        flip (20%):        Vertically flip a random MNIST image
        crop_shift (20%):  Shift image by 5-15px in random direction, zero-fill
        noise_patch (20%): Replace random 8x8-16x16 patch with uniform noise
    """

    STRATEGIES = {
        "overlap": 0.4,
        "flip": 0.2,
        "crop_shift": 0.2,
        "noise_patch": 0.2,
    }

    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset
        self._len = len(dataset)  # type: ignore[arg-type]

    def _random_image(self, device: torch.device) -> torch.Tensor:
        idx = torch.randint(0, self._len, (1,)).item()
        x, _ = self.dataset[idx]
        return x.to(device)

    def _overlap(self, batch_size: int, device: torch.device) -> torch.Tensor:
        out = []
        for _ in range(batch_size):
            a = self._random_image(device)
            b = self._random_image(device)
            out.append((a + b).clamp(0.0, 1.0))
        return torch.stack(out)

    def _flip(self, batch_size: int, device: torch.device) -> torch.Tensor:
        out = []
        for _ in range(batch_size):
            img = self._random_image(device).view(28, 28)
            img = img.flip(0)  # vertical flip
            out.append(img.view(784))
        return torch.stack(out)

    def _crop_shift(self, batch_size: int, device: torch.device) -> torch.Tensor:
        out = []
        for _ in range(batch_size):
            img = self._random_image(device).view(28, 28)
            shift = torch.randint(5, 16, (1,)).item()
            direction = torch.randint(0, 4, (1,)).item()
            result = torch.zeros_like(img)
            if direction == 0:  # up
                result[:28 - shift, :] = img[shift:, :]
            elif direction == 1:  # down
                result[shift:, :] = img[:28 - shift, :]
            elif direction == 2:  # left
                result[:, :28 - shift] = img[:, shift:]
            else:  # right
                result[:, shift:] = img[:, :28 - shift]
            out.append(result.view(784))
        return torch.stack(out)

    def _noise_patch(self, batch_size: int, device: torch.device) -> torch.Tensor:
        out = []
        for _ in range(batch_size):
            img = self._random_image(device).view(28, 28)
            patch_h = torch.randint(8, 17, (1,)).item()
            patch_w = torch.randint(8, 17, (1,)).item()
            top = torch.randint(0, 28 - patch_h + 1, (1,)).item()
            left = torch.randint(0, 28 - patch_w + 1, (1,)).item()
            img[top:top + patch_h, left:left + patch_w] = torch.rand(
                patch_h, patch_w, device=device
            )
            out.append(img.view(784))
        return torch.stack(out)

    def generate_batch(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Generate a batch of invalid digit images.

        Returns: Tensor of shape (batch_size, 784) with values in [0, 1].
        """
        strategies = list(self.STRATEGIES.keys())
        weights = list(self.STRATEGIES.values())

        # Determine how many samples per strategy
        counts = [0] * len(strategies)
        indices = torch.multinomial(
            torch.tensor(weights), batch_size, replacement=True
        )
        for i in indices.tolist():
            counts[i] += 1

        generators = {
            "overlap": self._overlap,
            "flip": self._flip,
            "crop_shift": self._crop_shift,
            "noise_patch": self._noise_patch,
        }

        parts = []
        for strategy, count in zip(strategies, counts):
            if count > 0:
                parts.append(generators[strategy](count, device))

        batch = torch.cat(parts, dim=0)
        # Shuffle so strategies are mixed
        perm = torch.randperm(batch.size(0), device=device)
        return batch[perm]

    def generate_batch_by_type(
        self, batch_size: int, device: torch.device
    ) -> dict[str, torch.Tensor]:
        """Generate equal-sized batches per corruption type (for visualization)."""
        generators = {
            "overlap": self._overlap,
            "flip": self._flip,
            "crop_shift": self._crop_shift,
            "noise_patch": self._noise_patch,
        }
        return {name: gen(batch_size, device) for name, gen in generators.items()}
