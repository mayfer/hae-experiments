from __future__ import annotations

import argparse
import json
import random
import wave
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from ff_harmonic.goodness import (
    GoodnessConfig,
    bin_indices_to_frequencies,
    compute_goodness,
    wrap_frequencies_to_audible,
)
from ff_harmonic.model import FFNetwork, FFTrainConfig


def flatten_tensor(t: torch.Tensor) -> torch.Tensor:
    return t.view(-1)


def overlay_label(x: torch.Tensor, y: torch.Tensor, n_classes: int = 10) -> torch.Tensor:
    x = x.clone()
    x[:, :n_classes] = 0.0
    x[torch.arange(x.size(0), device=x.device), y] = x.max(dim=1).values
    return x


def make_negative_labels(y: torch.Tensor, n_classes: int = 10) -> torch.Tensor:
    y_neg = y.clone()
    for i in range(y.size(0)):
        choices = [c for c in range(n_classes) if c != y[i].item()]
        y_neg[i] = random.choice(choices)
    return y_neg


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=str, default="final_output/harmonic_audio")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--hidden-dims", type=int, nargs="+", default=[1000, 1000, 1000])
    p.add_argument("--threshold", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--top-k", type=int, default=24)
    p.add_argument("--n-examples", type=int, default=10)
    p.add_argument("--duration-sec", type=float, default=3.0)
    p.add_argument("--sample-rate", type=int, default=44100)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def train_harmonic_ff(
    net: FFNetwork,
    train_loader: DataLoader,
    cfg: FFTrainConfig,
    epochs: int,
    device: torch.device,
) -> None:
    opts = [torch.optim.Adam(layer.parameters(), lr=cfg.lr) for layer in net.layers]
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        count = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            y_neg = make_negative_labels(y)
            x_pos = overlay_label(x, y)
            x_neg = overlay_label(x, y_neg)

            h_pos = x_pos
            h_neg = x_neg
            batch_loss = 0.0
            for layer, opt in zip(net.layers, opts):
                loss, _, _ = layer.train_step(h_pos, h_neg, opt, cfg)
                batch_loss += loss
                with torch.no_grad():
                    h_pos = layer(h_pos).detach()
                    h_neg = layer(h_neg).detach()

            running_loss += batch_loss / len(net.layers)
            count += 1
        print(f"[train epoch={epoch}] loss={running_loss / max(1, count):.4f}")


def final_layer_activation(net: FFNetwork, x: torch.Tensor) -> torch.Tensor:
    h = x
    for layer in net.layers:
        h = layer(h)
    return h


def extract_frequency_components(
    activation: torch.Tensor, top_k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    act = activation.detach().cpu()
    spec = torch.fft.rfft(act, dim=-1).abs()
    amps, idx = torch.topk(spec, k=min(top_k, spec.numel()), dim=-1)
    bins = idx.float() + 1.0
    return bins.numpy(), amps.numpy(), spec.numpy()


def synthesize_audio_from_bins(
    bins: np.ndarray,
    amps: np.ndarray,
    goodness_cfg: GoodnessConfig,
    duration_sec: float,
    sample_rate: int,
) -> tuple[np.ndarray, list[float]]:
    bin_tensor = torch.tensor(bins, dtype=torch.float32)
    freqs = bin_indices_to_frequencies(bin_tensor, goodness_cfg)
    freqs = wrap_frequencies_to_audible(freqs, min_hz=80.0, max_hz=1600.0)
    freqs_hz = freqs.detach().cpu().numpy().astype(np.float64)

    t = np.linspace(0.0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    signal = np.zeros_like(t, dtype=np.float64)

    amps = amps.astype(np.float64)
    amps = amps / max(1e-8, np.max(amps))
    for i, (f, a) in enumerate(zip(freqs_hz, amps)):
        phase = (i * np.pi / 7.0) % (2 * np.pi)
        signal += a * np.sin(2 * np.pi * f * t + phase)

    fade_len = int(0.03 * sample_rate)
    if fade_len > 0 and fade_len * 2 < signal.size:
        ramp = np.linspace(0.0, 1.0, fade_len)
        signal[:fade_len] *= ramp
        signal[-fade_len:] *= ramp[::-1]

    peak = np.max(np.abs(signal))
    if peak > 0:
        signal = signal / peak * 0.95
    return signal.astype(np.float32), freqs_hz.tolist()


def save_wav(path: Path, signal: np.ndarray, sample_rate: int) -> None:
    pcm = np.int16(np.clip(signal, -1.0, 1.0) * 32767)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def save_image(path: Path, flat_tensor: torch.Tensor) -> None:
    img = (flat_tensor.detach().cpu().view(28, 28).numpy() * 255.0).clip(0, 255).astype(np.uint8)
    Image.fromarray(img, mode="L").save(path)


def export_examples(
    net: FFNetwork,
    test_ds: datasets.MNIST,
    out_dir: Path,
    n_examples: int,
    duration_sec: float,
    sample_rate: int,
    top_k: int,
    device: torch.device,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    random_gen = random.Random(123)
    selected = list(range(n_examples))

    for i, idx in enumerate(selected):
        x, y = test_ds[idx]
        x = x.to(device)
        y_t = torch.tensor([y], dtype=torch.long, device=device)
        y_wrong = torch.tensor([random_gen.choice([c for c in range(10) if c != y])], dtype=torch.long, device=device)

        sample_specs = [
            ("good", y_t),
            ("bad", y_wrong),
        ]

        for kind, label in sample_specs:
            x_in = overlay_label(x.unsqueeze(0), label)
            act = final_layer_activation(net, x_in).squeeze(0)
            goodness = compute_goodness(act.unsqueeze(0), net.layers[-1].goodness_cfg).item()
            bins, amps, _ = extract_frequency_components(act, top_k=top_k)
            audio, freqs_hz = synthesize_audio_from_bins(
                bins=bins,
                amps=amps,
                goodness_cfg=net.layers[-1].goodness_cfg,
                duration_sec=duration_sec,
                sample_rate=sample_rate,
            )

            stem = f"example_{i:02d}_{kind}"
            img_path = out_dir / f"{stem}.png"
            wav_path = out_dir / f"{stem}.wav"
            json_path = out_dir / f"{stem}.json"

            save_image(img_path, x_in.squeeze(0))
            save_wav(wav_path, audio, sample_rate)

            payload = {
                "index": idx,
                "kind": kind,
                "true_label": int(y),
                "input_label": int(label.item()),
                "goodness_final_layer": float(goodness),
                "audio_seconds": float(duration_sec),
                "audio_sample_rate_hz": int(sample_rate),
                "top_k_bins": [float(v) for v in bins.tolist()],
                "top_k_amplitudes": [float(v) for v in amps.tolist()],
                "audio_frequencies_hz": [float(v) for v in freqs_hz],
                "raw_activation_final_layer": [float(v) for v in act.detach().cpu().tolist()],
                "image_file": img_path.name,
                "audio_file": wav_path.name,
            }
            json_path.write_text(json.dumps(payload, indent=2))


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    transform = transforms.Compose([transforms.ToTensor(), transforms.Lambda(flatten_tensor)])
    train_ds = datasets.MNIST(root="./data", train=True, transform=transform, download=True)
    test_ds = datasets.MNIST(root="./data", train=False, transform=transform, download=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)

    goodness_cfg = GoodnessConfig(
        name="hybrid",
        top_k=args.top_k,
        normalize=True,
        target_mean=2.0,
        target_std=1.0,
    )
    ff_cfg = FFTrainConfig(threshold=args.threshold, lr=args.lr)
    dims = [28 * 28] + args.hidden_dims
    net = FFNetwork(dims=dims, goodness_cfg=goodness_cfg).to(device)

    train_harmonic_ff(net, train_loader, ff_cfg, epochs=args.epochs, device=device)
    export_examples(
        net=net,
        test_ds=test_ds,
        out_dir=Path(args.output_dir),
        n_examples=args.n_examples,
        duration_sec=args.duration_sec,
        sample_rate=args.sample_rate,
        top_k=args.top_k,
        device=device,
    )
    print(f"[done] wrote artifacts to: {args.output_dir}")


if __name__ == "__main__":
    main()
