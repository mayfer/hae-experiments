from __future__ import annotations

import argparse
import json
import random
import re
import wave
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import datasets, transforms

from ff_harmonic.goodness import (
    GoodnessConfig,
    bin_indices_to_frequencies,
    compute_goodness,
    wrap_frequencies_to_audible,
)
from ff_harmonic.invalid_digits import InvalidDigitGenerator
from ff_harmonic.model import FFNetwork


def flatten_tensor(t: torch.Tensor) -> torch.Tensor:
    return t.view(-1)


def overlay_label(x: torch.Tensor, y: torch.Tensor, n_classes: int = 10) -> torch.Tensor:
    x = x.clone()
    x[:, :n_classes] = 0.0
    x[torch.arange(x.size(0), device=x.device), y] = x.max(dim=1).values
    return x


def resolve_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def find_latest_checkpoint(checkpoints_dir: Path) -> Path:
    best = None
    best_epoch = -1
    for p in checkpoints_dir.glob("model_epoch_*.pt"):
        m = re.match(r"model_epoch_(\d+)\.pt$", p.name)
        if not m:
            continue
        e = int(m.group(1))
        if e > best_epoch:
            best_epoch = e
            best = p
    if best is not None:
        return best
    final_path = checkpoints_dir / "model_final.pt"
    if final_path.exists():
        return final_path
    raise FileNotFoundError(f"No checkpoint found in {checkpoints_dir}")


def all_layer_activations(net: FFNetwork, x: torch.Tensor) -> list[torch.Tensor]:
    return net.forward_activations(x)


def extract_frequency_components(
    activation: torch.Tensor, top_k: int
) -> tuple[np.ndarray, np.ndarray, int]:
    spec = torch.fft.rfft(activation.detach().cpu(), dim=-1).abs()
    amps, idx = torch.topk(spec, k=min(top_k, spec.numel()), dim=-1)
    bins = idx.float() + 1.0
    return bins.numpy(), amps.numpy(), int(activation.numel())


def synthesize_audio_from_components(
    components: list[tuple[np.ndarray, np.ndarray, int]],
    goodness_cfg: GoodnessConfig,
    duration_sec: float,
    sample_rate: int,
) -> tuple[np.ndarray, list[float]]:
    t = np.linspace(0.0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    sig = np.zeros_like(t, dtype=np.float64)
    all_freqs = []
    comp_scale = 1.0 / max(1, len(components))
    idx_offset = 0
    for bins, amps, act_len in components:
        if goodness_cfg.frequency_mapping == "linear_bin":
            latent_sample_rate = 8000.0
            freqs = torch.tensor(
                bins * latent_sample_rate / max(1, act_len), dtype=torch.float32
            )
        else:
            bin_tensor = torch.tensor(bins, dtype=torch.float32)
            freqs = bin_indices_to_frequencies(bin_tensor, goodness_cfg)
        freqs = wrap_frequencies_to_audible(
            freqs,
            min_hz=goodness_cfg.min_frequency_hz,
            max_hz=goodness_cfg.max_frequency_hz,
        )
        freqs_hz = freqs.detach().cpu().numpy().astype(np.float64)
        all_freqs.extend(freqs_hz.tolist())
        amps = amps.astype(np.float64)
        amps = amps / max(1e-8, np.max(amps))
        for i, (f, a) in enumerate(zip(freqs_hz, amps)):
            phase = ((i + idx_offset) * np.pi / 7.0) % (2 * np.pi)
            sig += comp_scale * a * np.sin(2 * np.pi * f * t + phase)
        idx_offset += len(freqs_hz)
    peak = np.max(np.abs(sig))
    if peak > 0:
        sig = sig / peak * 0.95
    return sig.astype(np.float32), all_freqs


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


def infer_dims_from_state(state_dict: dict[str, torch.Tensor]) -> list[int]:
    dims = [28 * 28]
    i = 0
    while f"layers.{i}.linear.weight" in state_dict:
        w = state_dict[f"layers.{i}.linear.weight"]
        dims.append(int(w.shape[0]))
        i += 1
    if len(dims) == 1:
        raise ValueError("Could not infer layer dims from checkpoint")
    return dims


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=str, default="final_output/overnight_run_01")
    p.add_argument("--checkpoint", type=str, default="latest")
    p.add_argument("--output-dir", type=str, default="")
    p.add_argument("--n-examples", type=int, default=10)
    p.add_argument("--top-k", type=int, default=24)
    p.add_argument("--duration-sec", type=float, default=3.0)
    p.add_argument("--sample-rate", type=int, default=44100)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--invalid-digits", action="store_true",
                   help="Also render audio for invalid (corrupted) digit inputs")
    p.add_argument("--noise", action="store_true",
                   help="Also render audio for pure random noise inputs")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)

    run_dir = Path(args.run_dir)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_path = Path(args.checkpoint)
    if args.checkpoint == "latest":
        ckpt_path = find_latest_checkpoint(ckpt_dir)

    state = torch.load(ckpt_path, map_location=device)
    state_dict = state["model_state_dict"]
    dims = infer_dims_from_state(state_dict)
    cfg = state.get("config", {})
    goodness_cfg = GoodnessConfig(
        name=str(cfg.get("goodness", "hybrid")),
        top_k=int(cfg.get("top_k", args.top_k)),
        normalize=bool(cfg.get("normalize_goodness", True)),
        target_mean=float(cfg.get("target_mean", 2.0)),
        target_std=float(cfg.get("target_std", 1.0)),
        learnable_frequencies=bool(cfg.get("learnable_frequencies", False)),
        max_energy=float(cfg.get("max_energy", float("inf"))),
    )
    net = FFNetwork(dims=dims, goodness_cfg=goodness_cfg).to(device)
    net.load_state_dict(state_dict)
    net.eval()

    out_dir = Path(args.output_dir) if args.output_dir else run_dir / "audio_from_checkpoint"
    out_dir.mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose([transforms.ToTensor(), transforms.Lambda(flatten_tensor)])
    test_ds = datasets.MNIST(root="./data", train=False, transform=transform, download=True)
    train_ds = datasets.MNIST(root="./data", train=True, transform=transform, download=True)
    rng = random.Random(123)
    selected = list(range(args.n_examples))
    records = []

    def _render_example(x_in: torch.Tensor, stem: str, kind: str,
                        meta: dict) -> dict:
        """Render audio + image + json for a single input tensor."""
        acts = [a.squeeze(0) for a in all_layer_activations(net, x_in)]
        layer_goodness = [
            float(compute_goodness(a.unsqueeze(0), layer.goodness_cfg).item())
            for a, layer in zip(acts, net.layers)
        ]
        goodness = float(sum(layer_goodness))
        components = [extract_frequency_components(a, top_k=args.top_k) for a in acts]
        audio, freqs_hz = synthesize_audio_from_components(
            components=components,
            goodness_cfg=net.layers[-1].goodness_cfg,
            duration_sec=args.duration_sec,
            sample_rate=args.sample_rate,
        )
        img = out_dir / f"{stem}.png"
        wav = out_dir / f"{stem}.wav"
        js = out_dir / f"{stem}.json"
        save_image(img, x_in.squeeze(0))
        save_wav(wav, audio, args.sample_rate)
        payload = {
            **meta,
            "kind": kind,
            "checkpoint": str(ckpt_path),
            "goodness_global": goodness,
            "goodness_by_layer": layer_goodness,
            "audio_seconds": float(args.duration_sec),
            "audio_sample_rate_hz": int(args.sample_rate),
            "per_layer_top_k_bins": [[float(v) for v in bins.tolist()] for bins, _, _ in components],
            "per_layer_top_k_amplitudes": [[float(v) for v in amps.tolist()] for _, amps, _ in components],
            "audio_frequencies_hz": [float(v) for v in freqs_hz],
            "raw_activations_by_layer": [
                [float(v) for v in a.detach().cpu().tolist()] for a in acts
            ],
            "image_file": img.name,
            "audio_file": wav.name,
        }
        js.write_text(json.dumps(payload, indent=2))
        return payload

    for i, idx in enumerate(selected):
        x, y = test_ds[idx]
        x = x.to(device)
        y_true = torch.tensor([y], dtype=torch.long, device=device)
        y_wrong = torch.tensor([rng.choice([c for c in range(10) if c != y])], dtype=torch.long, device=device)
        for kind, lbl in [("good", y_true), ("bad", y_wrong)]:
            x_in = overlay_label(x.unsqueeze(0), lbl)
            meta = {"index": idx, "true_label": int(y), "input_label": int(lbl.item())}
            payload = _render_example(x_in, f"example_{i:02d}_{kind}", kind, meta)
            records.append(payload)

    if args.invalid_digits:
        invalid_gen = InvalidDigitGenerator(train_ds)
        for strategy in ["overlap", "flip", "crop_shift", "noise_patch"]:
            batch = getattr(invalid_gen, f"_{strategy}")(args.n_examples, device)
            for i in range(args.n_examples):
                x_inv = batch[i].unsqueeze(0)
                kind = f"invalid_{strategy}"
                meta = {"index": i, "corruption": strategy}
                stem = f"invalid_{strategy}_{i:02d}"
                payload = _render_example(x_inv, stem, kind, meta)
                records.append(payload)

    if args.noise:
        for i in range(args.n_examples):
            x_noise = torch.rand(1, 784, device=device)
            meta = {"index": i, "corruption": "pure_noise"}
            payload = _render_example(x_noise, f"noise_{i:02d}", "noise", meta)
            records.append(payload)

    manifest = {
        "run_dir": str(run_dir),
        "checkpoint": str(ckpt_path),
        "output_dir": str(out_dir),
        "count": len(records),
        "records": [{"image_file": r["image_file"], "audio_file": r["audio_file"], "kind": r["kind"]} for r in records],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[done] checkpoint={ckpt_path}")
    print(f"[done] wrote {len(records)} artifacts to {out_dir}")


if __name__ == "__main__":
    main()
