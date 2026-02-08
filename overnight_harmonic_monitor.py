from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from ff_harmonic.goodness import GoodnessConfig, compute_goodness
from ff_harmonic.invalid_digits import InvalidDigitGenerator
from ff_harmonic.model import FFNetwork, FFTrainConfig
from train_mnist import evaluate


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


def resolve_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def final_layer_activation(net: FFNetwork, x: torch.Tensor) -> torch.Tensor:
    h = x
    for layer in net.layers:
        h = layer(h)
    return h


def harmonic_metrics_from_bins(
    bins: np.ndarray, amps: np.ndarray
) -> dict[str, float]:
    simple_ratios = np.array([1.0, 1.5, 2.0, 2.5, 3.0], dtype=float)
    amps = amps / (np.max(amps) + 1e-12)

    b1 = bins[:, None]
    b2 = bins[None, :]
    ratio = np.maximum(b1, b2) / np.maximum(1e-9, np.minimum(b1, b2))
    dist = np.min(np.abs(ratio[..., None] - simple_ratios[None, None, :]), axis=-1)
    w = amps[:, None] * amps[None, :]
    ratio_dist = float((dist * w).sum() / (w.sum() + 1e-12))

    order = np.argsort(-amps)
    f0 = None
    for i in order:
        if bins[i] > 1:
            f0 = bins[i]
            break
    if f0 is None:
        f0 = max(1.0, float(bins[order[0]]))
    n = np.maximum(1, np.rint(bins / f0)).astype(float)
    template = 1.0 / n
    template_corr = float(np.dot(amps, template) / (np.linalg.norm(amps) * np.linalg.norm(template) + 1e-12))

    return {
        "ratio_dist_bins": ratio_dist,
        "template_corr_bins": template_corr,
    }


@torch.no_grad()
def run_harmonicity_probe(
    net: FFNetwork,
    test_ds: datasets.MNIST,
    probe_indices: list[int],
    top_k: int,
    device: torch.device,
) -> dict:
    rows = []
    rng = random.Random(12345)
    for idx in probe_indices:
        x, y = test_ds[idx]
        x = x.to(device)
        y_t = torch.tensor([y], dtype=torch.long, device=device)
        y_wrong = torch.tensor([rng.choice([c for c in range(10) if c != y])], dtype=torch.long, device=device)
        specs = [("good", y_t), ("bad", y_wrong)]
        for kind, lbl in specs:
            x_in = overlay_label(x.unsqueeze(0), lbl)
            act = final_layer_activation(net, x_in).squeeze(0)
            g = float(compute_goodness(act.unsqueeze(0), net.layers[-1].goodness_cfg, learned_freqs=net.layers[-1].freqs).item())
            spec = torch.fft.rfft(act, dim=-1).abs()
            amps, idxs = torch.topk(spec, k=min(top_k, spec.numel()), dim=-1)
            bins = (idxs.float() + 1.0).detach().cpu().numpy()
            a = amps.detach().cpu().numpy()
            h = harmonic_metrics_from_bins(bins, a)
            rows.append(
                {
                    "idx": int(idx),
                    "kind": kind,
                    "true_label": int(y),
                    "input_label": int(lbl.item()),
                    "goodness": g,
                    "ratio_dist_bins": h["ratio_dist_bins"],
                    "template_corr_bins": h["template_corr_bins"],
                    "top_k_bins": bins.tolist(),
                    "top_k_amplitudes": a.tolist(),
                    "raw_activation_final_layer": [float(v) for v in act.detach().cpu().tolist()],
                }
            )

    def stats(metric: str) -> dict[str, float]:
        good = np.array([r[metric] for r in rows if r["kind"] == "good"], dtype=float)
        bad = np.array([r[metric] for r in rows if r["kind"] == "bad"], dtype=float)
        diff = float(good.mean() - bad.mean())
        pooled = np.sqrt((good.var(ddof=1) + bad.var(ddof=1)) / 2)
        cohen_d = float(diff / (pooled + 1e-12))
        return {
            "good_mean": float(good.mean()),
            "bad_mean": float(bad.mean()),
            "diff_good_minus_bad": diff,
            "cohen_d": cohen_d,
        }

    by_idx = {}
    for r in rows:
        by_idx.setdefault(r["idx"], {})[r["kind"]] = r

    wins = {
        "ratio_dist_bins": int(sum(1 for v in by_idx.values() if v["good"]["ratio_dist_bins"] < v["bad"]["ratio_dist_bins"])),
        "template_corr_bins": int(sum(1 for v in by_idx.values() if v["good"]["template_corr_bins"] > v["bad"]["template_corr_bins"])),
        "goodness": int(sum(1 for v in by_idx.values() if v["good"]["goodness"] > v["bad"]["goodness"])),
    }

    return {
        "probe_size": len(probe_indices),
        "metrics": {
            "ratio_dist_bins": stats("ratio_dist_bins"),
            "template_corr_bins": stats("template_corr_bins"),
            "goodness": stats("goodness"),
        },
        "pairwise_wins": wins,
        "rows": rows,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=str, default="final_output/overnight_run")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--max-minutes", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--hidden-dims", type=int, nargs="+", default=[1000, 1000, 1000])
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--threshold", type=float, default=2.0)
    p.add_argument("--num-workers", type=int, default=0)

    p.add_argument("--goodness", type=str, default="hybrid")
    p.add_argument("--top-k", type=int, default=24)
    p.add_argument("--normalize-goodness", action="store_true", default=True)
    p.add_argument("--no-normalize-goodness", action="store_false", dest="normalize_goodness")
    p.add_argument("--target-mean", type=float, default=2.0)
    p.add_argument("--target-std", type=float, default=1.0)
    p.add_argument("--learnable-frequencies", action="store_true")
    p.add_argument("--max-energy", type=float, default=float("inf"))
    p.add_argument("--low-freq-weight", type=float, default=0.0)

    p.add_argument("--eval-every-epochs", type=int, default=1)
    p.add_argument("--eval-batches", type=int, default=100000)
    p.add_argument("--analysis-every-epochs", type=int, default=5)
    p.add_argument("--analysis-every-minutes", type=float, default=0.0)
    p.add_argument("--probe-size", type=int, default=10)
    p.add_argument("--probe-seed", type=int, default=7)
    p.add_argument("--auto-resume", type=str, choices=["ask", "yes", "no"], default="ask")
    p.add_argument("--invalid-digit-training", action="store_true")
    p.add_argument("--invalid-digit-threshold", type=float, default=None)
    p.add_argument("--noise-training", action="store_true")
    p.add_argument("--noise-threshold", type=float, default=None)
    return p.parse_args()


def find_latest_checkpoint(ckpt_dir: Path) -> tuple[Path | None, int]:
    if not ckpt_dir.exists():
        return None, 0
    best_path = None
    best_epoch = -1
    for p in ckpt_dir.glob("model_epoch_*.pt"):
        m = re.match(r"model_epoch_(\d+)\.pt$", p.name)
        if not m:
            continue
        epoch = int(m.group(1))
        if epoch > best_epoch:
            best_epoch = epoch
            best_path = p
    if best_path is not None:
        return best_path, best_epoch
    final_path = ckpt_dir / "model_final.pt"
    if final_path.exists():
        try:
            data = torch.load(final_path, map_location="cpu")
            return final_path, int(data.get("epoch", 0))
        except Exception:
            return final_path, 0
    return None, 0


def should_resume(auto_resume: str, ckpt_path: Path, ckpt_epoch: int) -> bool:
    if auto_resume == "yes":
        return True
    if auto_resume == "no":
        return False
    prompt = (
        f"Found checkpoint '{ckpt_path}' (epoch {ckpt_epoch}). "
        "Resume from it? [Y/n]: "
    )
    try:
        ans = input(prompt).strip().lower()
    except EOFError:
        return False
    if ans in {"", "y", "yes"}:
        return True
    return False


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis_snapshots").mkdir(exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    print(f"[device] requested={args.device} resolved={device}")

    transform = transforms.Compose([transforms.ToTensor(), transforms.Lambda(flatten_tensor)])
    train_ds = datasets.MNIST(root="./data", train=True, transform=transform, download=True)
    test_ds = datasets.MNIST(root="./data", train=False, transform=transform, download=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    probe_rng = random.Random(args.probe_seed)
    probe_indices = probe_rng.sample(range(len(test_ds)), k=args.probe_size)

    goodness_cfg = GoodnessConfig(
        name=args.goodness,
        top_k=args.top_k,
        normalize=args.normalize_goodness,
        target_mean=args.target_mean,
        target_std=args.target_std,
        learnable_frequencies=args.learnable_frequencies,
        max_energy=args.max_energy,
        low_freq_weight=args.low_freq_weight,
    )
    ff_cfg = FFTrainConfig(threshold=args.threshold, lr=args.lr)
    dims = [28 * 28] + args.hidden_dims
    net = FFNetwork(dims=dims, goodness_cfg=goodness_cfg).to(device)
    opts = [torch.optim.Adam(layer.parameters(), lr=ff_cfg.lr) for layer in net.layers]

    invalid_gen = None
    inv_threshold = args.invalid_digit_threshold if args.invalid_digit_threshold is not None else args.threshold
    if args.invalid_digit_training:
        invalid_gen = InvalidDigitGenerator(train_ds)
        inv_cfg = FFTrainConfig(threshold=inv_threshold, lr=args.lr)

    noise_training = args.noise_training
    noise_threshold = args.noise_threshold if args.noise_threshold is not None else args.threshold
    if noise_training:
        noise_cfg = FFTrainConfig(threshold=noise_threshold, lr=args.lr)
        if invalid_gen is None:
            invalid_gen = InvalidDigitGenerator(train_ds)
            inv_cfg = FFTrainConfig(threshold=inv_threshold, lr=args.lr)

    run_meta = {
        "seed": args.seed,
        "device_requested": args.device,
        "device_resolved": str(device),
        "config": vars(args),
        "probe_indices": probe_indices,
        "start_unix": time.time(),
    }
    start_epoch = 1
    resumed_from = None
    resume_elapsed_seconds = 0.0
    ckpt_path, ckpt_epoch = find_latest_checkpoint(out / "checkpoints")
    if ckpt_path is not None and should_resume(args.auto_resume, ckpt_path, ckpt_epoch):
        state = torch.load(ckpt_path, map_location=device)
        net.load_state_dict(state["model_state_dict"])
        if "optimizer_state_dicts" in state:
            for opt, opt_state in zip(opts, state["optimizer_state_dicts"]):
                opt.load_state_dict(opt_state)
        start_epoch = int(state.get("epoch", ckpt_epoch)) + 1
        resume_elapsed_seconds = float(state.get("elapsed_seconds", 0.0))
        resumed_from = str(ckpt_path)
        print(
            f"[resume] checkpoint={ckpt_path} epoch={start_epoch - 1} "
            f"elapsed_min={resume_elapsed_seconds / 60.0:.1f}"
        )

    run_meta["resumed_from"] = resumed_from
    run_meta["resume_start_epoch"] = start_epoch
    run_meta["resume_elapsed_seconds"] = resume_elapsed_seconds
    (out / "run_config.json").write_text(json.dumps(run_meta, indent=2))

    epoch_log = out / "epoch_metrics.jsonl"
    analysis_log = out / "harmonicity_summary.jsonl"
    start = time.time()
    last_analysis_time = start

    for epoch in range(start_epoch, args.epochs + 1):
        running_loss = 0.0
        running_pos = 0.0
        running_neg = 0.0
        inv_running_loss = 0.0
        inv_running_pos = 0.0
        inv_running_neg = 0.0
        noise_running_loss = 0.0
        noise_running_pos = 0.0
        noise_running_neg = 0.0
        count = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            y_neg = make_negative_labels(y)
            x_pos = overlay_label(x, y)
            x_neg = overlay_label(x, y_neg)

            h_pos = x_pos
            h_neg = x_neg
            layer_losses = []
            layer_pos = []
            layer_neg = []
            for layer, opt in zip(net.layers, opts):
                loss, g_pos, g_neg = layer.train_step(h_pos, h_neg, opt, ff_cfg)
                layer_losses.append(loss)
                layer_pos.append(g_pos)
                layer_neg.append(g_neg)
                with torch.no_grad():
                    h_pos = layer(h_pos).detach()
                    h_neg = layer(h_neg).detach()

            running_loss += sum(layer_losses) / len(layer_losses)
            running_pos += sum(layer_pos) / len(layer_pos)
            running_neg += sum(layer_neg) / len(layer_neg)

            # --- Invalid digit training step ---
            if invalid_gen is not None:
                batch_size = x.size(0)
                x_inv_pos = x  # real MNIST images, NO overlay
                x_inv_neg = invalid_gen.generate_batch(batch_size, device)

                h_inv_pos = x_inv_pos
                h_inv_neg = x_inv_neg
                inv_layer_losses = []
                inv_layer_pos = []
                inv_layer_neg = []
                for layer, opt in zip(net.layers, opts):
                    loss_i, gp_i, gn_i = layer.train_step(
                        h_inv_pos, h_inv_neg, opt, inv_cfg
                    )
                    inv_layer_losses.append(loss_i)
                    inv_layer_pos.append(gp_i)
                    inv_layer_neg.append(gn_i)
                    with torch.no_grad():
                        h_inv_pos = layer(h_inv_pos).detach()
                        h_inv_neg = layer(h_inv_neg).detach()
                inv_running_loss += sum(inv_layer_losses) / len(inv_layer_losses)
                inv_running_pos += sum(inv_layer_pos) / len(inv_layer_pos)
                inv_running_neg += sum(inv_layer_neg) / len(inv_layer_neg)

            # --- Noise training step: invalid > noise ---
            if noise_training:
                batch_size = x.size(0)
                x_noise_pos = invalid_gen.generate_batch(batch_size, device)
                x_noise_neg = torch.rand(batch_size, 784, device=device)

                h_n_pos = x_noise_pos
                h_n_neg = x_noise_neg
                n_layer_losses = []
                n_layer_pos = []
                n_layer_neg = []
                for layer, opt in zip(net.layers, opts):
                    loss_n, gp_n, gn_n = layer.train_step(
                        h_n_pos, h_n_neg, opt, noise_cfg
                    )
                    n_layer_losses.append(loss_n)
                    n_layer_pos.append(gp_n)
                    n_layer_neg.append(gn_n)
                    with torch.no_grad():
                        h_n_pos = layer(h_n_pos).detach()
                        h_n_neg = layer(h_n_neg).detach()
                noise_running_loss += sum(n_layer_losses) / len(n_layer_losses)
                noise_running_pos += sum(n_layer_pos) / len(n_layer_pos)
                noise_running_neg += sum(n_layer_neg) / len(n_layer_neg)

            count += 1

        elapsed_seconds = resume_elapsed_seconds + (time.time() - start)
        elapsed_min = elapsed_seconds / 60.0
        rec = {
            "epoch": epoch,
            "elapsed_minutes": elapsed_min,
            "loss": running_loss / max(1, count),
            "g_pos": running_pos / max(1, count),
            "g_neg": running_neg / max(1, count),
        }
        if args.invalid_digit_training:
            rec["inv_loss"] = inv_running_loss / max(1, count)
            rec["inv_g_pos"] = inv_running_pos / max(1, count)
            rec["inv_g_neg"] = inv_running_neg / max(1, count)
        if noise_training:
            rec["noise_loss"] = noise_running_loss / max(1, count)
            rec["noise_g_pos"] = noise_running_pos / max(1, count)
            rec["noise_g_neg"] = noise_running_neg / max(1, count)
        if epoch % args.eval_every_epochs == 0:
            rec["test_acc"] = evaluate(net, test_loader, device, max_batches=args.eval_batches)

        with epoch_log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        line = (
            f"[epoch={epoch}] loss={rec['loss']:.4f} g_pos={rec['g_pos']:.4f} "
            f"g_neg={rec['g_neg']:.4f} "
            + (f"test_acc={rec['test_acc']:.2f}% " if "test_acc" in rec else "")
            + f"elapsed_min={elapsed_min:.1f}"
        )
        if args.invalid_digit_training:
            line += f" | inv={rec['inv_loss']:.4f}"
        if noise_training:
            line += f" | nz={rec['noise_loss']:.4f}"
        print(line)

        need_epoch_analysis = args.analysis_every_epochs > 0 and epoch % args.analysis_every_epochs == 0
        need_time_analysis = False
        if args.analysis_every_minutes > 0:
            need_time_analysis = (time.time() - last_analysis_time) / 60.0 >= args.analysis_every_minutes
        if need_epoch_analysis or need_time_analysis:
            report = run_harmonicity_probe(net, test_ds, probe_indices, top_k=args.top_k, device=device)
            summary = {
                "epoch": epoch,
                "elapsed_minutes": elapsed_min,
                "metrics": report["metrics"],
                "pairwise_wins": report["pairwise_wins"],
            }
            snap_path = out / "analysis_snapshots" / f"analysis_epoch_{epoch:04d}.json"
            snap_path.write_text(json.dumps(report, indent=2))
            with analysis_log.open("a") as f:
                f.write(json.dumps(summary) + "\n")
            print(
                f"[analysis epoch={epoch}] ratio_dist_diff="
                f"{report['metrics']['ratio_dist_bins']['diff_good_minus_bad']:.4f} "
                f"template_corr_diff={report['metrics']['template_corr_bins']['diff_good_minus_bad']:.4f} "
                f"goodness_diff={report['metrics']['goodness']['diff_good_minus_bad']:.4f}"
            )
            torch.save(
                {
                    "epoch": epoch,
                    "elapsed_seconds": elapsed_seconds,
                    "model_state_dict": net.state_dict(),
                    "optimizer_state_dicts": [opt.state_dict() for opt in opts],
                    "config": vars(args),
                },
                out / "checkpoints" / f"model_epoch_{epoch:04d}.pt",
            )
            last_analysis_time = time.time()

        if args.max_minutes > 0 and elapsed_min >= args.max_minutes:
            print(f"[stop] reached max-minutes={args.max_minutes}")
            break

    final_elapsed_seconds = resume_elapsed_seconds + (time.time() - start)
    torch.save(
        {
            "epoch": epoch,
            "elapsed_seconds": final_elapsed_seconds,
            "model_state_dict": net.state_dict(),
            "optimizer_state_dicts": [opt.state_dict() for opt in opts],
            "config": vars(args),
        },
        out / "checkpoints" / "model_final.pt",
    )
    print(f"[done] outputs in {out}")


if __name__ == "__main__":
    main()
