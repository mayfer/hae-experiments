from __future__ import annotations

import argparse
import random

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from ff_harmonic.goodness import GoodnessConfig, compute_goodness
from ff_harmonic.goodness import ff_local_loss, normalize_goodness_pair
from ff_harmonic.invalid_digits import InvalidDigitGenerator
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
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--hidden-dims", type=int, nargs="+", default=[500, 500])
    p.add_argument("--threshold", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--goodness", type=str, default="hybrid")
    p.add_argument("--goodness-scope", type=str, choices=["local", "global"], default="local")
    p.add_argument("--top-k", type=int, default=24)
    p.add_argument("--normalize-goodness", action="store_true", default=True)
    p.add_argument("--no-normalize-goodness", action="store_false", dest="normalize_goodness")
    p.add_argument("--target-mean", type=float, default=2.0)
    p.add_argument("--target-std", type=float, default=1.0)
    p.add_argument("--learnable-frequencies", action="store_true")
    p.add_argument("--max-energy", type=float, default=float("inf"))
    p.add_argument("--low-freq-weight", type=float, default=0.0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-batches", type=int, default=100)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--no-tqdm", action="store_true")
    p.add_argument("--invalid-digit-training", action="store_true")
    p.add_argument("--invalid-digit-threshold", type=float, default=None)
    p.add_argument("--noise-training", action="store_true")
    p.add_argument("--noise-threshold", type=float, default=None)
    return p.parse_args()


def global_train_step(
    net: FFNetwork,
    x_pos: torch.Tensor,
    x_neg: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    cfg: FFTrainConfig,
) -> tuple[float, float, float]:
    net.train()
    acts_pos = net.forward_activations(x_pos)
    acts_neg = net.forward_activations(x_neg)
    g_pos = torch.zeros(x_pos.size(0), device=x_pos.device)
    g_neg = torch.zeros(x_neg.size(0), device=x_neg.device)
    for layer, a_pos, a_neg in zip(net.layers, acts_pos, acts_neg):
        g_pos = g_pos + compute_goodness(a_pos, layer.goodness_cfg, learned_freqs=layer.freqs)
        g_neg = g_neg + compute_goodness(a_neg, layer.goodness_cfg, learned_freqs=layer.freqs)
    if net.layers[0].goodness_cfg.normalize:
        g_pos, g_neg = normalize_goodness_pair(g_pos, g_neg, net.layers[0].goodness_cfg)
    loss = ff_local_loss(g_pos, g_neg, cfg.threshold)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return loss.item(), g_pos.mean().item(), g_neg.mean().item()


@torch.no_grad()
def predict_labels(net: FFNetwork, x: torch.Tensor, n_classes: int = 10) -> torch.Tensor:
    scores = []
    for y in range(n_classes):
        y_vec = torch.full((x.size(0),), y, dtype=torch.long, device=x.device)
        x_lab = overlay_label(x, y_vec, n_classes=n_classes)
        h = x_lab
        total_goodness = torch.zeros(x.size(0), device=x.device)
        for layer in net.layers:
            h = layer(h)
            total_goodness += compute_goodness(h, layer.goodness_cfg, learned_freqs=layer.freqs)
        scores.append(total_goodness.unsqueeze(1))
    score_mat = torch.cat(scores, dim=1)
    return score_mat.argmax(dim=1)


@torch.no_grad()
def evaluate(
    net: FFNetwork,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> float:
    net.eval()
    total = 0
    correct = 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x = x.to(device)
        y = y.to(device)
        preds = predict_labels(net, x)
        correct += (preds == y).sum().item()
        total += y.numel()
    return (correct / max(1, total)) * 100.0


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    transform = transforms.Compose([transforms.ToTensor(), transforms.Lambda(flatten_tensor)])
    train_ds = datasets.MNIST(root="./data", train=True, transform=transform, download=True)
    test_ds = datasets.MNIST(root="./data", train=False, transform=transform, download=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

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
    global_opt = torch.optim.Adam(net.parameters(), lr=ff_cfg.lr)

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

    for epoch in range(1, args.epochs + 1):
        running_loss = 0.0
        running_pos = 0.0
        running_neg = 0.0
        count = 0
        inv_running_loss = 0.0
        inv_running_pos = 0.0
        inv_running_neg = 0.0
        noise_running_loss = 0.0
        noise_running_pos = 0.0
        noise_running_neg = 0.0

        progress = train_loader
        if not args.no_tqdm:
            progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for x, y in progress:
            x = x.to(device)
            y = y.to(device)
            y_neg = make_negative_labels(y)
            x_pos = overlay_label(x, y)
            x_neg = overlay_label(x, y_neg)

            if args.goodness_scope == "global":
                loss, g_pos, g_neg = global_train_step(net, x_pos, x_neg, global_opt, ff_cfg)
                running_loss += loss
                running_pos += g_pos
                running_neg += g_neg
            else:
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

                if args.goodness_scope == "global":
                    inv_loss, inv_g_pos, inv_g_neg = global_train_step(
                        net, x_inv_pos, x_inv_neg, global_opt, inv_cfg
                    )
                    inv_running_loss += inv_loss
                    inv_running_pos += inv_g_pos
                    inv_running_neg += inv_g_neg
                else:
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

                if args.goodness_scope == "global":
                    n_loss, n_gp, n_gn = global_train_step(
                        net, x_noise_pos, x_noise_neg, global_opt, noise_cfg
                    )
                    noise_running_loss += n_loss
                    noise_running_pos += n_gp
                    noise_running_neg += n_gn
                else:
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
            if not args.no_tqdm:
                pf = {
                    "loss": f"{running_loss / count:.4f}",
                    "g_pos": f"{running_pos / count:.3f}",
                    "g_neg": f"{running_neg / count:.3f}",
                }
                if args.invalid_digit_training:
                    pf["inv_loss"] = f"{inv_running_loss / count:.4f}"
                if noise_training:
                    pf["nz_loss"] = f"{noise_running_loss / count:.4f}"
                progress.set_postfix(**pf)

        test_acc = evaluate(net, test_loader, device, max_batches=args.eval_batches)
        line = (
            f"[epoch={epoch}] loss={running_loss / count:.4f} "
            f"g_pos={running_pos / count:.4f} g_neg={running_neg / count:.4f} "
            f"test_acc={test_acc:.2f}%"
        )
        if args.invalid_digit_training:
            line += (
                f" | inv={inv_running_loss / count:.4f}"
            )
        if noise_training:
            line += (
                f" | nz={noise_running_loss / count:.4f}"
            )
        print(line)


if __name__ == "__main__":
    main()
