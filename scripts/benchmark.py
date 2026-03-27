"""
scripts/benchmark.py
Task 3 — Comprehensive benchmarking: compare baseline vs optimized.
Generates benchmark table, latency distribution, and accuracy comparison.

Usage:
    python scripts/benchmark.py
"""
import os
import json
import time
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEVICE    = torch.device("cpu")
DATA_DIR  = "./data"
MODEL_DIR = "./models"
BENCH_DIR = "./benchmarks"
NUM_CLASSES = 10

os.makedirs(BENCH_DIR, exist_ok=True)


def build_model():
    model = mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, NUM_CLASSES)
    model.features[0][0] = nn.Conv2d(3, 32, kernel_size=3,
                                      stride=1, padding=1, bias=False)
    return model.to(DEVICE)


def get_test_loader(batch_size=1):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2023, 0.1994, 0.2010)),
    ])
    ds = torchvision.datasets.CIFAR10(DATA_DIR, train=False,
                                       download=True, transform=transform)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    for inputs, labels in loader:
        outputs = model(inputs)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total   += inputs.size(0)
    return 100.0 * correct / total


def measure_latency_distribution(model, n_runs=200):
    """Return list of per-inference latencies (ms)."""
    model.eval()
    dummy = torch.randn(1, 3, 32, 32)
    # Warmup
    for _ in range(20):
        _ = model(dummy)
    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model(dummy)
            times.append((time.perf_counter() - t0) * 1000)
    return times


def measure_batch_latency(model, batch_sizes=(1, 4, 8, 16, 32)):
    """Measure throughput across different batch sizes."""
    model.eval()
    results = {}
    for bs in batch_sizes:
        dummy = torch.randn(bs, 3, 32, 32)
        for _ in range(5):
            _ = model(dummy)
        times = []
        with torch.no_grad():
            for _ in range(50):
                t0 = time.perf_counter()
                _ = model(dummy)
                times.append((time.perf_counter() - t0) * 1000)
        avg = sum(times) / len(times)
        results[bs] = {
            "latency_ms":        round(avg, 2),
            "throughput_img_s":  round(bs / (avg / 1000), 1),
        }
    return results


def get_model_size_mb(model):
    path = os.path.join(MODEL_DIR, "_temp_bench.pt")
    torch.save(model.state_dict(), path)
    size = os.path.getsize(path) / (1024 ** 2)
    os.remove(path)
    return size


def plot_latency_distribution(baseline_times, optimized_times):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Latency Distribution: Baseline vs Optimized", fontsize=13, fontweight="bold")

    for ax, times, label, color in zip(
        axes,
        [baseline_times, optimized_times],
        ["Baseline (FP32)", "Optimized (INT8 + Pruned)"],
        ["#4C72B0", "#55A868"],
    ):
        ax.hist(times, bins=30, color=color, alpha=0.8, edgecolor="white", linewidth=0.5)
        ax.axvline(np.mean(times), color="red", linestyle="--", linewidth=1.5,
                   label=f"Mean: {np.mean(times):.1f}ms")
        ax.axvline(np.percentile(times, 95), color="orange", linestyle="--", linewidth=1.5,
                   label=f"P95: {np.percentile(times, 95):.1f}ms")
        ax.set_title(label)
        ax.set_xlabel("Latency (ms)")
        ax.set_ylabel("Count")
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(BENCH_DIR, "latency_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path}")


def plot_batch_throughput(baseline_batch, optimized_batch):
    batch_sizes = sorted(baseline_batch.keys())
    base_tp  = [baseline_batch[bs]["throughput_img_s"]  for bs in batch_sizes]
    opt_tp   = [optimized_batch[bs]["throughput_img_s"] for bs in batch_sizes]

    x = np.arange(len(batch_sizes))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - width/2, base_tp,  width, label="Baseline",  color="#4C72B0", alpha=0.85)
    bars2 = ax.bar(x + width/2, opt_tp,   width, label="Optimized", color="#55A868", alpha=0.85)

    ax.set_title("Throughput vs Batch Size (CPU)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Images / Second")
    ax.set_xticks(x)
    ax.set_xticklabels(batch_sizes)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{bar.get_height():.0f}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{bar.get_height():.0f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    path = os.path.join(BENCH_DIR, "throughput_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path}")


def plot_summary_radar(baseline_metrics, optimized_metrics):
    """Spider/radar chart for overall comparison."""
    categories = ["Accuracy", "Speed\n(1/latency)", "Size\nEfficiency", "Throughput"]

    # Normalize to 0-1 (higher = better)
    base_acc   = baseline_metrics["accuracy"] / 100
    opt_acc    = optimized_metrics["accuracy"] / 100
    base_speed = 1 / baseline_metrics["latency_ms"]
    opt_speed  = 1 / optimized_metrics["latency_ms"]
    max_speed  = max(base_speed, opt_speed)
    base_size  = 1 / baseline_metrics["size_mb"]
    opt_size   = 1 / optimized_metrics["size_mb"]
    max_size   = max(base_size, opt_size)
    base_tp    = baseline_metrics["throughput"]
    opt_tp     = optimized_metrics["throughput"]
    max_tp     = max(base_tp, opt_tp)

    base_vals = [base_acc, base_speed/max_speed, base_size/max_size, base_tp/max_tp]
    opt_vals  = [opt_acc,  opt_speed/max_speed,  opt_size/max_size,  opt_tp/max_tp]

    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    base_vals += base_vals[:1]
    opt_vals  += opt_vals[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.plot(angles, base_vals, "o-", linewidth=2, color="#4C72B0", label="Baseline")
    ax.fill(angles, base_vals, alpha=0.15, color="#4C72B0")
    ax.plot(angles, opt_vals, "o-", linewidth=2, color="#55A868", label="Optimized")
    ax.fill(angles, opt_vals, alpha=0.15, color="#55A868")

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=10)
    ax.set_ylim(0, 1)
    ax.set_title("Model Performance Overview\n(normalized, higher = better)",
                 fontsize=11, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(BENCH_DIR, "performance_radar.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path}")


def main():
    print("=" * 60)
    print("  Task 3 — Benchmarking")
    print("=" * 60)

    # Load models
    baseline_path  = os.path.join(MODEL_DIR, "baseline_mobilenetv2.pt")
    optimized_path = os.path.join(MODEL_DIR, "optimized_mobilenetv2.pt")

    for path in [baseline_path, optimized_path]:
        if not os.path.exists(path):
            print(f"ERROR: {path} not found. Run train_baseline.py and optimize_model.py first.")
            return

    test_loader = get_test_loader(batch_size=32)

    baseline  = build_model()
    baseline.load_state_dict(torch.load(baseline_path, map_location=DEVICE))
    baseline.eval()

    optimized = build_model()
    optimized.load_state_dict(torch.load(optimized_path, map_location=DEVICE))
    optimized.eval()
    # Apply quantization again (dynamic quantization isn't saved in state_dict)
    optimized = torch.quantization.quantize_dynamic(
        optimized, {nn.Linear}, dtype=torch.qint8)

    print("\nEvaluating accuracy...")
    base_acc = evaluate(baseline, test_loader)
    opt_acc  = evaluate(optimized, test_loader)

    print("Measuring latency distributions...")
    base_times = measure_latency_distribution(baseline)
    opt_times  = measure_latency_distribution(optimized)

    print("Measuring batch throughput...")
    base_batch = measure_batch_latency(baseline)
    opt_batch  = measure_batch_latency(optimized)

    base_size = get_model_size_mb(baseline)
    opt_size  = get_model_size_mb(optimized)

    # ── Compile results ────────────────────────────────────────────────────────
    baseline_metrics = {
        "accuracy":    round(base_acc, 2),
        "latency_ms":  round(np.mean(base_times), 2),
        "latency_p50": round(np.percentile(base_times, 50), 2),
        "latency_p95": round(np.percentile(base_times, 95), 2),
        "latency_p99": round(np.percentile(base_times, 99), 2),
        "size_mb":     round(base_size, 2),
        "throughput":  base_batch[1]["throughput_img_s"],
        "batch_results": base_batch,
    }
    optimized_metrics = {
        "accuracy":    round(opt_acc, 2),
        "latency_ms":  round(np.mean(opt_times), 2),
        "latency_p50": round(np.percentile(opt_times, 50), 2),
        "latency_p95": round(np.percentile(opt_times, 95), 2),
        "latency_p99": round(np.percentile(opt_times, 99), 2),
        "size_mb":     round(opt_size, 2),
        "throughput":  opt_batch[1]["throughput_img_s"],
        "batch_results": opt_batch,
    }

    # ── Plots ──────────────────────────────────────────────────────────────────
    print("\nGenerating charts...")
    plot_latency_distribution(base_times, opt_times)
    plot_batch_throughput(base_batch, opt_batch)
    plot_summary_radar(baseline_metrics, optimized_metrics)

    # ── Summary table ──────────────────────────────────────────────────────────
    speedup      = baseline_metrics["latency_ms"] / optimized_metrics["latency_ms"]
    size_redux   = baseline_metrics["size_mb"]    / optimized_metrics["size_mb"]
    acc_drop     = baseline_metrics["accuracy"]   - optimized_metrics["accuracy"]

    benchmark = {
        "baseline":  baseline_metrics,
        "optimized": optimized_metrics,
        "comparison": {
            "speedup_x":        round(speedup, 2),
            "size_reduction_x": round(size_redux, 2),
            "accuracy_drop_pct": round(acc_drop, 2),
        },
    }

    out_path = os.path.join(BENCH_DIR, "full_benchmark.json")
    with open(out_path, "w") as f:
        json.dump(benchmark, f, indent=2)

    print("\n" + "=" * 60)
    print("  Benchmark Results")
    print("=" * 60)
    print(f"\n{'Metric':<25} {'Baseline':>12} {'Optimized':>12} {'Improvement':>14}")
    print("-" * 65)
    print(f"{'Accuracy (%)':<25} {base_acc:>12.2f} {opt_acc:>12.2f} {acc_drop:>+13.2f}%")
    print(f"{'Latency mean (ms)':<25} {baseline_metrics['latency_ms']:>12.2f} "
          f"{optimized_metrics['latency_ms']:>12.2f} {speedup:>12.2f}×")
    print(f"{'Latency P95 (ms)':<25} {baseline_metrics['latency_p95']:>12.2f} "
          f"{optimized_metrics['latency_p95']:>12.2f}")
    print(f"{'Model size (MB)':<25} {base_size:>12.2f} {opt_size:>12.2f} {size_redux:>12.2f}×")
    print(f"{'Throughput (img/s)':<25} {baseline_metrics['throughput']:>12.1f} "
          f"{optimized_metrics['throughput']:>12.1f}")
    print(f"\n  Saved → {out_path}")


if __name__ == "__main__":
    main()
