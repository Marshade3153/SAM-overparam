import re
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

log_dir = Path("logs/cifar10")
output_dir = Path("figures/cifar10")
output_dir.mkdir(parents=True, exist_ok=True)

params = {
    4: 45000,
    8: 176000,
    16: 701000,
    32: 2800000,
    64: 11200000,
    128: 44700000,
    256: 178600000
}

summary = []
history = []

# Extract results from each log file.
for path in sorted(log_dir.glob("*.log")):

    match = re.fullmatch(
        r"(sgd|sam)_f(\d+)_rho([\d.]+)_seed(\d+)_(\d+)ep",
        path.stem
    )

    if not match:
        continue

    optimizer, filters, rho, seed, epochs = match.groups()

    filters = int(filters)
    rho = float(rho)
    text = path.read_text(errors="replace")

    config = {
        "optimizer": optimizer,
        "filters": filters,
        "parameters": params[filters],
        "rho": rho,
        "seed": int(seed),
        "epochs": int(epochs)
    }

    # Best accuracy (completed experiments only).
    best = re.search(
        r"Best test acc ([\d.]+) at epoch (\d+)",
        text
    )

    if best:
        summary.append({
            **config,
            "best_accuracy": float(best[1]) * 100,
            "best_epoch": int(best[2])
        })

    # Extract metrics recorded after each epoch.
    metrics = re.findall(
        r"Train: loss ([\d.]+) acc ([\d.]+); "
        r"Val: loss ([\d.]+) acc ([\d.]+)",
        text
    )

    for epoch, values in enumerate(metrics, start=1):
        train_loss, train_acc, val_loss, val_acc = map(
            float, values
        )

        history.append({
            **config,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc * 100,
            "val_loss": val_loss,
            "val_accuracy": val_acc * 100
        })

df = pd.DataFrame(summary)
hist = pd.DataFrame(history)

df.to_csv(output_dir / "summary.csv", index=False)
hist.to_csv(output_dir / "epoch_metrics.csv", index=False)


def save_plot(filename, xlabel, ylabel, title):
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=300)
    plt.close()


if not df.empty:

    print(df.to_string(index=False))

    # Average results over available seeds.
    avg = df.groupby(
        ["parameters", "filters", "optimizer", "rho"]
    )["best_accuracy"].mean().reset_index()

    sgd = avg[avg.optimizer == "sgd"]
    sam = avg[avg.optimizer == "sam"]

    # Figure 1: SAM improvement over SGD.
    comparison = sam.merge(
        sgd[["parameters", "best_accuracy"]],
        on="parameters",
        suffixes=("_sam", "_sgd")
    )

    comparison["improvement"] = (
        comparison["best_accuracy_sam"]
        - comparison["best_accuracy_sgd"]
    )

    comparison.to_csv(
        output_dir / "sam_improvement.csv", index=False
    )

    if not comparison.empty:
        plt.figure(figsize=(8, 5))

        for rho, group in comparison.groupby("rho"):
            group = group.sort_values("parameters")
            plt.plot(group.parameters, group.improvement,
                     marker="o", label=f"SAM rho={rho}")

        best = comparison.groupby("parameters")[
            "improvement"
        ].max()

        plt.plot(best.index, best.values,
                 marker="s", linestyle="--",
                 label="Best tested SAM")

        plt.axhline(0, color="gray", linestyle=":")
        plt.xscale("log")

        save_plot(
            "sam_improvement.png",
            "Number of parameters",
            "Accuracy improvement (percentage points)",
            "SAM Improvement over SGD"
        )

    # Figure 7: Absolute accuracy.
    plt.figure(figsize=(8, 5))

    for (opt, rho), group in avg.groupby(
        ["optimizer", "rho"]
    ):
        group = group.sort_values("parameters")
        plt.plot(group.parameters, group.best_accuracy,
                 marker="o", label=f"{opt.upper()} rho={rho}")

    plt.xscale("log")

    save_plot(
        "absolute_accuracy.png",
        "Number of parameters",
        "Best validation accuracy (%)",
        "Accuracy vs. Model Size"
    )

    # Figure 4: Effect of perturbation radius.
    if not sam.empty:
        plt.figure(figsize=(8, 5))

        for filters, group in sam.groupby("filters"):
            group = group.sort_values("rho")
            plt.plot(group.rho, group.best_accuracy,
                     marker="o", label=f"{filters} filters")

        plt.xscale("log")

        save_plot(
            "rho_comparison.png",
            "Perturbation radius (rho)",
            "Best validation accuracy (%)",
            "Effect of SAM Perturbation Radius"
        )

# Training curves, including partially completed runs.
if not hist.empty:

    for filters, model in hist.groupby("filters"):

        for metric, ylabel in [
            ("train_loss", "Training loss"),
            ("val_accuracy", "Validation accuracy (%)")
        ]:
            plt.figure(figsize=(8, 5))

            for (opt, rho, seed), group in model.groupby(
                ["optimizer", "rho", "seed"]
            ):
                group = group.sort_values("epoch")
                plt.plot(group.epoch, group[metric],
                         label=f"{opt.upper()} rho={rho}")

            save_plot(
                f"{metric}_f{filters}.png",
                "Epoch",
                ylabel,
                f"{ylabel} - {filters} filters"
            )

print(f"\nResults saved to {output_dir}")
