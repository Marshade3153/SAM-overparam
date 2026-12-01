import re
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

log_dir = Path("logs/hypotheses")
output_dir = Path("figures/hypotheses")
output_dir.mkdir(parents=True, exist_ok=True)

records = []

# Load existing CIFAR-10 baseline results.
baseline = pd.read_csv("figures/cifar10/summary.csv")

for _, row in baseline.iterrows():
    if (
        row["filters"] == 64
        and row["seed"] == 0
        and row["epochs"] == 100
        and (
            (row["optimizer"] == "sgd" and row["rho"] == 0)
            or
            (row["optimizer"] == "sam" and row["rho"] == 0.2)
        )
    ):
        records.append({
            "hypothesis": "baseline",
            "dataset": "cifar10",
            "optimizer": row["optimizer"],
            "filters": 64,
            "batch_size": 128,
            "rho": row["rho"],
            "seed": 0,
            "epochs": 100,
            "accuracy": row["best_accuracy"],
            "best_epoch": row["best_epoch"]
        })

# Extract new experiment results.
for path in sorted(log_dir.glob("*.log")):

    match = re.fullmatch(
        r"(h\d)_(cifar10|cifar100)_(sgd|sam|usam)"
        r"_f(\d+)_bs(\d+)_rho([\d.]+)"
        r"_seed(\d+)_(\d+)ep",
        path.stem
    )

    if not match:
        continue

    hyp, dataset, optimizer, filters, batch, rho, seed, epochs = (
        match.groups()
    )

    text = path.read_text(errors="replace")

    best = re.search(
        r"Best test acc ([\d.]+) at epoch (\d+)",
        text
    )

    if not best:
        print(f"Incomplete experiment: {path.name}")
        continue

    records.append({
        "hypothesis": hyp,
        "dataset": dataset,
        "optimizer": optimizer,
        "filters": int(filters),
        "batch_size": int(batch),
        "rho": float(rho),
        "seed": int(seed),
        "epochs": int(epochs),
        "accuracy": float(best[1]) * 100,
        "best_epoch": int(best[2])
    })

df = pd.DataFrame(records)

df = df[
    (df["filters"] == 64)
    & (df["epochs"] == 100)
    & (df["seed"] == 0)
    & (
        ((df["optimizer"] == "sgd") & (df["rho"] == 0))
        | ((df["optimizer"] != "sgd") & (df["rho"] == 0.2))
    )
]

df.to_csv(output_dir / "summary.csv", index=False)

print(df.to_string(index=False))


def save_plot(filename, xlabel, ylabel, title):
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=300)
    plt.close()


# ==========================================
# HYPOTHESIS 1: BATCH SIZE
# ==========================================

h1 = df[df.hypothesis.isin(["baseline", "h1"])]

h1 = h1.pivot_table(
    index="batch_size",
    columns="optimizer",
    values="accuracy"
).sort_index()

h1.to_csv(output_dir / "h1_batch_size.csv")

if not h1.empty:

    plt.figure(figsize=(8, 5))

    for opt in ["sgd", "sam"]:
        if opt in h1.columns:
            plt.plot(
                h1.index,
                h1[opt],
                marker="o",
                label=opt.upper()
            )

    plt.xticks(h1.index)
    plt.legend()

    save_plot(
        "h1_accuracy_vs_batch_size.png",
        "Batch size",
        "Best accuracy (%)",
        "Effect of Batch Size on Accuracy"
    )

    if {"sgd", "sam"}.issubset(h1.columns):
        gap = (h1["sam"] - h1["sgd"]).dropna()

        plt.figure(figsize=(8, 5))
        plt.plot(gap.index, gap.values, marker="o")
        plt.axhline(0, color="gray", linestyle="--")
        plt.xticks(h1.index)

        save_plot(
            "h1_sam_advantage.png",
            "Batch size",
            "SAM - SGD accuracy (percentage points)",
            "Effect of Batch Size on SAM Advantage"
        )


# ==========================================
# HYPOTHESIS 2: GRADIENT NORMALIZATION
# ==========================================

h2 = df[df.hypothesis.isin(["baseline", "h2"])]

h2 = h2.groupby("optimizer")["accuracy"].mean()

h2 = h2.reindex(["sgd", "sam", "usam"]).dropna()

h2.to_csv(output_dir / "h2_normalization.csv")

if not h2.empty:

    plt.figure(figsize=(8, 5))

    bars = plt.bar(
        [opt.upper() for opt in h2.index],
        h2.values
    )

    plt.bar_label(bars, fmt="%.2f%%")
    plt.ylim(0, 105)

    save_plot(
        "h2_normalization_accuracy.png",
        "Optimizer",
        "Best accuracy (%)",
        "Normalized vs. Unnormalized SAM"
    )


# ==========================================
# HYPOTHESIS 3: CIFAR-10 VS CIFAR-100
# ==========================================

h3 = df[df.hypothesis.isin(["baseline", "h3"])]

h3 = h3.pivot_table(
    index="dataset",
    columns="optimizer",
    values="accuracy"
)

h3.to_csv(output_dir / "h3_dataset_comparison.csv")

if not h3.empty:

    ax = h3.plot.bar(figsize=(8, 5), rot=0)

    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f%%")

    plt.ylim(0, 105)

    save_plot(
        "h3_dataset_accuracy.png",
        "Dataset",
        "Best accuracy (%)",
        "CIFAR-10 vs. CIFAR-100 Accuracy"
    )

    if {"sgd", "sam"}.issubset(h3.columns):
        gap = (h3["sam"] - h3["sgd"]).dropna()

        plt.figure(figsize=(8, 5))

        bars = plt.bar(gap.index, gap.values)
        plt.bar_label(bars, fmt="%.2f")
        plt.axhline(0, color="gray", linestyle="--")
        plt.margins(y=0.2)

        save_plot(
            "h3_sam_advantage.png",
            "Dataset",
            "SAM - SGD accuracy (percentage points)",
            "SAM Advantage Across Datasets"
        )

print(f"\nAll results saved to {output_dir}")
