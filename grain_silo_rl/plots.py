"""Plots generated strictly from actual experiment data."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_trajectories(trajectories: dict[str, dict], path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for name, traj in trajectories.items():
        days = np.array(traj["hour"]) / 24.0
        axes[0].plot(days, traj["mean_temp_c"], label=name, lw=1.6)
        axes[1].plot(days, traj["mean_moisture_pct"], label=name, lw=1.6)
    first = next(iter(trajectories.values()))
    axes[0].plot(np.array(first["hour"]) / 24.0, first["ambient_temp_c"],
                 color="grey", lw=0.7, alpha=0.6, label="ambient (hourly)")
    axes[0].axhline(24.0, color="crimson", ls="--", lw=1, label="24 C target")
    axes[1].axhline(14.5, color="crimson", ls="--", lw=1, label="14.5% moisture target")
    axes[0].set_ylabel("mean grain temp (C)")
    axes[1].set_ylabel("mean moisture (% wb)")
    axes[1].set_xlabel("days")
    axes[0].set_title("Held-out hot-humid silo: temperature and moisture trajectories")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_energy_vs_spoilage(summary: dict, path: Path) -> None:
    names = list(summary)
    labels = [n.replace("_", "\n") for n in names]
    energy = [summary[n]["energy_cost_usd"] for n in names]
    spoilage = [summary[n]["spoilage_cost_usd"] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(x, energy, label="electricity cost", color="#3a7ca5")
    ax.bar(x, spoilage, bottom=energy, label="spoilage cost", color="#c0392b")
    for i, n in enumerate(names):
        total = energy[i] + spoilage[i]
        ax.text(i, total + 6, f"${total:,.0f}", ha="center", fontsize=9)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("mean cash cost per 30-day silo (USD)")
    ax.set_title("Energy vs spoilage cost on held-out silos (lower is better)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_learning_curve(history: list[dict], path: Path) -> None:
    returns = np.array([h["return"] for h in history], dtype=float)
    window = 25
    smooth = np.convolve(returns, np.ones(window) / window, mode="valid")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(returns, color="grey", alpha=0.35, lw=0.8, label="episode return")
    ax.plot(np.arange(window - 1, len(returns)), smooth, color="#1a5276",
            lw=2, label=f"{window}-episode moving average")
    ax.set_xlabel("training episode (14-day silo)")
    ax.set_ylabel("return (negative cost, USD-equivalent)")
    ax.set_title("SARSA(lambda) learning curve")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
