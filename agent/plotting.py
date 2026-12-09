"""Matplotlib figures for learning curves and evaluation results."""

from pathlib import Path
from typing import Dict, List, Sequence, Union

import matplotlib

matplotlib.use("Agg")  # headless: write files, never open windows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SERIES = "#257de0"  # primary series (blue)
SERIES_FAINT = "#b6d5f8"  # raw per-episode values behind the moving average
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"


def _style(ax: plt.Axes, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)


def moving_average(values: Sequence[float], window: int) -> np.ndarray:
    """Trailing moving average (shorter window at the start)."""
    x = np.asarray(values, dtype=float)
    if len(x) == 0:
        return x
    csum = np.cumsum(np.insert(x, 0, 0.0))
    idx = np.arange(1, len(x) + 1)
    start = np.maximum(0, idx - window)
    return (csum[idx] - csum[start]) / (idx - start)


def plot_learning_curves(
    history: Dict[str, List[float]], path: Union[str, Path], title: str, window: int = 100
) -> None:
    """Three stacked panels: reward, snake length, steps per episode."""
    panels = [("reward", "Episode reward"), ("length", "Snake length"), ("steps", "Steps survived")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 8), sharex=True)
    episodes = np.arange(1, len(history["reward"]) + 1)
    for ax, (key, label) in zip(axes, panels):
        ax.plot(episodes, history[key], color=SERIES_FAINT, linewidth=0.8)
        ax.plot(episodes, moving_average(history[key], window), color=SERIES, linewidth=2)
        _style(ax, f"{label} ({window}-episode moving average over raw values)")
    axes[-1].set_xlabel("Episode", color=TEXT_MUTED)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_evaluation(results: List[Dict[str, float]], path: Union[str, Path], title: str) -> None:
    """Small multiples: one bar panel per metric, one bar per board size."""
    metrics = [
        ("avg_length", "Average final length"),
        ("max_length", "Max final length"),
        ("avg_pct_board", "Average % of board filled"),
        ("max_pct_board", "Max % of board filled"),
        ("moves_per_apple", "Moves per apple"),
        ("avg_steps", "Survival time (steps)"),
    ]
    labels = [f"{int(r['board_size'])}x{int(r['board_size'])}" for r in results]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, (key, label) in zip(axes.ravel(), metrics):
        values = [r[key] for r in results]
        bars = ax.bar(labels, values, color=SERIES, width=0.6)
        for bar, value in zip(bars, values):
            text = f"{value:.0f}%" if "pct" in key else f"{value:,.1f}"
            ax.annotate(
                text,
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=9, color=TEXT,
            )
        if "pct" in key:
            ax.set_ylim(0, 112)
            ax.set_yticks([0, 25, 50, 75, 100])
        else:
            ax.set_ylim(0, max(values + [1]) * 1.15)
        _style(ax, label)
    axes[1, 1].set_xlabel("Board size", color=TEXT_MUTED)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
