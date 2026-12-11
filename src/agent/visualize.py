"""Draw Snake boards and replay recorded games with matplotlib."""

from typing import List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.colors import to_rgb

from snake.environment import Observation

EMPTY = "#f2f2f2"
GRID_LINE = "#ffffff"
HEAD = "#0e3d7e"  # dark blue
BODY_NECK = "#257de0"  # blue, fading toward the tail
BODY_TAIL = "#b6d5f8"
APPLE = "#f47230"  # orange
TEXT = "#191919"


def board_image(obs: Observation) -> np.ndarray:
    """RGB image (n x n x 3) of one observation."""
    n: int = obs["board_size"]  # type: ignore[assignment]
    img = np.empty((n, n, 3))
    img[:] = to_rgb(EMPTY)
    snake = obs["snake"]
    neck, tail = np.array(to_rgb(BODY_NECK)), np.array(to_rgb(BODY_TAIL))
    body = snake[1:]  # type: ignore[index]
    for i, (row, col) in enumerate(body):
        t = i / max(1, len(body) - 1)
        img[row, col] = (1 - t) * neck + t * tail
    if obs["food"] is not None:
        img[obs["food"]] = to_rgb(APPLE)  # type: ignore[index]
    img[snake[0]] = to_rgb(HEAD)  # type: ignore[index]
    return img


def draw_board(ax: plt.Axes, obs: Observation, title: Optional[str] = None) -> None:
    """Draw one board on ``ax``: dark head, blue body fading to the tail, orange apple."""
    n: int = obs["board_size"]  # type: ignore[assignment]
    ax.imshow(board_image(obs), interpolation="nearest")
    if n <= 16:  # cell outlines only where they stay readable
        ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
        ax.grid(which="minor", color=GRID_LINE, linewidth=1)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=10, color=TEXT)


def show_frames(
    frames: Sequence[Observation],
    indices: Sequence[int],
    suptitle: Optional[str] = None,
    size: float = 2.6,
) -> plt.Figure:
    """Side-by-side snapshots of a recorded game at the given step indices."""
    fig, axes = plt.subplots(1, len(indices), figsize=(size * len(indices), size + 0.5))
    axes = np.atleast_1d(axes)
    for ax, i in zip(axes, indices):
        obs = frames[i]
        draw_board(ax, obs, f"step {i}, length {len(obs['snake'])}")  # type: ignore[arg-type]
    if suptitle:
        fig.suptitle(suptitle, x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout()
    return fig


def animate_game(
    frames: Sequence[Observation], every: int = 1, interval: int = 60, size: float = 3.2
) -> animation.FuncAnimation:
    """Animation of a recorded game (every ``every``-th frame, always ending on the last)."""
    idx: List[int] = list(range(0, len(frames), every))
    if idx[-1] != len(frames) - 1:
        idx.append(len(frames) - 1)
    fig, ax = plt.subplots(figsize=(size, size + 0.3))
    draw_board(ax, frames[0])
    image = ax.images[0]
    title = ax.set_title("", fontsize=10, color=TEXT)

    def update(k: int):
        obs = frames[idx[k]]
        image.set_data(board_image(obs))
        title.set_text(f"step {idx[k]}, length {len(obs['snake'])}")  # type: ignore[arg-type]
        return image, title

    anim = animation.FuncAnimation(fig, update, frames=len(idx), interval=interval, blit=False)
    plt.close(fig)
    return anim
