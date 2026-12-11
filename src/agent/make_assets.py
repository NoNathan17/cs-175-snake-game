"""Pre-generate the game pictures, animation and small results the notebook shows.

Playing long games takes far longer than the notebook's one-minute budget, so
we run them here once and save the outputs under ``results/``.

    cd src
    python -m agent.make_assets --checkpoint ../models/dqn_features_8x8.pt
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import animation

from agent.config import PROJECT_ROOT
from agent.dqn_agent import DQNAgent, set_seed, use_single_thread
from agent.state import FeatureEncoder, StateEncoder, _flood, _move_outcome
from agent.train import make_env, run_episode
from agent.visualize import animate_game, draw_board, show_frames
from snake.environment import Observation

# Environment seeds picked by surveying greedy games of the final model.
EXAMPLES_8X8 = {"won": 1, "self-collision (trapped)": 21, "wall (already trapped)": 3, "timeout (looping)": 0}
WIN_12X12_SEED = 2


class OldFeatureEncoder(FeatureEncoder):
    """The encoder before our fix: a board-filling move gets ``tail_ok`` from the flood fill."""

    def encode(self, observation: Observation):
        x = super().encode(observation)
        n, snake, food = observation["board_size"], observation["snake"], observation["food"]
        head = snake[0]  # type: ignore[index]
        for i, (d_row, d_col) in enumerate([(-1, 0), (0, 1), (1, 0), (0, -1)]):
            fatal, body = _move_outcome(snake, food, (head[0] + d_row, head[1] + d_col), n)  # type: ignore
            if not fatal and len(body) == n * n:  # type: ignore[operator]
                x[8 + i] = float(_flood(body, n)[1])  # type: ignore[arg-type]
        return x


def play(agent: DQNAgent, board_size: int, seed: int,
         encoder: Optional[StateEncoder] = None) -> Tuple[List[Observation], Dict[str, object]]:
    """One greedy game, recording every frame."""
    frames: List[Observation] = []
    result = run_episode(make_env(board_size, agent.config, seed), encoder or FeatureEncoder(),
                         agent, learn=False, epsilon=0.0, frames=frames)
    return frames, result


def greedy_summary(agent: DQNAgent, board_size: int, episodes: int, encoder: StateEncoder,
                   seed: int = 0) -> Dict[str, float]:
    """Aggregate metrics over ``episodes`` greedy games."""
    env = make_env(board_size, agent.config, seed)
    df = pd.DataFrame([run_episode(env, encoder, agent, learn=False, epsilon=0.0)
                       for _ in range(episodes)])
    return {"games": episodes, "avg length": df["length"].mean(), "max length": df["length"].max(),
            "avg % filled": 100 * df["length"].mean() / board_size ** 2,
            "win rate": (df["outcome"] == "won").mean(),
            "timeout rate": (df["outcome"] == "timeout").mean(),
            "moves per apple": df["steps"].sum() / max(1, df["score"].sum())}


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def make_assets(checkpoint: Path, out_dir: Path) -> None:
    """Write every pre-generated asset to ``out_dir``."""
    use_single_thread()
    set_seed(0)
    out_dir.mkdir(parents=True, exist_ok=True)
    agent = DQNAgent.load(checkpoint)

    # A full winning 8x8 game: animation plus snapshots.
    win_frames, win = play(agent, 8, EXAMPLES_8X8["won"])
    anim = animate_game(win_frames, every=4, interval=90, size=3.0)
    anim.save(out_dir / "8x8_win.gif", writer=animation.PillowWriter(fps=12), dpi=70)
    print("wrote", out_dir / "8x8_win.gif", win)
    n = len(win_frames)
    save(show_frames(win_frames, [0, n // 4, n // 2, 3 * n // 4, n - 1],
                     f"A full greedy 8x8 game (seed {EXAMPLES_8X8['won']})"), out_dir / "8x8_win_snapshots.png")

    # How games end: one example of each outcome.
    games = {name: play(agent, 8, seed) for name, seed in EXAMPLES_8X8.items()}
    fig, axes = plt.subplots(1, len(games), figsize=(12, 3.4))
    rows = []
    for ax, (name, (frames, res)) in zip(axes, games.items()):
        draw_board(ax, frames[-1], f"{name}\nlength {res['length']}, {res['steps']} moves")
        rows.append({"example": name, "seed": EXAMPLES_8X8[name], **res})
    fig.tight_layout()
    save(fig, out_dir / "8x8_endings.png")
    pd.DataFrame(rows).drop(columns=["loss", "reward"]).to_csv(out_dir / "8x8_endings.csv", index=False)

    trap_frames, _ = games["self-collision (trapped)"]
    k = len(trap_frames)
    save(show_frames(trap_frames, [k - 9, k - 6, k - 3, k - 1], "Last moves before the self-collision"),
         out_dir / "8x8_trap_sequence.png")

    loop_frames, _ = games["timeout (looping)"]
    k = len(loop_frames)
    save(show_frames(loop_frames, [k - 120, k - 80, k - 40, k - 1],
                     "The same 2 free cells for 120 moves: circling instead of eating"),
         out_dir / "8x8_loop_sequence.png")

    # Generalisation: a 12x12 win by the 8x8-trained model.
    big_frames, big = play(agent, 12, WIN_12X12_SEED)
    m = len(big_frames)
    save(show_frames(big_frames, [m // 3, 2 * m // 3, m - 1],
                     f"12x12, trained only on 8x8 ({big['outcome']}, {big['steps']} moves)", size=3.0),
         out_dir / "12x12_win_snapshots.png")

    # The final-move feature bug: same weights, old vs fixed encoder on 3x3.
    fix = pd.DataFrame({"old feature": greedy_summary(agent, 3, 100, OldFeatureEncoder()),
                        "fixed feature": greedy_summary(agent, 3, 100, FeatureEncoder())}).T
    fix.to_csv(out_dir / "3x3_feature_fix.csv", index_label="encoder")
    print(fix)


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "models" / "dqn_features_8x8.pt")
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "games")
    args = p.parse_args(argv)
    make_assets(args.checkpoint, args.out_dir)


if __name__ == "__main__":
    main()
