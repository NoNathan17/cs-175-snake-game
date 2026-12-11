"""Evaluate trained DQN checkpoints greedily (epsilon = 0) across board sizes.

Examples:
    # one feature-encoder model on every board size
    python -m agent.evaluate --checkpoint runs/features_8_seed0/best.pt

    # a separate model per board size (needed for the grid encoder)
    python -m agent.evaluate --checkpoint 8=runs/grid_8_seed0/best.pt \
        --checkpoint 12=runs/grid_12_seed0/best.pt --board-sizes 8 12
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from agent.config import RUNS_DIR
from agent.dqn_agent import DQNAgent, set_seed, use_single_thread
from agent.plotting import plot_evaluation
from agent.state import make_encoder
from agent.train import make_env, run_episode


def evaluate_board(agent: DQNAgent, board_size: int, episodes: int, seed: int) -> Dict[str, float]:
    """Run ``episodes`` greedy games on one board size and summarise them."""
    encoder = make_encoder(agent.config.encoder)
    env = make_env(board_size, agent.config, seed)
    cells = board_size * board_size
    results = [run_episode(env, encoder, agent, learn=False, epsilon=0.0) for _ in range(episodes)]
    lengths = np.array([r["length"] for r in results], dtype=float)
    steps = np.array([r["steps"] for r in results], dtype=float)
    apples = float(sum(r["score"] for r in results))  # type: ignore[misc]
    outcomes = Counter(r["outcome"] for r in results)
    return {
        "board_size": board_size,
        "episodes": episodes,
        "max_length": float(lengths.max()),
        "avg_length": float(lengths.mean()),
        "std_length": float(lengths.std()),
        "max_pct_board": 100.0 * lengths.max() / cells,
        "avg_pct_board": 100.0 * lengths.mean() / cells,
        "moves_per_apple": float(steps.sum() / apples) if apples else float("nan"),
        "avg_steps": float(steps.mean()),
        "win_rate": outcomes["won"] / episodes,
        **{f"ended_{k}": outcomes[k] / episodes for k in ("wall", "self", "timeout", "won")},
    }


def parse_checkpoints(specs: Sequence[str], board_sizes: Sequence[int]) -> Dict[int, Path]:
    """Map board size -> checkpoint from ``PATH`` (all sizes) or ``SIZE=PATH`` entries."""
    mapping: Dict[int, Path] = {}
    default: Optional[Path] = None
    for spec in specs:
        size, sep, path = spec.partition("=")
        if sep and size.isdigit():
            mapping[int(size)] = Path(path)
        else:
            default = Path(spec)
    return {n: mapping.get(n, default) for n in board_sizes if mapping.get(n, default)}  # type: ignore[misc]


def evaluate(checkpoints: Dict[int, Path], episodes: int, seed: int,
             out_dir: Path) -> List[Dict[str, float]]:
    """Evaluate every (board size, checkpoint) pair and write results + plot."""
    set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: Dict[Path, DQNAgent] = {}
    rows: List[Dict[str, float]] = []
    for n, path in sorted(checkpoints.items()):
        agent = cache.setdefault(path, DQNAgent.load(path))
        encoder = make_encoder(agent.config.encoder)
        if encoder.size(n) != agent.state_size:
            print(f"skip {n}x{n}: {path} was trained with a {agent.config.encoder} "
                  f"encoder for a different board size")
            continue
        row = evaluate_board(agent, n, episodes, seed + n)
        row["checkpoint"] = str(path)  # type: ignore[assignment]
        rows.append(row)
        print(
            f"{n:2d}x{n:<2d} | avg len {row['avg_length']:7.2f} (max {row['max_length']:.0f}/{n * n}) "
            f"| avg fill {row['avg_pct_board']:5.1f}% (max {row['max_pct_board']:5.1f}%) "
            f"| moves/apple {row['moves_per_apple']:6.1f} | avg steps {row['avg_steps']:8.1f} "
            f"| wins {row['win_rate']:.0%} | wall {row['ended_wall']:.0%} self "
            f"{row['ended_self']:.0%} timeout {row['ended_timeout']:.0%}",
            flush=True,
        )
    if not rows:
        raise SystemExit("nothing evaluated: no checkpoint matched the requested board sizes")
    (out_dir / "results.json").write_text(json.dumps(rows, indent=2))
    with open(out_dir / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    plot_evaluation(rows, out_dir / "evaluation.png",
                    f"Greedy evaluation, {episodes} episodes per board")
    print(f"results written to {out_dir}")
    return rows


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", action="append", required=True,
                   help="PATH (used for every board) or SIZE=PATH; repeatable")
    p.add_argument("--board-sizes", type=int, nargs="+", default=[3, 8, 12, 24])
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out-dir", type=Path, default=RUNS_DIR / "eval")
    args = p.parse_args(argv)
    use_single_thread()
    checkpoints = parse_checkpoints(args.checkpoint, args.board_sizes)
    evaluate(checkpoints, args.episodes, args.seed, args.out_dir)


if __name__ == "__main__":
    main()
