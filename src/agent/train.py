"""Train a DQN agent on Snake.

Example:
    python -m agent.train --board-size 8 --episodes 3000 --seed 0
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from agent.config import RUNS_DIR, DQNConfig
from agent.dqn_agent import DQNAgent, set_seed, use_single_thread
from agent.plotting import plot_learning_curves
from agent.state import StateEncoder, make_encoder
from snake.environment import Observation, SnakeEnv

CSV_FIELDS = ["episode", "board_size", "reward", "length", "score", "steps", "epsilon",
              "loss", "outcome"]


STEP_LIMIT_FACTOR = 2


def step_limit(board_size: int) -> int:
    """Moves allowed without eating before the episode is cut off (scales with board area)."""
    return STEP_LIMIT_FACTOR * board_size * board_size


def make_env(board_size: int, config: DQNConfig, seed: int) -> SnakeEnv:
    """Create a seeded environment (rewards are remapped in ``shaped_reward``)."""
    return SnakeEnv(board_size, seed=seed)


def shaped_reward(info: Dict[str, object], config: DQNConfig) -> float:
    """Reward from the config's constants, based on what the env reports happened."""
    if info["collision"] is not None:
        return config.reward_death
    if info["ate_food"]:
        return config.reward_food
    return config.reward_step


def run_episode(
    env: SnakeEnv,
    encoder: StateEncoder,
    agent: DQNAgent,
    learn: bool,
    epsilon: Optional[float] = None,
    frames: Optional[List[Observation]] = None,
) -> Dict[str, object]:
    """Play one episode; when ``learn`` is True, store transitions and train.

    The episode is also cut off after ``step_limit(board_size)`` moves without
    eating (outcome ``"timeout"``). With ``config.penalize_timeout`` that
    cut-off is learned as a terminal death; otherwise it is non-terminal and
    the target still bootstraps from the next state. If ``frames`` is a list,
    every observation (initial and after each move) is appended to it.
    """
    obs = env.reset()
    if frames is not None:
        frames.append(obs)
    state = encoder.encode(obs)
    limit = step_limit(env.board_size)
    total_reward, losses, done, info = 0.0, [], False, {}
    steps = steps_since_food = 0
    truncated = False
    while not done:
        action = agent.act(state, epsilon)
        obs, _, done, info = env.step(action)
        if frames is not None:
            frames.append(obs)
        reward = shaped_reward(info, agent.config)
        steps += 1
        steps_since_food = 0 if info["ate_food"] else steps_since_food + 1
        if not done and steps_since_food >= limit:
            done = truncated = True
            if agent.config.penalize_timeout:
                reward = agent.config.reward_death
        next_state = encoder.encode(obs)
        if learn:
            terminal = done and (not truncated or agent.config.penalize_timeout)
            agent.remember(state, action, reward, next_state, terminal=terminal)
            loss = agent.maybe_learn()
            if loss is not None:
                losses.append(loss)
        state = next_state
        total_reward += reward
    if info["won"]:
        outcome = "won"
    elif truncated:
        outcome = "timeout"
    else:
        outcome = str(info["collision"])
    return {
        "reward": total_reward,
        "length": len(env.snake),
        "score": env.score,
        "steps": steps,
        "loss": float(np.mean(losses)) if losses else float("nan"),
        "outcome": outcome,
    }


def train(
    board_sizes: Sequence[int],
    episodes: int,
    seed: int,
    config: DQNConfig,
    out_dir: Path,
    init_checkpoint: Optional[Path] = None,
    log_every: int = 100,
    window: int = 100,
) -> DQNAgent:
    """Train and write metrics.csv, learning_curves.png, best.pt and final.pt to ``out_dir``."""
    set_seed(seed)
    encoder = make_encoder(config.encoder)
    if encoder.board_size_dependent and len(set(board_sizes)) > 1:
        raise ValueError(f"the {encoder.name!r} encoder needs a single board size")
    state_size = encoder.size(board_sizes[0])

    if init_checkpoint is not None:
        agent = DQNAgent.load(init_checkpoint)
        if agent.state_size != state_size:
            raise ValueError("checkpoint input size does not match this encoder/board")
        agent.config = config  # use this run's schedule/rewards, keep the weights
        for group in agent.optimizer.param_groups:
            group["lr"] = config.lr
    else:
        agent = DQNAgent(state_size, config, seed=seed)

    envs = {n: make_env(n, config, seed + 1000 * i) for i, n in enumerate(board_sizes)}
    rng = random.Random(seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    run_info = {"board_sizes": list(board_sizes), "episodes": episodes, "seed": seed,
                "init_checkpoint": str(init_checkpoint) if init_checkpoint else None,
                "config": config.to_dict()}
    (out_dir / "config.json").write_text(json.dumps(run_info, indent=2))

    history: Dict[str, List[float]] = {"reward": [], "length": [], "steps": []}
    best_avg = -float("inf")
    start = time.time()
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for episode in range(1, episodes + 1):
            epsilon = agent.set_epsilon_for_episode(episode - 1, episodes)
            n = rng.choice(list(board_sizes))
            result = run_episode(envs[n], encoder, agent, learn=True)
            writer.writerow({"episode": episode, "board_size": n, "epsilon": round(epsilon, 4),
                             **result})
            for key in history:
                history[key].append(float(result[key]))  # type: ignore[arg-type]

            avg_length = float(np.mean(history["length"][-window:]))
            if episode >= window and avg_length > best_avg:
                best_avg = avg_length
                agent.save(out_dir / "best.pt", extra={"episode": episode, "avg_length": avg_length,
                                                       "board_sizes": list(board_sizes)})
            if episode % log_every == 0 or episode == episodes:
                f.flush()
                print(
                    f"ep {episode:6d} | avg len {avg_length:6.2f} | max len "
                    f"{max(history['length'][-window:]):4.0f} | avg steps "
                    f"{np.mean(history['steps'][-window:]):7.1f} | eps {epsilon:.3f} | "
                    f"{time.time() - start:6.0f}s",
                    flush=True,
                )

    agent.save(out_dir / "final.pt", extra={"episode": episodes, "board_sizes": list(board_sizes)})
    sizes = "/".join(f"{n}x{n}" for n in board_sizes)
    plot_learning_curves(history, out_dir / "learning_curves.png",
                         f"DQN on Snake {sizes} ({config.encoder} encoder, seed {seed})", window)
    print(f"best {window}-episode avg length: {best_avg:.2f}; outputs in {out_dir}")
    return agent


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    d = DQNConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--board-size", type=int, nargs="+", default=[8],
                   help="board size(s); several sizes are sampled per episode (features encoder only)")
    p.add_argument("--episodes", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--encoder", choices=["features", "grid"], default=d.encoder)
    p.add_argument("--out-dir", type=Path, default=None, help="default: runs/<encoder>_<sizes>_seed<seed>")
    p.add_argument("--init-checkpoint", type=Path, default=None, help="continue from these weights")
    p.add_argument("--log-every", type=int, default=100)
    # Hyperparameter overrides (defaults live in agent/config.py)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--gamma", type=float, default=d.gamma)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--buffer-size", type=int, default=d.buffer_size)
    p.add_argument("--hidden", type=int, nargs="+", default=list(d.hidden_sizes))
    p.add_argument("--epsilon-start", type=float, default=d.epsilon_start)
    p.add_argument("--epsilon-end", type=float, default=d.epsilon_end)
    p.add_argument("--epsilon-decay-fraction", type=float, default=d.epsilon_decay_fraction)
    p.add_argument("--loss", choices=["huber", "mse"], default=d.loss)
    p.add_argument("--no-target-network", action="store_true")
    p.add_argument("--target-update-every", type=int, default=d.target_update_every)
    p.add_argument("--no-double-dqn", action="store_true")
    p.add_argument("--penalize-timeout", action=argparse.BooleanOptionalAction, default=d.penalize_timeout,
                   help="treat the starvation step limit as a death (reward_death, terminal)")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    use_single_thread()
    config = DQNConfig(
        hidden_sizes=tuple(args.hidden), lr=args.lr, gamma=args.gamma, batch_size=args.batch_size,
        buffer_size=args.buffer_size, epsilon_start=args.epsilon_start, epsilon_end=args.epsilon_end,
        epsilon_decay_fraction=args.epsilon_decay_fraction, loss=args.loss,
        use_target_network=not args.no_target_network, target_update_every=args.target_update_every,
        double_dqn=not args.no_double_dqn, encoder=args.encoder,
        penalize_timeout=args.penalize_timeout,
    )
    sizes = "-".join(str(n) for n in args.board_size)
    out_dir = args.out_dir or RUNS_DIR / f"{args.encoder}_{sizes}_seed{args.seed}"
    train(args.board_size, args.episodes, args.seed, config, out_dir, args.init_checkpoint, args.log_every)


if __name__ == "__main__":
    main()
