# Maximizing Snake Game Performance Using Reinforcement Learning

A custom Python implementation of Snake that uses a Deep Q-Network (DQN) built
with PyTorch to maximize the snake's length across configurable board sizes.

**GitHub repository:** https://github.com/NoNathan17/cs-175-snake-game

Nathan Ong contributed the Snake environment and test infrastructure. Amanda
Riordan contributed the DQN agent, state encoders, training, and evaluation.
The proposal, presentation, report, system design, tuning, and experiments were
completed collaboratively.

## Structure

| Path | What it is |
|---|---|
| `snake/environment.py` | `SnakeEnv`: square board of any size >= 3, Gym-style `reset()` / `step()` |
| `agent/state.py` | State encoders: `features` (fixed 27-value vector, any board size) and `grid` (flattened board, one network per size) |
| `agent/config.py` | `DQNConfig`: every hyperparameter in one dataclass |
| `agent/replay_buffer.py` | Circular numpy replay buffer |
| `agent/dqn_agent.py` | `QNetwork` MLP and `DQNAgent` (epsilon-greedy, replay, optional target network / Double DQN, checkpoints) |
| `agent/train.py` | Training loop, per-episode CSV log, learning-curve plot |
| `agent/evaluate.py` | Greedy (epsilon = 0) evaluation across board sizes, results table and plot |
| `tests/` | pytest suite for the environment, encoders, buffer, agent and scripts |

## Individual Contributions

### Amanda Riordan

I created the DQN agent and did not need to modify the Snake environment. I tuned
the agent and created the final project notebook. Nathan explained the completed
environment to me so I could begin implementing the agent. Afterward, I shared
my experience training and tuning the agent, the environment behavior, and the
training challenges with Nathan.

The project proposal, final presentation, and final report were completed jointly.
We divided the implementation by responsibility—Nathan focused on the environment
and Amanda focused on the agent—then collaborated on system design, tuning,
experiments, and project documentation.

### Nathan Ong

I primarily contributed to the Snake environment and project infrastructure. I
implemented `SnakeEnv`, including configurable board sizes, observations, wall
and self-collision detection, apple collection, snake growth, win detection,
randomized apple placement, and environment interface and reward behavior.

I also contributed to testing and repository setup. I wrote and maintained tests
for environment initialization, movement, collisions, rewards, apple placement,
growth, and episode termination. I helped maintain the repository documentation
and integrated the environment with the agent, training loop, and evaluation
modules.

Much of the project was collaborative. Amanda developed the primary DQN agent,
state encoders, replay buffer, and training/evaluation logic. We jointly discussed
system design, reward shaping, board configurations, hyperparameters, and
experimental goals, and we worked together on the project proposal, presentation,
report, and analysis of the results.

## Setup

Python 3.9 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest
```

Training runs on CPU; on a machine without an NVIDIA GPU, the CPU-only PyTorch
wheel is a much smaller download:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Environment

`SnakeEnv(board_size, seed)`; `reset()` returns an observation dict
(`board_size`, `snake` head-first, `direction`, `food`, `score`);
`step(action)` returns `(observation, reward, done, info)`. Actions are the
absolute directions `UP=0`, `RIGHT=1`, `DOWN=2`, `LEFT=3` (reversing into the
neck is a self-collision).

- The environment gives +1 for food, -1 for a collision and 0 otherwise.
  The training loop maps those events onto `reward_food`, `reward_death` and
  `reward_step` in `DQNConfig` (same defaults), so rewards can be tuned
  without touching the environment.
- Episodes end on a wall or self collision or a full board (`info["won"]`).
  The training/evaluation loop (`agent/train.py`) also cuts an episode off
  after `2 * board_size**2` moves without eating (`STEP_LIMIT_FACTOR`), so a
  looping agent can't run forever. That cut-off is recorded as a `timeout`.
  By default (`penalize_timeout = True`) it is learned as a death (reward
  `reward_death`, terminal), which stops the greedy policy from settling into
  safe endless loops; `--no-penalize-timeout` treats it as a neutral,
  non-terminal cut-off instead.

## State representation

The default `features` encoder gives the same 27 numbers on every board size,
so one network can be trained on 8x8 and evaluated on 3x3 to 24x24. Per
direction it reports: immediate danger, the fraction of free cells still
reachable after moving there (flood fill), whether the head can still reach the
tail, and the clear distance along that ray; plus the current heading, apple
direction and offset, and snake length / board area. The flood-fill and
tail-reachable features are what let the agent avoid trapping itself once the
snake is long.

`--encoder grid` swaps in a flattened board (head, body and food planes) and
needs a separate model per board size.

## Training

```bash
# 8x8 end-to-end run (start here)
python -m agent.train --board-size 8 --episodes 3000 --seed 0

# Other boards, or several sizes sampled per episode (features encoder only)
python -m agent.train --board-size 12 --episodes 3000 --seed 0
python -m agent.train --board-size 8 12 --episodes 4000 --seed 0

# Fine-tune existing weights on a bigger board
python -m agent.train --board-size 12 --episodes 1000 --init-checkpoint runs/features_8_seed0/best.pt \
    --epsilon-start 0.1 --out-dir runs/features_12_ft

# Grid encoder (one network per board size)
python -m agent.train --board-size 8 --episodes 5000 --encoder grid
```

Each run writes to `runs/<encoder>_<sizes>_seed<seed>/` (override with
`--out-dir`):

- `metrics.csv`: per-episode reward, snake length, score, steps, epsilon,
  mean loss, and how the episode ended (`wall`, `self`, `timeout`, `won`)
- `learning_curves.png`: reward, length and steps with a 100-episode moving average
- `best.pt` (best 100-episode average length) and `final.pt`
- `config.json`: the exact hyperparameters and seed

Hyperparameter defaults live in `agent/config.py`; the common ones can be
overridden on the command line (`--lr`, `--gamma`, `--batch-size`,
`--buffer-size`, `--hidden 256 256`, `--epsilon-start/-end/-decay-fraction`,
`--loss huber|mse`, `--no-target-network`, `--target-update-every`,
`--no-double-dqn`, `--[no-]penalize-timeout`). Run
`python -m agent.train --help` for the full list.

Each process pins PyTorch to one thread: the network is tiny, so extra
threads only add overhead, and it lets several runs share the CPU in
parallel. Training is several times slower on a laptop running on battery.

## Evaluation

```bash
# One features model on all four boards (3x3, 8x8, 12x12, 24x24), 100 greedy games each
python -m agent.evaluate --checkpoint runs/features_8_seed0/best.pt

# Separate models per board size
python -m agent.evaluate --checkpoint 8=runs/grid_8_seed0/best.pt --board-sizes 8
```

Reports, per board size: max and average final length, percent of the board
occupied (max and average), moves per apple, average survival time in steps,
win rate, and how episodes ended. Writes `results.json`, `results.csv` and
`evaluation.png` to `--out-dir` (default `runs/eval`).

## Results so far

One `features` model trained only on 8x8 (`python -m agent.train --board-size 8
--episodes 3000 --seed 0` with the defaults in `agent/config.py`, about 27
minutes on a laptop CPU), evaluated greedily on every board size (100 games;
20 on 24x24):

| Board | Avg length | Avg fill | Max length | Wins | Moves / apple | Avg steps | Ends: wall / self / timeout |
|---|---|---|---|---|---|---|---|
| 3x3 | 8.9 / 9 | 98.7% | 9 | 97% | 2.3 | 14 | 0% / 0% / 3% |
| 8x8 | 55.8 / 64 | 87.1% | 64 | 25% | 13.5 | 710 | 6% / 9% / 60% |
| 12x12 | 101.0 / 144 | 70.1% | 144 | 6% | 24.7 | 2,419 | 17% / 25% / 52% |
| 24x24 | 194.1 / 576 | 33.7% | 558 | 0% | 44.7 | 8,545 | 5% / 85% / 10% |

What mattered while tuning (8x8, greedy average length): `gamma` 0.95 -> 0.99
(31.9 -> 46.5), decaying epsilon over the first 20% of episodes instead of 50%
(same result in half the episodes), and treating starvation as a death
(49.8 -> 57.7). The main remaining failure on 8x8 and 12x12 is timeouts: late
in the game the greedy policy sometimes circles safely instead of taking a
risky path to the apple.

## Reproducibility

`--seed` seeds Python, numpy, torch, the replay buffer, the agent's
exploration RNG, and the environment's apple placement. Re-running a command
with the same seed on the same machine reproduces the run.
