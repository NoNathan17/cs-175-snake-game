# Maximizing Snake Game Performance Using Reinforcement Learning

Train a DQN agent (PyTorch, written from scratch, no RL or Snake libraries) to
maximize its length in Snake, ideally filling the board across configurable
board sizes.

**GitHub repository:** https://github.com/NoNathan17/cs-175-snake-game

Nathan Ong built the environment and test infrastructure. Amanda Riordan built
the DQN agent, state encoders, training, and evaluation. The proposal,
presentation, report, system design, tuning, and experiments were completed
collaboratively.

**Start with `project.ipynb`** (or `project.html` to read it without running
anything). It loads the trained model and pre-generated results and runs in
under a minute. There is no external dataset: all experience comes from our
own Snake environment.

## Files

Top level

| File | Description |
|---|---|
| `README.md` | This file: project overview, a one-line description of every file, and run commands. |
| `project.ipynb` | Demo notebook: environment, state features, the trained model's decisions, training/tuning results, example games, and findings. |
| `project.html` | `project.ipynb` exported to HTML with every cell's output. |
| `requirements.txt` | Python packages needed to run the code and the notebook. |
| `pytest.ini` | pytest settings: puts `src/` on the import path and points at `src/tests/`. |
| `.gitignore` | Keeps the virtual environment, training outputs (`runs/`) and other local files out of git. |

`models/`

| File | Description |
|---|---|
| `models/dqn_features_8x8.pt` | The final trained DQN (feature encoder, trained on 8x8, inference-only weights, 0.3 MB). |

`results/` (outputs recorded offline that the notebook loads)

| File | Description |
|---|---|
| `results/final_eval/results.csv` | Greedy evaluation of the final model on 3x3, 8x8, 12x12 and 24x24 (one row per board). |
| `results/final_eval/results.json` | Same evaluation results as JSON. |
| `results/final_eval/evaluation.png` | Bar charts of the final evaluation metrics across board sizes. |
| `results/training/1_baseline/metrics.csv` | Per-episode training log (reward, length, steps, epsilon, outcome) for the baseline (gamma 0.95, epsilon decays over 50%). |
| `results/training/1_baseline/config.json` | Hyperparameters and seed of the baseline run. |
| `results/training/2_gamma099/metrics.csv` | Training log with gamma 0.99. |
| `results/training/2_gamma099/config.json` | Hyperparameters of the gamma 0.99 run. |
| `results/training/3_fast_eps/metrics.csv` | Training log with epsilon decaying over the first 20% of episodes. |
| `results/training/3_fast_eps/config.json` | Hyperparameters of the fast-epsilon run. |
| `results/training/4_gamma099_fast_eps/metrics.csv` | Training log with gamma 0.99 and fast epsilon decay. |
| `results/training/4_gamma099_fast_eps/config.json` | Hyperparameters of the gamma 0.99 + fast-epsilon run. |
| `results/training/5_final/metrics.csv` | Training log of the final model (gamma 0.99, fast epsilon, starvation counts as death). |
| `results/training/5_final/config.json` | Hyperparameters and seed of the final model. |
| `results/training/5_final/learning_curves.png` | Reward, length and steps over training for the final model. |
| `results/tuning/greedy_eval.csv` | Greedy evaluations (30 games, 8x8 and 12x12) of the tuning runs, used to pick the final settings. |
| `results/games/8x8_win.gif` | Animation of a full greedy 8x8 game where the agent fills the board. |
| `results/games/8x8_win_snapshots.png` | Snapshots of that winning 8x8 game. |
| `results/games/8x8_endings.png` | Final boards of four 8x8 games: a win, a self-collision, a wall crash and a timeout. |
| `results/games/8x8_endings.csv` | Seed, outcome, length and steps of those four example games. |
| `results/games/8x8_trap_sequence.png` | The last moves of a game where the snake traps itself. |
| `results/games/8x8_loop_sequence.png` | A game where the snake circles safely instead of eating, until it times out. |
| `results/games/12x12_win_snapshots.png` | Snapshots of the 8x8-trained model filling a 12x12 board. |
| `results/games/3x3_feature_fix.csv` | 3x3 results of the same model with the original vs the fixed `tail_ok` feature. |

`src/` (all code we wrote)

| File | Description |
|---|---|
| `src/snake/__init__.py` | Marks the Snake environment package. |
| `src/snake/environment.py` | `SnakeEnv`: square board of any size >= 3 with a Gym-style `reset()` / `step()` interface. |
| `src/agent/__init__.py` | Marks the agent package. |
| `src/agent/config.py` | `DQNConfig`: every hyperparameter in one dataclass, plus project paths. |
| `src/agent/state.py` | State encoders: the 27-value `FeatureEncoder` (works on any board size) and the flattened-board `GridEncoder`. |
| `src/agent/replay_buffer.py` | Fixed-size circular experience replay buffer backed by numpy arrays. |
| `src/agent/dqn_agent.py` | `QNetwork` MLP and `DQNAgent`: epsilon-greedy acting, learning, target network / Double DQN, checkpoints. |
| `src/agent/train.py` | Training loop and CLI: step limit, reward mapping, per-episode CSV log, learning curves, checkpoints. |
| `src/agent/evaluate.py` | Greedy (epsilon = 0) evaluation of checkpoints across board sizes, writing tables and a plot. |
| `src/agent/plotting.py` | Matplotlib figures for learning curves and evaluation results. |
| `src/agent/visualize.py` | Draws boards, snapshot strips and animations of recorded games. |
| `src/agent/make_assets.py` | Re-generates the example games, animation and bug-fix comparison in `results/games/`. |
| `src/tests/__init__.py` | Marks the test package. |
| `src/tests/test_environment.py` | Tests for the Snake environment (movement, eating, collisions, reset). |
| `src/tests/test_agent.py` | Tests for the encoders, replay buffer, agent learning, checkpoints, step limit and training run. |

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
python -m pytest                   # run from the project root
```

Training runs on CPU. On a machine without an NVIDIA GPU, the CPU-only PyTorch
wheel is a much smaller download:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Running the notebook

```bash
jupyter notebook project.ipynb                         # open and run interactively
jupyter nbconvert --to notebook --execute --inplace project.ipynb
jupyter nbconvert --to html project.ipynb              # re-create project.html
```

Run these from the project root; the notebook adds `src/` to the import path.

## Training and evaluation

The scripts are modules inside `src/`, so run them from that folder. Outputs
go to `runs/` in the project root (ignored by git).

```bash
cd src

# Train the 8x8 model (about 25 minutes on a laptop CPU)
python -m agent.train --board-size 8 --episodes 3000 --seed 0

# Evaluate a model on all four boards (3x3, 8x8, 12x12, 24x24), 100 greedy games each
python -m agent.evaluate --checkpoint ../models/dqn_features_8x8.pt

# Re-generate the example games and pictures in results/games/
python -m agent.make_assets
```

More training options:

```bash
python -m agent.train --board-size 12 --episodes 3000 --seed 0           # another board size
python -m agent.train --board-size 8 12 --episodes 4000 --seed 0         # sample sizes per episode
python -m agent.train --board-size 12 --episodes 1000 \
    --init-checkpoint ../models/dqn_features_8x8.pt --epsilon-start 0.1  # fine-tune existing weights
python -m agent.train --board-size 8 --episodes 5000 --encoder grid      # flattened-board encoder
```

Each run writes `metrics.csv`, `learning_curves.png`, `best.pt`, `final.pt` and
`config.json` to `runs/<encoder>_<sizes>_seed<seed>/` (override with
`--out-dir`). Hyperparameter defaults live in `src/agent/config.py`. Common ones
can be overridden on the command line (`--lr`, `--gamma`, `--batch-size`,
`--buffer-size`, `--hidden 256 256`, `--epsilon-start/-end/-decay-fraction`,
`--loss huber|mse`, `--no-target-network`, `--target-update-every`,
`--no-double-dqn`, `--[no-]penalize-timeout`). Run `python -m agent.train
--help` for the full list.

Each process pins PyTorch to one thread. The network is tiny, so extra
threads only add overhead, and this lets several runs share the CPU. Training
is several times slower on a laptop running on battery.

## How it works

**Environment.** `SnakeEnv(board_size, seed)`. `reset()` returns an
observation dict (`board_size`, `snake` head-first, `direction`, `food`,
`score`), and `step(action)` returns `(observation, reward, done, info)`.
Actions are the absolute directions `UP=0`, `RIGHT=1`, `DOWN=2`, `LEFT=3`
(reversing into the neck is a self-collision). The environment gives +1 for
food, −1 for a collision and 0 otherwise, and ends on a collision or a full
board (`info["won"]`).

**Training loop.** `src/agent/train.py` maps the environment's events onto
`reward_food`, `reward_death` and `reward_step` in `DQNConfig` (same
defaults). It also ends an episode after `2 * board_size**2` moves without
eating (a `timeout`). By default (`penalize_timeout = True`) that cut-off is
learned as a death, which stops the greedy policy from settling into safe
endless loops.

**State.** The default `features` encoder gives the same 27 numbers on every
board size, so one network trained on 8x8 plays 3x3 through 24x24. For each
direction it gives immediate danger, the fraction of free cells still
reachable after moving there (flood fill), whether the head can still reach
the tail, and the clear distance in that direction. It also gives the heading,
the apple's direction and offset, and length / board area. `--encoder grid`
swaps in a flattened board that needs one model per board size.

**Agent.** An MLP (27 → 256 → 256 → 4 Q-values) with experience replay,
epsilon-greedy exploration, Huber loss, Adam, and a target network with
Double DQN (both optional).

## Results

The final model (`models/dqn_features_8x8.pt`) was trained only on 8x8 and
evaluated greedily on every board size (100 games; 20 on 24x24):

| Board | Avg length | Avg fill | Max length | Wins | Moves / apple | Avg steps | Ends: wall / self / timeout |
|---|---|---|---|---|---|---|---|
| 3x3 | 8.9 / 9 | 98.7% | 9 | 97% | 2.3 | 14 | 0% / 0% / 3% |
| 8x8 | 55.8 / 64 | 87.1% | 64 | 25% | 13.5 | 710 | 6% / 9% / 60% |
| 12x12 | 101.0 / 144 | 70.1% | 144 | 6% | 24.7 | 2,419 | 17% / 25% / 52% |
| 24x24 | 194.1 / 576 | 33.7% | 558 | 0% | 44.7 | 8,545 | 5% / 85% / 10% |

What mattered while tuning (8x8, greedy average length):
- `gamma` 0.95 → 0.99: 31.9 → 46.5.
- Decaying epsilon over the first 20% of episodes instead of 50%: the same
  result in half the episodes.
- Treating starvation as a death: 49.8 → 57.7.

After training we also fixed a bug in the `tail_ok` feature: it flagged the
board-filling final move as a trap. The fix raised 3x3 wins from 2% to 97% with
the same weights. The table above uses the fixed feature. The model itself was
trained before the fix, so retraining with the command above gives similar but
not identical numbers. The main remaining failure on 8x8 and 12x12 is timeouts:
late in the game the greedy policy sometimes circles safely instead of taking a
risky path to the apple.

## Reproducibility

`--seed` seeds Python, numpy, torch, the replay buffer, the agent's
exploration RNG, and the environment's apple placement. Re-running a command
with the same seed on the same machine reproduces the run.
