# Maximizing Snake Game Performance Using Reinforcement Learning

Train a DQN agent to maximize its length in Snake. Nathan is building the
environment and tests; Amanda is building the agent and training/evaluation.

## Structure

- `snake/` — Snake environment
- `agent/` — DQN and training code
- `tests/` — automated tests

## Environment

`SnakeEnv` supports configurable square boards. `reset()` starts a game;
`step(action)` returns `(observation, reward, done, info)`. Actions are
`UP=0`, `RIGHT=1`, `DOWN=2`, `LEFT=3`. Rewards are +1 for food, -1 for a
collision, and 0 otherwise.

## Setup

Python 3.9 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "from snake.environment import Action, SnakeEnv; print(SnakeEnv(seed=0).step(Action.RIGHT))"
```
