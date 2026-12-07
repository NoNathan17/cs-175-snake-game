# Maximizing Snake Game Performance Using Reinforcement Learning

This project will explore training a reinforcement-learning agent to maximize
its length in Snake. The work is split between two contributors: Nathan will
build and test the Snake environment, game mechanics, and state representation;
Amanda will implement the DQN agent, experience replay, training, and evaluation.

## Planned project layout

- `snake/` — custom Snake environment and game logic (to be implemented).
- `agent/` — DQN, experience replay, and training/evaluation code (to be
  implemented).
- `tests/` — automated tests for the environment and agent.

The directories are intentionally just a starting structure; no game, agent,
or training code has been added yet.

## Development setup

Python 3.9 or newer is recommended. From the project root, create and activate
a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate it with:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the current development dependency:

```bash
python -m pip install -r requirements.txt
```

Verify the setup by checking the test runner and importing the project packages:

```bash
python -m pytest --version
python -c "import snake, agent; print('Project packages import successfully')"
```

`pytest` is included for tests as they are added. Game and machine-learning
dependencies will be chosen when those parts of the project are implemented.
