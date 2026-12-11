"""All DQN hyperparameters in one place."""

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

#: Project root (the folder containing src/); training outputs go to RUNS_DIR.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "runs"


@dataclass
class DQNConfig:
    """Hyperparameters for the agent and training loop."""

    # Network
    hidden_sizes: Tuple[int, ...] = (256, 256)
    # Optimisation
    lr: float = 5e-4
    gamma: float = 0.99
    batch_size: int = 64
    loss: str = "huber"  # "huber" or "mse"
    grad_clip: Optional[float] = 10.0
    # Replay
    buffer_size: int = 100_000
    learning_starts: int = 1_000  # transitions collected before learning
    train_every: int = 4  # environment steps per gradient step
    # Exploration: linear decay from start to end over a fraction of episodes
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay_fraction: float = 0.2
    # Target network (optional)
    use_target_network: bool = True
    target_update_every: int = 1_000  # gradient steps between hard updates
    double_dqn: bool = True  # only used with the target network
    # Rewards (the training loop maps env events onto these)
    reward_food: float = 1.0
    reward_death: float = -1.0
    reward_step: float = 0.0
    # Treat hitting the starvation step limit as a death (reward_death, terminal)
    # instead of a neutral, non-terminal timeout. Discourages safe endless loops.
    penalize_timeout: bool = True
    # State representation ("features" or "grid")
    encoder: str = "features"

    def to_dict(self) -> Dict[str, Any]:
        """JSON-friendly dict."""
        data = asdict(self)
        data["hidden_sizes"] = list(self.hidden_sizes)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DQNConfig":
        """Inverse of ``to_dict``; unknown keys are ignored."""
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in known}
        if "hidden_sizes" in kwargs:
            kwargs["hidden_sizes"] = tuple(kwargs["hidden_sizes"])
        return cls(**kwargs)
