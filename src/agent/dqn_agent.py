"""Deep Q-Network agent (PyTorch, written from scratch)."""

import random
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agent.config import DQNConfig
from agent.replay_buffer import ReplayBuffer

NUM_ACTIONS = 4


def set_seed(seed: int) -> None:
    """Seed Python, numpy and torch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def use_single_thread() -> None:
    """The MLP is tiny: extra torch threads only add overhead (and slow parallel runs)."""
    torch.set_num_threads(1)


class QNetwork(nn.Module):
    """MLP: input -> hidden layers (ReLU) -> one Q-value per action."""

    def __init__(self, input_size: int, hidden_sizes: Sequence[int], num_actions: int = NUM_ACTIONS) -> None:
        super().__init__()
        layers = []
        size = input_size
        for hidden in hidden_sizes:
            layers += [nn.Linear(size, hidden), nn.ReLU()]
            size = hidden
        layers.append(nn.Linear(size, num_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DQNAgent:
    """Epsilon-greedy DQN with experience replay and an optional target network."""

    def __init__(
        self,
        state_size: int,
        config: DQNConfig,
        seed: int = 0,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        self.state_size = state_size
        self.config = config
        self.device = torch.device(device)
        self.q_net = QNetwork(state_size, config.hidden_sizes).to(self.device)
        self.target_net: Optional[QNetwork] = None
        if config.use_target_network:
            self.target_net = QNetwork(state_size, config.hidden_sizes).to(self.device)
            self.target_net.load_state_dict(self.q_net.state_dict())
            self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=config.lr)
        self._buffer: Optional[ReplayBuffer] = None  # allocated on first use
        self._seed = seed
        self.epsilon = config.epsilon_start
        self.extra: Dict[str, Any] = {}
        self.env_steps = 0
        self.grad_steps = 0
        self._rng = random.Random(seed)

    @property
    def buffer(self) -> ReplayBuffer:
        """Replay buffer, created lazily so evaluation never allocates it."""
        if self._buffer is None:
            self._buffer = ReplayBuffer(self.config.buffer_size, self.state_size, seed=self._seed)
        return self._buffer

    # ------------------------------------------------------------------ acting
    def act(self, state: np.ndarray, epsilon: Optional[float] = None) -> int:
        """Pick an action epsilon-greedily (``epsilon=0`` for greedy play)."""
        eps = self.epsilon if epsilon is None else epsilon
        if self._rng.random() < eps:
            return self._rng.randrange(NUM_ACTIONS)
        return int(self.q_values(state).argmax())

    @torch.no_grad()
    def q_values(self, state: np.ndarray) -> np.ndarray:
        """Q-values for a single state."""
        x = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        return self.q_net(x).squeeze(0).cpu().numpy()

    def set_epsilon_for_episode(self, episode: int, total_episodes: int) -> float:
        """Linear decay from epsilon_start to epsilon_end over a fraction of training."""
        c = self.config
        decay_episodes = max(1, int(c.epsilon_decay_fraction * total_episodes))
        frac = min(1.0, episode / decay_episodes)
        self.epsilon = c.epsilon_start + frac * (c.epsilon_end - c.epsilon_start)
        return self.epsilon

    # ---------------------------------------------------------------- learning
    def remember(
        self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, terminal: bool
    ) -> None:
        """Store a transition (``terminal`` is False for time-limit truncation)."""
        self.buffer.add(state, action, reward, next_state, terminal)
        self.env_steps += 1

    def maybe_learn(self) -> Optional[float]:
        """Run a gradient step if the schedule says so; return the loss."""
        c = self.config
        if len(self.buffer) < max(c.learning_starts, c.batch_size):
            return None
        if self.env_steps % c.train_every != 0:
            return None
        return self.learn()

    def learn(self) -> float:
        """One gradient step on a random mini-batch."""
        c = self.config
        states, actions, rewards, next_states, terminals = (
            torch.as_tensor(a, device=self.device) for a in self.buffer.sample(c.batch_size)
        )
        q = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            if self.target_net is None:
                next_q = self.q_net(next_states).max(1).values
            elif c.double_dqn:
                best = self.q_net(next_states).argmax(1, keepdim=True)
                next_q = self.target_net(next_states).gather(1, best).squeeze(1)
            else:
                next_q = self.target_net(next_states).max(1).values
            target = rewards + c.gamma * (1.0 - terminals) * next_q

        loss = F.smooth_l1_loss(q, target) if c.loss == "huber" else F.mse_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        if c.grad_clip:
            nn.utils.clip_grad_norm_(self.q_net.parameters(), c.grad_clip)
        self.optimizer.step()

        self.grad_steps += 1
        if self.target_net is not None and self.grad_steps % c.target_update_every == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        return float(loss.item())

    # ------------------------------------------------------------ checkpoints
    def save(
        self,
        path: Union[str, Path],
        extra: Optional[Dict[str, Any]] = None,
        inference_only: bool = False,
    ) -> None:
        """Save network weights and config, plus optimiser/target state unless ``inference_only``."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data: Dict[str, Any] = {
            "state_size": self.state_size,
            "config": self.config.to_dict(),
            "q_net": self.q_net.state_dict(),
            "epsilon": self.epsilon,
            "env_steps": self.env_steps,
            "grad_steps": self.grad_steps,
            "extra": extra if extra is not None else self.extra,
        }
        if not inference_only:
            data["target_net"] = None if self.target_net is None else self.target_net.state_dict()
            data["optimizer"] = self.optimizer.state_dict()
        torch.save(data, path)

    @classmethod
    def load(
        cls, path: Union[str, Path], device: Union[str, torch.device] = "cpu"
    ) -> "DQNAgent":
        """Restore an agent saved with ``save`` (replay buffer is not saved)."""
        data = torch.load(path, map_location=device, weights_only=False)
        agent = cls(data["state_size"], DQNConfig.from_dict(data["config"]), device=device)
        agent.q_net.load_state_dict(data["q_net"])
        if agent.target_net is not None:
            # Inference-only checkpoints carry no target net: start it from the Q-net.
            agent.target_net.load_state_dict(data.get("target_net") or data["q_net"])
        if data.get("optimizer") is not None:
            agent.optimizer.load_state_dict(data["optimizer"])
        agent.epsilon = data["epsilon"]
        agent.env_steps = data["env_steps"]
        agent.grad_steps = data["grad_steps"]
        agent.extra = data.get("extra", {})
        return agent
