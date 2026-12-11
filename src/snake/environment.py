"""A small, dependency-free Snake environment for reinforcement learning."""

import random
from enum import IntEnum
from typing import Dict, Optional, Tuple


Position = Tuple[int, int]
Observation = Dict[str, object]


class Action(IntEnum):
    """Cardinal movement actions, in a stable order for agent implementations."""

    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3


_MOVEMENTS = {
    Action.UP: (-1, 0),
    Action.RIGHT: (0, 1),
    Action.DOWN: (1, 0),
    Action.LEFT: (0, -1),
}


class SnakeEnv:
    """Grid-based Snake with a Gym-like reset/step interface and no Gym dependency."""

    def __init__(self, board_size: int = 8, seed: Optional[int] = None) -> None:
        if isinstance(board_size, bool) or not isinstance(board_size, int):
            raise TypeError("board_size must be an integer")
        if board_size < 3:
            raise ValueError("board_size must be at least 3")

        self.board_size = board_size
        self._random = random.Random(seed)
        self._snake = []  # Head first.
        self._direction = Action.RIGHT
        self._food = None
        self._score = 0
        self._done = False
        self.reset()

    def reset(self, seed: Optional[int] = None) -> Observation:
        """Start a new game and return its initial observation."""
        if seed is not None:
            self._random.seed(seed)

        middle_row = self.board_size // 2
        head_column = min(self.board_size - 1, max(2, self.board_size // 2))
        self._snake = [
            (middle_row, head_column),
            (middle_row, head_column - 1),
            (middle_row, head_column - 2),
        ]
        self._direction = Action.RIGHT
        self._score = 0
        self._done = False
        self._food = self._place_food()
        return self._observation()

    def step(
        self, action: Action
    ) -> Tuple[Observation, float, bool, Dict[str, object]]:
        """Advance one cell; return observation, reward, done, and diagnostic info.

        Rewards are +1 for eating food, -1 for a wall/self collision, and 0
        otherwise. A full board ends the episode as a win.
        """
        if self._done:
            raise RuntimeError("step() called after the episode ended; call reset()")

        try:
            next_action = Action(action)
        except (TypeError, ValueError):
            raise ValueError("action must be one of Action.UP, RIGHT, DOWN, or LEFT")

        row_delta, column_delta = _MOVEMENTS[next_action]
        head_row, head_column = self._snake[0]
        next_head = (head_row + row_delta, head_column + column_delta)

        collision = None
        row, column = next_head
        if not (0 <= row < self.board_size and 0 <= column < self.board_size):
            collision = "wall"

        ate_food = next_head == self._food
        body_to_check = self._snake if ate_food else self._snake[:-1]
        if collision is None and next_head in body_to_check:
            collision = "self"

        if collision is not None:
            self._done = True
            return self._observation(), -1.0, True, {
                "ate_food": False,
                "collision": collision,
                "won": False,
            }

        self._snake.insert(0, next_head)
        if ate_food:
            self._score += 1
            self._food = self._place_food()
            self._done = self._food is None
        else:
            self._snake.pop()

        self._direction = next_action
        return self._observation(), (1.0 if ate_food else 0.0), self._done, {
            "ate_food": ate_food,
            "collision": None,
            "won": self._done,
        }

    @property
    def score(self) -> int:
        """Number of food items eaten in the current episode."""
        return self._score

    @property
    def snake(self) -> Tuple[Position, ...]:
        """Snake coordinates, ordered from head to tail."""
        return tuple(self._snake)

    @property
    def food(self) -> Optional[Position]:
        """Food coordinate, or None when the snake fills the board."""
        return self._food

    def _place_food(self) -> Optional[Position]:
        occupied = set(self._snake)
        available = [
            (row, column)
            for row in range(self.board_size)
            for column in range(self.board_size)
            if (row, column) not in occupied
        ]
        return self._random.choice(available) if available else None

    def _observation(self) -> Observation:
        return {
            "board_size": self.board_size,
            "snake": tuple(self._snake),
            "direction": self._direction,
            "food": self._food,
            "score": self._score,
        }
