"""State encoders: turn an environment observation into a numeric vector.

Two encoders are provided and are swappable through ``make_encoder``:

* ``FeatureEncoder`` ("features"): a fixed-size vector that does not depend
  on the board size, so a single network can play every board.
* ``GridEncoder`` ("grid"): the flattened board, which needs one network per
  board size.

All direction-indexed features use the ``Action`` order UP, RIGHT, DOWN, LEFT.
"""

from abc import ABC, abstractmethod
from collections import deque
from typing import Dict, List, Sequence, Tuple, Type

import numpy as np

from snake.environment import Action, Observation, Position

DIRECTIONS: Tuple[Tuple[int, int], ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))


class StateEncoder(ABC):
    """Maps an observation dict to a 1-D float32 array."""

    name: str = ""
    #: True when the vector length depends on the board size.
    board_size_dependent: bool = False

    @abstractmethod
    def size(self, board_size: int) -> int:
        """Length of the encoded vector for a given board size."""

    @abstractmethod
    def encode(self, observation: Observation) -> np.ndarray:
        """Encode one observation."""


def _move_outcome(
    snake: Sequence[Position], food: Position, nxt: Position, n: int
) -> Tuple[bool, List[Position]]:
    """Return (is_fatal, body_after_move) for moving the head onto ``nxt``."""
    row, col = nxt
    if not (0 <= row < n and 0 <= col < n):
        return True, []
    eats = nxt == food
    blocking = snake if eats else snake[:-1]
    if nxt in set(blocking):
        return True, []
    body = [nxt, *snake] if eats else [nxt, *snake[:-1]]
    return False, body


def _flood(body: Sequence[Position], n: int) -> Tuple[int, bool]:
    """Count cells reachable from the head, and whether the tail is reachable.

    Every body segment except the tail is an obstacle (the tail moves away on
    the next step, so the head may follow it).
    """
    head, tail = body[0], body[-1]
    blocked = set(body[:-1])
    seen = {head}
    queue = deque([head])
    tail_reachable = False
    while queue:
        row, col = queue.popleft()
        for d_row, d_col in DIRECTIONS:
            cell = (row + d_row, col + d_col)
            if cell in seen or not (0 <= cell[0] < n and 0 <= cell[1] < n):
                continue
            if cell == tail:
                tail_reachable = True
            if cell in blocked:
                continue
            seen.add(cell)
            queue.append(cell)
    return len(seen) - 1, tail_reachable


class FeatureEncoder(StateEncoder):
    """Board-size-independent features (27 values).

    Per direction (x4 each):
      * danger: moving there is immediately fatal
      * free space: fraction of free cells still reachable after the move
      * tail reachable: the head can still reach its tail after the move
        (a reliable sign the snake is not trapping itself)
      * clearance: distance to the nearest wall/body along that ray, / n
    Plus: current direction one-hot (4), apple is up/right/down/left (4),
    apple offset (d_row, d_col) / n (2), and snake length / n^2 (1).
    """

    name = "features"
    board_size_dependent = False

    def size(self, board_size: int) -> int:
        return 27

    def encode(self, observation: Observation) -> np.ndarray:
        n: int = observation["board_size"]  # type: ignore[assignment]
        snake: Tuple[Position, ...] = observation["snake"]  # type: ignore[assignment]
        food = observation["food"]
        direction = int(observation["direction"])  # type: ignore[arg-type]
        head_row, head_col = snake[0]
        body_set = set(snake[:-1])

        danger = np.zeros(4, np.float32)
        space = np.zeros(4, np.float32)
        tail_ok = np.zeros(4, np.float32)
        clearance = np.zeros(4, np.float32)
        for i, (d_row, d_col) in enumerate(DIRECTIONS):
            nxt = (head_row + d_row, head_col + d_col)
            fatal, body = _move_outcome(snake, food, nxt, n)  # type: ignore[arg-type]
            if fatal:
                danger[i] = 1.0
            elif len(body) == n * n:
                # This move fills the board: the game is won, nothing to trap.
                space[i] = tail_ok[i] = 1.0
            else:
                reachable, tail_reachable = _flood(body, n)
                free_cells = n * n - len(body)
                space[i] = min(1.0, reachable / free_cells)
                tail_ok[i] = float(tail_reachable)
            distance = 0
            row, col = nxt
            while 0 <= row < n and 0 <= col < n and (row, col) not in body_set:
                distance += 1
                row, col = row + d_row, col + d_col
            clearance[i] = distance / n

        heading = np.zeros(4, np.float32)
        heading[direction] = 1.0

        apple_dir = np.zeros(4, np.float32)
        offset = np.zeros(2, np.float32)
        if food is not None:
            food_row, food_col = food  # type: ignore[misc]
            apple_dir[Action.UP] = float(food_row < head_row)
            apple_dir[Action.RIGHT] = float(food_col > head_col)
            apple_dir[Action.DOWN] = float(food_row > head_row)
            apple_dir[Action.LEFT] = float(food_col < head_col)
            offset[:] = ((food_row - head_row) / n, (food_col - head_col) / n)

        length = np.array([len(snake) / (n * n)], np.float32)
        return np.concatenate(
            [danger, space, tail_ok, clearance, heading, apple_dir, offset, length]
        )


class GridEncoder(StateEncoder):
    """Flattened board: head plane, body plane, food plane, plus direction.

    The body plane holds values from 1 (neck) down toward 0 (tail) so the
    network can tell which segments will move out of the way first.
    """

    name = "grid"
    board_size_dependent = True

    def size(self, board_size: int) -> int:
        return 3 * board_size * board_size + 4

    def encode(self, observation: Observation) -> np.ndarray:
        n: int = observation["board_size"]  # type: ignore[assignment]
        snake: Tuple[Position, ...] = observation["snake"]  # type: ignore[assignment]
        planes = np.zeros((3, n, n), np.float32)
        head_row, head_col = snake[0]
        planes[0, head_row, head_col] = 1.0
        length = len(snake)
        for i, (row, col) in enumerate(snake[1:], start=1):
            planes[1, row, col] = 1.0 - (i - 1) / length
        food = observation["food"]
        if food is not None:
            planes[2, food[0], food[1]] = 1.0  # type: ignore[index]
        heading = np.zeros(4, np.float32)
        heading[int(observation["direction"])] = 1.0  # type: ignore[arg-type]
        return np.concatenate([planes.ravel(), heading])


ENCODERS: Dict[str, Type[StateEncoder]] = {
    FeatureEncoder.name: FeatureEncoder,
    GridEncoder.name: GridEncoder,
}


def make_encoder(name: str) -> StateEncoder:
    """Build an encoder by name ("features" or "grid")."""
    try:
        return ENCODERS[name]()
    except KeyError:
        raise ValueError(f"unknown encoder {name!r}; choose from {sorted(ENCODERS)}")
