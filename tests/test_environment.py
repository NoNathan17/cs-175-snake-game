import pytest

from snake.environment import Action, SnakeEnv


def test_reset_returns_reproducible_initial_observation():
    env = SnakeEnv(board_size=8)
    matching_env = SnakeEnv(board_size=8)
    observation = env.reset(seed=42)
    matching_observation = matching_env.reset(seed=42)

    assert observation == matching_observation
    assert observation["board_size"] == 8
    assert len(observation["snake"]) == 3
    assert observation["direction"] == Action.RIGHT
    assert observation["score"] == 0
    assert observation["food"] not in observation["snake"]


def test_ordinary_move_advances_snake_without_changing_length():
    env = SnakeEnv(board_size=8, seed=0)
    initial_snake = env.snake

    observation, reward, done, info = env.step(Action.RIGHT)

    assert observation["snake"][0] == (initial_snake[0][0], initial_snake[0][1] + 1)
    assert observation["snake"][1] == initial_snake[0]
    assert len(observation["snake"]) == len(initial_snake)
    assert reward == 0
    assert not done
    assert info == {"ate_food": False, "collision": None, "won": False}


def test_eating_food_grows_snake_and_increments_score():
    env = SnakeEnv(board_size=3, seed=7)

    observation, reward, done, info = env.step(Action.UP)

    assert observation["snake"][0] == (0, 2)
    assert len(observation["snake"]) == 4
    assert observation["score"] == 1
    assert observation["food"] not in observation["snake"]
    assert reward == 1
    assert not done
    assert info == {"ate_food": True, "collision": None, "won": False}


@pytest.mark.parametrize(
    ("board_size", "seed", "action", "collision"),
    [
        (3, 0, Action.RIGHT, "wall"),
        (8, 1, Action.LEFT, "self"),
    ],
)
def test_collision_ends_episode_with_penalty(board_size, seed, action, collision):
    env = SnakeEnv(board_size=board_size, seed=seed)
    initial_snake = env.snake

    observation, reward, done, info = env.step(action)

    assert observation["snake"] == initial_snake
    assert reward == -1
    assert done
    assert info == {"ate_food": False, "collision": collision, "won": False}

    with pytest.raises(RuntimeError, match="call reset"):
        env.step(Action.UP)


def test_reset_starts_a_new_episode_after_collision():
    env = SnakeEnv(board_size=8, seed=0)
    env.step(Action.LEFT)

    observation = env.reset(seed=0)
    _, _, done, info = env.step(Action.UP)

    assert observation["score"] == 0
    assert len(observation["snake"]) == 3
    assert not done
    assert info["collision"] is None


@pytest.mark.parametrize("board_size", [0, 1, 2])
def test_board_size_must_be_at_least_three(board_size):
    with pytest.raises(ValueError, match="at least 3"):
        SnakeEnv(board_size=board_size)
