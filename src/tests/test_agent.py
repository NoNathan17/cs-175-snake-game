import numpy as np
import pytest
import torch

from agent.config import DQNConfig
from agent.dqn_agent import DQNAgent, set_seed
from agent.evaluate import parse_checkpoints
from agent.replay_buffer import ReplayBuffer
from agent.state import FeatureEncoder, GridEncoder, make_encoder
from agent.train import run_episode, shaped_reward, step_limit, train
from snake.environment import Action, SnakeEnv

UP, RIGHT, DOWN, LEFT = Action.UP, Action.RIGHT, Action.DOWN, Action.LEFT


def obs(snake, food, n=8, direction=RIGHT):
    return {"board_size": n, "snake": tuple(snake), "direction": direction, "food": food, "score": 0}


# ----------------------------------------------------------------- encoders
@pytest.mark.parametrize("n", [3, 8, 12, 24])
def test_feature_encoder_size_is_board_independent(n):
    env = SnakeEnv(board_size=n, seed=0)
    vec = FeatureEncoder().encode(env.reset())
    assert vec.shape == (27,) and vec.dtype == np.float32
    assert np.all(np.isfinite(vec))


def test_feature_encoder_danger_and_apple_direction():
    # Head at (0, 2) moving right along the top wall; neck at (0, 1).
    v = FeatureEncoder().encode(obs([(0, 2), (0, 1), (0, 0)], food=(5, 2)))
    danger, heading, apple = v[0:4], v[16:20], v[20:24]
    assert list(danger) == [1, 0, 0, 1]  # wall above, own neck to the left
    assert list(heading) == [0, 1, 0, 0]
    assert list(apple) == [0, 0, 1, 0]  # apple straight down


def test_feature_encoder_detects_dead_end():
    # The only legal move (UP) enters the pocket {(0,1), (0,0)}, walled in by
    # the body, with the tail at (1,4) out of reach: a trap.
    n = 5
    snake = [(1, 1), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2), (0, 3), (0, 4), (1, 4)]
    v = FeatureEncoder().encode(obs(snake, food=(4, 4), n=n, direction=RIGHT))
    danger, space, tail_ok = v[0:4], v[4:8], v[8:12]
    assert list(danger) == [0, 1, 1, 1]
    assert space[UP] == pytest.approx(1 / 15)  # 1 of 15 free cells reachable
    assert tail_ok[UP] == 0


def test_tail_cell_is_not_danger():
    # Tight loop: the head may step onto the tail cell because the tail moves.
    snake = [(1, 1), (1, 2), (2, 2), (2, 1)]
    v = FeatureEncoder().encode(obs(snake, food=(0, 0), n=4, direction=LEFT))
    assert v[DOWN] == 0  # (2,1) is the tail
    assert v[8 + DOWN] == 1  # and the tail stays reachable


def test_grid_encoder_shape_and_planes():
    enc = GridEncoder()
    v = enc.encode(obs([(4, 4), (4, 3), (4, 2)], food=(0, 0)))
    assert v.shape == (enc.size(8),) == (3 * 64 + 4,)
    planes = v[:-4].reshape(3, 8, 8)
    assert planes[0, 4, 4] == 1 and planes[0].sum() == 1
    assert planes[1, 4, 3] > planes[1, 4, 2] > 0
    assert planes[2, 0, 0] == 1


def test_make_encoder_rejects_unknown_name():
    assert isinstance(make_encoder("grid"), GridEncoder)
    with pytest.raises(ValueError):
        make_encoder("pixels")


# ------------------------------------------------------------ replay buffer
def test_replay_buffer_wraps_and_samples():
    buf = ReplayBuffer(capacity=5, state_size=2, seed=0)
    for i in range(8):
        buf.add(np.full(2, i), i % 4, float(i), np.full(2, i + 1), i == 7)
    assert len(buf) == 5
    s, a, r, s2, t = buf.sample(32)
    assert s.shape == (32, 2) and set(r.tolist()) <= {3.0, 4.0, 5.0, 6.0, 7.0}
    assert np.all(s2[:, 0] == s[:, 0] + 1)
    assert np.all(t[r == 7.0] == 1) and np.all(t[r != 7.0] == 0)


# -------------------------------------------------------------------- agent
def small_config(**kw):
    base = dict(hidden_sizes=(32, 32), batch_size=16, learning_starts=16, buffer_size=1000,
                target_update_every=10)
    base.update(kw)
    return DQNConfig(**base)


def test_greedy_action_matches_argmax():
    set_seed(0)
    agent = DQNAgent(27, small_config())
    state = np.random.rand(27).astype(np.float32)
    assert agent.act(state, epsilon=0.0) == int(np.argmax(agent.q_values(state)))


def test_epsilon_schedule_is_linear_then_flat():
    agent = DQNAgent(27, small_config(epsilon_start=1.0, epsilon_end=0.1, epsilon_decay_fraction=0.5))
    assert agent.set_epsilon_for_episode(0, 100) == pytest.approx(1.0)
    assert agent.set_epsilon_for_episode(25, 100) == pytest.approx(0.55)
    assert agent.set_epsilon_for_episode(80, 100) == pytest.approx(0.1)


@pytest.mark.parametrize("target", [True, False])
def test_learning_fits_terminal_targets(target):
    # One terminal transition with reward -1: Q(s, a) must move toward -1 (no bootstrap).
    set_seed(0)
    agent = DQNAgent(4, small_config(use_target_network=target, lr=1e-2))
    s = np.array([1, 0, 0, 0], np.float32)
    for _ in range(20):
        agent.remember(s, 2, -1.0, s, terminal=True)
    for _ in range(200):
        agent.learn()
    assert agent.q_values(s)[2] == pytest.approx(-1.0, abs=0.05)


def test_non_terminal_target_bootstraps():
    # Self-loop with reward 1 and gamma 0.5 has fixed point Q = 1 / (1 - 0.5) = 2.
    set_seed(0)
    agent = DQNAgent(4, small_config(gamma=0.5, lr=5e-3, use_target_network=False))
    s = np.array([0, 1, 0, 0], np.float32)
    for _ in range(20):
        agent.remember(s, 0, 1.0, s, terminal=False)
    for _ in range(1500):
        agent.learn()
    assert agent.q_values(s).max() == pytest.approx(2.0, abs=0.15)


def test_checkpoint_round_trip(tmp_path):
    agent = DQNAgent(27, small_config(encoder="features"))
    agent.epsilon = 0.3
    path = tmp_path / "model.pt"
    agent.save(path, extra={"note": "hi"})
    loaded = DQNAgent.load(path)
    state = np.random.rand(27).astype(np.float32)
    assert np.allclose(agent.q_values(state), loaded.q_values(state))
    assert loaded.config == agent.config and loaded.epsilon == 0.3
    assert loaded.extra == {"note": "hi"}
    for p1, p2 in zip(agent.q_net.parameters(), loaded.q_net.parameters()):
        assert torch.equal(p1, p2)


# ------------------------------------------------------------ train / eval
def test_run_episode_without_learning_leaves_buffer_empty():
    agent = DQNAgent(27, small_config())
    result = run_episode(SnakeEnv(6, seed=0), FeatureEncoder(), agent, learn=False, epsilon=1.0)
    assert result["length"] >= 3 and result["steps"] >= 1
    assert agent._buffer is None


def test_short_training_run_writes_outputs(tmp_path):
    agent = train([5], episodes=30, seed=0, config=small_config(), out_dir=tmp_path,
                  log_every=1000, window=10)
    for name in ["metrics.csv", "config.json", "learning_curves.png", "final.pt", "best.pt"]:
        assert (tmp_path / name).exists(), name
    assert agent.grad_steps > 0


def test_parse_checkpoints():
    m = parse_checkpoints(["all.pt", "8=eight.pt"], [3, 8])
    assert str(m[3]) == "all.pt" and str(m[8]) == "eight.pt"
    assert parse_checkpoints(["8=eight.pt"], [3, 8]).keys() == {8}


def test_shaped_reward_uses_config_constants():
    cfg = small_config(reward_food=5.0, reward_death=-3.0, reward_step=-0.1)
    assert shaped_reward({"ate_food": True, "collision": None}, cfg) == 5.0
    assert shaped_reward({"ate_food": False, "collision": "wall"}, cfg) == -3.0
    assert shaped_reward({"ate_food": False, "collision": None}, cfg) == -0.1


class CircleAgent(DQNAgent):
    """Walks a 2x2 square forever without eating."""

    def act(self, state, epsilon=None):
        self._i = getattr(self, "_i", -1) + 1
        return [UP, LEFT, DOWN, RIGHT][self._i % 4]


def test_step_limit_cuts_off_looping_agent():
    # The snake starts at (4,4),(4,3),(4,2) facing right; the loop covers
    # (3,3), (3,4), (4,3), (4,4). Pick a seed whose apple (placed by the
    # reset() inside run_episode) is outside that square.
    loop = {(3, 3), (3, 4), (4, 3), (4, 4)}
    seed = next(s for s in range(100) if SnakeEnv(8, seed=s).reset()["food"] not in loop)
    env = SnakeEnv(8, seed=seed)
    agent = CircleAgent(27, small_config(learning_starts=10_000, penalize_timeout=False))
    result = run_episode(env, FeatureEncoder(), agent, learn=True)
    assert result["outcome"] == "timeout"
    assert result["steps"] == step_limit(8) and result["score"] == 0
    # The cut-off transition is stored as non-terminal so it still bootstraps.
    assert agent.buffer.terminals[: len(agent.buffer)].sum() == 0


def test_penalize_timeout_makes_cutoff_a_terminal_death():
    loop = {(3, 3), (3, 4), (4, 3), (4, 4)}
    seed = next(s for s in range(100) if SnakeEnv(8, seed=s).reset()["food"] not in loop)
    agent = CircleAgent(27, small_config(learning_starts=10_000, penalize_timeout=True))
    result = run_episode(SnakeEnv(8, seed=seed), FeatureEncoder(), agent, learn=True)
    assert result["outcome"] == "timeout" and result["reward"] == -1.0
    last = len(agent.buffer) - 1
    assert agent.buffer.terminals[last] == 1 and agent.buffer.rewards[last] == -1.0
    assert agent.buffer.terminals[:last].sum() == 0


def test_winning_move_is_not_flagged_as_a_trap():
    # Length 8 around the 3x3 perimeter, apple in the centre: moving DOWN from
    # (0,1) fills the board. The tail (0,2) is not adjacent to the centre, but
    # the move wins, so it must look fully safe.
    snake = [(0, 1), (0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2)]
    v = FeatureEncoder().encode(obs(snake, food=(1, 1), n=3, direction=LEFT))
    danger, space, tail_ok = v[0:4], v[4:8], v[8:12]
    assert danger[DOWN] == 0 and space[DOWN] == 1 and tail_ok[DOWN] == 1
