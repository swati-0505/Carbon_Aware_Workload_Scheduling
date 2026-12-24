import numpy as np

from src.scheduling.rl_env import StoppingEnv, encode_state
from src.scheduling.rl_scheduler import train_q


def test_q_learning_returns_finite_normalized_policy():
    ci = 100.0 + 20.0 * np.sin(np.arange(800) / 24.0)
    env = StoppingEnv(ci, slack_hours=24, seed=7)

    q = train_q(env, episodes=100, alpha=0.1, seed=7)

    assert q.shape == (env.n_states, env.n_actions)
    assert np.isfinite(q).all()


def test_rl_state_encoder_is_bounded():
    state = encode_state(0.99, 24, 23)
    assert 0 <= state < StoppingEnv.n_states
