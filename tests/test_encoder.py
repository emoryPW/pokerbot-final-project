"""Tests for state encoding and illegal actions."""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bot import DQNBot
from encoder import StateEncoder
from env import CALL, FOLD, RAISE, LimitPokerEnv


def initial_request(game):
    env = LimitPokerEnv(game)
    env.reset({"seed": 7, "button": 0})
    pid = env.current_player
    request = env._get_obs(pid)[pid]
    request["stage"] = "play"
    return env, request


@pytest.mark.parametrize("game,expected_dim", [
    ("leduc", 83),
    ("limit_holdem", 469),
])
def test_state_dimension(game, expected_dim):
    encoder = StateEncoder(game)
    _, request = initial_request(game)
    state = encoder.encode(request)

    assert encoder.state_dim == expected_dim
    assert state.shape == (expected_dim,)
    assert state.dtype == np.float32
    assert np.isfinite(state).all()


@pytest.mark.parametrize("game", ["leduc", "limit_holdem"])
def test_state_encoder_no_hidden_cards(game):
    env, request = initial_request(game)
    pid = request["your_id"]
    other_pid = 1 - pid
    encoder = StateEncoder(game)
    state_before = encoder.encode(request)

    # Change only the opponent's hidden cards. The observation should not change.
    excluded = set(env.hole_cards[pid] + env.hole_cards[other_pid] + env.board)
    alternatives = [c for c in env.cfg["deck"] if c not in excluded]
    env.hole_cards[other_pid] = alternatives[:env.cfg["num_hole"]]

    next_request = env._get_obs(pid)[pid]
    state_after = encoder.encode(next_request)

    assert request["hole_cards"] == next_request["hole_cards"]
    assert "opponent_hole_cards" not in next_request
    np.testing.assert_array_equal(state_before, state_after)


@pytest.mark.parametrize("game", ["leduc", "limit_holdem"])
def test_legal_action_mask(game):
    _, request = initial_request(game)
    encoder = StateEncoder(game)
    mask = StateEncoder.legal_mask(request)

    expected = np.array([a in request["legal_actions"] for a in (FOLD, CALL, RAISE)])
    assert mask.dtype == bool
    np.testing.assert_array_equal(mask, expected)
    np.testing.assert_array_equal(encoder.encode(request)[-3:], expected)

    # A restricted request should mark only CALL as available.
    restricted = dict(request, legal_actions=[CALL])
    np.testing.assert_array_equal(StateEncoder.legal_mask(restricted), [False, True, False])


def test_state_encoding_deterministic():
    encoder = StateEncoder("leduc")
    _, request = initial_request("leduc")

    first = encoder.encode(request)
    second = encoder.encode(request)
    np.testing.assert_array_equal(first, second)

    changed_request = dict(request, pot=request["pot"] + 2)
    assert not np.array_equal(first, encoder.encode(changed_request))


class FixedQNet(torch.nn.Module):
    """Always prefers Fold, even when Fold is illegal."""
    def forward(self, states):
        values = torch.tensor([10.0, 1.0, 5.0], device=states.device)
        return values.unsqueeze(0).expand(states.shape[0], -1)


def test_dqn_never_selects_illegal_action():
    env, request = initial_request("leduc")
    # At the start of Leduc, folding is illegal, so only CALL or RAISE.
    assert request["legal_actions"] == [CALL, RAISE]

    bot = DQNBot(game="leduc", q_net=FixedQNet(), epsilon=0.0, train=False)
    assert bot.handle_request(request) == RAISE  # Fold has higher Q, but is illegal.

    # With full exploration, the bot must still choose a legal action.
    explorer = DQNBot(game="leduc", q_net=FixedQNet(), epsilon=1.0, train=True)
    for _ in range(100):
        assert explorer.handle_request(request) in request["legal_actions"]

    # After reaching the raise cap, RAISE becomes illegal.
    for _ in range(2):
        env.step({"player": env.current_player, "action": RAISE})
    pid = env.current_player
    capped_request = env._get_obs(pid)[pid]
    capped_request["stage"] = "play"
    assert RAISE not in capped_request["legal_actions"]
    assert bot.handle_request(capped_request) in capped_request["legal_actions"]