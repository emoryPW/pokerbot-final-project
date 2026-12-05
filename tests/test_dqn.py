"""Tests for the Q-network, replay buffer, DQN updates, and checkpoints."""

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bot import load_dqn_bot
from dqn import DQNLearner, QNet, ReplayBuffer, trajectory_to_transitions


def test_qnet_output_shape():
    net = QNet(state_dim=83, num_actions=3, hidden_sizes=(16, 16))
    states = torch.zeros((4, 83), dtype=torch.float32)

    q_values = net(states)

    assert q_values.shape == (4, 3)
    assert torch.isfinite(q_values).all()


def test_replay_buffer_add_and_sample():
    buffer = ReplayBuffer(capacity=10, state_dim=4, num_actions=3)
    state = np.array([1, 2, 3, 4], dtype=np.float32)
    next_state = np.array([4, 3, 2, 1], dtype=np.float32)
    next_legal = np.array([False, True, True])

    buffer.add(state, 2, 1.5, next_state, next_legal, 0.0)
    assert len(buffer) == 1

    # With one entry, every sampled transition must equal that entry.
    states, actions, rewards, next_states, masks, dones = buffer.sample(5)
    assert states.shape == (5, 4)
    assert actions.shape == (5,)
    assert masks.shape == (5, 3)
    for i in range(5):
        np.testing.assert_array_equal(states[i], state)
        assert actions[i] == 2
        assert rewards[i] == pytest.approx(1.5)
        np.testing.assert_array_equal(next_states[i], next_state)
        np.testing.assert_array_equal(masks[i], next_legal)
        assert dones[i] == 0.0


def test_replay_buffer_capacity():
    buffer = ReplayBuffer(capacity=3, state_dim=2)
    for i in range(5):
        state = np.array([i, i], dtype=np.float32)
        buffer.add(state, i % 3, float(i), state, [True, True, False], 0.0)

    assert len(buffer) == 3
    assert sorted(buffer.rewards.tolist()) == [2.0, 3.0, 4.0]


def test_trajectory_to_transitions():
    trajectory = [
        {"state": np.array([1, 0], dtype=np.float32),
         "action": 2, "legal_mask": np.array([False, True, True])},
        {"state": np.array([0, 1], dtype=np.float32),
         "action": 1, "legal_mask": np.array([True, True, False])},
    ]

    transitions = trajectory_to_transitions(trajectory, final_reward=3.0)
    assert len(transitions) == 2

    first, last = transitions
    assert first[1] == 2 and first[2] == 0.0 and first[5] == 0.0
    np.testing.assert_array_equal(first[3], trajectory[1]["state"])
    np.testing.assert_array_equal(first[4], trajectory[1]["legal_mask"])

    assert last[1] == 1 and last[2] == 3.0 and last[5] == 1.0
    np.testing.assert_array_equal(last[3], np.zeros(2, dtype=np.float32))
    np.testing.assert_array_equal(last[4], [False, False, False])


def terminal_batch():
    """Small deterministic batch for testing gradient updates."""
    return (
        np.ones((4, 4), dtype=np.float32),
        np.zeros(4, dtype=np.int64),
        np.full(4, 5.0, dtype=np.float32),
        np.zeros((4, 4), dtype=np.float32),
        np.zeros((4, 3), dtype=bool),
        np.ones(4, dtype=np.float32),
    )


def test_dqn_update_changes_weights():
    torch.manual_seed(0)
    net = QNet(state_dim=4, hidden_sizes=(8,))
    learner = DQNLearner(net, lr=0.01, target_update=100)
    before = [p.detach().clone() for p in net.parameters()]

    loss, q_mean = learner.update(terminal_batch())

    assert np.isfinite(loss) and loss >= 0
    assert np.isfinite(q_mean)
    assert learner.num_updates == 1
    assert any(not torch.equal(old, new) for old, new in zip(before, net.parameters()))


def test_target_network_sync():
    torch.manual_seed(0)
    net = QNet(state_dim=4, hidden_sizes=())
    learner = DQNLearner(net, lr=0.01, target_update=2)
    initial_target = [p.detach().clone() for p in learner.target_net.parameters()]

    learner.update(terminal_batch())
    # The online network changed, but the target remains frozen for update 1.
    assert all(torch.equal(old, new) for old, new in
               zip(initial_target, learner.target_net.parameters()))
    assert any(not torch.equal(online, target) for online, target in
               zip(learner.q_net.parameters(), learner.target_net.parameters()))

    learner.update(terminal_batch())
    # Target weights are automatically synchronized at update 2.
    assert learner.num_updates == 2
    assert all(torch.equal(online, target) for online, target in
               zip(learner.q_net.parameters(), learner.target_net.parameters()))


def test_dqn_update_masks_illegal_next_actions():
    net = QNet(state_dim=2, hidden_sizes=())
    learner = DQNLearner(net, gamma=1.0, target_update=100)
    with torch.no_grad():
        learner.q_net.net[-1].weight.zero_()
        learner.q_net.net[-1].bias.zero_()
        learner.target_net.net[-1].weight.zero_()
        learner.target_net.net[-1].bias.copy_(torch.tensor([100.0, 2.0, 1.0]))

    batch = (
        np.zeros((2, 2), dtype=np.float32),
        np.array([0, 0], dtype=np.int64),
        np.array([0.0, 3.0], dtype=np.float32),
        np.zeros((2, 2), dtype=np.float32),
        np.array([[False, True, False], [False, False, False]]),
        np.array([0.0, 1.0], dtype=np.float32),
    )
    loss, _ = learner.update(batch)

    # Sample 1: legal max Q = 2, not illegal Q = 100; loss = 2**2.
    # Sample 2: terminal, so target = reward = 3; loss = 3**2.
    assert loss == pytest.approx((4.0 + 9.0) / 2)


def test_checkpoint_loading(tmp_path):
    torch.manual_seed(0)
    net = QNet(state_dim=83, num_actions=3, hidden_sizes=(16, 16))
    path = tmp_path / "test_checkpoint.pt"
    torch.save({
        "model_state_dict": net.state_dict(),
        "config": {"game": "leduc", "state_dim": 83,
                   "num_actions": 3, "hidden_sizes": [16, 16]},
    }, path)

    bot = load_dqn_bot(path)

    assert bot.game == "leduc"
    assert bot.train is False and bot.epsilon == 0.0
    for original, loaded in zip(net.parameters(), bot.q_net.parameters()):
        assert torch.equal(original, loaded)