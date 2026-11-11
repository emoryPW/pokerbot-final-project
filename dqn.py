"""DQN: a Q-network, replay buffer, target network, and TD updates."""

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNet(nn.Module):
    """Map state vectors to action Q-values with shape (batch_size, num_actions)"""
    def __init__(self, state_dim, num_actions=3, hidden_sizes=(256, 256)):
            super().__init__()
            layers = []
            width = state_dim
            for size in hidden_sizes:
                layers.extend([nn.Linear(width, size), nn.ReLU()])
                width = size
            layers.append(nn.Linear(width, num_actions))
            self.net = nn.Sequential(*layers)
    
    def forward(self, state):
        return self.net(state)


class ReplayBuffer:
    """A fixed-capacity circular buffer storing transitions
    (state, action, reward, next_state, next_legal_mask, done)
    """
    def __init__(self, capacity, state_dim, num_actions=3):
        self.capacity = capacity
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.next_legal = np.zeros((capacity, num_actions), dtype=bool)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0

    def add(self, state, action, reward, next_state, next_legal, done):
        i = self.position
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.next_legal[i] = next_legal
        self.done[i] = done
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def __len__(self):
        return self.size

    def sample(self, batch_size):
        idx = np.random.randint(self.size, size=batch_size)
        return (self.states[idx], self.actions[idx], self.rewards[idx],
                self.next_states[idx], self.next_legal[idx], self.done[idx])

def trajectory_to_transitions(traj, final_reward):
    """Convert one player's hand trajectory into DQN transitions.

    Intermediate steps receive zero reward and lead to the player's
    next decision. The final step receives the hand's net payoff.
    """
    samples = []

    for i, step in enumerate(traj):
        if i + 1 < len(traj):
            next_step = traj[i + 1]
            samples.append((
                step["state"],
                step["action"],
                0.0,
                next_step["state"],
                next_step["legal_mask"],
                0.0,
            ))
        else:
            samples.append((
                step["state"],
                step["action"],
                float(final_reward),
                np.zeros_like(step["state"]),
                np.zeros_like(step["legal_mask"]),
                1.0,
            ))

    return samples


class DQNLearner:
    """Update an online Q-network using a separate target network
    Copy the online weights to the target network every target_update
    gradient updates
    """
    def __init__(self, q_net, lr=1e-4, gamma=1.0, target_update=1000, device="cpu"):
        self.q_net = q_net
        self.target_net = copy.deepcopy(q_net).to(device)
        self.target_net.eval()
        for parameter in self.target_net.parameters():
            parameter.requires_grad_(False)

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.gamma = gamma
        self.target_update = target_update
        self.device = torch.device(device)
        self.num_updates = 0

    def update(self, batch):
        states, actions, rewards, next_states, next_legal, done = [
            torch.as_tensor(item, device=self.device) for item in batch
        ]

        # Get the Q-value for the action taken in each state.
        chosen_q = self.q_net(states).gather(1, actions[:, None]).squeeze(1)

        # Only consider legal next actions. Once the hand ends, future value is zero.
        with torch.no_grad():
            next_q = self.target_net(next_states).masked_fill(
                ~next_legal, float("-inf")  # Ignore illegal actions.
            ).max(dim=1).values
            next_q = torch.where(done > 0, torch.zeros_like(next_q), next_q)
            target_q = rewards + self.gamma * next_q
        loss = F.mse_loss(chosen_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        self.num_updates += 1
        if self.num_updates % self.target_update == 0:
            self.sync_target()
        return loss.item(), chosen_q.mean().item()

    def sync_target(self):
        self.target_net.load_state_dict(self.q_net.state_dict())