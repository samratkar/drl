"""
Self-contained Modular Reinforcement Learning Core for Lab 5.
Contains:
- ReplayBuffer: Experience replay buffer for breaking temporal autocorrelation.
- QNetwork: Deep Multi-Layer Perceptron approximating Q(s, a).
- DQNAgent: Deep Q-Network agent with target network and epsilon-greedy exploration.
"""

from typing import Tuple, Optional
import random
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

class ReplayBuffer:
    """
    Experience Replay Buffer for off-policy reinforcement learning algorithms (DQN).
    Breaks temporal correlations across consecutive transitions by uniform random sampling.
    """
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool):
        """Appends transition (s, a, r, s', done) to the buffer."""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Uniformly samples a batch of transitions and converts them to PyTorch tensors."""
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)

        state_t = torch.tensor(np.array(state), dtype=torch.float32)
        action_t = torch.tensor(action, dtype=torch.long).unsqueeze(1)
        reward_t = torch.tensor(reward, dtype=torch.float32).unsqueeze(1)
        next_state_t = torch.tensor(np.array(next_state), dtype=torch.float32)
        done_t = torch.tensor(done, dtype=torch.float32).unsqueeze(1)

        return state_t, action_t, reward_t, next_state_t, done_t

    def __len__(self) -> int:
        return len(self.buffer)


class QNetwork(nn.Module):
    """
    Multi-Layer Perceptron (MLP) function approximator for Q(s, a).
    Maps observation state vector s in R^state_dim to Q-values for all discrete actions.
    """
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super(QNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Computes Q(s, a) for all actions."""
        return self.net(state)


class DQNAgent:
    """
    Deep Q-Network (DQN) Agent (Mnih et al., 2015).
    Features:
    - Primary Q-Network and Target Q-Network to avoid moving-target instability.
    - Experience Replay to eliminate sample correlations.
    - Epsilon-greedy exploration schedule with geometric decay.
    """
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.995,
        buffer_capacity: int = 10000,
        batch_size: int = 64,
        target_update_freq: int = 10,
        device: str = "cpu"
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.device = torch.device(device)
        self.steps_done = 0

        # Primary and Target Q-Networks
        self.q_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.memory = ReplayBuffer(capacity=buffer_capacity)

    def select_action(self, state: np.ndarray, evaluate: bool = False) -> int:
        """Selects action via epsilon-greedy policy (or purely greedy if evaluate=True)."""
        if not evaluate and random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        
        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_net(state_tensor)
        return int(torch.argmax(q_values, dim=1).item())

    def update(self) -> Optional[float]:
        """Samples a mini-batch from replay memory and performs one gradient step on Bellman loss."""
        if len(self.memory) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # Current Q-values: Q(s, a; theta)
        current_q = self.q_net(states).gather(1, actions)

        # Target Q-values: r + gamma * max_a' Q(s', a'; theta^-) * (1 - done)
        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(dim=1, keepdim=True)[0]
            target_q = rewards + (1.0 - dones) * self.gamma * max_next_q

        # Smooth L1 / Huber Loss
        loss = F.smooth_l1_loss(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for numerical stability
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.steps_done += 1
        return loss.item()

    def update_epsilon(self):
        """Decays epsilon by decay factor."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def update_target_network(self):
        """Hard update: copies weights from active Q-network to target network."""
        self.target_net.load_state_dict(self.q_net.state_dict())
