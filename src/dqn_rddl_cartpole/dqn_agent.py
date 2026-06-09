"""
DQN Agent: Q-network, target network, epsilon-greedy policy, and training step.

Key design choices:
- Two QNetwork instances: q_net (trained online) and target_net (frozen copy).
- target_net is updated every target_update_freq gradient steps (hard copy).
- Loss: SmoothL1Loss (Huber), which is more robust to outlier TD errors than MSE.
- Optimizer: Adam.
- Gradient clipping (max norm = 10) for numerical stability.
- Epsilon decay is episode-based: decay_epsilon() is called once per completed
  training episode, not once per environment step.
"""
import copy
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .q_network import QNetwork
from .replay_buffer import ReplayBuffer


class DQNAgent:
    """
    Deep Q-Network agent.

    Maintains:
        q_net        — online network, updated by gradient descent.
        target_net   — periodically-synced copy used to compute TD targets.
        replay_buffer — experience replay memory.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int,
        gamma: float,
        learning_rate: float,
        batch_size: int,
        replay_buffer_capacity: int,
        target_update_freq: int,
        epsilon_start: float,
        epsilon_end: float,
        epsilon_decay_episodes: int,
        min_replay_size: int,
        device: torch.device,
    ) -> None:
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.min_replay_size = min_replay_size
        self.device = device

        # Epsilon-greedy schedule: linear decay over epsilon_decay_episodes episodes.
        self.epsilon: float = epsilon_start
        self.epsilon_end: float = epsilon_end
        self._epsilon_decay: float = (epsilon_start - epsilon_end) / max(epsilon_decay_episodes, 1)

        # Networks
        self.q_net = QNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.target_net = copy.deepcopy(self.q_net)
        self.target_net.eval()

        # Optimizer and loss
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=learning_rate)
        # Huber loss: L2 for small errors, L1 for large errors
        self._loss_fn = nn.SmoothL1Loss()

        # Replay buffer
        self.replay_buffer = ReplayBuffer(replay_buffer_capacity, device)

        # Gradient-step counter for triggering target network updates
        self._grad_steps: int = 0

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def sample_action(self, state: np.ndarray, Explore: bool = True) -> int:
        """
        Select an action under epsilon-greedy policy.

        Args:
            state:   Current environment observation as a float32 numpy array.
            Explore: If True, use epsilon-greedy (training).
                     If False, always select the greedy action (evaluation).

        Returns:
            Integer action ID in {0, 1, 2}.
        """
        if Explore and np.random.random() < self.epsilon:
            return int(np.random.randint(self.action_dim))

        state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_net(state_t)
        return int(q_values.argmax(dim=1).item())

    # ------------------------------------------------------------------
    # Experience storage
    # ------------------------------------------------------------------

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Add a (s, a, r, s', done) transition to the replay buffer."""
        self.replay_buffer.add(state, action, reward, next_state, done)

    # ------------------------------------------------------------------
    # Training step
    # ------------------------------------------------------------------

    def update(self) -> Optional[float]:
        """
        Sample a mini-batch and perform one gradient update on the Q-network.

        Skips if the buffer does not yet contain enough transitions.

        Returns:
            Scalar loss value if a gradient step was taken, else None.
        """
        if len(self.replay_buffer) < self.min_replay_size:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        # TD target using the frozen target network
        # y = r  +  gamma * max_a' Q_target(s', a')  *  (1 - done)
        with torch.no_grad():
            next_q_max = self.target_net(next_states).max(dim=1).values
            targets = rewards + self.gamma * next_q_max * (1.0 - dones)

        # Current Q estimates for the executed actions
        current_q = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        loss = self._loss_fn(current_q, targets)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self._grad_steps += 1

        # Hard update: copy Q-network weights into target network every C steps
        if self._grad_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        return float(loss.item())

    # ------------------------------------------------------------------
    # Epsilon schedule (episode-based)
    # ------------------------------------------------------------------

    def decay_epsilon(self) -> None:
        """
        Decay epsilon by one linear step, clamped at epsilon_end.

        Call once per completed training episode.
        """
        self.epsilon = max(self.epsilon_end, self.epsilon - self._epsilon_decay)
