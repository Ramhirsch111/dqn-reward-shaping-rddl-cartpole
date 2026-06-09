"""
Fixed-capacity replay buffer for DQN experience replay.

Stores (state, action, reward, next_state, done) transitions.
Old transitions are discarded once the buffer is full (circular FIFO).
Supports random mini-batch sampling and returns PyTorch tensors ready for training.
"""
import random
from collections import deque
from typing import Tuple

import numpy as np
import torch


class ReplayBuffer:
    """Circular replay buffer with configurable capacity."""

    def __init__(self, capacity: int, device: torch.device) -> None:
        self.capacity = capacity
        self.device = device
        self._buffer: deque = deque(maxlen=capacity)

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Push a single transition onto the buffer."""
        self._buffer.append((state.copy(), int(action), float(reward), next_state.copy(), bool(done)))

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """
        Sample a random mini-batch of transitions.

        Returns:
            states      (batch_size, state_dim)  float32
            actions     (batch_size,)             int64
            rewards     (batch_size,)             float32
            next_states (batch_size, state_dim)  float32
            dones       (batch_size,)             float32  (1.0 = terminal)
        """
        batch = random.sample(self._buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.tensor(np.array(states), dtype=torch.float32, device=self.device),
            torch.tensor(actions, dtype=torch.long, device=self.device),
            torch.tensor(rewards, dtype=torch.float32, device=self.device),
            torch.tensor(np.array(next_states), dtype=torch.float32, device=self.device),
            torch.tensor(dones, dtype=torch.float32, device=self.device),
        )

    def __len__(self) -> int:
        return len(self._buffer)
