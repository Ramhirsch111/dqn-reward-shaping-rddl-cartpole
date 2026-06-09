"""
Q-Network: two-hidden-layer MLP mapping a state vector to per-action Q-values.

Architecture:
    Linear(state_dim, hidden_dim) -> ReLU
    Linear(hidden_dim, hidden_dim) -> ReLU
    Linear(hidden_dim, action_dim)

Input  shape: (batch_size, state_dim)
Output shape: (batch_size, action_dim)
"""
import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """Two-hidden-layer MLP Q-network."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: State tensor of shape (batch_size, state_dim).
        Returns:
            Q-values tensor of shape (batch_size, action_dim).
        """
        return self.net(x)
