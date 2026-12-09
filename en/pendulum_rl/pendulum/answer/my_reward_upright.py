"""Filled in: only the upright score. Energy is still 0."""
import torch

PENDULUM_INERTIA = 3.258e-05
GRAVITY_TORQUE = 0.00694 * 9.81 * 0.05585


def upright_score(theta: torch.Tensor) -> torch.Tensor:
    return (1.0 + torch.cos(theta)) / 2.0


def energy(theta: torch.Tensor, speed: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(theta)
