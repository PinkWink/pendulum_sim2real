"""pendulum_rl 에서 채운 보상 (세운 정도 + 에너지). 여기서는 고치지 않음."""
import torch

PENDULUM_INERTIA = 3.258e-05
GRAVITY_TORQUE = 0.00694 * 9.81 * 0.05585


def upright_score(theta: torch.Tensor) -> torch.Tensor:
    return (1.0 + torch.cos(theta)) / 2.0


def energy(theta: torch.Tensor, speed: torch.Tensor) -> torch.Tensor:
    kinetic = 0.5 * PENDULUM_INERTIA * speed ** 2
    potential = GRAVITY_TORQUE * (torch.cos(theta) - 1.0)
    return (kinetic + potential) / (2.0 * GRAVITY_TORQUE)
