"""The reward I fill in.

upright_score   how upright the pendulum is
energy          energy of the pendulum

Check after filling in:  ./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/check_reward.py
"""
import torch

PENDULUM_INERTIA = 3.258e-05                    # inertia of the pendulum about its axis [kg·m²]
GRAVITY_TORQUE = 0.00694 * 9.81 * 0.05585       # pendulum mass x gravity x distance to the center of mass [N·m]


def upright_score(theta: torch.Tensor) -> torch.Tensor:
    """How upright the pendulum is.  theta: pendulum angle [rad], 0 = upright, ±π = hanging down.

    Make it 1 when upright, 0 when hanging down, and 0.5 when sideways.
    You can use: torch.cos(theta)
    """
    # ---------- fill in here: delete the line below and write the formula ----------
    raise NotImplementedError("Fill in upright_score in my_reward.py")
    # -------------------------------------------------------------


def energy(theta: torch.Tensor, speed: torch.Tensor) -> torch.Tensor:
    """Energy of the pendulum.  theta: pendulum angle [rad],  speed: pendulum speed [rad/s].

    Scaled so that upright at rest is 0 and hanging at rest is -1.
        kinetic energy = 0.5 x PENDULUM_INERTIA x speed²
        potential energy = GRAVITY_TORQUE x (cos(theta) - 1)
        energy = (kinetic energy + potential energy) / (2 x GRAVITY_TORQUE)
    """
    # ---------- fill in here: later, delete the line below and write the formula ----------
    return torch.zeros_like(theta)              # the energy term is not used for now (always 0)
    # ---------------------------------------------------------------------
