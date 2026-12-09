"""내가 채우는 보상.

upright_score   진자가 선 정도
energy          진자의 에너지

채운 뒤 확인:  ./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/check_reward.py
"""
import torch

PENDULUM_INERTIA = 3.258e-05                    # 축에 대한 진자의 관성 [kg·m²]
GRAVITY_TORQUE = 0.00694 * 9.81 * 0.05585       # 진자 무게 x 중력 x 무게중심까지의 거리 [N·m]


def upright_score(theta: torch.Tensor) -> torch.Tensor:
    """진자가 선 정도.  theta: 진자 각도 [rad], 0 = 똑바로 섬, ±π = 아래로 매달림.

    똑바로 서면 1, 아래로 매달리면 0, 옆으로 누우면 0.5 가 되게 함.
    쓸 수 있는 것: torch.cos(theta)
    """
    # ---------- 여기를 채움: 아래 한 줄을 지우고 식을 적음 ----------
    raise NotImplementedError("my_reward.py 의 upright_score 를 채우세요")
    # -------------------------------------------------------------


def energy(theta: torch.Tensor, speed: torch.Tensor) -> torch.Tensor:
    """진자의 에너지.  theta: 진자 각도 [rad],  speed: 진자 속도 [rad/s].

    서서 멈춘 상태가 0, 매달려 멈춘 상태가 -1 이 되게 맞춘 값.
        운동 에너지 = 0.5 x PENDULUM_INERTIA x speed²
        위치 에너지 = GRAVITY_TORQUE x (cos(theta) - 1)
        에너지 = (운동 에너지 + 위치 에너지) / (2 x GRAVITY_TORQUE)
    """
    # ---------- 여기를 채움: 나중에 아래 한 줄을 지우고 식을 적음 ----------
    return torch.zeros_like(theta)              # 지금은 에너지 항을 쓰지 않음 (늘 0)
    # ---------------------------------------------------------------------
