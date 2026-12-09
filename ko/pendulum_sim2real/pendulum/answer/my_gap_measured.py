"""채운 모습: 측정한 값을 넣은 것. 값은 영상의 PC 에서 잰 결과이고, 각자 잰 값을 씀."""
import torch

# ---------- 지연 ----------
DELAY_MS = (40.0, 40.0)          # 명령이 팔에 닿기까지의 지연 [ms]


def delayed_command(history: torch.Tensor, rows: torch.Tensor, delay_steps: torch.Tensor) -> torch.Tensor:
    """팔에 줄 명령을 고름.

    history      [진자 수, 48]  최근 명령들. history[:, 0] 이 지금 명령, history[:, k] 가 물리 k 번(k/700초) 전의 명령
    rows         [진자 수]      0, 1, 2, ... (진자 번호)
    delay_steps  [진자 수]      진자마다의 지연 (물리 스텝 수)
    돌려줄 값    [진자 수]      진자마다 delay_steps 번 전의 명령
    """
    return history[rows, delay_steps]


# ---------- 측정한 값 ----------
ACCEL_GAIN = (0.8, 0.8)          # 팔 각가속도의 배율. 1 = 명령한 만큼 가속함
VISCOUS = (2.0, 2.0)             # 속도에 비례하는 마찰의 배율
COULOMB = (2.0, 2.0)             # 방향만 따르는 마찰의 배율

# ---------- 센서 ----------
SENSOR_MODEL = False             # True: 실물의 센서처럼 관측을 만듦 (눈금 · 잡음 · 각도의 차이로 구한 속도 · 스텝 수로 센 팔 각도)


def encoder(theta: torch.Tensor, step: float, noise: float) -> torch.Tensor:
    """진자 각도 센서가 읽는 값.

    theta  [진자 수]  진자의 참 각도 [rad]
    step              센서의 눈금 한 칸 [rad]  (한 바퀴 4096칸)
    noise             잡음의 크기 [rad]
    돌려줄 값: theta 를 눈금에 맞춰 반올림하고, 크기 noise 의 잡음을 더한 값
    쓸 수 있는 것: torch.round(x), torch.randn_like(theta)  (평균 0 · 표준편차 1 의 무작위 값)
    """
    return theta                 # 지금은 센서가 완벽함: 참 각도를 그대로 줌  <- 이 줄을 고침
