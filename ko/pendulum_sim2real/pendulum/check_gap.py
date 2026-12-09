"""my_gap.py 의 맞게 채웠는지 확인 (시뮬레이터를 켜지 않음).

    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/check_gap.py
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import my_gap  # noqa: E402

print("지금 적힌 값")
print(f"  지연 {my_gap.DELAY_MS} ms · 가속 {my_gap.ACCEL_GAIN} · 점성 마찰 {my_gap.VISCOUS} · 쿨롱 마찰 {my_gap.COULOMB} · 센서 {my_gap.SENSOR_MODEL}")

print("delayed_command (지연된 명령 고르기)")
history = torch.arange(48.0).repeat(3, 1) + torch.tensor([[0.0], [100.0], [200.0]])      # 진자 3대. k 칸 전의 명령 = k (+100, +200)
rows, steps = torch.arange(3), torch.tensor([0, 5, 28])
got = my_gap.delayed_command(history, rows, steps)
want = torch.tensor([0.0, 105.0, 228.0])
if torch.equal(got, history[:, 0]) and not torch.equal(got, want):
    print("  아직 채우지 않음 (지금 명령을 그대로 줌) — 지연이 0 이면 이대로도 됨")
else:
    for i in range(3):
        print(f"  {'맞음' if got[i] == want[i] else '틀림'}  진자 {i}: {int(steps[i])}칸 전의 명령 = 내 값 {got[i]:.0f}   기대한 값 {want[i]:.0f}")

print("encoder (센서가 읽는 각도)")
step = 2.0 * math.pi / 4096
theta = torch.linspace(-3.0, 3.0, 20000)
quiet = my_gap.encoder(theta, step, 0.0)
noisy = my_gap.encoder(theta, step, 0.004)
if torch.equal(quiet, theta):
    print("  아직 채우지 않음 (참 각도를 그대로 줌)")
else:
    on_grid = float(((quiet / step) - torch.round(quiet / step)).abs().max()) < 1e-3
    close = float((quiet - theta).abs().max()) <= step / 2 + 1e-6
    spread = float((noisy - quiet).std())
    print(f"  {'맞음' if on_grid and close else '틀림'}  눈금에 맞춰 반올림: 눈금 위의 값 {'임' if on_grid else '아님'} · 참값과의 차이 {'눈금 반 칸 이내' if close else '너무 큼'}")
    print(f"  {'맞음' if 0.003 < spread < 0.005 else '틀림'}  잡음: 표준편차 {spread:.4f} rad   기대한 값 0.0040")
