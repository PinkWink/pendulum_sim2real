"""측정 ①: 실물 진자를 손으로 들어 올렸다 놓고, 흔들리다 멈추는 모습을 기록함 (자유진동).

팔은 움직이지 않음. 진자의 각도 센서(엔코더) 값을 1/700초마다 적음. 마찰이 클수록 빨리 멈춤.

    cd ~/PinkLAB/IsaacLab
    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/measure_swing.py --headless
    옵션: --from 120 (들어 올리는 각도 [도], 매달린 자리 기준)  --seconds 12  --out 파일.csv
"""
import argparse
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--from", dest="start", type=float, default=120.0, help="들어 올리는 각도 [도] (매달린 자리 = 0)")
parser.add_argument("--seconds", type=float, default=12.0)
parser.add_argument("--out", default=None, help="기록할 CSV 파일 (기본: real/swing_real.csv)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from real_pendulum import RealPendulum, RealPendulumCfg  # noqa: E402

out = args.out or os.path.join(HERE, "swing_real.csv")
cfg = RealPendulumCfg()
cfg.seed = 0
cfg.scene.num_envs = 1
cfg.decimation = 1                       # 1/700초마다 한 번씩 읽음
cfg.sim.render_interval = 12
cfg.start_angle = math.radians(args.start)
cfg.viewer.eye = (0.55, 0.55, 0.36)
real = RealPendulum(cfg)
real.reset()
zero = torch.zeros(1, 1, device=real.device)
rows, crossings, last = [], [], None
with torch.inference_mode():
    for step in range(int(args.seconds * 700)):
        observation, _, _, _, _ = real.step(zero)
        sin, cos = float(observation["policy"][0, 1]), float(observation["policy"][0, 2])
        hang = math.degrees(math.atan2(-sin, -cos))          # 매달린 자리 = 0 으로 바꾼 진자 각도 (센서 값)
        t = (step + 1) / 700.0
        rows.append((t, hang))
        if hang < -3.0:
            last = "below"                                   # 잡음에 속지 않게: -3° 아래로 갔다가 +3° 위로 올라온 때만 셈
        elif hang > 3.0 and last == "below":
            crossings.append(t)
            last = "above"
with open(out, "w") as file:
    file.write("time,pendulum_deg\n")
    file.writelines(f"{t:.5f},{a:.3f}\n" for t, a in rows)
print(f"[측정] 빨간 진자를 {args.start:.0f}° 들어 올렸다 놓고 {args.seconds:.0f}초 동안 기록함", flush=True)
if len(crossings) >= 3:
    period = (crossings[-1] - crossings[0]) / (len(crossings) - 1)
    print(f"[측정] 흔들린 횟수 {len(crossings) - 1}번 · 한 번 흔들리는 데 평균 {period:.3f}초", flush=True)
still = next((t for t, a in rows if all(abs(b) < 1.0 for s, b in rows if s >= t)), None)
if still is not None:
    print(f"[측정] {still:.1f}초 뒤로는 ±1° 안에 머묾 (멈춘 것으로 봄)", flush=True)
print(f"[측정] 기록: {out}  ({len(rows)}줄)", flush=True)
real.close()
app.close()
