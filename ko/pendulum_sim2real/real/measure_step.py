"""측정 ②: 실물의 팔에 "최대로 가속" 명령을 잠깐 주고, 팔이 언제 · 얼마나 빨리 움직이는지 기록함 (스텝 응답).

팔의 각도는 실물의 센서로는 알 수 없어(모터에 보낸 스텝 수만 셈), 고속 카메라로 찍어 잰 것으로 침. 1/700초마다 적음.

    cd ~/PinkLAB/IsaacLab
    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/measure_step.py --headless
    옵션: --push 0.15 (가속 명령을 주는 시간 [초])  --out 파일.csv

명령: 0.100초에 행동 +1 (팔을 최대로 가속) → --push 초 뒤 행동 -1 (같은 시간 동안 감속) → 0
"""
import argparse
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--push", type=float, default=0.15, help="가속 명령을 주는 시간 [초]")
parser.add_argument("--out", default=None, help="기록할 CSV 파일 (기본: real/step_real.csv)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from real_pendulum import RealPendulum, RealPendulumCfg  # noqa: E402

START = 0.100                            # 명령을 주기 시작하는 때 [초]
out = args.out or os.path.join(HERE, "step_real.csv")
cfg = RealPendulumCfg()
cfg.seed = 0
cfg.scene.num_envs = 1
cfg.decimation = 1
cfg.sim.render_interval = 12
cfg.viewer.eye = (0.55, 0.55, 0.36)
real = RealPendulum(cfg)
real.reset()
rows = []
with torch.inference_mode():
    for step in range(int((START + 2.0 * args.push + 0.3) * 700)):
        t = step / 700.0
        action = 1.0 if START <= t < START + args.push else (-1.0 if START + args.push <= t < START + 2.0 * args.push else 0.0)
        real.step(torch.full((1, 1), action, device=real.device))
        camera = math.degrees(float(real.robot.data.joint_pos[0, real.arm])) + 0.05 * float(torch.randn(1))     # 카메라로 잰 팔 각도
        rows.append(((step + 1) / 700.0, action, camera))
with open(out, "w") as file:
    file.write("time,action,arm_deg\n")
    file.writelines(f"{t:.5f},{u:.0f},{a:.3f}\n" for t, u, a in rows)
moved = next((t for t, u, a in rows if abs(a) > 0.5), None)
print(f"[측정] {START:.3f}초에 행동 +1 을 {args.push:.2f}초 동안 줌", flush=True)
if moved is not None:
    print(f"[측정] 팔이 0.5° 넘게 움직인 때: {moved:.3f}초", flush=True)
print(f"[측정] 팔이 가장 멀리 간 각도: {max(abs(a) for _, _, a in rows):.1f}°", flush=True)
print(f"[측정] 기록: {out}  ({len(rows)}줄)", flush=True)
real.close()
app.close()
