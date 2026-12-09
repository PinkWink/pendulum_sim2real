"""Measurement ②: give the arm of the real pendulum a brief "full acceleration" command and record when and how fast the arm moves (step response).

The real pendulum's sensors cannot give the arm angle (only the steps sent to the motor are counted), so we treat it as measured with a high-speed camera. Written every 1/700 s.

    cd ~/PinkLAB/IsaacLab
    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/measure_step.py --headless
    Options: --push 0.15 (duration of the acceleration command [s])  --out FILE.csv

Command: at 0.100 s action +1 (full arm acceleration) → after --push seconds action -1 (deceleration for the same duration) → 0
"""
import argparse
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--push", type=float, default=0.15, help="duration of the acceleration command [s]")
parser.add_argument("--out", default=None, help="CSV file to write (default: real/step_real.csv)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from real_pendulum import RealPendulum, RealPendulumCfg  # noqa: E402

START = 0.100                            # when the command starts [s]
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
        camera = math.degrees(float(real.robot.data.joint_pos[0, real.arm])) + 0.05 * float(torch.randn(1))     # arm angle measured by the camera
        rows.append(((step + 1) / 700.0, action, camera))
with open(out, "w") as file:
    file.write("time,action,arm_deg\n")
    file.writelines(f"{t:.5f},{u:.0f},{a:.3f}\n" for t, u, a in rows)
moved = next((t for t, u, a in rows if abs(a) > 0.5), None)
print(f"[measure] at {START:.3f} s, action +1 for {args.push:.2f} s", flush=True)
if moved is not None:
    print(f"[measure] arm moved more than 0.5° at: {moved:.3f} s", flush=True)
print(f"[measure] farthest arm angle: {max(abs(a) for _, _, a in rows):.1f}°", flush=True)
print(f"[measure] record: {out}  ({len(rows)} rows)", flush=True)
real.close()
app.close()
