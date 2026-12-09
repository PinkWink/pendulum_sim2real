"""Measurement ①: lift the real pendulum by hand, release it, and record it swinging until it stops (free swing).

The arm does not move. The pendulum angle sensor (encoder) value is written every 1/700 s. More friction means it stops sooner.

    cd ~/PinkLAB/IsaacLab
    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/measure_swing.py --headless
    Options: --from 120 (lift angle [deg], from the hanging position)  --seconds 12  --out FILE.csv
"""
import argparse
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--from", dest="start", type=float, default=120.0, help="lift angle [deg] (hanging position = 0)")
parser.add_argument("--seconds", type=float, default=12.0)
parser.add_argument("--out", default=None, help="CSV file to write (default: real/swing_real.csv)")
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
cfg.decimation = 1                       # read once every 1/700 s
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
        hang = math.degrees(math.atan2(-sin, -cos))          # pendulum angle with the hanging position as 0 (sensor value)
        t = (step + 1) / 700.0
        rows.append((t, hang))
        if hang < -3.0:
            last = "below"                                   # not to be fooled by noise: count only when it went below -3° and then came above +3°
        elif hang > 3.0 and last == "below":
            crossings.append(t)
            last = "above"
with open(out, "w") as file:
    file.write("time,pendulum_deg\n")
    file.writelines(f"{t:.5f},{a:.3f}\n" for t, a in rows)
print(f"[measure] lifted the red pendulum {args.start:.0f}°, released it, and recorded for {args.seconds:.0f} s", flush=True)
if len(crossings) >= 3:
    period = (crossings[-1] - crossings[0]) / (len(crossings) - 1)
    print(f"[measure] swings: {len(crossings) - 1} · mean time per swing {period:.3f} s", flush=True)
still = next((t for t, a in rows if all(abs(b) < 1.0 for s, b in rows if s >= t)), None)
if still is not None:
    print(f"[measure] after {still:.1f} s it stays within ±1° (counted as stopped)", flush=True)
print(f"[measure] record: {out}  ({len(rows)} rows)", flush=True)
real.close()
app.close()
