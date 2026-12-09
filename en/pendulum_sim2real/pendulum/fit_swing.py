"""Solving measurement ①: find, in my simulation, the friction values that best fit the free-swing record of the real pendulum.

Each pendulum gets a different candidate friction scale (viscous x Coulomb = 15 x 15 = 225 pendulums) and is lifted and released just like the real pendulum.
The values of the pendulum that swings most like the real record are the answer.

    cd ~/PinkLAB/IsaacLab
    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/fit_swing.py --headless
    Options: --real FILE.csv (default: ../real/swing_real.csv)  --low 0.5 --high 4.0 (range of scales to search)

Result: prints the best-fit values and saves the overlaid plot to pendulum/fit_swing.png.
"""
import argparse
import math
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--real", default=None, help="free-swing record of the real pendulum (output of measure_swing.py)")
parser.add_argument("--low", type=float, default=0.5)
parser.add_argument("--high", type=float, default=4.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pendulum_env import PendulumEnv, PendulumEnvCfg  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
path = args.real or os.path.join(os.path.dirname(HERE), "real", "swing_real.csv")
real = np.loadtxt(path, delimiter=",", skiprows=1)
steps = len(real)
start = math.radians(real[:20, 1].mean())            # the angle the real pendulum was released from

N = 15
values = torch.linspace(args.low, args.high, N)
viscous, coulomb = torch.meshgrid(values, values, indexing="ij")
cfg = PendulumEnvCfg()
cfg.seed = 0
cfg.scene.num_envs = N * N
cfg.decimation = 1                                   # read at the same interval as the real record (1/700 s)
cfg.sim.render_interval = 12
cfg.episode_length_s = 3600.0
cfg.start_hanging = True
env = PendulumEnv(cfg)
env.reset()
env.viscous_scale[:] = viscous.reshape(-1).to(env.device)
env.coulomb_scale[:] = coulomb.reshape(-1).to(env.device)
position = torch.zeros(N * N, 2, device=env.device)
position[:, env.pendulum] = start
env.robot.write_joint_state_to_sim(position, torch.zeros_like(position))
zero = torch.zeros(N * N, 1, device=env.device)
trace = torch.zeros(steps, N * N, device=env.device)
with torch.inference_mode():
    for step in range(steps):
        env.step(zero)
        hang = env.robot.data.joint_pos[:, env.pendulum]
        trace[step] = torch.rad2deg(torch.atan2(torch.sin(hang), torch.cos(hang)))
target = torch.tensor(real[:, 1], dtype=torch.float32, device=env.device).unsqueeze(1)
error = torch.sqrt(((trace - target) ** 2).mean(dim=0))                # each pendulum's difference from the real pendulum (RMS) [deg]
best = int(error.argmin())
ideal = int(((viscous.reshape(-1) - 1.0).abs() + (coulomb.reshape(-1) - 1.0).abs()).argmin())
print(f"[fit] red pendulum record: {path}  ({steps} rows, released from {start * 180 / math.pi:.0f}°)", flush=True)
print(f"[fit] {N * N} candidates (viscous {N} x Coulomb {N}, scale {args.low} ~ {args.high})", flush=True)
print(f"[fit] candidate closest to my simulation now (viscous {viscous.reshape(-1)[ideal]:.2f} · Coulomb {coulomb.reshape(-1)[ideal]:.2f}): difference {error[ideal]:.1f}°", flush=True)
print(f"[fit] best fit: viscous friction {viscous.reshape(-1)[best]:.2f}x · Coulomb friction {coulomb.reshape(-1)[best]:.2f}x   (difference {error[best]:.1f}°)", flush=True)
order = error.argsort()[:5]
print("[fit] top five by fit: " + "  ".join(f"({viscous.reshape(-1)[i]:.2f}, {coulomb.reshape(-1)[i]:.2f}) {error[i]:.1f}°" for i in order), flush=True)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
t = real[:, 0]
fig, ax = plt.subplots(figsize=(11, 4.2), dpi=120)
ax.plot(t, real[:, 1], color="#E03131", lw=2.2, label="red pendulum")
ax.plot(t, trace[:, ideal].cpu().numpy(), color="#8A94A6", lw=1.4, label=f"my sim now ({viscous.reshape(-1)[ideal]:.2f}, {coulomb.reshape(-1)[ideal]:.2f})")
ax.plot(t, trace[:, best].cpu().numpy(), color="#0052CC", lw=1.4, ls="--", label=f"best fit ({viscous.reshape(-1)[best]:.2f}, {coulomb.reshape(-1)[best]:.2f})")
ax.set_xlabel("time [s]"); ax.set_ylabel("pendulum angle [deg], 0 = hanging"); ax.grid(alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fit_swing.png"))
print(f"[fit] plot: {os.path.join(HERE, 'fit_swing.png')}", flush=True)
env.close()
app.close()
