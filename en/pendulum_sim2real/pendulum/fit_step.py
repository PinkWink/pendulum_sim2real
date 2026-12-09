"""Solving measurement ②: find, in my simulation, the delay and acceleration scale that best fit the step-response record of the real pendulum.

Each pendulum gets a different candidate delay and acceleration scale (delay 25 x accel 13 = 325 pendulums) and receives the same command as the real pendulum.
The values of the pendulum whose arm moves most like the real record are the answer.

    cd ~/PinkLAB/IsaacLab
    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/fit_step.py --headless
    Options: --real FILE.csv (default: ../real/step_real.csv)

Result: prints the best-fit values and saves the overlaid plot to pendulum/fit_step.png.
Fill in delayed_command in my_gap.py first, or the delay has no effect.
"""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--real", default=None, help="step-response record of the real pendulum (output of measure_step.py)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pendulum_env import PendulumEnv, PendulumEnvCfg  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
path = args.real or os.path.join(os.path.dirname(HERE), "real", "step_real.csv")
real = np.loadtxt(path, delimiter=",", skiprows=1)
steps = len(real)

delays = torch.arange(0.0, 49.0, 2.0)                    # physics steps: 0, 2, ... 48  (0 ~ 69 ms)
gains = torch.linspace(0.5, 1.1, 13)
delay, gain = torch.meshgrid(delays, gains, indexing="ij")
count = delay.numel()
cfg = PendulumEnvCfg()
cfg.seed = 0
cfg.scene.num_envs = count
cfg.decimation = 1
cfg.sim.render_interval = 12
cfg.episode_length_s = 3600.0
cfg.start_hanging = True
env = PendulumEnv(cfg)
env.reset()
env.delay_steps[:] = delay.reshape(-1).long().to(env.device).clamp(max=47)
env.accel_gain[:] = gain.reshape(-1).to(env.device)
trace = torch.zeros(steps, count, device=env.device)
actions = torch.tensor(real[:, 1], dtype=torch.float32, device=env.device)
with torch.inference_mode():
    for step in range(steps):
        env.step(actions[step].expand(count, 1))
        trace[step] = torch.rad2deg(env.robot.data.joint_pos[:, env.arm])
target = torch.tensor(real[:, 2], dtype=torch.float32, device=env.device).unsqueeze(1)
error = torch.sqrt(((trace - target) ** 2).mean(dim=0))
best = int(error.argmin())
now = int((delay.reshape(-1).float().abs() + (gain.reshape(-1) - 1.0).abs() * 100).argmin())
ms = delay.reshape(-1).float() / 700.0 * 1000.0
print(f"[fit] red pendulum record: {path}  ({steps} rows)", flush=True)
print(f"[fit] {count} candidates (delay {len(delays)} x accel {len(gains)})", flush=True)
print(f"[fit] delay 0 ms · accel 1.00x (my simulation now): difference {error[now]:.2f}°", flush=True)
print(f"[fit] best fit: delay {ms[best]:.0f} ms · accel {gain.reshape(-1)[best]:.2f}x   (difference {error[best]:.2f}°)", flush=True)
order = error.argsort()[:5]
print("[fit] top five by fit: " + "  ".join(f"({ms[i]:.0f} ms, {gain.reshape(-1)[i]:.2f}) {error[i]:.2f}°" for i in order), flush=True)
if torch.allclose(trace[:, :len(gains)], trace[:, -len(gains):]):
    print("[fit] note: changing the delay gives the same result → delayed_command in my_gap.py is not filled in yet", flush=True)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
t = real[:, 0]
fig, ax = plt.subplots(figsize=(11, 4.2), dpi=120)
ax.plot(t, real[:, 2], color="#E03131", lw=2.2, label="red pendulum (camera)")
ax.plot(t, trace[:, now].cpu().numpy(), color="#8A94A6", lw=1.4, label="my sim now (0 ms, 1.00)")
ax.plot(t, trace[:, best].cpu().numpy(), color="#0052CC", lw=1.4, ls="--", label=f"best fit ({ms[best]:.0f} ms, {gain.reshape(-1)[best]:.2f})")
ax2 = ax.twinx(); ax2.step(t, real[:, 1], color="#6B4FBB", lw=1.0, alpha=0.7, where="post"); ax2.set_ylabel("action"); ax2.set_ylim(-1.5, 4.5)
ax.set_xlabel("time [s]"); ax.set_ylabel("arm angle [deg]"); ax.grid(alpha=0.3); ax.legend(loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fit_step.png"))
print(f"[fit] plot: {os.path.join(HERE, 'fit_step.png')}", flush=True)
env.close()
app.close()
