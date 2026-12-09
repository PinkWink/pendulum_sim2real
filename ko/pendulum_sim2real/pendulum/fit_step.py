"""측정 ②의 풀이: 실물의 스텝 응답 기록에 가장 잘 맞는 지연과 가속 배율을 내 시뮬레이션에서 찾음.

지연과 가속 배율의 후보를 진자마다 다르게 넣고(지연 25 x 가속 13 = 325대), 실물과 똑같은 명령을 줌.
실물의 기록과 팔이 가장 비슷하게 움직인 진자의 값이 답임.

    cd ~/PinkLAB/IsaacLab
    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/fit_step.py --headless
    옵션: --real 파일.csv (기본: ../real/step_real.csv)

결과: 가장 잘 맞는 값을 출력하고, 겹쳐 그린 그림을 pendulum/fit_step.png 로 저장함.
먼저 my_gap.py 의 delayed_command 를 채워야 지연이 들어감.
"""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--real", default=None, help="실물의 스텝 응답 기록 (measure_step.py 의 결과)")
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

delays = torch.arange(0.0, 49.0, 2.0)                    # 물리 스텝 수: 0, 2, ... 48  (0 ~ 69 ms)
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
print(f"[맞추기] 빨간 진자의 기록: {path}  ({steps}줄)", flush=True)
print(f"[맞추기] 후보 {count}개 (지연 {len(delays)} x 가속 {len(gains)})", flush=True)
print(f"[맞추기] 지연 0 ms · 가속 1.00배 (지금 내 시뮬레이션): 차이 {error[now]:.2f}°", flush=True)
print(f"[맞추기] 가장 잘 맞는 값: 지연 {ms[best]:.0f} ms · 가속 {gain.reshape(-1)[best]:.2f}배   (차이 {error[best]:.2f}°)", flush=True)
order = error.argsort()[:5]
print("[맞추기] 잘 맞는 순서로 다섯: " + "  ".join(f"({ms[i]:.0f} ms, {gain.reshape(-1)[i]:.2f}) {error[i]:.2f}°" for i in order), flush=True)
if torch.allclose(trace[:, :len(gains)], trace[:, -len(gains):]):
    print("[맞추기] 주의: 지연을 바꿔도 결과가 같음 → my_gap.py 의 delayed_command 를 아직 채우지 않았음", flush=True)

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
print(f"[맞추기] 그림: {os.path.join(HERE, 'fit_step.png')}", flush=True)
env.close()
app.close()
