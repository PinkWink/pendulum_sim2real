"""측정 ①의 풀이: 실물의 자유진동 기록에 가장 잘 맞는 마찰 값을 내 시뮬레이션에서 찾음.

마찰 배율의 후보를 진자마다 다르게 넣고(점성 x 쿨롱 = 15 x 15 = 225대), 실물과 똑같이 들어 올렸다 놓음.
실물의 기록과 가장 비슷하게 흔들린 진자의 값이 답임.

    cd ~/PinkLAB/IsaacLab
    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/fit_swing.py --headless
    옵션: --real 파일.csv (기본: ../real/swing_real.csv)  --low 0.5 --high 4.0 (찾아볼 배율의 범위)

결과: 가장 잘 맞는 값을 출력하고, 겹쳐 그린 그림을 pendulum/fit_swing.png 로 저장함.
"""
import argparse
import math
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--real", default=None, help="실물의 자유진동 기록 (measure_swing.py 의 결과)")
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
start = math.radians(real[:20, 1].mean())            # 실물을 놓은 각도

N = 15
values = torch.linspace(args.low, args.high, N)
viscous, coulomb = torch.meshgrid(values, values, indexing="ij")
cfg = PendulumEnvCfg()
cfg.seed = 0
cfg.scene.num_envs = N * N
cfg.decimation = 1                                   # 실물의 기록과 같은 간격(1/700초)으로 읽음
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
error = torch.sqrt(((trace - target) ** 2).mean(dim=0))                # 진자마다 실물과의 차이 (RMS) [도]
best = int(error.argmin())
ideal = int(((viscous.reshape(-1) - 1.0).abs() + (coulomb.reshape(-1) - 1.0).abs()).argmin())
print(f"[맞추기] 빨간 진자의 기록: {path}  ({steps}줄, {start * 180 / math.pi:.0f}° 에서 놓음)", flush=True)
print(f"[맞추기] 후보 {N * N}개 (점성 {N} x 쿨롱 {N}, 배율 {args.low} ~ {args.high})", flush=True)
print(f"[맞추기] 지금 내 시뮬레이션에 가까운 후보 (점성 {viscous.reshape(-1)[ideal]:.2f} · 쿨롱 {coulomb.reshape(-1)[ideal]:.2f}): 차이 {error[ideal]:.1f}°", flush=True)
print(f"[맞추기] 가장 잘 맞는 값: 점성 마찰 {viscous.reshape(-1)[best]:.2f}배 · 쿨롱 마찰 {coulomb.reshape(-1)[best]:.2f}배   (차이 {error[best]:.1f}°)", flush=True)
order = error.argsort()[:5]
print("[맞추기] 잘 맞는 순서로 다섯: " + "  ".join(f"({viscous.reshape(-1)[i]:.2f}, {coulomb.reshape(-1)[i]:.2f}) {error[i]:.1f}°" for i in order), flush=True)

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
print(f"[맞추기] 그림: {os.path.join(HERE, 'fit_swing.png')}", flush=True)
env.close()
app.close()
