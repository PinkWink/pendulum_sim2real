"""학습한 정책을 "실물" 진자에 올려 봄.

실물 진자(real_pendulum)는 안을 볼 수 없음. 행동을 보내고, 센서가 읽은 값을 받을 수만 있음.

    cd ~/PinkLAB/IsaacLab
    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py                      # 창에서 한 대를 계속 봄
    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py --headless --tries 20 --seconds 8      # 20번 해 보고 숫자로
    옵션: --checkpoint 파일 (없으면 가장 최근 학습의 마지막 정책)  --trace 파일.csv (첫 번째 시도의 기록)

"섰다" = 진자가 똑바른 자세의 ±10° 안에 1초 동안 머문 것.
"""
import argparse
import glob
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default=None, help="정책 파일 model_N.pt")
parser.add_argument("--onnx", default=None, help="ONNX 로 내보낸 정책 policy.onnx (주면 --checkpoint 대신 이것을 씀. Isaac Lab 의 학습 코드 없이 실행)")
parser.add_argument("--tries", type=int, default=1, help="해 볼 횟수 (한 번에 나란히 돌림)")
parser.add_argument("--seconds", type=float, default=0.0, help="이 시간만 돌리고 결과를 출력함. 0 이면 창을 닫을 때까지")
parser.add_argument("--trace", default=None, help="첫 번째 시도의 시간 · 각도 · 행동을 이 CSV 파일에 적음")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PENDULUM = os.path.join(os.path.dirname(HERE), "pendulum")
sys.path.insert(0, HERE)
sys.path.insert(0, PENDULUM)
from ppo_cfg import PendulumPpoCfg  # noqa: E402
from real_pendulum import RealPendulum, RealPendulumCfg  # noqa: E402

checkpoint = args.checkpoint
if args.onnx is None and checkpoint is None:
    runs = [r for r in sorted(glob.glob(os.path.join(PENDULUM, "logs", "*"))) if glob.glob(os.path.join(r, "model_*.pt"))]   # 정책이 저장된 폴더만
    assert runs, "저장된 정책이 없습니다. pendulum/train.py 를 먼저 끝까지 실행하세요."
    checkpoint = max(glob.glob(os.path.join(runs[-1], "model_*.pt")), key=os.path.getmtime)
print(f"정책: {args.onnx or checkpoint}", flush=True)

cfg = RealPendulumCfg()
cfg.seed = 0                                # 평가는 늘 같은 seed 로
cfg.scene.num_envs = args.tries
if args.tries == 1:
    cfg.viewer.eye = (0.55, 0.55, 0.36)
real = RealPendulum(cfg)
wrapped = RslRlVecEnvWrapper(real)
if args.onnx:                                        # ONNX: 파일 하나와 onnxruntime 만으로 행동을 계산함
    import onnxruntime
    session = onnxruntime.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])

    def policy(observation):
        action = session.run(["action"], {"obs": observation["policy"].cpu().numpy()})[0]
        return torch.as_tensor(action, device=real.device)
else:
    agent_cfg = PendulumPpoCfg()
    runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(checkpoint)
    policy = runner.get_inference_policy(device=real.device)

step_time = cfg.sim.dt * cfg.decimation
steps = int(args.seconds / step_time) if args.seconds > 0 else None
inside = torch.zeros(args.tries, device=real.device)                 # ±10° 안에 연속으로 머문 스텝 수
stood_at = torch.full((args.tries,), float("nan"), device=real.device)
max_arm = torch.zeros(args.tries, device=real.device)
observation = wrapped.get_observations()
trace = []
step = 0
with torch.inference_mode():
    while app.is_running() and (steps is None or step < steps):
        observation, _, _, _ = wrapped.step(policy(observation))
        step += 1
        if args.trace:
            trace.append((step * step_time, math.degrees(float(real.upright_angle()[0])),
                          math.degrees(float(real.robot.data.joint_pos[0, real.arm])), float(real.action[0])))
        theta = real.upright_angle().abs()
        inside = torch.where(theta < math.radians(10.0), inside + 1, torch.zeros_like(inside))
        just_stood = (inside * step_time >= 1.0) & torch.isnan(stood_at)
        stood_at[just_stood] = step * step_time - 1.0
        max_arm = torch.maximum(max_arm, real.robot.data.joint_pos[:, real.arm].abs())
        if steps is None and step % 58 == 0:
            print(f"[빨간 진자] {step * step_time:5.1f}초   진자 {math.degrees(float(theta[0])):5.1f}° (0 = 섬, 180 = 매달림)"
                  f"   팔 {math.degrees(float(real.robot.data.joint_pos[0, real.arm])):+6.1f}°", flush=True)

if args.trace:
    with open(args.trace, "w") as file:
        file.write("time,pendulum_deg,arm_deg,action\n")
        file.writelines(f"{t:.4f},{p:.2f},{a:.2f},{u:.3f}\n" for t, p, a, u in trace)
    print(f"기록: {args.trace}", flush=True)
if steps is not None:
    stood = ~torch.isnan(stood_at)
    still_up = real.upright_angle().abs() < math.radians(10.0)
    print(f"빨간 진자에 {args.tries}번, 매달린 자세에서 {args.seconds:.0f}초씩 해 봤습니다.", flush=True)
    print(f"  선 횟수: {int(stood.sum())}번 ({100.0 * stood.float().mean():.0f} %)", flush=True)
    if stood.any():
        print(f"  서는 데 걸린 시간: 평균 {stood_at[stood].mean():.2f}초, 가장 느린 것 {stood_at[stood].max():.2f}초", flush=True)
    print(f"  끝날 때 서 있던 횟수: {int(still_up.sum())}번", flush=True)
    print(f"  팔이 가장 멀리 간 각도: 평균 {math.degrees(max_arm.mean()):.0f}°, 최대 {math.degrees(max_arm.max()):.0f}°", flush=True)
real.close()
app.close()
