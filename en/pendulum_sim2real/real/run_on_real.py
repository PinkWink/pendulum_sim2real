"""Run the trained policy on the "real" pendulum.

You cannot see inside the real pendulum (real_pendulum). You can only send actions and receive the values its sensors read.

    cd ~/PinkLAB/IsaacLab
    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py                      # keep watching one pendulum in a window
    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py --headless --tries 20 --seconds 8      # try 20 times and report numbers
    Options: --checkpoint FILE (default: the last policy of the most recent training)  --trace FILE.csv (record of the first try)

"Stood up" = the pendulum stayed within ±10° of upright for 1 second.
"""
import argparse
import glob
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default=None, help="policy file model_N.pt")
parser.add_argument("--onnx", default=None, help="policy exported to ONNX, policy.onnx (if given, used instead of --checkpoint. Runs without Isaac Lab's training code)")
parser.add_argument("--tries", type=int, default=1, help="number of tries (run side by side at once)")
parser.add_argument("--seconds", type=float, default=0.0, help="run for this long, then print the result. 0 = until the window is closed")
parser.add_argument("--trace", default=None, help="write the time · angles · action of the first try to this CSV file")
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
    runs = [r for r in sorted(glob.glob(os.path.join(PENDULUM, "logs", "*"))) if glob.glob(os.path.join(r, "model_*.pt"))]   # only folders that contain a saved policy
    assert runs, "No saved policy found. Run pendulum/train.py to the end first."
    checkpoint = max(glob.glob(os.path.join(runs[-1], "model_*.pt")), key=os.path.getmtime)
print(f"Policy: {args.onnx or checkpoint}", flush=True)

cfg = RealPendulumCfg()
cfg.seed = 0                                # always evaluate with the same seed
cfg.scene.num_envs = args.tries
if args.tries == 1:
    cfg.viewer.eye = (0.55, 0.55, 0.36)
real = RealPendulum(cfg)
wrapped = RslRlVecEnvWrapper(real)
if args.onnx:                                        # ONNX: computes the action with just one file and onnxruntime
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
inside = torch.zeros(args.tries, device=real.device)                 # consecutive steps spent within ±10°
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
            print(f"[red pendulum] {step * step_time:5.1f} s   pendulum {math.degrees(float(theta[0])):5.1f}° (0 = upright, 180 = hanging)"
                  f"   arm {math.degrees(float(real.robot.data.joint_pos[0, real.arm])):+6.1f}°", flush=True)

if args.trace:
    with open(args.trace, "w") as file:
        file.write("time,pendulum_deg,arm_deg,action\n")
        file.writelines(f"{t:.4f},{p:.2f},{a:.2f},{u:.3f}\n" for t, p, a, u in trace)
    print(f"Record: {args.trace}", flush=True)
if steps is not None:
    stood = ~torch.isnan(stood_at)
    still_up = real.upright_angle().abs() < math.radians(10.0)
    print(f"Tried {args.tries} times on the red pendulum, {args.seconds:.0f} s each, from the hanging pose.", flush=True)
    print(f"  Stood up: {int(stood.sum())} times ({100.0 * stood.float().mean():.0f} %)", flush=True)
    if stood.any():
        print(f"  Time to stand up: mean {stood_at[stood].mean():.2f} s, slowest {stood_at[stood].max():.2f} s", flush=True)
    print(f"  Still upright at the end: {int(still_up.sum())} times", flush=True)
    print(f"  Farthest arm angle: mean {math.degrees(max_arm.mean()):.0f}°, max {math.degrees(max_arm.max()):.0f}°", flush=True)
real.close()
app.close()
