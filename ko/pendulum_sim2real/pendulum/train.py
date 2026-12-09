"""핑크랩 로터리 역진자를 PPO (rsl_rl) 로 학습함. 실물과의 차이는 my_gap.py 의 값대로 들어감.

    cd ~/PinkLAB/IsaacLab
    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/train.py --headless                       # 창 없이 600번
    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/train.py --headless --max_iterations 1000 --name delay
    옵션: --num_envs 4096  --energy_weight 0.5  --arm_center_weight 0.02  --name 이름

결과: ~/PinkLAB/pendulum_sim2real/pendulum/logs/<날짜_시각>/model_N.pt (정책), events.* (TensorBoard 기록)
"""
import argparse
import os
import time
from datetime import datetime

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=4096, help="동시에 돌릴 진자 수")
parser.add_argument("--max_iterations", type=int, default=600, help="정책을 고치는 횟수")
parser.add_argument("--energy_weight", type=float, default=0.5, help="보상에서 에너지 항의 가중치")
parser.add_argument("--arm_center_weight", type=float, default=0.02, help="보상에서 팔이 가운데를 벗어난 벌점의 가중치")
parser.add_argument("--name", default="", help="결과 폴더 이름 뒤에 붙일 말 (예: energy)")
parser.add_argument("--seed", type=int, default=1, help="난수의 seed. 같은 seed 면 같은 PC 에서 같은 결과가 나옴")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from pendulum_env import PendulumEnv, PendulumEnvCfg  # noqa: E402
from ppo_cfg import PendulumPpoCfg  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
log_dir = os.path.join(HERE, "logs", datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + (f"_{args.name}" if args.name else ""))

env_cfg = PendulumEnvCfg()
env_cfg.seed = args.seed                    # seed 를 고정: 신경망의 처음 값 · 시작 자세가 실행마다 같아짐
env_cfg.scene.num_envs = args.num_envs
env_cfg.energy_weight = args.energy_weight
env_cfg.arm_center_weight = args.arm_center_weight
print(f"[차이] 지연 {env_cfg.delay_range[0] * 1000:.0f} ~ {env_cfg.delay_range[1] * 1000:.0f} ms · 가속 {env_cfg.accel_range} · "
      f"점성 마찰 {env_cfg.viscous_range} · 쿨롱 마찰 {env_cfg.coulomb_range} · 센서 {'빨간 진자처럼' if env_cfg.sensor_model else '완벽'}", flush=True)
env = RslRlVecEnvWrapper(PendulumEnv(env_cfg))

agent_cfg = PendulumPpoCfg()
agent_cfg.seed = args.seed
agent_cfg.max_iterations = args.max_iterations
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)

started = time.time()
runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
print(f"학습 시간: {time.time() - started:.0f}초", flush=True)
print(f"저장: {log_dir}", flush=True)
env.close()
app.close()
