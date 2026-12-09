"""Train the PinkLAB rotary inverted pendulum with PPO (rsl_rl). The gap to the real pendulum comes from the values in my_gap.py.

    cd ~/PinkLAB/IsaacLab
    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/train.py --headless                       # 600 iterations, no window
    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/train.py --headless --max_iterations 1000 --name delay
    Options: --num_envs 4096  --energy_weight 0.5  --arm_center_weight 0.02  --name NAME

Result: ~/PinkLAB/pendulum_sim2real/pendulum/logs/<date_time>/model_N.pt (policy), events.* (TensorBoard logs)
"""
import argparse
import os
import time
from datetime import datetime

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=4096, help="number of pendulums to run at once")
parser.add_argument("--max_iterations", type=int, default=600, help="number of policy updates")
parser.add_argument("--energy_weight", type=float, default=0.5, help="weight of the energy term in the reward")
parser.add_argument("--arm_center_weight", type=float, default=0.02, help="weight of the penalty for the arm being off center in the reward")
parser.add_argument("--name", default="", help="suffix for the result folder name (e.g. energy)")
parser.add_argument("--seed", type=int, default=1, help="random seed. The same seed gives the same result on the same PC")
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
env_cfg.seed = args.seed                    # fix the seed: the network's initial values and the start poses are the same on every run
env_cfg.scene.num_envs = args.num_envs
env_cfg.energy_weight = args.energy_weight
env_cfg.arm_center_weight = args.arm_center_weight
print(f"[gap] delay {env_cfg.delay_range[0] * 1000:.0f} ~ {env_cfg.delay_range[1] * 1000:.0f} ms · accel {env_cfg.accel_range} · "
      f"viscous friction {env_cfg.viscous_range} · Coulomb friction {env_cfg.coulomb_range} · sensor {'like the red pendulum' if env_cfg.sensor_model else 'perfect'}", flush=True)
env = RslRlVecEnvWrapper(PendulumEnv(env_cfg))

agent_cfg = PendulumPpoCfg()
agent_cfg.seed = args.seed
agent_cfg.max_iterations = args.max_iterations
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)

started = time.time()
runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
print(f"Training time: {time.time() - started:.0f} s", flush=True)
print(f"Saved: {log_dir}", flush=True)
env.close()
app.close()
