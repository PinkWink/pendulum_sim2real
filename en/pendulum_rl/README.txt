Reinforcement Learning with the PinkLAB Pendulum - pendulum_rl (first training with a pendulum)

Put this folder at:  ~/PinkLAB/pendulum_rl      (Isaac Lab is at ~/PinkLAB/IsaacLab)

pendulum/my_reward.py      the reward I fill in (upright_score · energy)  <- the only file to edit
pendulum/check_reward.py   checks that it is filled in correctly
pendulum/pendulum_env.py   pendulum task (observation · action · reward · reset)
pendulum/ppo_cfg.py        PPO settings
pendulum/train.py          training
pendulum/play.py           plays and evaluates the trained policy in my simulation
pendulum/answer/           filled-in versions (my_reward_upright.py · my_reward_energy.py)
real/run_on_real.py        runs the same policy on the red pendulum (red pendulum = the pendulum that plays the real one, with hidden values. You cannot see inside it)

Start:
  cd ~/PinkLAB/IsaacLab
  ./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/check_reward.py
