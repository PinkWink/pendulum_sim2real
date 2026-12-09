Reinforcement Learning with the PinkLAB Pendulum - pendulum_sim2real (pendulum Sim-to-Real)

Put this folder at:  ~/PinkLAB/pendulum_sim2real      (Isaac Lab is at ~/PinkLAB/IsaacLab)

pendulum/my_gap.py         the gap between my simulation and the red pendulum (delay · measured values · sensor and ranges)  <- the only file to edit
pendulum/check_gap.py      checks that it is filled in correctly
pendulum/pendulum_env.py   pendulum task (the one from pendulum_rl + lines marked "# sim2real")
pendulum/my_reward.py      the reward filled in in pendulum_rl (used as is)
pendulum/train.py · play.py · ppo_cfg.py     training · play · PPO settings
pendulum/plot_trace.py     overlays two records (CSV) in one plot
pendulum/fit_swing.py      finds the friction that fits the free-swing record
pendulum/fit_step.py       finds the delay · acceleration scale that fit the step-response record
pendulum/export_onnx.py    exports the policy to an ONNX file
pendulum/answer/           filled-in versions (my_gap_delay.py · my_gap_measured.py · my_gap_final.py)
real/run_on_real.py        runs the policy on the red pendulum (red pendulum = the pendulum that plays the real one, with hidden values. You cannot see inside it)
real/measure_swing.py      records the free swing of the red pendulum
real/measure_step.py       records the step response of the red pendulum
pretrained/                policies trained in advance
    ideal.pt      trained with no gap                 delay.pt     trained with only the delay
    measured.pt   trained with the measured values    final.pt     trained with ranges + sensor

Start:
  cd ~/PinkLAB/IsaacLab
  ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/check_gap.py
