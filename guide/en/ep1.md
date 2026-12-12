# Episode 1 — What does RL learn?

[← List](../../README_en.md#follow-along-by-episode)

Run every command from `~/PinkLAB/IsaacLab`. For installation, see the [README](../../README_en.md#install).

```bash
cd ~/PinkLAB/IsaacLab
```

## 1. Install

The commands for the four steps explained in episode 1 (Isaac Sim → Isaac Lab → exercise files → check) are in the [Install section of the README](../../README_en.md#install).

## 2. Check

```bash
cd ~/PinkLAB/IsaacLab
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/check_reward.py
```

If it prints `not filled in yet`, you are ready. The blank is filled in during episode 2.

## 3. What you see in episode 1

The pendulum scenes in episode 1 (one pendulum standing, 4,096 training together, the red pendulum) are results you produce yourself from episode 2 on. After you fill in the reward and finish training in episode 2, these commands show the same scenes.

```bash
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/play.py --num_envs 1 --eye 0.55 0.55 0.36    # one pendulum in my simulation
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/real/run_on_real.py                                     # the same policy on the red pendulum
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/train.py                                       # train 4,096 pendulums with the window open
```
