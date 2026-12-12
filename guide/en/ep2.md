# Episode 2 — What one reward term decided · Which policy to use

[← List](../../README_en.md#follow-along-by-episode)

Run every command from `~/PinkLAB/IsaacLab`. For installation, see the [README](../../README_en.md#install).

```bash
cd ~/PinkLAB/IsaacLab
```

> The numbers are from the PC the course was made on (RTX 5060 Ti 16GB, seed 1). They may differ a little on other PCs.
> Without `--checkpoint`, the last policy of the most recent training is used. `<run folder>` is the date-and-time folder that each training creates under `logs/`.

## 1. Fill in the upright term only, then train

In `~/PinkLAB/pendulum_rl/pendulum/my_reward.py`, delete the `raise …` line in `upright_score` and write this one line. (Filled-in version: `answer/my_reward_upright.py`)

```python
    return (1.0 + torch.cos(theta)) / 2.0
```

```bash
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/check_reward.py                                # three 'OK' lines for upright_score
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/train.py --headless --max_iterations 300     # 300 iterations
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/play.py --headless --num_envs 256 --seconds 8     # evaluate with 256 pendulums
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/play.py                                        # watch in the window
```

Result: **0** of 256 stand. The mean upright stays near 0.5.

## 2. Add the energy term and train again

Fill in `energy` in `my_reward.py`. The filled-in version is `answer/my_reward_energy.py`.

```bash
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/check_reward.py                                # all OK
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/train.py --headless                             # 600 iterations (default)
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/play.py --headless --num_envs 256 --seconds 8
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/play.py
```

Result: **256** of 256 stand (1.22 s on average until standing).

## 3. Which policy to use

Evaluate the policies saved during training one by one. Change only the number (100, 200, 300, 400, 500, 599).

```bash
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/play.py --headless --num_envs 256 --seconds 8 --checkpoint ~/PinkLAB/pendulum_rl/pendulum/logs/<run folder>/model_100.pt
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/play.py --headless --num_envs 256 --seconds 8 --checkpoint ~/PinkLAB/pendulum_rl/pendulum/logs/<run folder>/model_599.pt
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/play.py --headless --num_envs 256 --seconds 8     # the same evaluation twice: the same result
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/play.py
```

## 4. A first look at the red pendulum

```bash
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/real/run_on_real.py --checkpoint ~/PinkLAB/pendulum_rl/pendulum/logs/<run folder>/model_0.pt     # the untrained policy: it just hangs
```
