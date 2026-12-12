# Episode 4 — Measuring the real thing: release it · push it

[← List](../../README_en.md#follow-along-by-episode)

Run every command from `~/PinkLAB/IsaacLab`. For installation, see the [README](../../README_en.md#install).

```bash
cd ~/PinkLAB/IsaacLab
```

> The numbers are from the PC the course was made on (RTX 5060 Ti 16GB, seed 1). They may differ a little on other PCs.
> Without `--checkpoint`, the last policy of the most recent training is used. `<run folder>` is the date-and-time folder that each training creates under `logs/`.

## 1. Release it (free swing → friction)

```bash
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/measure_swing.py                 # window: lift the pendulum and let go
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/measure_swing.py --headless      # record only: real/swing_real.csv
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/fit_swing.py             # window
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/fit_swing.py --headless
```

Result: viscous friction **×2.00**, Coulomb friction **×2.00**.

## 2. Push it (step response → delay, acceleration)

```bash
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/measure_step.py                  # window: a short push on the arm
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/measure_step.py --headless       # record only: real/step_real.csv
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/fit_step.py
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/fit_step.py --headless
```

Result: delay **40 ms**, acceleration **×0.80**.

## 3. Put the measured values in and train

Change three lines in `my_gap.py` to the measured values. (Filled-in version: `answer/my_gap_measured.py`)

```python
ACCEL_GAIN = (0.8, 0.8)
VISCOUS = (2.0, 2.0)
COULOMB = (2.0, 2.0)
```

```bash
grep -n -E '^(ACCEL_GAIN|VISCOUS|COULOMB)' ~/PinkLAB/pendulum_sim2real/pendulum/my_gap.py
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/check_gap.py
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/train.py --headless --max_iterations 1000 --name measured
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py --headless --tries 20 --seconds 8
```

Result: it stands **18** times out of 20. (To skip training: `--checkpoint ~/PinkLAB/pendulum_sim2real/pretrained/measured.pt`)
