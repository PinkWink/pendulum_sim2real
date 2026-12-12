# Episode 3 — It stood in simulation (Reality Gap) · What is different

[← List](../../README_en.md#follow-along-by-episode)

Run every command from `~/PinkLAB/IsaacLab`. For installation, see the [README](../../README_en.md#install).

```bash
cd ~/PinkLAB/IsaacLab
```

> The numbers are from the PC the course was made on (RTX 5060 Ti 16GB, seed 1). They may differ a little on other PCs.
> Without `--checkpoint`, the last policy of the most recent training is used. `<run folder>` is the date-and-time folder that each training creates under `logs/`.

From this episode on, we use the `pendulum_sim2real` folder. `pretrained/ideal.pt` is a policy trained in advance the same way as in episode 2.

## 1. It stands in my simulation, not on the red pendulum

```bash
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/play.py --checkpoint ~/PinkLAB/pendulum_sim2real/pretrained/ideal.pt          # 16 pendulums in my simulation
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py --checkpoint ~/PinkLAB/pendulum_sim2real/pretrained/ideal.pt       # the red pendulum (window)
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py --headless --tries 20 --seconds 8 --checkpoint ~/PinkLAB/pendulum_sim2real/pretrained/ideal.pt
```

Result: on the red pendulum it stands **0** times out of 20.

## 2. What my simulation assumes

```bash
grep -n -E '^(DELAY_MS|ACCEL_GAIN|VISCOUS|COULOMB|SENSOR_MODEL)' ~/PinkLAB/pendulum_sim2real/pendulum/my_gap.py
```

## 3. Overlay the records

```bash
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/play.py --headless --num_envs 256 --seconds 8 --checkpoint ~/PinkLAB/pendulum_sim2real/pretrained/ideal.pt --trace ~/PinkLAB/pendulum_sim2real/trace_sim.csv
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py --headless --tries 20 --seconds 8 --checkpoint ~/PinkLAB/pendulum_sim2real/pretrained/ideal.pt --trace ~/PinkLAB/pendulum_sim2real/trace_real.csv
head -5 ~/PinkLAB/pendulum_sim2real/trace_real.csv
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/plot_trace.py ~/PinkLAB/pendulum_sim2real/trace_sim.csv ~/PinkLAB/pendulum_sim2real/trace_real.csv --zoom 0.4 --out ~/PinkLAB/pendulum_sim2real/trace_zoom.png
```

Open `trace_zoom.png`: in the first 0.4 s the two records drift apart (the red pendulum moves about 40 ms late).

## 4. Add the delay only and retrain

Change two lines in `~/PinkLAB/pendulum_sim2real/pendulum/my_gap.py`. (Filled-in version: `answer/my_gap_delay.py`)

```python
DELAY_MS = (40.0, 40.0)
    return history[rows, delay_steps]
```

```bash
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/check_gap.py
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/train.py --headless --max_iterations 1000 --name delay
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py                                   # the policy just trained, on the red pendulum (window)
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py --headless --tries 20 --seconds 8
```

Result: still **0** of 20. The delay alone is not enough. (To skip training: `--checkpoint ~/PinkLAB/pendulum_sim2real/pretrained/delay.pt`)
