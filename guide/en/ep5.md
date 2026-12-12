# Episode 5 — Sensor and Domain Randomization · Export to one file

[← List](../../README_en.md#follow-along-by-episode)

Run every command from `~/PinkLAB/IsaacLab`. For installation, see the [README](../../README_en.md#install).

```bash
cd ~/PinkLAB/IsaacLab
```

> The numbers are from the PC the course was made on (RTX 5060 Ti 16GB, seed 1). They may differ a little on other PCs.
> Without `--checkpoint`, the last policy of the most recent training is used. `<run folder>` is the date-and-time folder that each training creates under `logs/`.

## 1. Add the sensor and value ranges, then train

In `my_gap.py`, turn the values into ranges, switch the sensor on, and change the `return` line of `encoder()`. (Filled-in version: `answer/my_gap_final.py`)

```python
DELAY_MS = (30.0, 50.0)
ACCEL_GAIN = (0.7, 0.9)
VISCOUS = (1.5, 2.5)
COULOMB = (1.5, 2.5)
SENSOR_MODEL = True
    return torch.round(theta / step) * step + noise * torch.randn_like(theta)
```

```bash
grep -n -E '^(DELAY_MS|ACCEL_GAIN|VISCOUS|COULOMB|SENSOR_MODEL)|^    return ' ~/PinkLAB/pendulum_sim2real/pendulum/my_gap.py
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/check_gap.py
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/train.py --headless --max_iterations 2000 --name final
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py --headless --tries 20 --seconds 8
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/play.py --headless --num_envs 256 --seconds 8     # evaluate in my simulation too
```

Result: on the red pendulum it stands **20** times out of 20 (1.73 s on average). (To skip training: `--checkpoint ~/PinkLAB/pendulum_sim2real/pretrained/final.pt`)

## 2. Export to a single ONNX file

```bash
./isaaclab.sh -p -m pip install onnxruntime        # once
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/export_onnx.py        # last policy of the most recent training → policy.onnx in its run folder
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py --onnx ~/PinkLAB/pendulum_sim2real/pendulum/logs/<run folder>/policy.onnx
./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/real/run_on_real.py --headless --tries 20 --seconds 8 --onnx ~/PinkLAB/pendulum_sim2real/pendulum/logs/<run folder>/policy.onnx
```

Result: the exported ONNX policy also stands **20** times out of 20 (1.73 s on average).
