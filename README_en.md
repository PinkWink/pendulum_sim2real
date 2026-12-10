# Sim-to-Real Reinforcement Learning with the PinkLAB Pendulum — exercise files

[한국어](README.md)

These are the exercise files for the 10-episode YouTube course "Sim-to-Real Reinforcement Learning with the PinkLAB Pendulum".
You train a policy that swings up and balances one pendulum in Isaac Lab, watch it fail on a pendulum that plays the role of the real device, and then fix the simulation step by step until it works.

- About the PinkLAB Pendulum (PL-Pendulum): https://pinklab.art/pendulum/?lang=en
- The pendulum model in this repository is the simulation model of the PL-Pendulum.

## What is inside

| Folder | Contents | Episodes |
|---|---|---|
| `en/pendulum_rl` | First training: fill in the reward, train, evaluate | 1 – 5 |
| `en/pendulum_sim2real` | Sim-to-Real: overlaying records, measuring friction and delay, sensor and ranges, ONNX export | 5 – 10 |
| `ko/…` | The same code in Korean (only comments and printed text differ) | |

Each folder has a `README.txt` with a file list and the first command.
You edit one file in each: `pendulum/my_reward.py` in `pendulum_rl`, and `pendulum/my_gap.py` in `pendulum_sim2real`. Filled-in versions are in `pendulum/answer/`.

### The red pendulum

The scripts in `real/` start the **red pendulum**: a pendulum whose delay, motor acceleration, friction and sensor values are hidden. It plays the role of the real device.
`real/real_pendulum.pyc`, which holds those values, is shipped without source on purpose. The course is about finding the values by releasing and pushing the pendulum, not by looking inside.
The file is for Python 3.11 (the Python bundled with Isaac Sim 5.1).

## Environment

The course was made with the versions below. Other versions were not tested.

- Ubuntu 24.04, NVIDIA GPU (RTX 5060 Ti 16GB), NVIDIA driver
- Isaac Sim 5.1.0, Isaac Lab v2.3.2, rsl_rl (PPO)

## Install

This assumes Isaac Sim 5.1.0 is at `~/PinkLAB/isaacsim`. If it is elsewhere, change the link path.

```bash
sudo apt update
sudo apt install -y git unzip cmake build-essential

mkdir -p ~/PinkLAB && cd ~/PinkLAB
git clone -b v2.3.2 https://github.com/isaac-sim/IsaacLab.git

cd ~/PinkLAB/IsaacLab
ln -s ~/PinkLAB/isaacsim _isaac_sim                                      # link to Isaac Sim
./isaaclab.sh -p -m pip install --no-build-isolation flatdict==4.0.1     # first; the next line may fail without it
./isaaclab.sh --install none                                              # Isaac Lab itself
./isaaclab.sh -p -m pip install -e "source/isaaclab_rl[skrl,rsl-rl]"      # RL libraries
./isaaclab.sh -p -m pip install onnxruntime                               # only for episode 10 (ONNX)
```

Get the exercise files and put them in place. The repository is cloned under a different name here because one exercise folder has the same name as the repository.

```bash
cd ~/PinkLAB
git clone https://github.com/PinkWink/pendulum_sim2real.git pendulum_files
cp -r pendulum_files/en/pendulum_rl pendulum_files/en/pendulum_sim2real ~/PinkLAB/
```

## Start

Every command is run from `~/PinkLAB/IsaacLab` as `./isaaclab.sh -p <file>`.

```bash
cd ~/PinkLAB/IsaacLab
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/check_reward.py        # is the reward filled in correctly?
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/train.py --headless    # train
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/play.py                # play in my simulation
./isaaclab.sh -p ~/PinkLAB/pendulum_rl/real/run_on_real.py             # run on the red pendulum
```

## Numbers from the course

Results on an RTX 5060 Ti 16GB with seed 1. They may differ on other GPUs or PCs.

| Step | Result |
|---|---|
| Reward on uprightness only (300 iterations) → 256 pendulums in my simulation | 0 stood |
| Energy term added (600 iterations) → 256 pendulums | 256 stood, 1.22 s on average |
| That policy on the red pendulum, 20 tries | 0 stood |
| Retrained with delay only (1,000 iterations) → red pendulum | 0 stood |
| Friction fitted from the free swing | viscous ×2.00, Coulomb ×2.00 |
| Values fitted from the step response | delay 40 ms, acceleration ×0.80 |
| Trained with the measured values (1,000 iterations) → red pendulum | 18 stood |
| Trained with ranges + sensor (2,000 iterations) → red pendulum | 20 stood, 1.73 s on average |
| Exported to ONNX → red pendulum | 20 stood, 1.73 s on average |

## Contact

Product and training information: https://pinklab.art/pendulum/?lang=en

© PinkLAB. The code and model in this repository are published for following the course.

## License

- Code (Python, shell scripts, configuration files): MIT License — [LICENSE](LICENSE)
- Pendulum 3D model (`*.usd`, `model/` directories): CC BY-NC 4.0 — [LICENSE-MODEL](LICENSE-MODEL). Free to use for learning, research and other non-commercial purposes; commercial use requires prior permission from PinkLAB.
