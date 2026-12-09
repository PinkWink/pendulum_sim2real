"""Export the trained policy to a single ONNX file (observation normalization included). Does not start the simulator.

    cd ~/PinkLAB/IsaacLab
    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/export_onnx.py                     # the last policy of the most recent training
    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/export_onnx.py --checkpoint FILE.pt

Result: policy.onnx next to that policy.  Input obs [1, 6] = (arm angle, sin, cos, arm speed, pendulum speed, previous action)  Output action [1, 1]
"""
import argparse
import glob
import os

import torch
import torch.nn as nn

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default=None, help="policy file model_N.pt")
args = parser.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
checkpoint = args.checkpoint
if checkpoint is None:
    runs = [r for r in sorted(glob.glob(os.path.join(HERE, "logs", "*"))) if glob.glob(os.path.join(r, "model_*.pt"))]   # only folders that contain a saved policy
    assert runs, "No saved policy found. Run train.py to the end first."
    checkpoint = max(glob.glob(os.path.join(runs[-1], "model_*.pt")), key=os.path.getmtime)
state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]


class Policy(nn.Module):
    """Same computation as in training: normalize the observation by mean · standard deviation, feed it to the network (6 → 64 → 64 → 1), and clip to -1 ~ 1."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", state["actor_obs_normalizer._mean"])
        self.register_buffer("std", state["actor_obs_normalizer._std"])
        self.net = nn.Sequential(nn.Linear(6, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(), nn.Linear(64, 1))
        self.net.load_state_dict({key[len("actor."):]: value for key, value in state.items() if key.startswith("actor.")})

    def forward(self, obs):
        return self.net((obs - self.mean) / (self.std + 0.01)).clamp(-1.0, 1.0)


policy = Policy().eval()
out = os.path.join(os.path.dirname(checkpoint), "policy.onnx")
torch.onnx.export(policy, torch.zeros(1, 6), out, input_names=["obs"], output_names=["action"], opset_version=17,
                  dynamic_axes={"obs": {0: "n"}, "action": {0: "n"}})
print(f"Policy: {checkpoint}", flush=True)
print(f"Observation mean: {[round(float(v), 3) for v in state['actor_obs_normalizer._mean'][0]]}", flush=True)
print(f"Observation std:  {[round(float(v), 3) for v in state['actor_obs_normalizer._std'][0]]}", flush=True)
hanging = torch.tensor([[0.0, 0.0, -1.0, 0.0, 0.0, 0.0]])
print(f"Action for the hanging-at-rest observation: {float(policy(hanging)):+.3f}", flush=True)
print(f"Saved: {out}  ({os.path.getsize(out) / 1024:.0f} KB)", flush=True)
