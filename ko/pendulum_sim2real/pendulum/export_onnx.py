"""학습한 정책을 ONNX 파일 하나로 내보냄 (관측 정규화까지 넣음). 시뮬레이터를 켜지 않음.

    cd ~/PinkLAB/IsaacLab
    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/export_onnx.py                     # 가장 최근 학습의 마지막 정책
    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/export_onnx.py --checkpoint 파일.pt

결과: 그 정책 옆에 policy.onnx.  입력 obs [1, 6] = (팔 각도, sin, cos, 팔 속도, 진자 속도, 직전 행동)  출력 action [1, 1]
"""
import argparse
import glob
import os

import torch
import torch.nn as nn

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default=None, help="정책 파일 model_N.pt")
args = parser.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
checkpoint = args.checkpoint
if checkpoint is None:
    runs = [r for r in sorted(glob.glob(os.path.join(HERE, "logs", "*"))) if glob.glob(os.path.join(r, "model_*.pt"))]   # 정책이 저장된 폴더만
    assert runs, "저장된 정책이 없습니다. train.py 를 먼저 끝까지 실행하세요."
    checkpoint = max(glob.glob(os.path.join(runs[-1], "model_*.pt")), key=os.path.getmtime)
state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]


class Policy(nn.Module):
    """학습할 때와 같은 계산: 관측을 평균 · 표준편차로 맞춘 뒤 신경망(6 → 64 → 64 → 1)에 넣고, -1 ~ 1 로 자름."""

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
print(f"정책: {checkpoint}", flush=True)
print(f"관측의 평균:     {[round(float(v), 3) for v in state['actor_obs_normalizer._mean'][0]]}", flush=True)
print(f"관측의 표준편차: {[round(float(v), 3) for v in state['actor_obs_normalizer._std'][0]]}", flush=True)
hanging = torch.tensor([[0.0, 0.0, -1.0, 0.0, 0.0, 0.0]])
print(f"매달려 멈춘 관측에 대한 행동: {float(policy(hanging)):+.3f}", flush=True)
print(f"저장: {out}  ({os.path.getsize(out) / 1024:.0f} KB)", flush=True)
