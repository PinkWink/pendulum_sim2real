"""my_reward.py 의 맞게 채웠는지 확인 (시뮬레이터를 켜지 않음).

    ./isaaclab.sh -p ~/PinkLAB/pendulum_rl/pendulum/check_reward.py
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import my_reward  # noqa: E402

ok = True


def check(name, got, want):
    global ok
    good = abs(got - want) < 1e-3
    ok = ok and good
    print(f"  {'맞음' if good else '틀림'}  {name}: 내 값 {got:+.3f}   기대한 값 {want:+.3f}")


print("upright_score (진자가 선 정도)")
try:
    for name, deg, want in (("똑바로 섬 (0°)", 0.0, 1.0), ("옆으로 누움 (90°)", 90.0, 0.5), ("아래로 매달림 (180°)", 180.0, 0.0)):
        check(name, float(my_reward.upright_score(torch.tensor([math.radians(deg)]))[0]), want)
except NotImplementedError as error:
    ok = False
    print(f"  아직 채우지 않음: {error}")

print("energy (진자의 에너지)")
zero = torch.zeros(1)
values = [float(my_reward.energy(torch.tensor([math.radians(d)]), torch.tensor([w]))[0]) for d, w in ((0.0, 0.0), (180.0, 0.0), (180.0, 21.6))]
if all(v == 0.0 for v in values):
    print("  아직 채우지 않음 (늘 0) — 처음에는 이대로 둠")
else:
    check("서서 멈춤", values[0], 0.0)
    check("매달려 멈춤", values[1], -1.0)
    check("매달린 자리를 21.6 rad/s 로 지남", values[2], 0.0)

print("결과:", "모두 맞음" if ok else "고칠 곳이 있음")
