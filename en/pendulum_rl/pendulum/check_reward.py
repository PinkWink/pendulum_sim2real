"""Check that my_reward.py is filled in correctly (does not start the simulator).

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
    print(f"  {'OK' if good else 'WRONG'}  {name}: mine {got:+.3f}   expected {want:+.3f}")


print("upright_score (how upright the pendulum is)")
try:
    for name, deg, want in (("upright (0°)", 0.0, 1.0), ("sideways (90°)", 90.0, 0.5), ("hanging down (180°)", 180.0, 0.0)):
        check(name, float(my_reward.upright_score(torch.tensor([math.radians(deg)]))[0]), want)
except NotImplementedError as error:
    ok = False
    print(f"  not filled in yet: {error}")

print("energy (energy of the pendulum)")
zero = torch.zeros(1)
values = [float(my_reward.energy(torch.tensor([math.radians(d)]), torch.tensor([w]))[0]) for d, w in ((0.0, 0.0), (180.0, 0.0), (180.0, 21.6))]
if all(v == 0.0 for v in values):
    print("  not filled in yet (always 0) — leave it like this at first")
else:
    check("upright at rest", values[0], 0.0)
    check("hanging at rest", values[1], -1.0)
    check("passing the hanging position at 21.6 rad/s", values[2], 0.0)

print("Result:", "all OK" if ok else "something to fix")
