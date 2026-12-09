"""Check that my_gap.py is filled in correctly (does not start the simulator).

    ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/check_gap.py
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import my_gap  # noqa: E402

print("Current values")
print(f"  delay {my_gap.DELAY_MS} ms · accel {my_gap.ACCEL_GAIN} · viscous friction {my_gap.VISCOUS} · Coulomb friction {my_gap.COULOMB} · sensor {my_gap.SENSOR_MODEL}")

print("delayed_command (picking the delayed command)")
history = torch.arange(48.0).repeat(3, 1) + torch.tensor([[0.0], [100.0], [200.0]])      # 3 pendulums. the command k slots ago = k (+100, +200)
rows, steps = torch.arange(3), torch.tensor([0, 5, 28])
got = my_gap.delayed_command(history, rows, steps)
want = torch.tensor([0.0, 105.0, 228.0])
if torch.equal(got, history[:, 0]) and not torch.equal(got, want):
    print("  not filled in yet (gives the current command as is) — fine as is when the delay is 0")
else:
    for i in range(3):
        print(f"  {'OK' if got[i] == want[i] else 'WRONG'}  pendulum {i}: command {int(steps[i])} slots ago = mine {got[i]:.0f}   expected {want[i]:.0f}")

print("encoder (the angle the sensor reads)")
step = 2.0 * math.pi / 4096
theta = torch.linspace(-3.0, 3.0, 20000)
quiet = my_gap.encoder(theta, step, 0.0)
noisy = my_gap.encoder(theta, step, 0.004)
if torch.equal(quiet, theta):
    print("  not filled in yet (gives the true angle as is)")
else:
    on_grid = float(((quiet / step) - torch.round(quiet / step)).abs().max()) < 1e-3
    close = float((quiet - theta).abs().max()) <= step / 2 + 1e-6
    spread = float((noisy - quiet).std())
    print(f"  {'OK' if on_grid and close else 'WRONG'}  rounding to ticks: on a tick {'yes' if on_grid else 'no'} · difference from the true value {'within half a tick' if close else 'too large'}")
    print(f"  {'OK' if 0.003 < spread < 0.005 else 'WRONG'}  noise: standard deviation {spread:.4f} rad   expected 0.0040")
