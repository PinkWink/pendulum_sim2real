"""Write the gap between my simulation and the real pendulum here.

delay              DELAY_MS and delayed_command()
measured values    ACCEL_GAIN · VISCOUS · COULOMB
sensor · ranges    SENSOR_MODEL and encoder(), ranges of the values

Every value is written as (smallest, largest). In training, each pendulum draws one value from this range.
If the two are equal, every pendulum uses the same value.

Check after filling in:  ./isaaclab.sh -p ~/PinkLAB/pendulum_sim2real/pendulum/check_gap.py
"""
import torch

# ---------- delay ----------
DELAY_MS = (0.0, 0.0)            # delay before a command reaches the arm [ms]


def delayed_command(history: torch.Tensor, rows: torch.Tensor, delay_steps: torch.Tensor) -> torch.Tensor:
    """Pick the command to give the arm.

    history      [pendulums, 48]  recent commands. history[:, 0] is the current command, history[:, k] the command k physics steps (k/700 s) ago
    rows         [pendulums]      0, 1, 2, ... (pendulum index)
    delay_steps  [pendulums]      delay of each pendulum (in physics steps)
    returns      [pendulums]      for each pendulum, the command delay_steps steps ago
    """
    return history[:, 0]         # no delay for now: gives the current command as is  <- edit this line


# ---------- measured values ----------
ACCEL_GAIN = (1.0, 1.0)          # scale of the arm angular acceleration. 1 = accelerates exactly as commanded
VISCOUS = (1.0, 1.0)             # scale of the friction proportional to speed
COULOMB = (1.0, 1.0)             # scale of the friction that depends only on direction

# ---------- sensor ----------
SENSOR_MODEL = False             # True: build observations like the real pendulum's sensors (ticks · noise · speed from angle differences · arm angle from counted steps)


def encoder(theta: torch.Tensor, step: float, noise: float) -> torch.Tensor:
    """The value the pendulum angle sensor reads.

    theta  [pendulums]  true angle of the pendulum [rad]
    step                one sensor tick [rad]  (4096 ticks per turn)
    noise               size of the noise [rad]
    Returns: theta rounded to the sensor ticks, plus noise of size noise
    You can use: torch.round(x), torch.randn_like(theta)  (random values with mean 0 · standard deviation 1)
    """
    return theta                 # the sensor is perfect for now: gives the true angle as is  <- edit this line
