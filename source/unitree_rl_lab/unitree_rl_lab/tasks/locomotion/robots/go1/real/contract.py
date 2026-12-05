"""Nominal LowCmd contract and domain ranges, independent of Isaac imports."""
import math

KP = 20.0
KD = 0.5
ACTION_SCALE = (0.125, 0.25, 0.25) * 4
NOMINAL_Q = (-0.1, 0.85, -1.7, 0.1, 0.85, -1.7) * 2
TORQUE_LIMITS = (23.7, 23.7, 35.55) * 4
PHYSICS_DT = 0.002
DECIMATION = 10
MAX_DELAY = 7  # physics steps: 0..14 ms; not policy steps
MAX_TARGET_STEP = math.radians(5.0)  # retained policy smoothing, not SDK requirement
# Intersection of the current USD limits and native Go1 PositionLimit bounds.
SDK_Q_MIN = (-1.047, -0.663, -2.721) * 4
SDK_Q_MAX = (1.047, 2.966, -0.837) * 4
Q_MIN = (-0.863, -0.663, -2.721) * 4
Q_MAX = (0.863, 2.966, -0.888) * 4


def sample_command_modes(count, max_vx, max_yaw, *, device, generator=None):
    """10% stand, 20% pure yaw, 20% forward arc, 50% straight.

    Early arcs respect the current linear curriculum; full-speed arcs have
    R=3..4 m and |yaw|>=0.1. Returns commands and the standing mask.
    """
    import torch
    r = torch.rand(count, 5, device=device, generator=generator)
    commands = torch.zeros(count, 3, device=device)
    stand, turn, arc = r[:, 0] < .1, (r[:, 0] >= .1) & (r[:, 0] < .3), (r[:, 0] >= .3) & (r[:, 0] < .5)
    straight = r[:, 0] >= .5
    commands[straight, 0] = (2 * r[straight, 1] - 1) * max_vx
    signs = torch.where(r[:, 2] < .5, -1., 1.)
    yaw_min = min(.1, max_yaw)
    commands[turn, 2] = signs[turn] * (yaw_min + r[turn, 3] * (max_yaw - yaw_min))
    radius = 3. + r[:, 4]
    lower = torch.minimum(.1 * radius, torch.full_like(radius, max_vx * .5))
    # Once the full legal radius/velocity set is reachable, cover it explicitly.
    lower = torch.where(max_vx >= .1 * radius, .1 * radius, lower)
    velocity = lower + r[:, 1] * (max_vx - lower)
    commands[arc, 0] = velocity[arc]
    commands[arc, 2] = signs[arc] * velocity[arc] / radius[arc]
    return commands, stand
