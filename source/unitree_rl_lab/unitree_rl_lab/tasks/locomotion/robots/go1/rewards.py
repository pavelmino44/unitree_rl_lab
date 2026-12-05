"""Additional reward for policy outputs that remain close to safe targets."""

from __future__ import annotations

import torch


def safety_target_correction_l2(env, action_name: str = "JointPositionAction") -> torch.Tensor:
    """Penalize the correction needed to enforce limits/rate constraints."""
    term = env.action_manager.get_term(action_name)
    return torch.sum(torch.square(term.requested_target - term.processed_actions), dim=-1)


def feet_air_time_moving(env, command_name: str, threshold: float, sensor_cfg,
                         lin_deadband: float = 0.05, yaw_deadband: float = 0.05) -> torch.Tensor:
    """isaaclab feet_air_time, but also active for in-place turns and slow walking.

    The upstream term is gated by |v_xy command| > 0.1, so turning in place
    (vx = vy = 0) and 0.1 m/s walking get no stepping reward at all.
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    cmd = env.command_manager.get_command(command_name)
    moving = (torch.linalg.vector_norm(cmd[:, :2], dim=1) > lin_deadband) | (
        cmd[:, 2].abs() > yaw_deadband
    )
    return reward * moving
