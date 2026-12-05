# Portions adapted from Isaac Lab actuator_net.py (2022-2025 Isaac Lab Project Developers).
# SPDX-License-Identifier: BSD-3-Clause
"""Optional learned motor plus transport delay and motor-strength uncertainty.

PD gain randomization is deliberately NOT used with this network: its prediction
ignores stiffness/damping fields. These fields only state the LowCmd contract.
"""
import torch
from isaaclab.actuators import ActuatorNetMLP
from isaaclab.utils.buffers import DelayBuffer
from .contract import MAX_DELAY


class DelayedGo1ActuatorNet(ActuatorNetMLP):
    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.positions_delay_buffer = DelayBuffer(MAX_DELAY, self._num_envs, device=self._device)
        self.motor_strength = torch.ones(self._num_envs, 1, device=self._device)
        # WTW's source uses 5 ms physics. Preserve 0/5/10 ms history on
        # our 2 ms grid; 5 ms is the midpoint between samples at 4 and 6 ms.
        self._joint_pos_error_history = torch.zeros(self._num_envs, 6, self.num_joints, device=self._device)
        self._joint_vel_history = torch.zeros_like(self._joint_pos_error_history)

    def reset(self, env_ids):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        count = self._num_envs if isinstance(ids, slice) else len(ids)
        lags = torch.randint(0, MAX_DELAY + 1, (count,), dtype=torch.int, device=self._device)
        self.positions_delay_buffer.set_time_lag(lags, env_ids)
        self.positions_delay_buffer.reset(env_ids)
        self.motor_strength[ids] = torch.empty(count, 1, device=self._device).uniform_(.8, 1.2)

    def compute(self, control_action, joint_pos, joint_vel):
        target = self.positions_delay_buffer.compute(control_action.joint_positions)
        self._joint_pos_error_history = self._joint_pos_error_history.roll(1, 1)
        self._joint_vel_history = self._joint_vel_history.roll(1, 1)
        self._joint_pos_error_history[:, 0] = target - joint_pos
        self._joint_vel_history[:, 0] = joint_vel
        self._joint_vel.copy_(joint_vel)
        def samples(history):
            return torch.stack((history[:, 0], .5 * (history[:, 2] + history[:, 3]), history[:, 5]), dim=-1).reshape(-1, 3)
        pos = samples(self._joint_pos_error_history) * self.cfg.pos_scale
        vel = samples(self._joint_vel_history) * self.cfg.vel_scale
        inputs = torch.cat((pos, vel) if self.cfg.input_order == 'pos_vel' else (vel, pos), dim=-1)
        with torch.inference_mode():
            raw = self.network(inputs).reshape(self._num_envs, self.num_joints)
        self.computed_effort = raw * self.cfg.torque_scale * self.motor_strength
        self.applied_effort = self._clip_effort(self.computed_effort)
        control_action.joint_efforts = self.applied_effort
        control_action.joint_positions = None
        control_action.joint_velocities = None
        return control_action
