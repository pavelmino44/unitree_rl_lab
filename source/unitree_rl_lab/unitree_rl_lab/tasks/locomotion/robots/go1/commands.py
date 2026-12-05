"""Uniform Go2-style commands with episode-mean Go1 diagnostics."""

from __future__ import annotations

import torch
from isaaclab.envs.mdp import UniformVelocityCommand
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz

from unitree_rl_lab.tasks.locomotion.mdp.commands import UniformLevelVelocityCommandCfg


class Go1VelocityCommand(UniformVelocityCommand):
    """Average actual samples, independently of command resampling intervals.

    Upstream velocity errors accumulate over an episode but are divided by
    max command duration. With 20 s episodes and 10 s commands this doubles
    the reported full-episode error. These metrics use running sample means.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._go1_env = env
        self._metric_steps = torch.zeros(self.num_envs, device=self.device)
        for name in (
            "velocity_x",
            "command_velocity_x",
            "angular_velocity_z",
            "command_angular_velocity_z",
        ):
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)
        for name in ("bound_clip", "step_clip", "nonfinite_reject", "torque_reject",
                     "collision_reject", "accepted", "exact_collision_check"):
            self.metrics["safety_" + name] = torch.zeros(self.num_envs, device=self.device)

    def _update_metrics(self):
        self._metric_steps += 1
        velocity = self.robot.data.root_lin_vel_b
        samples = {
            "error_vel_xy": torch.linalg.vector_norm(
                self.command[:, :2] - velocity[:, :2], dim=-1
            ),
            "error_vel_yaw": torch.abs(
                self.command[:, 2] - self.robot.data.root_ang_vel_b[:, 2]
            ),
            "velocity_x": velocity[:, 0],
            "command_velocity_x": self.command[:, 0],
            "angular_velocity_z": self.robot.data.root_ang_vel_b[:, 2],
            "command_angular_velocity_z": self.command[:, 2],
        }
        manager = getattr(self._go1_env, "action_manager", None)
        if manager is not None:
            term = manager.get_term("JointPositionAction")
            for name, value in term.safety_metrics.items():
                samples["safety_" + name] = value
        for name, sample in samples.items():
            self.metrics[name] += (sample - self.metrics[name]) / self._metric_steps

    def reset(self, env_ids=None):
        result = super().reset(env_ids)
        self._metric_steps[slice(None) if env_ids is None else env_ids] = 0
        return result

    def _set_debug_vis_impl(self, debug_vis: bool):
        # Keep the exact Go2 target/actual XY arrows, and add axial yaw arrows.
        super()._set_debug_vis_impl(debug_vis)
        if debug_vis and not hasattr(self, "goal_yaw_visualizer"):
            self.goal_yaw_visualizer = VisualizationMarkers(
                self.cfg.goal_yaw_visualizer_cfg
            )
            self.current_yaw_visualizer = VisualizationMarkers(
                self.cfg.current_yaw_visualizer_cfg
            )
        if hasattr(self, "goal_yaw_visualizer"):
            self.goal_yaw_visualizer.set_visibility(debug_vis)
            self.current_yaw_visualizer.set_visibility(debug_vis)

    def _debug_vis_callback(self, event):
        super()._debug_vis_callback(event)
        if not self.robot.is_initialized:
            return
        for visualizer, velocity, offset in (
            (self.goal_yaw_visualizer, self.command[:, 2], -0.12),
            (self.current_yaw_visualizer, self.robot.data.root_ang_vel_b[:, 2], 0.12),
        ):
            position = self.robot.data.root_pos_w.clone()
            position[:, 0] += offset
            position[:, 2] += 0.8
            scale, quat = self._resolve_yaw_velocity_to_arrow(velocity)
            visualizer.visualize(position, quat, scale)

    def _resolve_yaw_velocity_to_arrow(self, velocity: torch.Tensor):
        """Axial vector: +wz points up, -wz down, length tracks |wz|.

        Zero speed has zero longitudinal scale, so it cannot suggest rotation.
        The marker is a yaw component indicator, independent of body tilt.
        """
        scale = torch.empty((velocity.shape[0], 3), device=velocity.device)
        scale[:, 0] = velocity.abs() * 0.3
        scale[:, 1:] = 0.08
        zero = torch.zeros_like(velocity)
        pitch = torch.where(velocity >= 0, -torch.pi / 2, torch.pi / 2)
        return scale, quat_from_euler_xyz(zero, pitch, zero)


@configclass
class Go1VelocityCommandCfg(UniformLevelVelocityCommandCfg):
    class_type: type = Go1VelocityCommand
    goal_yaw_visualizer_cfg: VisualizationMarkersCfg = GREEN_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Command/go1_yaw_goal"
    )
    current_yaw_visualizer_cfg: VisualizationMarkersCfg = (
        BLUE_ARROW_X_MARKER_CFG.replace(prim_path="/Visuals/Command/go1_yaw_current")
    )


class Go1Task1VelocityCommand(Go1VelocityCommand):
    """Commands shaped like competition task 1 (straight, turn in place, arc).

    The uniform Go2 sampler draws vx, vy, wz independently, so pure in-place
    turns (vx = 0, |wz| = 0.1..0.6) and slow walking (|v| ~ 0.1) are rare.
    Here every resample picks one of the motion types with the configured
    probabilities; standing envs (rel_standing_envs) are still zeroed later
    by UniformVelocityCommand._update_command. cfg.ranges is ignored.
    """

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)  # heading / standing flags
        cfg = self.cfg
        n = len(env_ids)
        if n == 0:
            return
        dev = self.device

        def uniform(lo, hi):
            return torch.empty(n, device=dev).uniform_(lo, hi)

        def signed(lo, hi):
            sign = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
            return sign * uniform(lo, hi)

        probs = torch.tensor(
            [cfg.p_turn_in_place, cfg.p_straight, cfg.p_arc, cfg.p_backward], device=dev
        )
        kind = torch.multinomial(probs / probs.sum(), n, replacement=True)
        vx = torch.zeros(n, device=dev)
        vy = torch.zeros(n, device=dev)
        wz = torch.zeros(n, device=dev)
        # 0: turn in place
        m = kind == 0
        wz = torch.where(m, signed(*cfg.turn_wz), wz)
        # 1: straight (small yaw correction like an operator holding a line)
        m = kind == 1
        vx = torch.where(m, uniform(*cfg.forward_vx), vx)
        wz = torch.where(m, uniform(-cfg.straight_wz, cfg.straight_wz), wz)
        # 2: arc / walk + turn
        m = kind == 2
        vx = torch.where(m, uniform(*cfg.forward_vx), vx)
        wz = torch.where(m, signed(*cfg.arc_wz), wz)
        # 3: slow backward (recovering position in the corridor)
        m = kind == 3
        vx = torch.where(m, -uniform(*cfg.backward_vx), vx)
        # optional small lateral component on walking commands
        walking = (kind == 1) | (kind == 2)
        vy = torch.where(walking, uniform(-cfg.lateral_vy, cfg.lateral_vy), vy)
        self.vel_command_b[env_ids, 0] = vx
        self.vel_command_b[env_ids, 1] = vy
        self.vel_command_b[env_ids, 2] = wz


@configclass
class Go1Task1VelocityCommandCfg(Go1VelocityCommandCfg):
    class_type: type = Go1Task1VelocityCommand
    p_turn_in_place: float = 0.30
    p_straight: float = 0.25
    p_arc: float = 0.40
    p_backward: float = 0.05
    forward_vx: tuple[float, float] = (0.08, 0.70)  # [m/s]; task 1 needs 0.1..0.6
    backward_vx: tuple[float, float] = (0.08, 0.30)
    turn_wz: tuple[float, float] = (0.08, 0.80)     # [rad/s] |wz| of in-place turns
    arc_wz: tuple[float, float] = (0.05, 0.80)
    straight_wz: float = 0.05
    lateral_vy: float = 0.05
