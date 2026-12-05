"""Nominal LowCmd safety and export independent of motor-model/DR gains."""
import torch
from isaaclab.utils import configclass

from ..actions import RateLimitedJointPositionAction, RateLimitedJointPositionActionCfg
from .contract import KD, KP, Q_MAX, Q_MIN


class Go1RealPositionAction(RateLimitedJointPositionAction):
    target_bound_profile = 'USD_intersect_native_Go1'

    def _target_limit_contract(self):
        return Q_MIN, Q_MAX

    def _safety_gains(self):
        # An actuator net does not use PD gains, and DR gains are not LowCmd gains.
        return torch.full_like(self._offset, KP), torch.full_like(self._offset, KD)

    def _collision_start(self):
        # FreeDog's external checker receives measured state, not last target.
        return self._asset.data.joint_pos[:, self._joint_ids]

    def export_deploy_overrides(self):
        from .provenance import source_provenance
        return {
            'stiffness': [KP] * 12,
            'damping': [KD] * 12,
            'go1_real': {
                'profile': 'v7_real', 'policy_hz': 50, 'lowcmd_stream_hz': 500,
                'use_sim_time_on_hardware': False, 'command_timeout_s': 0.4,
                'stand_duration_s': 3.0, 'settle_duration_s': 1.0,
                'sdk_safety_required': True,
                'sdk_commit': 'b91bb9d87c0e7d1e00c0c14c43b301fe324ca619',
                'five_degree_step_is_policy_smoothing': True,
                'sim_filter_is_not_native_PowerProtect': True,
                'actuator_classes': sorted({type(a).__name__ for a in self._asset.actuators.values()}) if hasattr(self._asset, 'actuators') else [],
                'source': source_provenance(),
                'reference_actuator_network_sha256': 'd7ae096eb4cbee2ff40e394bbee07c6d95fef340007531ca0eb97ea3367b1027',
            },
        }


@configclass
class Go1RealPositionActionCfg(RateLimitedJointPositionActionCfg):
    class_type: type = Go1RealPositionAction
    min_target: tuple = tuple(Q_MIN)
    max_target: tuple = tuple(Q_MAX)
