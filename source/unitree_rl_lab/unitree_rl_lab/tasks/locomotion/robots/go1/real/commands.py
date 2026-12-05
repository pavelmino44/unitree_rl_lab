"""Go2-style command sampling and separate evidence of actual translation."""
import torch
from isaaclab.utils import configclass
from ..commands import Go1VelocityCommand, Go1VelocityCommandCfg
from .contract import sample_command_modes
from .motion_evidence import moving_samples


class Go1OnsiteVelocityCommand(Go1VelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._moving_metric_steps = torch.zeros(self.num_envs, device=self.device)
        self._curriculum_evidence = torch.zeros(3, device=self.device)
        for name in ('moving_relative_error', 'moving_progress_ratio'):
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

    def _resample_command(self, env_ids):
        if self.cfg.fixed_command is not None:
            self.vel_command_b[env_ids] = self.vel_command_b.new_tensor(self.cfg.fixed_command)
            self.is_standing_env[env_ids] = False
        elif self.cfg.sampling_mode == 'uniform':
            # Original Go2 sampler: independently sample vx/vy/yaw, then stand mask.
            super()._resample_command(env_ids)
        elif self.cfg.sampling_mode == 'onsite':
            cap = max(abs(v) for v in self.cfg.ranges.lin_vel_x)
            yaw = max(abs(v) for v in self.cfg.ranges.ang_vel_z)
            commands, standing = sample_command_modes(len(env_ids), cap, yaw, device=self.device)
            self.vel_command_b[env_ids] = commands
            self.is_standing_env[env_ids] = standing
        else:
            raise ValueError('sampling_mode must be uniform or onsite')

    def _update_metrics(self):
        super()._update_metrics()
        eligible, error, progress = moving_samples(
            self.command[:, :2], self.robot.data.root_lin_vel_b[:, :2],
            self.is_standing_env, self.cfg.min_moving_command,
        )
        self._moving_metric_steps += eligible
        denominator = self._moving_metric_steps.clamp_min(1.)
        for name, sample in (('moving_relative_error', error), ('moving_progress_ratio', progress)):
            current = self.metrics[name]
            current[eligible] += ((sample - current) / denominator)[eligible]
        self._curriculum_evidence += torch.stack((eligible.sum(), error[eligible].sum(), progress[eligible].sum()))

    def consume_curriculum_evidence(self):
        result = self._curriculum_evidence.clone()
        self._curriculum_evidence.zero_()
        return result

    def reset(self, env_ids=None):
        result = super().reset(env_ids)
        self._moving_metric_steps[slice(None) if env_ids is None else env_ids] = 0
        # Global evidence spans completed episodes; per-env reset must not clear it.
        return result


@configclass
class Go1OnsiteVelocityCommandCfg(Go1VelocityCommandCfg):
    class_type: type = Go1OnsiteVelocityCommand
    fixed_command: tuple | None = None
    sampling_mode: str = 'uniform'
    min_moving_command: float = .02
