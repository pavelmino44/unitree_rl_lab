"""Movement-gated evidence windows; independent of exact global reset phases."""
import torch
from isaaclab.managers import ManagerTermBase


class Go1MovingVelocityCurriculum(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._reward_sum = torch.zeros((), device=env.device)
        self._episode_count = 0
        self._last_check_step = env.common_step_counter
        self.last_report = {}

    def __call__(self, env, env_ids, reward_term_name='track_lin_vel_xy', increment=.06,
                 threshold=.8, min_progress=.5, max_relative_error=.7):
        if increment <= 0 or not 0 < threshold <= 1:
            raise ValueError('Invalid Go1 movement curriculum parameters')
        command = env.command_manager.get_term('base_velocity')
        weight = env.reward_manager.get_term_cfg(reward_term_name).weight
        if weight <= 0:
            raise ValueError('Tracking weight must be positive')
        if env_ids is None or isinstance(env_ids, slice):
            ids = torch.arange(env.num_envs, device=env.device)[slice(None) if env_ids is None else env_ids]
        else:
            ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
        valid = env.episode_length_buf[ids] > 0
        scores = env.reward_manager._episode_sums[reward_term_name][ids]
        self._reward_sum += scores[valid].sum()
        self._episode_count += int(valid.sum().item())
        elapsed = env.common_step_counter - self._last_check_step
        # No modulo equality: asynchronous reset phases cannot starve this check.
        if self._episode_count >= env.num_envs and elapsed >= env.max_episode_length:
            tracking = float(self._reward_sum / (self._episode_count * env.max_episode_length_s * weight))
            count, error_sum, progress_sum = command.consume_curriculum_evidence().detach().cpu().tolist()
            relative_error = error_sum / count if count else 1.
            progress = progress_sum / count if count else 0.
            enough_samples = count >= env.num_envs * max(1, env.max_episode_length // 10)
            passed = (tracking >= threshold and enough_samples and
                      relative_error <= max_relative_error and progress >= min_progress)
            if passed:
                for name in ('lin_vel_x', 'lin_vel_y'):
                    low, high = getattr(command.cfg.ranges, name)
                    limit_low, limit_high = getattr(command.cfg.limit_ranges, name)
                    setattr(command.cfg.ranges, name, (max(limit_low, low-increment), min(limit_high, high+increment)))
            self.last_report = {'tracking': tracking, 'moving_samples': count,
                'moving_relative_error': relative_error, 'moving_progress': progress,
                'episodes': self._episode_count, 'advanced': passed,
                'max_vx': float(command.cfg.ranges.lin_vel_x[1])}
            print('[GO1 REAL CURRICULUM]', self.last_report, flush=True)
            self._reward_sum.zero_()
            self._episode_count = 0
            self._last_check_step = env.common_step_counter
        return float(command.cfg.ranges.lin_vel_x[1])
