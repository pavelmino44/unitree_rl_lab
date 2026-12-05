"""Preserve every reward function/parameter and isolate real-only weights."""
import sys
import unittest
from unittest.mock import patch

import torch
from test_go1_real import real_module
import test_go1_real_curriculum as curriculum_tests
from test_go1_safety import PACKAGE
from test_go1_training import normalized


class RealRewardContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg, _, _, _, cls.fixtures = real_module()
        cls.base = cls.fixtures[PACKAGE + '.velocity_env_cfg'].Go1RewardsCfg

    def test_same_terms_functions_and_parameters_only_five_weights_change(self):
        original, real = self.base(), self.cfg.Go1RealRewardsCfg()
        self.assertEqual(set(vars(original)), set(vars(real)))
        changed = {}
        for name, old in vars(original).items():
            new = getattr(real, name)
            self.assertIs(new.func, old.func, name)
            self.assertEqual(normalized(getattr(new, 'params', {})), normalized(getattr(old, 'params', {})), name)
            self.assertEqual(set(vars(new)), set(vars(old)), name)
            if old.weight != new.weight:
                changed[name] = (old.weight, new.weight)
        self.assertEqual(changed, {'track_lin_vel_xy': (1.5, 3.), 'track_ang_vel_z': (.75, 1.5),
            'action_rate': (-.1, -.01), 'joint_pos': (-.7, -.14), 'air_time_variance': (-1., -.2)})

    def test_weight_changes_do_not_leak_to_t3_or_another_instance(self):
        real = self.cfg.Go1RealEnvCfg()
        second = self.cfg.Go1RealNetEnvCfg()
        real.rewards.action_rate.weight = -9.
        real.rewards.joint_pos.params['stand_still_scale'] = 999.
        self.assertEqual(self.base().action_rate.weight, -.1)
        self.assertEqual(second.rewards.action_rate.weight, -.01)
        self.assertEqual(self.base().joint_pos.params['stand_still_scale'], 5.)
        self.assertEqual(second.rewards.joint_pos.params['stand_still_scale'], 5.)

    def test_curriculum_gate_is_invariant_to_tracking_weight_scaling(self):
        # Execute the real curriculum with identical motion and normalized
        # tracking at the old/new reward weights. Reweighting cannot fake progress.
        helper = curriculum_tests.MovingCurriculumTests()
        with patch.dict(sys.modules, self.fixtures):
            from test_go1_safety import load
            helper.curr = load('real.curriculum')
        results = []
        for weight in (1.5, 3.):
            env, command, curriculum = helper.env()
            env.reward_manager.get_term_cfg = lambda _, weight=weight: type('Term', (), {'weight': weight})()
            env.reward_manager._episode_sums['track_lin_vel_xy'].fill_(.9*env.max_episode_length_s*weight)
            command.evidence = torch.tensor([100., 100., 0.])  # stationary
            env.common_step_counter = 11
            curriculum(env, torch.arange(env.num_envs))
            results.append(curriculum.last_report)
        self.assertAlmostEqual(results[0]['tracking'], results[1]['tracking'])
        self.assertFalse(results[0]['advanced'])
        self.assertFalse(results[1]['advanced'])


if __name__ == '__main__':
    unittest.main()
