"""CPU evidence: asynchronous resets, actual motion gates and sampling paths."""
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from test_go1_real import real_module
from test_go1_safety import load
from test_go1_training import LOCOMOTION, load_file


class MovingCurriculumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg, _, _, _, fixtures = real_module()
        cls.fixtures = fixtures
        with patch.dict(sys.modules, fixtures):
            cls.curr = load('real.curriculum')
            cls.commands = load('real.commands')
        cls.motion = load('real.motion_evidence')

    def env(self, *, count=4):
        command = NS(cfg=NS(ranges=NS(lin_vel_x=(-.06,.06), lin_vel_y=(-.06,.06)),
                            limit_ranges=NS(lin_vel_x=(-.7,.7),lin_vel_y=(-.24,.24))))
        command.evidence = torch.tensor([100., 0., 100.])
        def consume():
            result=command.evidence.clone();command.evidence.zero_();return result
        command.consume_curriculum_evidence=consume
        env=NS(device='cpu',num_envs=count,common_step_counter=0,max_episode_length=10,
            max_episode_length_s=20.,episode_length_buf=torch.full((count,),10,dtype=torch.long),
            command_manager=NS(get_term=lambda _:command),
            reward_manager=NS(get_term_cfg=lambda _:NS(weight=1.5),
                _episode_sums={'track_lin_vel_xy':torch.full((count,),29.6)}))
        return env,command,self.curr.Go1MovingVelocityCurriculum(None,env)

    def test_asynchronous_resets_advance_without_any_modulo_zero_reset(self):
        env,command,curr=self.env()
        phases=torch.tensor([1,3,6,9])
        advanced_step=None
        for step in range(1,16):
            ids=((phases+step)%10==0).nonzero().flatten()
            if not len(ids): continue
            self.assertNotEqual(step%10,0)
            env.common_step_counter=step
            curr(env,ids)
            if command.cfg.ranges.lin_vel_x[1]>.06:
                advanced_step=step;break
        self.assertEqual(advanced_step,11)
        self.assertAlmostEqual(command.cfg.ranges.lin_vel_x[1],.12)

    def test_existing_modulo_gate_reproduces_stall_with_good_episode_rewards(self):
        original = load_file('original_go1_curriculum', LOCOMOTION / 'mdp/curriculums.py')
        env, command, _ = self.env()
        phases = torch.tensor([1, 3, 6, 9])
        calls = 0
        for step in range(1, 101):
            ids = ((phases + step) % 10 == 0).nonzero().flatten()
            if not len(ids):
                continue
            env.common_step_counter = step
            original.lin_vel_cmd_levels(env, ids, increment=.06)
            calls += 1
        self.assertEqual(calls, 40)
        self.assertEqual(command.cfg.ranges.lin_vel_x, (-.06, .06))

    def test_high_reward_stationary_policy_does_not_advance(self):
        env,command,curr=self.env()
        command.evidence=torch.tensor([100.,100.,0.])  # zero velocity: error=1, progress=0
        env.common_step_counter=11
        curr(env,torch.arange(4))
        self.assertEqual(command.cfg.ranges.lin_vel_x,(-.06,.06))
        self.assertFalse(curr.last_report['advanced'])
        self.assertGreater(curr.last_report['tracking'],.98)

    def test_initialization_and_single_lucky_episode_are_insufficient(self):
        env,command,curr=self.env()
        env.episode_length_buf.zero_()
        env.common_step_counter=100
        curr(env,torch.arange(4))
        self.assertEqual(curr._episode_count,0)
        env.episode_length_buf.fill_(10)
        curr(env,torch.tensor([0]))
        self.assertEqual(curr._episode_count,1)
        self.assertEqual(command.cfg.ranges.lin_vel_x,(-.06,.06))
        self.assertEqual(curr.last_report,{})

    def test_short_fallen_episodes_do_not_pass_full_horizon_reward_gate(self):
        env,command,curr=self.env()
        env.common_step_counter=11
        env.reward_manager._episode_sums['track_lin_vel_xy'].fill_(1.)
        curr(env,torch.arange(4))
        self.assertFalse(curr.last_report['advanced'])
        self.assertEqual(command.cfg.ranges.lin_vel_x,(-.06,.06))

    def test_true_tracking_advances_once_per_window_and_respects_caps(self):
        env,command,curr=self.env()
        command.cfg.ranges.lin_vel_x=(-.69,.69)
        command.cfg.ranges.lin_vel_y=(-.24,.24)
        env.common_step_counter=11
        curr(env,torch.arange(4))
        self.assertEqual(command.cfg.ranges.lin_vel_x,(-.7,.7))
        self.assertEqual(command.cfg.ranges.lin_vel_y,(-.24,.24))
        self.assertEqual(curr._episode_count,0)
        self.assertTrue(torch.all(command.evidence==0))
        self.assertEqual(float(curr._reward_sum),0.)

    def test_standing_or_pure_yaw_never_supplies_translation_evidence(self):
        cmd=torch.tensor([[0.,0.],[0.,0.],[.3,0.],[0.,-.2]])
        vel=torch.tensor([[0.,0.],[0.,0.],[.3,0.],[0.,-.2]])
        eligible,error,progress=self.motion.moving_samples(cmd,vel,torch.tensor([True,False,False,False]),.02)
        self.assertEqual(eligible.tolist(),[False,False,True,True])
        torch.testing.assert_close(error[eligible],torch.zeros(2))
        torch.testing.assert_close(progress[eligible],torch.ones(2))
        eligible,error,progress=self.motion.moving_samples(cmd,torch.zeros_like(cmd),torch.zeros(4,dtype=torch.bool),.02)
        torch.testing.assert_close(error[eligible],torch.ones(2))
        torch.testing.assert_close(progress[eligible],torch.zeros(2))

    def test_opposite_motion_and_nonfinite_telemetry_cannot_qualify(self):
        cmd=torch.tensor([[.3,0.],[.3,0.]])
        vel=torch.tensor([[-.3,0.],[float('nan'),0.]])
        _,error,progress=self.motion.moving_samples(cmd,vel,torch.zeros(2,dtype=torch.bool),.02)
        self.assertGreaterEqual(float(error[0]),2.)
        self.assertLess(float(progress[0]),0.)
        self.assertTrue(torch.isfinite(error).all())
        self.assertGreater(float(error[1]),100.)

    def test_command_metrics_partial_reset_preserves_global_evidence(self):
        cfg=self.commands.Go1OnsiteVelocityCommandCfg(debug_vis=False)
        data=NS(root_lin_vel_b=torch.zeros(2,3),root_ang_vel_b=torch.zeros(2,3),root_pos_w=torch.zeros(2,3))
        env=NS(num_envs=2,device='cpu',scene={'robot':NS(data=data,is_initialized=True)})
        term=self.commands.Go1OnsiteVelocityCommand(cfg,env)
        term.is_standing_env=torch.zeros(2,dtype=torch.bool)
        term.command[:,0]=.3
        data.root_lin_vel_b[1,0]=.3
        term._update_metrics()
        torch.testing.assert_close(term.metrics['moving_progress_ratio'],torch.tensor([0.,1.]))
        torch.testing.assert_close(term.metrics['moving_relative_error'],torch.tensor([1.,0.]))
        term.reset([0])
        self.assertEqual(float(term._moving_metric_steps[0]),0.)
        self.assertEqual(float(term._moving_metric_steps[1]),1.)
        torch.testing.assert_close(term.consume_curriculum_evidence(),torch.tensor([2.,1.,1.]))
        self.assertTrue(torch.all(term.consume_curriculum_evidence()==0))

    def test_uniform_path_delegates_to_go2_parent_sampler(self):
        cfg=self.commands.Go1OnsiteVelocityCommandCfg(debug_vis=False)
        data=NS(root_lin_vel_b=torch.zeros(2,3),root_ang_vel_b=torch.zeros(2,3),root_pos_w=torch.zeros(2,3))
        term=self.commands.Go1OnsiteVelocityCommand(cfg,NS(num_envs=2,device='cpu',scene={'robot':NS(data=data,is_initialized=True)}))
        parent=self.commands.Go1OnsiteVelocityCommand.__mro__[1]
        with patch.object(parent,'_resample_command',create=True) as original:
            term._resample_command([0,1])
        original.assert_called_once_with([0,1])


if __name__=='__main__':unittest.main()
