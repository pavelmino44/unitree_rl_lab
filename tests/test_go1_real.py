"""CPU config/export/physics-interface regressions; no Isaac or robot is started."""
import ast
import importlib
import importlib.util
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import yaml
from test_go1_safety import PACKAGE, NAMES, OFFSET, ASSET, load, module, action_type, JointPositionFixture
from test_go1_training import Record, configclass, FunctionRegistry, command_type, load_config_contracts
from test_go1_deploy_export import Config, exporter

contract = load('real.contract')
ROOT = Path(__file__).resolve().parents[1]
ISAAC = Path(os.environ.get('ISAACLAB_SOURCE_ROOT', ROOT.parent / 'IsaacLab'))


def isaac_file(short, relative):
    p = ISAAC / relative
    if not p.exists(): p = ISAAC / short
    if not p.exists(): raise unittest.SkipTest('Set ISAACLAB_SOURCE_ROOT to the pinned IsaacLab checkout')
    return p


def selected(path, names, context):
    tree = ast.parse(path.read_text())
    body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec'), context)
    return context


def delay_class():
    context = {'torch': torch, 'Sequence': list}
    selected(isaac_file('circular_buffer.py', 'source/isaaclab/isaaclab/utils/buffers/circular_buffer.py'), {'CircularBuffer'}, context)
    selected(isaac_file('delay_buffer.py', 'source/isaaclab/isaaclab/utils/buffers/delay_buffer.py'), {'DelayBuffer'}, context)
    return context['DelayBuffer']


class NetFixture:
    def __init__(self, cfg, *a, **k):
        self.cfg, self._num_envs, self.num_joints, self._device = cfg, 2, 1, 'cpu'
        self._joint_vel = torch.zeros(2, 1)
        self._joint_pos_error_history = torch.zeros(2, 3, 1)
        self._joint_vel_history = torch.zeros_like(self._joint_pos_error_history)
        self.network = lambda x: torch.zeros(x.shape[0], 1)
    def reset(self, ids):
        self._joint_pos_error_history[ids] = 0
        self._joint_vel_history[ids] = 0
    def _clip_effort(self, efforts): return efforts.clamp(-23.7, 23.7)


@configclass
class BaseEnv:
    scene = Record(robot=Record(), terrain=Record(physics_material=Record(static_friction=1., dynamic_friction=1.)))
    observations = Record(policy=Record(enable_corruption=True))
    curriculum = Record()
    rewards = Record(marker='unchanged Go2 rewards')
    def __post_init__(self): pass


@configclass
class BaseEvents:
    reset_base = Record(func=lambda *a: None, mode='reset', params={'pose_range': {}, 'velocity_range': {}})


class ManagerFixture:
    def __init__(self, cfg, env): self.cfg, self._env = cfg, env
    def reset(self, env_ids=None): pass


def real_module():
    base, fixtures = action_type()
    mdp = FunctionRegistry()
    reward_contracts, _ = load_config_contracts()
    fixtures.update({
        'isaaclab.managers': module('managers', EventTermCfg=Record, SceneEntityCfg=Record,
                                   CurriculumTermCfg=Record, ManagerTermBase=ManagerFixture),
        'isaaclab.utils': module('utils', configclass=configclass),
        'isaaclab.assets': module('assets', Articulation=object),
        'isaaclab.sim': module('sim'),
        'isaaclab.actuators': module('actuators', DelayedPDActuatorCfg=Record, ActuatorNetMLP=NetFixture),
        'isaaclab.utils.buffers': module('buffers', DelayBuffer=delay_class()),
        'isaaclab_assets.robots.unitree': module('unitree', GO1_ACTUATOR_CFG=Record(input_idx=[0,1,2], input_order='pos_vel', pos_scale=-1., vel_scale=1., torque_scale=1.)),
        'unitree_rl_lab.assets.robots.go1': module('go1', GO1_SDK_JOINTS=NAMES,
            UNITREE_GO1_CFG=Record(actuators={}), GO1_ASSET_DIR=ASSET, GO1_PHYSICS_MANIFEST=ASSET/'physics.json'),
        'unitree_rl_lab.tasks.locomotion': module('locomotion', mdp=mdp),
        PACKAGE+'.velocity_env_cfg': module('cfg', Go1FlatEnvCfg=BaseEnv, Go1ActionsCfg=Record,
                                          Go1EventsCfg=BaseEvents, Go1RewardsCfg=reward_contracts.Go1RewardsCfg),
        PACKAGE+'.agents': module('agents', Go1FlatPPORunnerCfg=Record),
        PACKAGE+'.commands': command_type(),
    })
    fixtures['isaaclab'] = module('isaaclab', sim=fixtures['isaaclab.sim'], __path__=[])
    with patch.dict(sys.modules, fixtures), patch(PACKAGE+'.real.network_file.ensure_go1_network', return_value='/validated-local/unitree_go1.pt'):
        for name in ('real.asset', 'real.commands', 'real.events', 'real.actions', 'real.actuator_net', 'real.env_cfg', 'real.curriculum'):
            sys.modules.pop(PACKAGE+'.'+name, None)
        cfg = load('real.env_cfg')
        action = load('real.actions')
        events = load('real.events')
        net = load('real.actuator_net')
    return cfg, action, events, net, fixtures


class RealProfile(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.cfg, cls.action, cls.events, cls.net, cls.fixtures = real_module()

    def test_domain_ranges_and_startup_order(self):
        cfg = self.cfg.Go1RealEnvCfg()
        cfg.__post_init__()
        self.assertEqual(list(vars(cfg.events))[0], 'validate_physics')
        self.assertEqual(cfg.events.add_base_mass.params['mass_distribution_params'], (-.5, 2.))
        self.assertTrue(cfg.events.add_base_mass.params['recompute_inertia'])
        self.assertEqual(cfg.events.push_robot.interval_range_s, (8., 12.))
        self.assertEqual(cfg.events.actuator_gains.params['stiffness_distribution_params'], (.8, 1.2))
        actuator = cfg.scene.robot.actuators['GO1']
        self.assertEqual((actuator.stiffness, actuator.damping, actuator.min_delay, actuator.max_delay), (20., .5, 0, 7))
        self.assertEqual(actuator.velocity_limit_sim, 30.)
        self.assertEqual(actuator.viscous_friction, .05)
        self.assertEqual(cfg.actions.JointPositionAction.scale['.*_hip_joint'], .125)
        self.assertEqual(cfg.actions.JointPositionAction.scale['.*_calf_joint'], .25)
        self.assertTrue(cfg.observations.policy.enable_corruption)
        self.assertEqual(cfg.commands.base_velocity.sampling_mode, 'uniform')
        self.assertEqual(cfg.commands.base_velocity.ranges.ang_vel_z, (-1.,1.))
        self.assertEqual(cfg.commands.base_velocity.resampling_time_range, (10.,10.))
        self.assertEqual(cfg.curriculum.lin_vel_cmd_levels.params['increment'], .06)

    def test_net_has_distinct_calf_saturation_and_no_ineffective_gain_dr(self):
        with patch.dict(sys.modules, self.fixtures), patch(PACKAGE+'.real.network_file.ensure_go1_network', return_value='/validated-local/unitree_go1.pt'):
            cfg = self.cfg.Go1RealNetEnvCfg(); cfg.__post_init__()
        self.assertIsNone(cfg.events.actuator_gains)
        groups = cfg.scene.robot.actuators
        self.assertEqual(groups['GO1_calf'].saturation_effort, 35.55)
        self.assertEqual(groups['GO1_hip_thigh'].saturation_effort, 23.7)
        self.assertEqual(groups['GO1_calf'].stiffness, 20.)
        self.assertEqual(groups['GO1_calf'].network_file, '/validated-local/unitree_go1.pt')

    def test_evaluation_does_not_randomize_payload_or_push_by_default(self):
        cfg = self.cfg.Go1RealPlayEnvCfg(); cfg.__post_init__()
        self.assertIsNone(cfg.events.add_base_mass)
        self.assertIsNone(cfg.events.push_robot)
        self.assertIsNone(cfg.curriculum)
        self.assertEqual(cfg.commands.base_velocity.fixed_command, (.3, 0., 0.))

    def test_command_mixture_has_stops_turns_and_correct_radius(self):
        commands, standing = contract.sample_command_modes(20000, .7, .6, device='cpu', generator=torch.Generator().manual_seed(7))
        turn = (commands[:,0] == 0) & (commands[:,2] != 0)
        arc = (commands[:,0] != 0) & (commands[:,2] != 0)
        self.assertTrue(torch.all(commands[:,1] == 0))
        self.assertTrue(.09 < float(standing.float().mean()) < .11)
        self.assertTrue(.19 < float(turn.float().mean()) < .21)
        radius = commands[arc,0] / commands[arc,2].abs()
        self.assertTrue(torch.all((radius >= 3.-1e-5) & (radius <= 4.+1e-5)))
        self.assertTrue(torch.all(commands[arc,2].abs() >= .1-1e-6))
        early, _ = contract.sample_command_modes(1000, .06, .6, device='cpu')
        self.assertLessEqual(float(early[:,0].abs().max()), .06)

    def test_passive_friction_ranges_are_separate_and_partial(self):
        called = {}
        robot = NS(device='cpu', num_joints=12,
            write_joint_friction_coefficient_to_sim=lambda **kwargs: called.update(kwargs),
            write_joint_armature_to_sim=lambda values, **kwargs: called.update(armature=values))
        self.events.randomize_passive_joints(NS(num_envs=128, scene={'robot': robot}), [2,3,7])
        self.assertEqual(tuple(called['joint_friction_coeff'].shape), (3,12))
        self.assertTrue(torch.all(called['joint_viscous_friction_coeff'] <= .1))
        self.assertTrue(torch.all(called['joint_friction_coeff'] <= .3))
        self.assertTrue(torch.all((called['armature'] >= .008) & (called['armature'] <= .012)))
        self.assertEqual(called['env_ids'].tolist(), [2,3,7])

    def test_real_action_checks_nominal_lowcmd_even_with_zero_net_gains(self):
        q = torch.tensor(OFFSET)[None].repeat(2,1)
        data = NS(default_joint_pos=q.clone(), joint_pos=q.clone(), joint_vel=torch.zeros_like(q),
                  default_joint_stiffness=torch.zeros_like(q), default_joint_damping=torch.zeros_like(q))
        cfg = NS(min_target=contract.Q_MIN, max_target=contract.Q_MAX, clip=None,
                 max_delta_rad=contract.MAX_TARGET_STEP, raw_action_clip=math.inf, check_torques=True, collision_check='none')
        with patch.dict(sys.modules, self.fixtures):
            term = self.action.Go1RealPositionAction(cfg, NS(num_envs=2, robot=NS(data=data)))
        self.assertTrue(torch.all(term._kp == 20.))
        self.assertTrue(torch.all(term._kd == .5))
        term.reset()
        data.joint_pos[0,0] -= 2.
        previous = term._last_target.clone()
        term.process_actions(torch.zeros_like(q))
        self.assertEqual(term.safety_metrics['torque_reject'].tolist(), [1.,0.])
        torch.testing.assert_close(term._processed_actions[0], previous[0])
        values = term.export_deploy_overrides()
        self.assertEqual(values['stiffness'], [20.]*12)
        self.assertEqual(values['damping'], [.5]*12)
        self.assertEqual(term.export_safety_config()['max_target'], list(contract.Q_MAX))

    def test_native_intersection_never_requests_out_of_sdk_or_usd(self):
        legacy = load('safety_reference.joint_limits')
        self.assertTrue(all(max(a,b) == c for a,b,c in zip(legacy.Q_MIN, contract.SDK_Q_MIN, contract.Q_MIN)))
        self.assertTrue(all(min(a,b) == c for a,b,c in zip(legacy.Q_MAX, contract.SDK_Q_MAX, contract.Q_MAX)))

    def test_net_preserves_five_and_ten_ms_history_at_two_ms_physics(self):
        cfg = NS(pos_scale=-1., vel_scale=1., torque_scale=1., input_order='pos_vel')
        motor = self.net.DelayedGo1ActuatorNet(cfg)
        motor.positions_delay_buffer.set_time_lag(0)
        captured = []
        motor.network = lambda inputs: captured.append(inputs.clone()) or torch.zeros(inputs.shape[0],1)
        for step in range(8):
            target = torch.full((2,1), float(step))
            motor.compute(NS(joint_positions=target, joint_velocities=torch.zeros_like(target), joint_efforts=torch.zeros_like(target)), torch.zeros_like(target), target*2)
        torch.testing.assert_close(captured[-1][0], torch.tensor([-7., -4.5, -2., 14., 9., 4.]))
        motor.reset([0])
        self.assertTrue(torch.all(motor._joint_pos_error_history[0] == 0))
        self.assertTrue(torch.any(motor._joint_pos_error_history[1] != 0))

    def test_upstream_delayed_pd_delays_physics_ticks_not_policy_ticks(self):
        class Base:
            def __init__(self, cfg, *a, **k):
                self.cfg, self._num_envs, self._device = cfg, 1, 'cpu'
                self.stiffness, self.damping = torch.tensor([[20.]]), torch.tensor([[.5]])
            def _clip_effort(self, effort): return effort.clamp(-23.7,23.7)
        context={'torch':torch, 'Sequence':list, 'ActuatorBase':Base, 'DelayBuffer':delay_class(),
                 'IdealPDActuatorCfg':object,'DelayedPDActuatorCfg':object,'ArticulationActions':object}
        selected(isaac_file('actuator_pd.py','source/isaaclab/isaaclab/actuators/actuator_pd.py'),
                 {'IdealPDActuator','DelayedPDActuator'},context)
        motor=context['DelayedPDActuator'](NS(min_delay=7,max_delay=7))
        motor.reset(None)
        output=[]
        for i in range(10):
            control=NS(joint_positions=torch.tensor([[i*.01]]), joint_velocities=torch.zeros(1,1), joint_efforts=torch.zeros(1,1))
            result=motor.compute(control, torch.zeros(1,1), torch.zeros(1,1))
            output.append(float(result.joint_efforts[0,0]))
        self.assertEqual(output[:8],[0.]*8)
        self.assertAlmostEqual(output[8],.2,places=6)  # 7*2 ms lag, not 7*20 ms

    def test_loaded_physics_readback_and_rejection_of_old_mjcf_damping(self):
        import json
        spec = json.loads((ASSET/'physics.json').read_text())
        names = list(spec['bodies'])
        masses = torch.tensor([[spec['bodies'][n]['mass_kg'] for n in names]])
        coms = torch.zeros(1, len(names), 7)
        coms[0,:,:3] = torch.tensor([spec['bodies'][n]['com_m'] for n in names])
        inertias = torch.tensor([[spec['bodies'][n]['inertia_kgm2'] for n in names]])
        passive = torch.tensor([.15,.15,.05]).expand(1,12,3).clone()
        view = NS(get_dof_friction_properties=lambda: passive,
            get_dof_stiffnesses=lambda: torch.zeros(1,12), get_dof_dampings=lambda: torch.zeros(1,12),
            get_dof_armatures=lambda: torch.full((1,12),.01), get_dof_max_velocities=lambda: torch.full((1,12),30.),
            get_masses=lambda: masses, get_coms=lambda: coms, get_inertias=lambda: inertias)
        motor = NS(stiffness=torch.full((1,12),20.), damping=torch.full((1,12),.5), joint_indices=slice(None),
                   effort_limit=torch.tensor([contract.TORQUE_LIMITS]))
        robot = NS(is_fixed_base=False, joint_names=NAMES, body_names=names, num_joints=12,
                   root_physx_view=view, actuators={'GO1':motor})
        env = NS(scene={'robot':robot}, physics_dt=.002, step_dt=.02)
        self.events.validate_real_profile(env)
        passive[:,:,2] = torch.tensor([1.,2.,2.]*4)
        with self.assertRaisesRegex(RuntimeError,'Stale passive friction'):
            self.events.validate_real_profile(env)

    def test_export_nominal_gains_after_randomized_env_zero(self):
        from test_go1_deploy_export import export_fixture, EXPORTER
        # First exercise the real generic hook and child method with a real export fixture.
        from test_go1_safety import make_action
        action, data = make_action(count=1)
        action.export_deploy_overrides = self.action.Go1RealPositionAction.export_deploy_overrides.__get__(action)
        data.default_joint_stiffness.fill_(23.1); data.default_joint_damping.fill_(.43)
        data.joint_names=NAMES
        action.cfg=Config(**vars(action.cfg), class_type=type(action), asset_name='robot', debug_vis=False,
            preserve_order=True, use_default_offset=True, joint_names=NAMES, scale={'.*':.25}, offset=0.)
        env=NS(scene={'robot':NS(data=data)}, cfg=NS(scene=NS(robot=NS(joint_sdk_names=NAMES)), sim=NS(dt=.002), decimation=10,commands=NS()),
            action_manager=NS(active_terms=['JointPositionAction'],_terms={'JointPositionAction':action}),
            observation_manager=NS(active_terms={'policy':[]},_group_obs_term_cfgs={'policy':[]}))
        with tempfile.TemporaryDirectory() as folder:
            exporter()(env,folder)
            result=yaml.safe_load((Path(folder)/'params/deploy.yaml').read_text())
        self.assertEqual(result['stiffness'], [20.]*12)
        self.assertEqual(result['damping'], [.5]*12)
        self.assertTrue(result['go1_real']['sdk_safety_required'])


if __name__ == '__main__': unittest.main()
