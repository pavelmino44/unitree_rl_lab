"""New 20/.5 sim-to-real tasks, without changing T3 v6 or Go2."""
import copy

from isaaclab.managers import EventTermCfg as EventTerm, SceneEntityCfg, CurriculumTermCfg as CurrTerm
from isaaclab.utils import configclass
from unitree_rl_lab.assets.robots.go1 import GO1_SDK_JOINTS
from unitree_rl_lab.tasks.locomotion import mdp
from ..velocity_env_cfg import Go1FlatEnvCfg, Go1ActionsCfg, Go1EventsCfg, Go1RewardsCfg
from ..agents import Go1FlatPPORunnerCfg
from .actions import Go1RealPositionActionCfg
from .asset import make_real_go1
from .commands import Go1OnsiteVelocityCommandCfg
from .contract import Q_MAX, Q_MIN
from .events import randomize_passive_joints, validate_real_profile
from .curriculum import Go1MovingVelocityCurriculum


@configclass
class Go1RealEventsCfg:
    # Declaration order is intentional: verify the nominal model before DR.
    validate_physics = EventTerm(func=validate_real_profile, mode='startup')
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material, mode='startup',
        params={'asset_cfg': SceneEntityCfg('robot', body_names='.*'),
                'static_friction_range': (.4, 1.25), 'dynamic_friction_range': (.4, 1.25),
                'restitution_range': (0., .1), 'num_buckets': 64, 'make_consistent': True},
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass, mode='startup',
        params={'asset_cfg': SceneEntityCfg('robot', body_names='trunk'),
                'mass_distribution_params': (-.5, 2.), 'operation': 'add',
                'distribution': 'uniform', 'recompute_inertia': True},
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com, mode='startup',
        params={'asset_cfg': SceneEntityCfg('robot', body_names='trunk'),
                'com_range': {'x': (-.03, .03), 'y': (-.03, .03), 'z': (-.03, .03)}},
    )
    passive_joints = EventTerm(func=randomize_passive_joints, mode='startup')
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains, mode='reset',
        params={'asset_cfg': SceneEntityCfg('robot', joint_names='.*'),
                'stiffness_distribution_params': (.8, 1.2),
                'damping_distribution_params': (.8, 1.2), 'operation': 'scale', 'distribution': 'uniform'},
    )
    reset_base = copy.deepcopy(Go1EventsCfg().reset_base)
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale, mode='reset',
        params={'position_range': (.9, 1.1), 'velocity_range': (-.1, .1)},
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity, mode='interval', interval_range_s=(8., 12.),
        params={'asset_cfg': SceneEntityCfg('robot'), 'velocity_range': {'x': (-.5, .5), 'y': (-.5, .5)}},
    )


@configclass
class Go1RealActionsCfg(Go1ActionsCfg):
    JointPositionAction = Go1RealPositionActionCfg(
        asset_name='robot', joint_names=GO1_SDK_JOINTS, preserve_order=True,
        scale={'.*_hip_joint': .125, '.*_thigh_joint': .25, '.*_calf_joint': .25},
        use_default_offset=True, clip=None, min_target=tuple(Q_MIN), max_target=tuple(Q_MAX),
        check_torques=True, collision_check='none',
    )


@configclass
class Go1RealCommandsCfg:
    base_velocity = Go1OnsiteVelocityCommandCfg(
        asset_name='robot', heading_command=False, resampling_time_range=(10., 10.),
        rel_standing_envs=.1, debug_vis=True,
        ranges=Go1OnsiteVelocityCommandCfg.Ranges(lin_vel_x=(-.06, .06), lin_vel_y=(-.06, .06), ang_vel_z=(-1., 1.)),
        limit_ranges=Go1OnsiteVelocityCommandCfg.Ranges(lin_vel_x=(-.7, .7), lin_vel_y=(-.24, .24), ang_vel_z=(-1., 1.)),
    )


@configclass
class Go1RealCurriculumCfg:
    lin_vel_cmd_levels = CurrTerm(func=Go1MovingVelocityCurriculum,
        params={'increment': .06, 'threshold': .8, 'min_progress': .5, 'max_relative_error': .7})


@configclass
class Go1RealRewardsCfg(Go1RewardsCfg):
    """Real-profile exploration preset: change weights only, preserve all MDPs.

    Each term is an independent copy: the Go2 and legacy T3 configurations must
    never acquire these weights through shared mutable RewardTermCfg objects.
    """
    track_lin_vel_xy = copy.deepcopy(Go1RewardsCfg().track_lin_vel_xy)
    track_lin_vel_xy.weight = 3.0
    track_ang_vel_z = copy.deepcopy(Go1RewardsCfg().track_ang_vel_z)
    track_ang_vel_z.weight = 1.5
    action_rate = copy.deepcopy(Go1RewardsCfg().action_rate)
    action_rate.weight = -0.01
    joint_pos = copy.deepcopy(Go1RewardsCfg().joint_pos)
    joint_pos.weight = -0.14
    air_time_variance = copy.deepcopy(Go1RewardsCfg().air_time_variance)
    air_time_variance.weight = -0.2


@configclass
class Go1RealEnvCfg(Go1FlatEnvCfg):
    actions: Go1RealActionsCfg = Go1RealActionsCfg()
    commands: Go1RealCommandsCfg = Go1RealCommandsCfg()
    events: Go1RealEventsCfg = Go1RealEventsCfg()
    curriculum: Go1RealCurriculumCfg = Go1RealCurriculumCfg()
    rewards: Go1RealRewardsCfg = Go1RealRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = make_real_go1('delayed_pd').replace(prim_path='{ENV_REGEX_NS}/Robot')
        # Avoid multiplying the randomized foot friction by a second random floor.
        self.scene.terrain.physics_material.static_friction = 1.
        self.scene.terrain.physics_material.dynamic_friction = 1.


@configclass
class Go1RealNetEnvCfg(Go1RealEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = make_real_go1('actuator_net').replace(prim_path='{ENV_REGEX_NS}/Robot')
        # Learned torques ignore PD gains. Use motor-strength uncertainty instead.
        self.events.actuator_gains = None


@configclass
class Go1RealPlayEnvCfg(Go1RealEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_evaluation(self)


@configclass
class Go1RealNetPlayEnvCfg(Go1RealNetEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        configure_evaluation(self)


def configure_evaluation(cfg):
    cfg.scene.num_envs = 1
    cfg.episode_length_s = 120.
    cfg.curriculum = None
    cfg.observations.policy.enable_corruption = False
    cfg.commands.base_velocity.fixed_command = (.3, 0., 0.)
    cfg.commands.base_velocity.resampling_time_range = (1000., 1000.)
    cfg.events.physics_material = None
    cfg.events.add_base_mass = None
    cfg.events.base_com = None
    cfg.events.passive_joints = None
    cfg.events.actuator_gains = None
    cfg.events.push_robot = None
    cfg.events.reset_robot_joints.params['position_range'] = (1., 1.)
    cfg.events.reset_robot_joints.params['velocity_range'] = (0., 0.)
    cfg.events.reset_base.params['pose_range'] = {'x': (0., 0.), 'y': (0., 0.), 'yaw': (0., 0.)}
    cfg.events.reset_base.params['velocity_range'] = {key: (0., 0.) for key in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')}


@configclass
class Go1RealPPORunnerCfg(Go1FlatPPORunnerCfg):
    experiment_name = 'unitree_go1_real_v7'
    max_iterations = 10000
    save_interval = 100


@configclass
class Go1RealNetPPORunnerCfg(Go1RealPPORunnerCfg):
    experiment_name = 'unitree_go1_real_net_v7'
