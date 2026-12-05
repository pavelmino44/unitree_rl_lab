"""Go1 flat locomotion for the PHYSICAL Go1 Pro (task Unitree-Go1-Real-Flat).

Same policy contract as Unitree-Go1-T3-Flat, so go1_control deploys it unchanged:
observations (5-step proprioceptive history, no base_lin_vel), 50 Hz policy,
action offsets, T2 joint bounds, the 5-degree step limiter and the torque check.

What changes, and why:
* Actuator: kp=20, kd=0.5 (DelayedPD, 0..16 ms latency) instead of the MJCF
  servo kp=100/kd=0 with 1/2/2 N*m*s/rad passive damping. These are the gains
  sent in LowCmd on hardware; see UNITREE_GO1_REAL_CFG.
* Action scale: hip 0.125, thigh/calf 0.25 (Walk These Ways for kp=20). With a
  softer servo the targets must lead the measured pose further.
* Domain randomization: ground friction, payload (Jetson, lidar and RealSense on
  the head) and its COM shift, PD gains, joint friction/armature, pushes and
  initial joint pose. Without it the policy only knows one exact simulator.
* The MJCF physics check is dropped: it asserts the MuJoCo servo gains.
Rewards, commands, curriculum and terminations are inherited unchanged.
"""

from __future__ import annotations

from isaaclab.assets import ArticulationCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from unitree_rl_lab.assets.robots.go1 import (
    GO1_SDK_JOINTS,
    UNITREE_GO1_REAL_CFG,
    UNITREE_GO1_REAL_STIFF_CFG,
)
from unitree_rl_lab.tasks.locomotion import mdp

from .actions import RateLimitedJointPositionActionCfg
from .safety_reference.joint_limits import STEP_LIMIT_RAD
from .velocity_env_cfg import (
    JOINT_MAX,
    JOINT_MIN,
    Go1EventsCfg,
    Go1FlatEnvCfg,
    Go1FlatSceneCfg,
)


@configclass
class Go1RealSceneCfg(Go1FlatSceneCfg):
    robot: ArticulationCfg = UNITREE_GO1_REAL_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class Go1RealActionsCfg:
    JointPositionAction = RateLimitedJointPositionActionCfg(
        asset_name="robot",
        joint_names=GO1_SDK_JOINTS,
        preserve_order=True,
        scale={
            ".*_hip_joint": 0.125,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
        },
        use_default_offset=True,
        clip=None,
        raw_action_clip=float("inf"),
        max_delta_rad=STEP_LIMIT_RAD,
        min_target=JOINT_MIN,
        max_target=JOINT_MAX,
        check_torques=True,
        collision_check="none",
    )


@configclass
class Go1RealEventsCfg(Go1EventsCfg):
    # Asserts the MuJoCo servo gains (kp=100, kv=0); not valid for this actuator.
    mjcf_physics = None

    # --- startup -------------------------------------------------------------
    # Ground friction is 1.0 with "multiply" combine, so this is the effective
    # foot friction: from polished linoleum to rubber on carpet.
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.4, 1.25),
            "dynamic_friction_range": (0.4, 1.25),
            "restitution_range": (0.0, 0.1),
            "num_buckets": 64,
        },
    )
    # Extra hardware on the trunk/head (Jetson, lidar, RealSense, mounts).
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="trunk"),
            "mass_distribution_params": (-0.5, 2.0),
            "operation": "add",
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="trunk"),
            "com_range": {"x": (-0.03, 0.05), "y": (-0.02, 0.02), "z": (-0.02, 0.03)},
        },
    )

    # --- reset ---------------------------------------------------------------
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.7, 1.3),
            "operation": "scale",
        },
    )
    joint_parameters = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            # Isaac Sim >= 5: one range for static, dynamic (clamped <= static) and
            # viscous friction, written to PhysX together, so ordering is safe here.
            "friction_distribution_params": (0.05, 0.3),
            "armature_distribution_params": (0.008, 0.012),  # kg*m^2, nominal 0.01
            "operation": "abs",
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.9, 1.1), "velocity_range": (0.0, 0.0)},
    )

    # --- interval ------------------------------------------------------------
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(8.0, 12.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )


@configclass
class Go1RealFlatEnvCfg(Go1FlatEnvCfg):
    scene: Go1RealSceneCfg = Go1RealSceneCfg(num_envs=4096, env_spacing=2.5)
    actions: Go1RealActionsCfg = Go1RealActionsCfg()
    events: Go1RealEventsCfg = Go1RealEventsCfg()


@configclass
class Go1RealFlatPlayEnvCfg(Go1RealFlatEnvCfg):
    """Nominal robot (no randomization), constant 0.30 m/s; mirrors Go1FlatPlayEnvCfg."""

    def __post_init__(self):
        super().__post_init__()
        self.curriculum = None
        self.scene.num_envs = 1
        self.episode_length_s = 95.0
        self.observations.policy.enable_corruption = False
        for name in ("physics_material", "add_base_mass", "base_com", "actuator_gains",
                     "joint_parameters", "push_robot"):
            setattr(self.events, name, None)
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        self.events.reset_base.params["pose_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.resampling_time_range = (1000.0, 1000.0)
        for ranges in (
            self.commands.base_velocity.ranges,
            self.commands.base_velocity.limit_ranges,
        ):
            ranges.lin_vel_x = (0.30, 0.30)
            ranges.lin_vel_y = (0.0, 0.0)
            ranges.ang_vel_z = (0.0, 0.0)


@configclass
class Go1RealStiffSceneCfg(Go1FlatSceneCfg):
    robot: ArticulationCfg = UNITREE_GO1_REAL_STIFF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class Go1RealStiffFlatEnvCfg(Go1RealFlatEnvCfg):
    """Fallback: kp=40, kd=1.0, everything else as Unitree-Go1-Real-Flat."""

    scene: Go1RealStiffSceneCfg = Go1RealStiffSceneCfg(num_envs=4096, env_spacing=2.5)


@configclass
class Go1RealStiffFlatPlayEnvCfg(Go1RealFlatPlayEnvCfg):
    scene: Go1RealStiffSceneCfg = Go1RealStiffSceneCfg(num_envs=1, env_spacing=2.5)
