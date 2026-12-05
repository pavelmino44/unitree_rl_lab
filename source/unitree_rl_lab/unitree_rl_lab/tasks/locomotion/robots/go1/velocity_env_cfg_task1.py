"""Fine-tuning of the Kp40 real-robot policy for competition task 1
(task Unitree-Go1-Real-Flat-Kp40-Task1).

Starts from a Unitree-Go1-Real-Flat-Kp40 checkpoint (same observations, actions,
actuator and deploy contract, so go1_control / go2_policy_runner run it unchanged).

Why the Kp40 policy turns badly and ignores slow commands
(sim2sim in MuJoCo: 0.1 m/s -> stands, 0.3 rad/s -> 0.03 rad/s, 0.5 rad/s -> 40 %):
1. Tracking rewards use std = 0.5. Standing still under a 0.3 rad/s command still
   earns exp(-0.3^2/0.25) = 70 % of the yaw reward, under 0.1 m/s 96 % of the linear
   one; stepping costs action-rate/energy/joint penalties, so standing wins.
2. feet_air_time is gated by |v_xy command| > 0.1: turning in place gets no
   stepping reward, and with threshold 0.5 s every normal Go1 step (~0.25 s)
   is penalized.
3. Commands are drawn uniformly and independently: pure in-place turns and
   0.1 m/s walking are rare.
4. PhysX feet have no torsional friction, MuJoCo feet (condim 6) and rubber feet
   do: the policy turns by twisting stance feet, which fails off Isaac
   (MuJoCo with condim 3: 0.5 rad/s tracking rises from 0.31 to 0.47 rad/s at 0.6 cmd).

Changes (everything else = Unitree-Go1-Real-Flat-Kp40):
* commands: task-1 mixture (turn in place / straight / arc / slow backward),
  4..8 s resampling for more start/stop and straight->turn transitions;
  no speed curriculum (the policy already walks at 0.7 m/s).
* rewards: extra narrow tracking terms (std 0.1 m/s, 0.15 rad/s), air-time
  reward also for turns with a Go1-sized 0.3 s threshold.
* physics: torsional friction patch on the robot shapes.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from unitree_rl_lab.assets.robots.go1 import UNITREE_GO1_REAL_STIFF_CFG
from unitree_rl_lab.tasks.locomotion import mdp

from .commands import Go1Task1VelocityCommandCfg
from .rewards import feet_air_time_moving
from .velocity_env_cfg import Go1FlatSceneCfg, Go1RewardsCfg
from .velocity_env_cfg_real import Go1RealStiffFlatEnvCfg, Go1RealStiffFlatPlayEnvCfg

# PhysX torsional friction ~ mu * radius * normal force. MuJoCo Go1 feet use
# 0.02 m (condim 6); with mu ~0.8 a 0.01..0.02 m patch is comparable.
# Set to None to keep the USD value (no torsional friction).
TORSIONAL_PATCH_RADIUS = 0.015

_ROBOT = UNITREE_GO1_REAL_STIFF_CFG
if TORSIONAL_PATCH_RADIUS is not None:
    _ROBOT = _ROBOT.replace(
        spawn=_ROBOT.spawn.replace(
            collision_props=sim_utils.CollisionPropertiesCfg(
                torsional_patch_radius=TORSIONAL_PATCH_RADIUS,
                min_torsional_patch_radius=0.5 * TORSIONAL_PATCH_RADIUS,
            )
        )
    )


@configclass
class Go1Task1SceneCfg(Go1FlatSceneCfg):
    robot: ArticulationCfg = _ROBOT.replace(prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class Go1Task1CommandsCfg:
    base_velocity = Go1Task1VelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(4.0, 8.0),
        rel_standing_envs=0.10,
        debug_vis=True,
        # Not used by the sampler (see Go1Task1VelocityCommand); kept for logging/export.
        ranges=Go1Task1VelocityCommandCfg.Ranges(
            lin_vel_x=(-0.3, 0.7), lin_vel_y=(-0.05, 0.05), ang_vel_z=(-0.8, 0.8)
        ),
        limit_ranges=Go1Task1VelocityCommandCfg.Ranges(
            lin_vel_x=(-0.3, 0.7), lin_vel_y=(-0.05, 0.05), ang_vel_z=(-0.8, 0.8)
        ),
    )


@configclass
class Go1Task1RewardsCfg(Go1RewardsCfg):
    # wide terms (std 0.5) are inherited: they give gradient far from the target
    track_lin_vel_xy_fine = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": 0.10},
    )
    track_ang_vel_z_fine = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=1.0,
        params={"command_name": "base_velocity", "std": 0.15},
    )
    feet_air_time = RewTerm(
        func=feet_air_time_moving,
        weight=0.15,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "command_name": "base_velocity",
            "threshold": 0.3,
        },
    )


@configclass
class Go1Task1FlatEnvCfg(Go1RealStiffFlatEnvCfg):
    scene: Go1Task1SceneCfg = Go1Task1SceneCfg(num_envs=4096, env_spacing=2.5)
    commands: Go1Task1CommandsCfg = Go1Task1CommandsCfg()
    rewards: Go1Task1RewardsCfg = Go1Task1RewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        # Fixed task-1 command mixture: no speed curriculum while fine-tuning.
        self.curriculum = None


@configclass
class Go1Task1FlatPlayEnvCfg(Go1RealStiffFlatPlayEnvCfg):
    """Play: nominal robot, torsional friction as in training, constant 0.30 m/s."""

    scene: Go1Task1SceneCfg = Go1Task1SceneCfg(num_envs=1, env_spacing=2.5)
