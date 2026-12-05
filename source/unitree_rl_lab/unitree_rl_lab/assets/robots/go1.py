"""Go1 physics built from the SHA-pinned hackathon MuJoCo 3.3.7 model.

This Go1-only USD bypasses the unitree_ros URDF and its implicit frame masses.
The distributed USD includes exact authored inertias and MJCF collision shapes.
PhysX contacts remain an approximation of MuJoCo contacts; see physics.json.
"""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg, IdealPDActuatorCfg
from isaaclab.assets import ArticulationCfg

from unitree_rl_lab.assets.robots.unitree import UnitreeArticulationCfg, UnitreeUsdFileCfg

GO1_ASSET_DIR = Path(__file__).with_name("go1_mjcf")
GO1_USD = GO1_ASSET_DIR / "go1.usda"
GO1_PHYSICS_MANIFEST = GO1_ASSET_DIR / "physics.json"
GO1_SDK_JOINTS = [
    f"{leg}_{joint}_joint"
    for leg in ("FR", "FL", "RR", "RL")
    for joint in ("hip", "thigh", "calf")
]

UNITREE_GO1_CFG = UnitreeArticulationCfg(
    spawn=UnitreeUsdFileCfg(
        usd_path=str(GO1_USD),
        # Filters in USD preserve MuJoCo welded-body/parent-child exclusions.
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    # Preserve v3's policy offsets/action contract. The MJCF home keyframe is
    # not a required physical property and has hips outside v3 target margins.
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.32),
        joint_pos={
            ".*R_hip_joint": -0.10,
            ".*L_hip_joint": 0.10,
            ".*_thigh_joint": 0.85,
            ".*_calf_joint": -1.70,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        "GO1": IdealPDActuatorCfg(
            joint_names_expr=GO1_SDK_JOINTS,
            stiffness=100.0,  # Position servo in the supplied, unmodified MJCF.
            damping=0.0,  # MJCF servo kv=0; passive damping is separate below.
            effort_limit={
                ".*_hip_joint": 23.7,
                ".*_thigh_joint": 23.7,
                ".*_calf_joint": 35.55,
            },
            # MuJoCo clamps the servo BEFORE adding passive joint resistance.
            # Avoid an extra solver cap on the sum of servo/passive efforts.
            effort_limit_sim=1.0e9,
            # MJCF has no hard angular-velocity limit; do not inherit URDF's.
            velocity_limit=1.0e6,
            velocity_limit_sim=1.0e6,
            armature=0.01,
            # Isaac Sim >=5.0: effort [N*m], not legacy dimensionless friction.
            friction=0.2,
            dynamic_friction=0.2,
            viscous_friction={
                ".*_hip_joint": 1.0,
                ".*_thigh_joint": 2.0,
                ".*_calf_joint": 2.0,
            },
        )
    },
    joint_sdk_names=GO1_SDK_JOINTS.copy(),
)


# ---------------------------------------------------------------------------
# Real-robot variant (Unitree-Go1-Real-Flat).
#
# The MJCF servo above (kp=100, kv=0 + 1/2/2 N*m*s/rad passive joint damping)
# reproduces the hackathon MuJoCo model, not the physical Go1: real Unitree
# drives have little passive damping, so kp=100/kd=0 on hardware oscillates.
# This variant trains with the PD gains that are actually sent in LowCmd and
# that are proven on the real Go1 (Walk These Ways, legged_gym: kp=20, kd=0.5).
# deploy.yaml exports these gains, and go1_control sends them unchanged.
GO1_REAL_KP = 20.0
GO1_REAL_KD = 0.5
# Command transport latency on the robot: UDP + Python safety layer + loop
# phase. Sampled per environment on reset, in physics steps of 2 ms (0..16 ms).
GO1_REAL_MAX_DELAY_STEPS = 8

UNITREE_GO1_REAL_CFG = UNITREE_GO1_CFG.replace(
    actuators={
        "GO1": DelayedPDActuatorCfg(
            joint_names_expr=GO1_SDK_JOINTS,
            stiffness=GO1_REAL_KP,
            damping=GO1_REAL_KD,
            effort_limit={
                ".*_hip_joint": 23.7,
                ".*_thigh_joint": 23.7,
                ".*_calf_joint": 35.55,
            },
            effort_limit_sim={
                ".*_hip_joint": 23.7,
                ".*_thigh_joint": 23.7,
                ".*_calf_joint": 35.55,
            },
            velocity_limit=30.0,
            velocity_limit_sim=30.0,
            min_delay=0,
            max_delay=GO1_REAL_MAX_DELAY_STEPS,
            # Nominal drive-train losses; randomized per environment by events.
            # Coulomb friction stays equal to the USD-authored MJCF value (0.2 N*m):
            # Isaac Lab writes static friction before dynamic friction, and PhysX
            # rejects static < dynamic. Lowering both here logs one PhysX error per
            # joint and environment, and the GUI app then stops the simulation.
            armature=0.01,
            friction=0.2,
            dynamic_friction=0.2,
            viscous_friction=0.05,
        )
    },
)

# Fallback if kp=20 does not learn to walk in time: still a realistic hardware
# setting (common Go1 low-level gains), half the sag under gravity and twice the
# torque per unit of action. Task Unitree-Go1-Real-Flat-Kp40.
GO1_REAL_STIFF_KP = 40.0
GO1_REAL_STIFF_KD = 1.0
UNITREE_GO1_REAL_STIFF_CFG = UNITREE_GO1_REAL_CFG.replace(
    actuators={
        "GO1": UNITREE_GO1_REAL_CFG.actuators["GO1"].replace(
            stiffness=GO1_REAL_STIFF_KP, damping=GO1_REAL_STIFF_KD)
    },
)
