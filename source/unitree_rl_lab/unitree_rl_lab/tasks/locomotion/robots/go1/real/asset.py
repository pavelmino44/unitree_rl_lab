"""Motor profiles for new real-Go1 policies, retaining the validated body USD."""
from isaaclab.actuators import DelayedPDActuatorCfg
from unitree_rl_lab.assets.robots.go1 import GO1_SDK_JOINTS, UNITREE_GO1_CFG
from .contract import KD, KP, MAX_DELAY
from .spawn import Go1RealArticulation


def make_real_go1(model='delayed_pd'):
    common = dict(stiffness=KP, damping=KD, velocity_limit=30., velocity_limit_sim=30.,
                  effort_limit_sim=1.e9, armature=.01,
                  friction=.15, dynamic_friction=.15, viscous_friction=.05)
    if model == 'delayed_pd':
        actuator = DelayedPDActuatorCfg(
            joint_names_expr=GO1_SDK_JOINTS, min_delay=0, max_delay=MAX_DELAY,
            effort_limit={'.*_hip_joint': 23.7, '.*_thigh_joint': 23.7, '.*_calf_joint': 35.55},
            **common,
        )
        groups = {'GO1': actuator}
    elif model == 'actuator_net':
        from isaaclab_assets.robots.unitree import GO1_ACTUATOR_CFG
        from .actuator_net import DelayedGo1ActuatorNet
        from .network_file import ensure_go1_network
        network_file = ensure_go1_network()
        # This Isaac version only accepts scalar saturation_effort: split calves.
        groups = {
            name: GO1_ACTUATOR_CFG.replace(
                class_type=DelayedGo1ActuatorNet, joint_names_expr=joints,
                network_file=network_file,
                effort_limit=limit, saturation_effort=limit, **common,
            )
            for name, joints, limit in (
                ('GO1_hip_thigh', ['.*_hip_joint', '.*_thigh_joint'], 23.7),
                ('GO1_calf', ['.*_calf_joint'], 35.55),
            )
        }
    else:
        raise ValueError(f'Unknown real Go1 actuator model: {model}')
    return UNITREE_GO1_CFG.replace(class_type=Go1RealArticulation, actuators=groups)
