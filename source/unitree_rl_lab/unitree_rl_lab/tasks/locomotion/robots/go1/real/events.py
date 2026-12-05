"""Real-profile randomization and startup readback (Isaac Sim >=5.0)."""
import json
import torch
from unitree_rl_lab.assets.robots.go1 import GO1_PHYSICS_MANIFEST
from .contract import KD, KP, PHYSICS_DT


def randomize_passive_joints(env, env_ids=None):
    robot = env.scene['robot']
    ids = torch.arange(env.num_envs, device=robot.device) if env_ids is None else torch.as_tensor(env_ids, device=robot.device)
    shape = (len(ids), robot.num_joints)
    dry = torch.empty(shape, device=robot.device).uniform_(0., .3)
    viscous = torch.empty(shape, device=robot.device).uniform_(0., .1)
    armature = torch.empty(shape, device=robot.device).uniform_(.008, .012)
    # The stock joint-parameter event uses ONE range for all friction types.
    # Separate them here to avoid accidentally sampling viscous friction to .3.
    robot.write_joint_friction_coefficient_to_sim(
        joint_friction_coeff=dry, joint_dynamic_friction_coeff=dry,
        joint_viscous_friction_coeff=viscous, env_ids=ids,
    )
    robot.write_joint_armature_to_sim(armature, env_ids=ids)


def validate_real_profile(env, env_ids=None):
    """Runs BEFORE startup randomization; catches stale PD/MJCF friction."""
    robot = env.scene['robot']
    if robot.is_fixed_base or len(robot.joint_names) != 12:
        raise RuntimeError('Real Go1 requires a floating base and twelve joints')
    if abs(env.physics_dt - PHYSICS_DT) > 1e-8 or abs(env.step_dt - .02) > 1e-8:
        raise RuntimeError('Real Go1 requires 2 ms physics and 20 ms policy ticks')
    view = robot.root_physx_view
    if not hasattr(view, 'get_dof_friction_properties'):
        raise RuntimeError('Real Go1 friction profile requires Isaac Sim >=5.0')
    friction = view.get_dof_friction_properties()[0].cpu()
    nominal = torch.tensor([.15, .15, .05]).expand_as(friction)
    if not torch.allclose(friction, nominal, atol=2e-6):
        raise RuntimeError(f'Stale passive friction (expected .15/.15/.05): {friction.tolist()}')
    for getter, expected in ((view.get_dof_stiffnesses, 0.), (view.get_dof_dampings, 0.),
                             (view.get_dof_armatures, .01), (view.get_dof_max_velocities, 30.)):
        actual = getter()[0].cpu()
        if not torch.allclose(actual, torch.full_like(actual, expected), atol=2e-5):
            raise RuntimeError(f'Real Go1 property mismatch: {getter.__name__}')
    for actuator in robot.actuators.values():
        if not torch.allclose(actuator.stiffness, torch.full_like(actuator.stiffness, KP)):
            raise RuntimeError('Nominal real Go1 stiffness must be 20')
        if not torch.allclose(actuator.damping, torch.full_like(actuator.damping, KD)):
            raise RuntimeError('Nominal real Go1 servo damping must be .5')
        names = [robot.joint_names[i] for i in range(robot.num_joints)] if isinstance(actuator.joint_indices, slice) else [robot.joint_names[i] for i in actuator.joint_indices]
        expected = torch.tensor([35.55 if 'calf' in n else 23.7 for n in names], device=actuator.effort_limit.device)
        if not torch.allclose(actuator.effort_limit, expected.expand_as(actuator.effort_limit), atol=2e-5):
            raise RuntimeError('Wrong motor cap, check the calf actuator group')
    mass = float(view.get_masses()[0].sum())
    spec = json.loads(GO1_PHYSICS_MANIFEST.read_text())
    if set(robot.body_names) != set(spec['bodies']):
        raise RuntimeError('Real Go1 must use the validated 17-body geometry')
    masses = view.get_masses()[0].cpu()
    coms = view.get_coms()[0, :, :3].cpu()
    inertias = view.get_inertias()[0].cpu().reshape(-1, 3, 3)
    for index, name in enumerate(robot.body_names):
        expected = spec['bodies'][name]
        for value, key in ((masses[index], 'mass_kg'), (coms[index], 'com_m'), (inertias[index], 'inertia_kgm2')):
            reference = torch.as_tensor(expected[key], dtype=value.dtype)
            if not torch.allclose(value, reference, rtol=2e-4, atol=3e-8):
                raise RuntimeError(f'Real Go1 geometry mismatch before randomization: {name} {key}')
    if abs(mass - spec['total_mass_kg']) > 2e-4:
        raise RuntimeError('Unexpected base body mass before domain randomization')
    print(f'[GO1 REAL PHYSICS] nominal mass={mass:.6f}; kp=20; kd=.5; passive=.15/.15/.05; velocity=30', flush=True)
