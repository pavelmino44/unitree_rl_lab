"""Short Isaac-only motor/policy diagnostic; never modifies training settings.

No checkpoint: nominal stand and three independent sinusoidal joint probes.
With a v7 PD checkpoint: additionally test stand/forward/yaw actor means.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import traceback


def column_stats(rows):
    """Population statistics across TIME, separately for each joint."""
    if not rows:
        return None
    width = len(rows[0])
    if not width or any(len(row) != width for row in rows):
        raise ValueError('Inconsistent time-series dimensions')
    if not all(math.isfinite(x) for row in rows for x in row):
        raise ValueError('Nonfinite probe telemetry')
    columns = list(zip(*rows))
    return {'mean': [statistics.fmean(col) for col in columns],
            'std_over_time': [statistics.pstdev(col) for col in columns],
            'rms': [math.sqrt(statistics.fmean(x*x for x in col)) for col in columns]}


def command_history_error(policy_row, command):
    """The known v7 actor layout: 15 angvel + 15 gravity + 15 commands + 180.

    This check is applied only after warmup under a CONSTANT command. It verifies
    the actual actor input, including all five history slots, before normalization.
    """
    if len(policy_row) != 225 or len(command) != 3:
        raise ValueError('Expected the v7 225D actor input and a 3D command')
    expected = list(command) * 5
    return max(abs(a-b) for a,b in zip(policy_row[30:45], expected))


def sine_raw_action(amplitude_rad, scale, frequency_hz, time_s):
    if scale <= 0 or amplitude_rad <= 0 or frequency_hz <= 0:
        raise ValueError('Positive amplitude, action scale and frequency required')
    return amplitude_rad / scale * math.sin(2 * math.pi * frequency_hz * time_s)


def main(args):
    import gymnasium as gym
    import torch
    import yaml
    import unitree_rl_lab.tasks  # noqa: F401
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from unitree_rl_lab.tasks.locomotion.robots.go1.real.env_cfg import Go1RealPlayEnvCfg, Go1RealPPORunnerCfg
    from unitree_rl_lab.tasks.locomotion.robots.go1.real.provenance import source_provenance

    checkpoint = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else None
    if checkpoint:
        if not checkpoint.is_file():
            raise ValueError(f'Checkpoint missing: {checkpoint}')
        deploy_path = checkpoint.parent / 'params/deploy.yaml'
        if not deploy_path.is_file():
            raise ValueError(f'Checkpoint metadata missing: {deploy_path}')
        deploy = yaml.safe_load(deploy_path.read_text())
        real = deploy.get('go1_real', {})
        if real.get('profile') != 'v7_real' or 'DelayedPDActuator' not in real.get('actuator_classes', []):
            raise ValueError('This probe requires a v7 DelayedPD checkpoint; not v6 or ActuatorNet')
        if deploy.get('stiffness') != [20.] * 12 or deploy.get('damping') != [.5] * 12:
            raise ValueError('Checkpoint LowCmd gains differ from 20/.5')

    cfg = Go1RealPlayEnvCfg()
    cfg.seed = 42
    cfg.sim.device = args.device
    cfg.scene.num_envs = 1
    cfg.episode_length_s = args.duration + 5.
    cfg.commands.base_velocity.debug_vis = not args.headless
    cfg.commands.base_velocity.fixed_command = (0., 0., 0.)
    # A controlled mechanical test: no DR, pushes, sensor noise or random delay.
    # Model and all action safety checks otherwise remain the current real PD.
    cfg.scene.robot.actuators['GO1'].min_delay = 0
    cfg.scene.robot.actuators['GO1'].max_delay = 0
    raw_env = gym.make('Unitree-Go1-Real-Flat-v0', cfg=cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=None)
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {'diagnostic_only': True, 'condition': 'nominal_PD20_KD0.5_no_DR_no_delay',
              'checkpoint': str(checkpoint) if checkpoint else None, 'cases': [],
              'source': source_provenance()}

    def save():
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')

    try:
        base = env.unwrapped
        robot = base.scene['robot']
        action = base.action_manager.get_term('JointPositionAction')
        command = base.command_manager.get_term('base_velocity')
        joint_ids = action._joint_ids
        names = list(action._joint_names)
        scales = torch.as_tensor(action._scale, device=base.device).expand_as(action.processed_actions)[0]
        view = robot.root_physx_view
        report['loaded'] = {
            'joint_order': names, 'scale': scales.tolist(), 'fixed_base': robot.is_fixed_base,
            'engine_joint_order': list(robot.joint_names),
            'mass_kg': float(view.get_masses()[0].sum()),
            'engine_stiffness': view.get_dof_stiffnesses()[0].tolist(),
            'engine_damping': view.get_dof_dampings()[0].tolist(),
            'engine_friction_static_dynamic_viscous': view.get_dof_friction_properties()[0].tolist(),
            'engine_armature': view.get_dof_armatures()[0].tolist(),
            'engine_max_velocity': view.get_dof_max_velocities()[0].tolist(),
            'actuators': {name: {'class': type(a).__name__,
                                'joint_names': [robot.joint_names[i] for i in
                                    (range(robot.num_joints) if isinstance(a.joint_indices, slice) else a.joint_indices)],
                                'kp': a.stiffness[0].tolist(),
                                'kd': a.damping[0].tolist(), 'effort_limit': a.effort_limit[0].tolist()}
                          for name, a in robot.actuators.items()},
            'note': 'Engine gains are zero for explicit PD; actual servo gains are in actuators.',
        }
        print('[GO1 MOTION LOADED] ' + json.dumps(report['loaded']), flush=True)
        save()
        policy = None
        if checkpoint:
            agent = Go1RealPPORunnerCfg()
            runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=base.device)
            runner.load(str(checkpoint))
            policy = runner.get_inference_policy(device=base.device)
        cases = [('zero_stand', None, (0., 0., 0.))]
        cases += [('sine_' + j, j, (0., 0., 0.)) for j in ('FR_hip_joint', 'FR_thigh_joint', 'FR_calf_joint')]
        if policy:
            cases += [('policy_stand', None, (0., 0., 0.)),
                      ('policy_forward', None, (.3, 0., 0.)),
                      ('policy_yaw', None, (0., 0., .5))]
        dt = float(base.step_dt)
        for case_name, selected, cmd in cases:
            print(f'[GO1 MOTION CASE] {case_name}', flush=True)
            command.cfg.fixed_command = cmd
            obs, _ = env.reset()
            series = {key: [] for key in ('raw_action', 'requested_target', 'filtered_target',
                     'actual_q', 'joint_error', 'dq', 'actuator_torque', 'body_velocity', 'height', 'safety')}
            command_errors = []
            done_at = None
            index = names.index(selected) if selected else None
            for step in range(math.ceil(args.duration / dt)):
                t = step * dt - args.warmup
                if case_name.startswith('policy_'):
                    raw = policy(obs)
                else:
                    raw = torch.zeros(1, 12, device=base.device)
                    if index is not None and t >= 0:
                        raw[0, index] = sine_raw_action(args.amplitude, float(scales[index]), args.frequency, t)
                if t >= 0:
                    command_errors.append(command_history_error(obs['policy'][0].tolist(), list(cmd)))
                obs, _, done, _ = env.step(raw)
                if bool(done[0]):
                    done_at = (step + 1) * dt
                    break  # state has already auto-reset: do not log it as a valid sample
                if t < 0:
                    continue
                q = robot.data.joint_pos[:, joint_ids]
                values = {
                    'raw_action': raw[0], 'requested_target': action.requested_target[0],
                    'filtered_target': action.processed_actions[0], 'actual_q': q[0],
                    'joint_error': (action.processed_actions - q)[0],
                    'dq': robot.data.joint_vel[0, joint_ids],
                    'actuator_torque': robot.data.applied_torque[0, joint_ids],
                    'body_velocity': torch.stack((robot.data.root_lin_vel_b[0, 0],
                        robot.data.root_lin_vel_b[0, 1], robot.data.root_ang_vel_b[0, 2])),
                    'height': robot.data.root_pos_w[0, 2:3],
                    'safety': torch.stack([value[0] for value in action.safety_metrics.values()]),
                }
                for key, value in values.items():
                    series[key].append(value.detach().cpu().clone())
            row = {'name': case_name, 'command': cmd, 'done_at_s': done_at,
                   'samples': len(series['actual_q']),
                   'actor_command_history_max_error': max(command_errors) if command_errors else None,
                   'stats': {key: column_stats(torch.stack(values).tolist()) if values else None
                             for key, values in series.items()}}
            if row['samples']:
                row['safety_means'] = dict(zip(action.safety_metrics, row['stats']['safety']['mean']))
            if index is not None and row['samples']:
                target_std = row['stats']['filtered_target']['std_over_time'][index]
                actual_std = row['stats']['actual_q']['std_over_time'][index]
                row['selected_joint'] = {'name': selected,
                    'target_std_rad': target_std, 'actual_std_rad': actual_std,
                    'response_std_ratio': actual_std / target_std if target_std > 1e-8 else None,
                    'torque_rms_nm': row['stats']['actuator_torque']['rms'][index]}
            report['cases'].append(row)
            save()
            brief = {key: row.get(key) for key in ('name', 'samples', 'done_at_s',
                     'actor_command_history_max_error', 'selected_joint', 'safety_means')}
            if row['samples']:
                brief['body_velocity_mean_vx_vy_yaw'] = row['stats']['body_velocity']['mean']
                brief['body_velocity_rms_vx_vy_yaw'] = row['stats']['body_velocity']['rms']
            print('[GO1 MOTION RESULT] ' + json.dumps(brief, allow_nan=False), flush=True)
        report['completed'] = True
        save()
        print(f'[GO1 MOTION COMPLETE] {output.resolve()}', flush=True)
    except BaseException as error:
        report['completed'] = False
        report['error'] = repr(error)
        save()
        raise
    finally:
        env.close()


if __name__ == '__main__':
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', help='Optional v7 DelayedPD model_*.pt; params/deploy.yaml must be adjacent')
    parser.add_argument('--duration', type=float, default=6.)
    parser.add_argument('--warmup', type=float, default=2.)
    parser.add_argument('--amplitude', type=float, default=.2, help='Joint TARGET amplitude in radians, not raw action')
    parser.add_argument('--frequency', type=float, default=.5)
    parser.add_argument('--output', default='logs/go1_real_motion_probe.json')
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not all(math.isfinite(v) for v in (args.duration, args.warmup, args.amplitude, args.frequency)):
        parser.error('Probe parameters must be finite')
    if args.warmup < .5 or args.duration - args.warmup < 2. or not 0 < args.amplitude <= .3 or not 0 < args.frequency <= 1.:
        parser.error('Require warmup>=.5, measurement>=2 seconds, amplitude in (0,.3], frequency in (0,1]')
    if 2*math.pi*args.frequency*args.amplitude*.02 >= math.radians(5)-1e-6:
        parser.error('Signal slope would activate the 5-degree action-step limiter')
    app = AppLauncher(args).app
    try:
        main(args)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        app.close()
