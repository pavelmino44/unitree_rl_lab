"""Isaac ground-truth rehearsal: straight 3 m, stop, 180 yaw, R=3.5 m arc.

This is an offline diagnostic, not visual judging and not native FreeDog Safety.
"""
import argparse
import json
import math
import traceback
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint', required=True)
parser.add_argument('--actuator', choices=('pd', 'net'), default='pd')
parser.add_argument('--episodes', type=int, default=5)
parser.add_argument('--payload', type=float, default=0.)
parser.add_argument('--com-forward', type=float, default=0.)
parser.add_argument('--com-up', type=float, default=0.)
parser.add_argument('--speed', type=float, default=.35)
parser.add_argument('--turn-rate', type=float, default=.5)
parser.add_argument('--delay-ms', type=int, default=None, help='PD-only fixed latency stress test, 0..20 ms in 2 ms increments')
parser.add_argument('--output', default='logs/go1_onsite_eval.json')
parser.add_argument('--collision-check', choices=('mujoco', 'none'), default='mujoco')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not (.35 <= args.speed <= .6) or not (.1 <= args.turn_rate <= .6) or args.episodes < 1:
    parser.error('speed must be .35.. .6 (R=3.5 with yaw>=.1), turn-rate .1.. .6; episodes >=1')
if not (-.5 <= args.payload <= 2.) or max(abs(args.com_forward), abs(args.com_up)) > .03:
    parser.error('stress test supports payload -.5..2 kg, COM shifts up to .03 m')
if args.delay_ms is not None and (args.actuator != 'pd' or args.delay_ms not in range(0,21,2)):
    parser.error('--delay-ms requires actuator=pd and a value 0,2,...,20')
app = AppLauncher(args).app

import gymnasium as gym
import torch
import yaml
from isaaclab.utils.math import euler_xyz_from_quat
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.tasks.locomotion import mdp
from unitree_rl_lab.tasks.locomotion.robots.go1.real.env_cfg import (
    Go1RealPlayEnvCfg, Go1RealNetPlayEnvCfg, Go1RealPPORunnerCfg)


@torch.inference_mode()
def main():
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    deploy_file = checkpoint.parent / 'params' / 'deploy.yaml'
    if not deploy_file.exists() or yaml.safe_load(deploy_file.read_text()).get('go1_real', {}).get('profile') != 'v7_real':
        raise ValueError('This evaluator requires a new v7_real checkpoint and its params/deploy.yaml; do not load v6 with different gains/scales')
    classes = yaml.safe_load(deploy_file.read_text())['go1_real']['actuator_classes']
    trained_with_net = 'DelayedGo1ActuatorNet' in classes
    if trained_with_net != (args.actuator == 'net'):
        raise ValueError('--actuator must match the actuator model in the training deploy.yaml')
    cfg = (Go1RealPlayEnvCfg if args.actuator == 'pd' else Go1RealNetPlayEnvCfg)()
    cfg.seed = 42
    cfg.episode_length_s = 240.
    cfg.actions.JointPositionAction.collision_check = args.collision_check
    if args.delay_ms is not None:
        cfg.scene.robot.actuators['GO1'].min_delay = args.delay_ms // 2
        cfg.scene.robot.actuators['GO1'].max_delay = args.delay_ms // 2
    if args.payload:
        cfg.events.add_base_mass = EventTermCfg(func=mdp.randomize_rigid_body_mass, mode='startup',
            params={'asset_cfg': SceneEntityCfg('robot', body_names='trunk'), 'mass_distribution_params': (args.payload, args.payload),
                    'operation': 'add', 'recompute_inertia': True})
    if args.com_forward or args.com_up:
        cfg.events.base_com = EventTermCfg(func=mdp.randomize_rigid_body_com, mode='startup',
            params={'asset_cfg': SceneEntityCfg('robot', body_names='trunk'),
                    'com_range': {'x': (args.com_forward,) * 2, 'z': (args.com_up,) * 2}})
    task = 'Unitree-Go1-Real-Flat-v0' if args.actuator == 'pd' else 'Unitree-Go1-Real-ActuatorNet-v0'
    env = RslRlVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=None)
    agent = Go1RealPPORunnerCfg()
    runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=env.unwrapped.device)
    runner.load(str(Path(args.checkpoint).expanduser().resolve()))
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    base = env.unwrapped
    robot = base.scene['robot']
    command = base.command_manager.get_term('base_velocity')
    action = base.action_manager.get_term('JointPositionAction')
    dt = float(base.step_dt)
    records = []
    for episode in range(args.episodes):
        obs, _ = env.reset()
        origin = robot.data.root_pos_w[0, :2].clone()
        row = {'episode': episode + 1, 'payload_kg': args.payload, 'actuator': args.actuator,
               'delay_ms': args.delay_ms,
               'collision_check': args.collision_check, 'arc_radius_cmd_m': 3.5}
        fallen = False
        samples = []
        yaw_integral = 0.
        previous_yaw = float(euler_xyz_from_quat(robot.data.root_quat_w[:1])[2][0])
        phases = [('settle', 0., 0., 3.), ('straight', args.speed, 0., 60.),
                  ('stop', 0., 0., 2.), ('turn', 0., args.turn_rate, 40.),
                  ('stop_after_turn', 0., 0., 2.), ('arc', args.speed, args.speed / 3.5, 90.),
                  ('final_stand', 0., 0., 2.)]
        for phase, vx, wz, timeout in phases:
            phase_start = robot.data.root_pos_w[0, :2].clone()
            phase_yaw_start = yaw_integral
            elapsed = 0.
            max_body_center_y = 0.
            reached = False
            for _ in range(math.ceil(timeout / dt)):
                command.vel_command_b[:] = torch.tensor([vx, 0., wz], device=base.device)
                command.is_standing_env[:] = False
                command.cfg.fixed_command = (vx, 0., wz)
                previous_target = action._processed_actions.clone()
                obs, _, done, _ = env.step(policy(obs))
                elapsed += dt
                roll, pitch, yaw = euler_xyz_from_quat(robot.data.root_quat_w[:1])
                current_yaw = float(yaw[0])
                yaw_integral += math.atan2(math.sin(current_yaw - previous_yaw), math.cos(current_yaw - previous_yaw))
                previous_yaw = current_yaw
                position = robot.data.root_pos_w[0, :2]
                offset = position - origin
                max_body_center_y = max(max_body_center_y, float((robot.data.body_pos_w[0, :, 1] - origin[1]).abs().max()))
                samples.append({'phase': phase, 'roll': float(roll[0]), 'pitch': float(pitch[0]),
                    'target_rate_rad_s': float(((action._processed_actions - previous_target) / dt).square().mean().sqrt()),
                    **{k: float(v[0]) for k, v in action.safety_metrics.items()}})
                if bool(done[0]):
                    fallen = True
                    break
                if phase == 'straight' and float(offset[0]) >= 3.:
                    reached = True
                    break
                if phase == 'turn' and yaw_integral - phase_yaw_start >= math.pi:
                    reached = True
                    break
                if phase == 'arc' and float(offset[0]) <= 0.:
                    reached = True
                    break
            row[phase] = {'seconds': round(elapsed, 3), 'reached': reached,
                'displacement_xy_m': [float(v) for v in (robot.data.root_pos_w[0, :2] - phase_start)],
                'yaw_change_rad': yaw_integral - phase_yaw_start,
                'max_abs_body_center_y_m': max_body_center_y}
            if fallen or (phase in ('straight', 'turn', 'arc') and not reached):
                break
        row['training_termination'] = fallen
        row['completed_sequence'] = not fallen and 'final_stand' in row
        if samples:
            row['rms_roll_rad'] = math.sqrt(sum(v['roll'] ** 2 for v in samples) / len(samples))
            row['rms_pitch_rad'] = math.sqrt(sum(v['pitch'] ** 2 for v in samples) / len(samples))
            row['rms_target_rate_rad_s'] = math.sqrt(sum(v['target_rate_rad_s'] ** 2 for v in samples) / len(samples))
            row['mean_safety'] = {key: sum(v[key] for v in samples) / len(samples) for key in action.safety_metrics}
        records.append(row)
        print(json.dumps(row))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({'diagnostic_only': True,
        'corridor_note': 'body-center envelope is approximate; robot outer boundary must be judged separately',
        'results': records}, indent=2) + '\n')
    print('Saved:', output)
    env.close()


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()
