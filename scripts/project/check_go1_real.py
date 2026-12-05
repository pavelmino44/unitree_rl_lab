"""Validate loaded real-profile physics/export, then run a zero-action stand."""
import argparse
import traceback
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--actuator', choices=('pd', 'net'), default='pd')
parser.add_argument('--num_envs', type=int, default=8)
parser.add_argument('--duration', type=float, default=5.)
parser.add_argument('--output', type=str, default='logs/go1_real_preflight')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs < 1 or args.duration <= 0:
    parser.error('num_envs and duration must be positive')
app = AppLauncher(args).app

import gymnasium as gym
import torch
import yaml
import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.tasks.locomotion.robots.go1.real.env_cfg import Go1RealPlayEnvCfg, Go1RealNetPlayEnvCfg
from unitree_rl_lab.utils.export_deploy_cfg import export_deploy_cfg


@torch.inference_mode()
def main():
    cfg = (Go1RealPlayEnvCfg if args.actuator == 'pd' else Go1RealNetPlayEnvCfg)()
    cfg.seed = 42
    cfg.scene.num_envs = args.num_envs
    cfg.commands.base_velocity.fixed_command = (0., 0., 0.)
    task = 'Unitree-Go1-Real-Flat-v0' if args.actuator == 'pd' else 'Unitree-Go1-Real-ActuatorNet-v0'
    env = gym.make(task, cfg=cfg)
    env.reset()
    export_deploy_cfg(env.unwrapped, args.output)
    path = Path(args.output) / 'params/deploy.yaml'
    deploy = yaml.safe_load(path.read_text())
    assert deploy['stiffness'] == [20.] * 12
    assert deploy['damping'] == [.5] * 12
    assert deploy['step_dt'] == .02
    assert len(env.unwrapped.observation_manager.compute()['policy'][0]) == 225
    actions = torch.zeros(args.num_envs, 12, device=env.unwrapped.device)
    failed = torch.zeros(args.num_envs, dtype=torch.bool, device=actions.device)
    for _ in range(round(args.duration / env.unwrapped.step_dt)):
        _, _, terminated, _, _ = env.step(actions)
        failed |= terminated
    robot = env.unwrapped.scene['robot']
    print({'preflight': 'PASS' if not failed.any() else 'STAND_FAILED',
           'actuator': args.actuator, 'failed_envs': int(failed.sum()),
           'mean_height_m': float(robot.data.root_pos_w[:, 2].mean()), 'deploy': str(path)})
    env.close()
    if failed.any():
        raise RuntimeError('Zero-action stand failed; inspect before PPO')


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()
