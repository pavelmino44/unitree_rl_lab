"""Flat-surface Unitree Go1 locomotion, intended for Hackathon task T3."""

import gymnasium as gym

gym.register(
    id="Unitree-Go1-T3-Flat",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:Go1FlatEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:Go1FlatPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:Go1FlatPPORunnerCfg",
    },
)

# New policies only: preserve the old T3 registration and its motor model.
for task, env_name, play_name, agent_name in (
    ('Unitree-Go1-Real-Flat-v0', 'Go1RealEnvCfg', 'Go1RealPlayEnvCfg', 'Go1RealPPORunnerCfg'),
    ('Unitree-Go1-Real-ActuatorNet-v0', 'Go1RealNetEnvCfg', 'Go1RealNetPlayEnvCfg', 'Go1RealNetPPORunnerCfg'),
):
    gym.register(
        id=task, entry_point='isaaclab.envs:ManagerBasedRLEnv', disable_env_checker=True,
        kwargs={
            'env_cfg_entry_point': f'{__name__}.real.env_cfg:{env_name}',
            'play_env_cfg_entry_point': f'{__name__}.real.env_cfg:{play_name}',
            'rsl_rl_cfg_entry_point': f'{__name__}.real.env_cfg:{agent_name}',
        },
    )
