"""PPO runner for Go1 on flat ground (separate experiment from Go2)."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

from unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg import BasePPORunnerCfg


@configclass
class Go1FlatPPORunnerCfg(BasePPORunnerCfg):
    experiment_name = "unitree_go1_t3_flat"
    num_steps_per_env = 32
    max_iterations = 15000
    save_interval = 200
    empirical_normalization = False
    clip_actions = None  # Physical target limits live in the Go1 action term.
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.6,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 128],
        critic_hidden_dims=[256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=2.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class Go1RealFlatPPORunnerCfg(Go1FlatPPORunnerCfg):
    """Same PPO as the simulator task; separate log folder for the real-robot policy."""

    experiment_name = "unitree_go1_real_flat"
    # v6 (no randomization) converged in ~4.5k iterations / ~5 h. Randomization
    # slows convergence; 10k is an upper bound, stop earlier once tracking plateaus.
    max_iterations = 10000
    # Exploration as in legged_gym / Walk These Ways for kp=20 and scale 0.25.
    # With v6's init_noise_std=0.6 and entropy 0.005 the action noise produced
    # ~7x less torque than with kp=100/scale 0.35, collapsed to 0.24 by iteration
    # 160 and the policy settled on standing (no yaw/linear tracking).
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 128],
        critic_hidden_dims=[256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class Go1RealStiffFlatPPORunnerCfg(Go1RealFlatPPORunnerCfg):
    experiment_name = "unitree_go1_real_flat_kp40"


@configclass
class Go1Task1PPORunnerCfg(Go1RealStiffFlatPPORunnerCfg):
    """Fine-tuning from a Kp40 checkpoint.

    Same experiment folder as Kp40, so the old run can be loaded with
    --resume --load_run <kp40 run> --checkpoint model_XXXX.pt; the new run gets
    the suffix _task1. max_iterations counts from the loaded iteration.
    Lower learning rate / entropy: refine the gait, do not relearn it.
    """

    run_name = "task1"
    max_iterations = 3000
    save_interval = 100
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
