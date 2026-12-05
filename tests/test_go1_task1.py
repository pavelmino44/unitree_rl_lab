"""Offline checks for Unitree-Go1-Real-Flat-Kp40-Task1 (command sampler, air-time reward).

Run: python -m unittest discover -s tests -p 'test_go1_task1.py' -v
Needs torch; Isaac Lab modules are replaced by stubs.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

ROOT = Path(__file__).resolve().parents[1] / "source/unitree_rl_lab/unitree_rl_lab"
GO1 = ROOT / "tasks/locomotion/robots/go1"


def module(name, **attrs):
    result = ModuleType(name)
    result.__dict__.update(attrs)
    return result


class BaseCommand:
    def __init__(self, cfg, num_envs):
        self.cfg, self.num_envs, self.device = cfg, num_envs, "cpu"
        self.vel_command_b = torch.full((num_envs, 3), 9.0)
        self.metrics = {}

    def _resample_command(self, env_ids):
        pass


class Ranges(SimpleNamespace):
    pass


class BaseCfg:
    Ranges = Ranges


def load_commands():
    fixtures = {
        "isaaclab": module("isaaclab"),
        "isaaclab.envs": module("isaaclab.envs"),
        "isaaclab.envs.mdp": module("isaaclab.envs.mdp", UniformVelocityCommand=BaseCommand),
        "isaaclab.markers": module("isaaclab.markers", VisualizationMarkers=object,
                                   VisualizationMarkersCfg=object),
        "isaaclab.markers.config": module(
            "isaaclab.markers.config",
            BLUE_ARROW_X_MARKER_CFG=SimpleNamespace(replace=lambda **k: None),
            GREEN_ARROW_X_MARKER_CFG=SimpleNamespace(replace=lambda **k: None)),
        "isaaclab.utils": module("isaaclab.utils", configclass=lambda c: c),
        "isaaclab.utils.math": module("isaaclab.utils.math", quat_from_euler_xyz=None),
        "unitree_rl_lab": module("unitree_rl_lab"),
        "unitree_rl_lab.tasks": module("unitree_rl_lab.tasks"),
        "unitree_rl_lab.tasks.locomotion": module("unitree_rl_lab.tasks.locomotion"),
        "unitree_rl_lab.tasks.locomotion.mdp": module("unitree_rl_lab.tasks.locomotion.mdp"),
        "unitree_rl_lab.tasks.locomotion.mdp.commands": module(
            "unitree_rl_lab.tasks.locomotion.mdp.commands",
            UniformLevelVelocityCommandCfg=BaseCfg),
    }
    spec = importlib.util.spec_from_file_location("go1_commands_under_test", GO1 / "commands.py")
    result = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, fixtures):
        spec.loader.exec_module(result)
    return result


def load_rewards():
    spec = importlib.util.spec_from_file_location("go1_rewards_under_test", GO1 / "rewards.py")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@unittest.skipIf(torch is None, "torch is not installed")
class Task1Commands(unittest.TestCase):
    def setUp(self):
        mod = load_commands()
        self.cfg = mod.Go1Task1VelocityCommandCfg()
        self.cmd = mod.Go1Task1VelocityCommand.__new__(mod.Go1Task1VelocityCommand)
        BaseCommand.__init__(self.cmd, self.cfg, 20000)
        torch.manual_seed(0)
        self.cmd._resample_command(torch.arange(20000))
        self.v = self.cmd.vel_command_b

    def test_every_env_resampled(self):
        self.assertTrue((self.v != 9.0).all())

    def test_mixture(self):
        vx, wz = self.v[:, 0], self.v[:, 2]
        turn = (vx == 0) & (wz.abs() >= self.cfg.turn_wz[0])
        backward = vx < 0
        forward = vx > 0
        self.assertAlmostEqual(turn.float().mean().item(), self.cfg.p_turn_in_place, delta=0.02)
        self.assertAlmostEqual(backward.float().mean().item(), self.cfg.p_backward, delta=0.01)
        self.assertAlmostEqual(forward.float().mean().item(),
                               self.cfg.p_straight + self.cfg.p_arc, delta=0.02)
        # task-1 speeds are well covered
        self.assertGreater(((vx > 0.08) & (vx < 0.15)).float().mean().item(), 0.05)
        self.assertGreater(((wz.abs() > 0.08) & (wz.abs() < 0.35)).float().mean().item(), 0.15)

    def test_bounds(self):
        vx, vy, wz = self.v.T
        self.assertLessEqual(vx.max().item(), self.cfg.forward_vx[1] + 1e-6)
        self.assertGreaterEqual(vx.min().item(), -self.cfg.backward_vx[1] - 1e-6)
        self.assertLessEqual(vy.abs().max().item(), self.cfg.lateral_vy + 1e-6)
        self.assertLessEqual(wz.abs().max().item(), self.cfg.turn_wz[1] + 1e-6)
        # turns in place and backward have no lateral command
        self.assertEqual(vy[vx <= 0].abs().max().item(), 0.0)

    def test_both_turn_directions(self):
        wz = self.v[self.v[:, 0] == 0, 2]
        self.assertAlmostEqual((wz > 0).float().mean().item(), 0.5, delta=0.03)


@unittest.skipIf(torch is None, "torch is not installed")
class Task1AirTime(unittest.TestCase):
    def env(self, command):
        sensor = SimpleNamespace(
            compute_first_contact=lambda dt: torch.ones(len(command), 4),
            data=SimpleNamespace(last_air_time=torch.full((len(command), 4), 0.4)),
        )
        return SimpleNamespace(
            scene=SimpleNamespace(sensors={"contact_forces": sensor}),
            step_dt=0.02,
            command_manager=SimpleNamespace(get_command=lambda name: torch.tensor(command)),
        )

    def test_turn_in_place_and_slow_walk_are_rewarded(self):
        f = load_rewards().feet_air_time_moving
        cfg = SimpleNamespace(name="contact_forces", body_ids=slice(None))
        r = f(self.env([[0.0, 0.0, 0.3], [0.1, 0.0, 0.0], [0.0, 0.0, 0.0]]),
              "base_velocity", 0.3, cfg)
        self.assertAlmostEqual(r[0].item(), 0.4, places=5)  # 4 feet * (0.4 - 0.3)
        self.assertAlmostEqual(r[1].item(), 0.4, places=5)
        self.assertEqual(r[2].item(), 0.0)


class Task1Registration(unittest.TestCase):
    def test_registered_and_resumable(self):
        src = (GO1 / "__init__.py").read_text()
        self.assertIn('id="Unitree-Go1-Real-Flat-Kp40-Task1"', src)
        self.assertIn("velocity_env_cfg_task1:Go1Task1FlatEnvCfg", src)
        tree = ast.parse((GO1 / "agents.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == "Go1Task1PPORunnerCfg")
        # inherits the Kp40 experiment_name -> --load_run finds the Kp40 runs
        self.assertEqual(cls.bases[0].id, "Go1RealStiffFlatPPORunnerCfg")
        names = {t.id for n in cls.body if isinstance(n, ast.Assign) for t in n.targets}
        self.assertNotIn("experiment_name", names)
        self.assertNotIn("policy", names)  # same network -> checkpoint loads

    def test_same_policy_contract(self):
        src = (GO1 / "velocity_env_cfg_task1.py").read_text()
        for forbidden in ("observations", "actions:"):
            self.assertNotIn(forbidden, src.split('"""', 2)[2])
        self.assertIn("UNITREE_GO1_REAL_STIFF_CFG", src)


if __name__ == "__main__":
    unittest.main()
