"""Offline contract checks for the real-robot task Unitree-Go1-Real-Flat.

Run: python -m unittest discover -s tests -p 'test_go1_real.py' -v
No simulator: Isaac Lab modules are replaced by small records, the same way
test_go1_training.py does it. Physics behaviour still needs a training run.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "source/unitree_rl_lab/unitree_rl_lab"
GO1 = ROOT / "tasks/locomotion/robots/go1"
ASSET = ROOT / "assets/robots/go1.py"


class Record:
    def __init__(self, *args, **kwargs):
        if args:
            kwargs["func" if callable(args[0]) else "name"] = args[0]
        self.__dict__.update(kwargs)

    def replace(self, **kwargs):
        result = Record(**self.__dict__)
        result.__dict__.update(kwargs)
        return result


def module(name, **attrs):
    result = ModuleType(name)
    result.__dict__.update(attrs)
    return result


def load_asset():
    articulation = Record
    articulation.InitialStateCfg = Record
    fixtures = {
        "isaaclab": module("isaaclab"),
        "isaaclab.sim": module("isaaclab.sim", ArticulationRootPropertiesCfg=Record),
        "isaaclab.actuators": module("isaaclab.actuators", IdealPDActuatorCfg=Record,
                                     DelayedPDActuatorCfg=Record),
        "isaaclab.assets": module("isaaclab.assets", ArticulationCfg=articulation),
        "unitree_rl_lab": module("unitree_rl_lab"),
        "unitree_rl_lab.assets": module("unitree_rl_lab.assets"),
        "unitree_rl_lab.assets.robots": module("unitree_rl_lab.assets.robots"),
        "unitree_rl_lab.assets.robots.unitree": module(
            "unitree_rl_lab.assets.robots.unitree", UnitreeArticulationCfg=Record,
            UnitreeUsdFileCfg=Record),
    }
    fixtures["isaaclab"].sim = fixtures["isaaclab.sim"]
    spec = importlib.util.spec_from_file_location("go1_asset_under_test", ASSET)
    result = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, fixtures):
        spec.loader.exec_module(result)
    return result


def configclass(cls):
    return cls


class FunctionRegistry:
    def __getattr__(self, name):
        def fn(*args, **kwargs):
            return None
        fn.__name__ = name
        setattr(self, name, fn)
        return fn


def load_real_classes():
    source = (GO1 / "velocity_env_cfg_real.py").read_text()
    tree = ast.parse(source)
    wanted = {"Go1RealActionsCfg", "Go1RealEventsCfg"}
    body = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in wanted]
    context = {
        "configclass": configclass,
        "EventTerm": Record,
        "SceneEntityCfg": Record,
        "mdp": FunctionRegistry(),
        "RateLimitedJointPositionActionCfg": Record,
        "GO1_SDK_JOINTS": [f"{l}_{j}_joint" for l in ("FR", "FL", "RR", "RL")
                           for j in ("hip", "thigh", "calf")],
        "STEP_LIMIT_RAD": math.radians(5),
        "JOINT_MIN": (-1,) * 12,
        "JOINT_MAX": (1,) * 12,
        "Go1EventsCfg": type("Go1EventsCfg", (), {"mjcf_physics": "validator"}),
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), "velocity_env_cfg_real.py", "exec"),  # noqa: S102
         context)
    return context, tree


class RealActuatorTests(unittest.TestCase):
    def setUp(self):
        self.asset = load_asset()

    def test_real_gains_are_the_ones_sent_in_lowcmd(self):
        act = self.asset.UNITREE_GO1_REAL_CFG.actuators["GO1"]
        self.assertEqual((act.stiffness, act.damping), (20.0, 0.5))
        self.assertEqual((act.min_delay, act.max_delay), (0, 8))  # 0..16 ms at dt=2 ms
        self.assertEqual(act.effort_limit, act.effort_limit_sim)
        self.assertEqual(act.effort_limit[".*_calf_joint"], 35.55)
        self.assertLess(act.viscous_friction, 0.5)  # not the MJCF 1/2/2 passive damping
        # PhysX rejects static < dynamic, and static is written first: keep the
        # USD-authored 0.2 N*m so the initial write never violates the order.
        self.assertEqual((act.friction, act.dynamic_friction), (0.2, 0.2))

    def test_stiff_fallback_only_changes_gains(self):
        stiff = self.asset.UNITREE_GO1_REAL_STIFF_CFG.actuators["GO1"]
        soft = self.asset.UNITREE_GO1_REAL_CFG.actuators["GO1"]
        self.assertEqual((stiff.stiffness, stiff.damping), (40.0, 1.0))
        for name in ("max_delay", "effort_limit", "friction", "dynamic_friction", "armature"):
            self.assertEqual(getattr(stiff, name), getattr(soft, name))

    def test_simulator_task_is_untouched(self):
        sim = self.asset.UNITREE_GO1_CFG.actuators["GO1"]
        self.assertEqual((sim.stiffness, sim.damping), (100.0, 0.0))
        self.assertEqual(self.asset.UNITREE_GO1_REAL_CFG.init_state,
                         self.asset.UNITREE_GO1_CFG.init_state)


class RealEnvTests(unittest.TestCase):
    def setUp(self):
        self.ctx, self.tree = load_real_classes()

    def test_action_scale_for_soft_servo_and_same_safety_contract(self):
        action = self.ctx["Go1RealActionsCfg"].JointPositionAction
        self.assertEqual(action.scale, {".*_hip_joint": 0.125, ".*_thigh_joint": 0.25,
                                        ".*_calf_joint": 0.25})
        self.assertTrue(action.use_default_offset and action.preserve_order and action.check_torques)
        self.assertTrue(math.isinf(action.raw_action_clip))
        self.assertIsNone(action.clip)
        self.assertEqual(action.max_delta_rad, math.radians(5))

    def test_randomization_terms(self):
        ev = self.ctx["Go1RealEventsCfg"]
        self.assertIsNone(ev.mjcf_physics)
        self.assertEqual(ev.physics_material.params["static_friction_range"], (0.4, 1.25))
        self.assertEqual(ev.add_base_mass.params["mass_distribution_params"], (-0.5, 2.0))
        self.assertEqual(ev.add_base_mass.params["asset_cfg"].name, "robot")
        self.assertEqual(ev.add_base_mass.params["asset_cfg"].body_names, "trunk")
        self.assertEqual(ev.actuator_gains.params["operation"], "scale")
        self.assertEqual(ev.joint_parameters.params["operation"], "abs")
        self.assertEqual(ev.push_robot.interval_range_s, (8.0, 12.0))
        for name in ("physics_material", "add_base_mass", "base_com"):
            self.assertEqual(getattr(ev, name).mode, "startup")
        for name in ("actuator_gains", "joint_parameters", "reset_robot_joints"):
            self.assertEqual(getattr(ev, name).mode, "reset")

    def test_observation_contract_is_inherited_not_redefined(self):
        # go1_control and go1_rl_controller rely on the same 225-dim observation.
        env = next(n for n in self.tree.body
                   if isinstance(n, ast.ClassDef) and n.name == "Go1RealFlatEnvCfg")
        fields = {t.target.id for t in env.body if isinstance(t, ast.AnnAssign)}
        self.assertNotIn("observations", fields)
        self.assertEqual(fields, {"scene", "actions", "events"})

    def test_task_is_registered(self):
        init = (GO1 / "__init__.py").read_text()
        self.assertIn('id="Unitree-Go1-Real-Flat"', init)
        self.assertIn("velocity_env_cfg_real:Go1RealFlatEnvCfg", init)
        self.assertIn("agents:Go1RealFlatPPORunnerCfg", init)
        self.assertIn('id="Unitree-Go1-Real-Flat-Kp40"', init)
        self.assertIn("velocity_env_cfg_real:Go1RealStiffFlatEnvCfg", init)

    def test_ppo_exploration_for_soft_servo(self):
        tree = ast.parse((GO1 / "agents.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == "Go1RealFlatPPORunnerCfg")
        calls = {k.arg: ast.literal_eval(k.value) for n in ast.walk(cls)
                 if isinstance(n, ast.Call) for k in n.keywords
                 if k.arg in ("init_noise_std", "entropy_coef", "actor_hidden_dims")}
        self.assertEqual(calls["init_noise_std"], 1.0)
        self.assertEqual(calls["entropy_coef"], 0.01)
        self.assertEqual(calls["actor_hidden_dims"], [256, 128])  # same network as v6


if __name__ == "__main__":
    unittest.main()
