"""Regressions for v7's first PhysX friction writes and bad model downloads."""
import ast
import hashlib
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from pxr import Usd
from test_go1_safety import ASSET, PACKAGE, load, module
from test_go1_real import isaac_file, real_module, selected


class StrictPhysX:
    def __init__(self, value): self.value, self.writes = value.clone(), []
    def get_dof_friction_properties(self): return self.value.clone()
    def set_dof_friction_properties(self, value, indices):
        selected = value[indices]
        if torch.any(selected[:, :, 0] < selected[:, :, 1]):
            raise RuntimeError('Static friction effort must be greater than or equal to dynamic friction effort')
        self.value[indices] = selected
        self.writes.append(self.value.clone())


def friction_from_usd(root):
    from pxr import UsdPhysics
    joints = [p for p in Usd.PrimRange(root) if p.IsA(UsdPhysics.RevoluteJoint)]
    return torch.tensor([[[p.GetAttribute('physxJointAxis:angular:' + name).Get() * scale
        for name, scale in (('staticFrictionEffort', 1.), ('dynamicFrictionEffort', 1.),
                            ('viscousFrictionCoefficient', 180./math.pi))] for p in joints]])


class StartupFriction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        *_, fixtures = real_module()
        with patch.dict(__import__('sys').modules, fixtures):
            cls.spawn = load('real.spawn')
        context = {'torch': torch, 'Sequence': list, 'get_version': lambda: ['0','0','5'],
                   'omni': NS(log=NS(warn=lambda *a: None))}
        source = isaac_file('articulation.py', 'source/isaaclab/isaaclab/assets/articulation/articulation.py')
        tree = ast.parse(source.read_text())
        art = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Articulation')
        methods = [n for n in art.body if isinstance(n, ast.FunctionDef) and n.name in (
            'write_joint_friction_coefficient_to_sim', 'write_joint_dynamic_friction_coefficient_to_sim',
            'write_joint_viscous_friction_coefficient_to_sim')]
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), 'exec'), context)
        cls.writers = context

    def fixture(self, values):
        view = StrictPhysX(values)
        data = NS(joint_friction_coeff=values[:, :, 0].clone(),
                  joint_dynamic_friction_coeff=values[:, :, 1].clone(),
                  joint_viscous_friction_coeff=values[:, :, 2].clone())
        return NS(root_physx_view=view, _data=data, _ALL_INDICES=torch.arange(values.shape[0]))

    def stage(self):
        stage = Usd.Stage.CreateInMemory()
        roots = []
        for name in ('/Robot0', '/Robot1'):
            prim = stage.DefinePrim(name, 'Xform')
            prim.GetReferences().AddReference(str(ASSET/'go1.usda'))
            roots.append(prim)
        return stage, roots

    def test_reproduces_original_first_write_failure_with_real_isaac_writer(self):
        stage, roots = self.stage()
        values = friction_from_usd(roots[0])
        fixture = self.fixture(values)
        with self.assertRaisesRegex(RuntimeError, 'Static friction effort'):
            self.writers['write_joint_friction_coefficient_to_sim'](fixture, .15)

    def test_stage_overrides_make_the_original_sequential_writes_valid(self):
        original = hashlib.sha256((ASSET/'go1.usda').read_bytes()).hexdigest()
        stage, roots = self.stage()
        self.assertEqual(self.spawn.author_nominal_joint_friction(roots), 24)
        for root in roots:
            values = friction_from_usd(root)
            torch.testing.assert_close(values, torch.tensor([.15, .15, .05]).expand_as(values))
            fixture = self.fixture(values)
            self.writers['write_joint_friction_coefficient_to_sim'](fixture, .15)
            self.writers['write_joint_dynamic_friction_coefficient_to_sim'](fixture, .15)
            self.writers['write_joint_viscous_friction_coefficient_to_sim'](fixture, .05)
            self.assertEqual(len(fixture.root_physx_view.writes), 3)
            # Later DR still makes one joint-friction transaction with both values.
            self.writers['write_joint_friction_coefficient_to_sim'](
                fixture, .01, joint_dynamic_friction_coeff=.01, joint_viscous_friction_coeff=.02)
        self.assertEqual(hashlib.sha256((ASSET/'go1.usda').read_bytes()).hexdigest(), original)

    def test_authoring_happens_after_spawn_and_before_play(self):
        stage, roots = self.stage()
        calls = []
        class Base:
            def __init__(self, cfg): calls.append('spawn')
        sim = NS(SimulationContext=NS(instance=lambda: NS(is_playing=lambda: False)),
                 find_matching_prims=lambda path: roots)
        def author(roots):
            self.assertEqual(calls, ['spawn'])
            calls.append('author')
            return self.spawn.author_nominal_joint_friction(roots)
        context = {'Articulation': Base, 'sim_utils': sim, 'author_nominal_joint_friction': author}
        selected(Path(self.spawn.__file__), {'Go1RealArticulation'}, context)
        context['Go1RealArticulation'](NS(prim_path='/Robot.*'))
        self.assertEqual(calls, ['spawn', 'author'])
        sim.SimulationContext.instance = lambda: NS(is_playing=lambda: True)
        with self.assertRaisesRegex(RuntimeError, 'before starting PhysX'):
            context['Go1RealArticulation'](NS(prim_path='/Robot.*'))


class NetworkPayload(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.network = load('real.network_file')

    def test_bundled_network_validates_offline_and_never_uses_http(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(self.network, '_download') as download:
            path = self.network.ensure_go1_network(allow_download=False)
        self.assertEqual(Path(path), self.network.BUNDLED_FILE.resolve())
        self.assertEqual(hashlib.sha256(Path(path).read_bytes()).hexdigest(), self.network.EXPECTED_SHA256)
        download.assert_not_called()

    def test_corrupt_html_payload_is_rejected_before_torch_deserialization(self):
        with patch('torch.jit.load') as jit:
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                self.network.validate_network_bytes(b'<html>AccessDenied</html>')
        jit.assert_not_called()

    def test_bad_first_download_falls_back_to_verified_second_source(self):
        good = self.network.BUNDLED_FILE.read_bytes()
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {}, clear=True), \
             patch.object(self.network, '_download', side_effect=[b'invalid header', good]) as download:
            path = self.network.ensure_go1_network(folder)
            self.assertEqual(Path(path).read_bytes(), good)
            self.assertEqual(download.call_count, 2)
            self.assertEqual(list(Path(folder).glob('go1_actuator_*')), [])

    def test_both_bad_downloads_never_replace_a_cache_with_bad_bytes(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {}, clear=True), \
             patch.object(self.network, '_download', return_value=b'not a TorchScript'):
            target = Path(folder) / f'unitree_go1_{self.network.EXPECTED_SHA256[:12]}.pt'
            target.write_bytes(b'old broken cache')
            with self.assertRaisesRegex(RuntimeError, 'No invalid file was installed'):
                self.network.ensure_go1_network(folder)
            self.assertEqual(target.read_bytes(), b'old broken cache')

    def test_explicit_invalid_file_is_not_overwritten_or_silently_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder)/'mine.pt'; file.write_bytes(b'invalid')
            with patch.dict(os.environ, {'GO1_ACTUATOR_NET_FILE': str(file)}), \
                 patch.object(self.network, '_download') as download:
                with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                    self.network.ensure_go1_network()
            self.assertEqual(file.read_bytes(), b'invalid')
            download.assert_not_called()


if __name__ == '__main__': unittest.main()
