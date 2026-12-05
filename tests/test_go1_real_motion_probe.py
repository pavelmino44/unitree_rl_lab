"""CPU checks for diagnostic measurements; no simulator substitute."""
import importlib.util
import math
from pathlib import Path
import unittest

PATH = Path(__file__).resolve().parents[1] / 'scripts/project/probe_go1_real_motion.py'
spec = importlib.util.spec_from_file_location('go1_real_motion_probe', PATH)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class ProbeMeasurements(unittest.TestCase):
    def test_constant_pose_is_not_mistaken_for_temporal_movement(self):
        result = probe.column_stats([[1., -2., 3.]] * 100)
        self.assertEqual(result['std_over_time'], [0., 0., 0.])
        self.assertEqual(result['rms'], [1., 2., 3.])

    def test_per_joint_sinusoidal_response_is_measured_across_time(self):
        rows = [[.2*math.sin(2*math.pi*i/200), -.1*math.sin(2*math.pi*i/200)] for i in range(200)]
        result = probe.column_stats(rows)
        self.assertAlmostEqual(result['std_over_time'][0], .2/math.sqrt(2))
        self.assertAlmostEqual(result['std_over_time'][1], .1/math.sqrt(2))

    def test_wrong_command_or_stale_history_is_detected(self):
        row = [0.] * 225
        command = [.3, 0., .5]
        self.assertEqual(probe.command_history_error(row, command), .5)
        row[30:45] = command * 5
        self.assertEqual(probe.command_history_error(row, command), 0.)
        row[30] = 0.
        self.assertEqual(probe.command_history_error(row, command), .3)

    def test_changed_observation_contract_is_not_silently_accepted(self):
        with self.assertRaises(ValueError):
            probe.command_history_error([0.] * 45, [0., 0., 0.])

    def test_physical_amplitude_is_independent_of_action_scale(self):
        for scale in (.125, .25, .35):
            action = probe.sine_raw_action(.2, scale, .5, .5)
            self.assertAlmostEqual(action*scale, .2)
        # A .2 rad, .5 Hz target at 50 Hz stays below the existing 5 degree limit.
        targets = [.125*probe.sine_raw_action(.2, .125, .5, i*.02) for i in range(200)]
        self.assertLess(max(abs(b-a) for a,b in zip(targets, targets[1:])), math.radians(5))

    def test_empty_and_invalid_data_cannot_report_successful_motion(self):
        self.assertIsNone(probe.column_stats([]))
        with self.assertRaises(ValueError):
            probe.column_stats([[float('nan')]])
        with self.assertRaises(ValueError):
            probe.column_stats([[1.], [1., 2.]])


if __name__ == '__main__':
    unittest.main()
