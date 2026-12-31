import unittest
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from vla.g1d_joint_temporal import JointTemporalConfig, reference, validate_packet


def packet(identifier, observed, received, arm, hand=0.0):
    actions = np.zeros((16, 44))
    actions[:, :14] = np.asarray(arm)
    actions[:, 26:38] = hand
    return validate_packet(dict(request_id=identifier, observed_at=observed,
                                received_at=received, actions=actions))


class JointTemporalTest(unittest.TestCase):
    def test_align_physical_time_not_chunk_indices(self):
        a = packet(0, 0.0, 0.02, 0)
        b = packet(1, 0.1, 0.12, 0)
        a['actions'][:, :14] = (np.arange(16) / 30)[:, None]
        b['actions'][:, :14] = (0.1 + np.arange(16) / 30)[:, None]
        out = reference([a, b], 0.25)
        np.testing.assert_allclose(out['action'][:14], 0.25)
        self.assertEqual(np.count_nonzero(out['weights']), 2)

    def test_weight_law_matches_wla_defaults(self):
        config = JointTemporalConfig()
        now = 0.25
        a, b = packet(0, 0, 0.02, 1), packet(1, 0.1, 0.12, 3)
        w = np.exp(-np.array([0.25, 0.15]) / config.age_decay_s)
        w /= w.sum()  # arrival and expiration ramps both saturated here
        out = reference([a, b], now)
        np.testing.assert_allclose(out['weights'][:2], w)
        np.testing.assert_allclose(out['action'][:14], w @ [1, 3])

    def test_hands_latest_not_averaged(self):
        out = reference([packet(0, 0, 0.02, 1, 0.2),
                         packet(1, 0.1, 0.12, 3, 0.8)], 0.25)
        np.testing.assert_allclose(out['action'][26:38], 0.8)

    def test_future_response_cannot_leak(self):
        out = reference([packet(0, 0, 0.02, 1), packet(1, 0.1, 0.3, 99)], 0.25)
        np.testing.assert_allclose(out['action'][:14], 1)

    def test_first_response_and_expired_tail(self):
        p = packet(0, 0, 0.1, 2)
        self.assertFalse(reference([p], 0.1)['held_tail'])
        out = reference([p], 0.7)
        self.assertTrue(out['held_tail'])
        np.testing.assert_allclose(out['action'][:14], 2)

    def test_new_chunk_ramps_in(self):
        a, b = packet(0, 0, 0.02, 1), packet(1, 0.1, 0.2, 3)
        first = reference([a, b], 0.2)
        later = reference([a, b], 0.23)
        np.testing.assert_allclose(first['action'][:14], 1)
        self.assertGreater(later['action'][0], 1)
        self.assertLess(later['action'][0], 3)

    def test_history_bounded_to_four(self):
        ps = [packet(i, i * 0.01, i * 0.01 + 0.01, i) for i in range(6)]
        out = reference(ps, 0.2)
        np.testing.assert_array_equal(out['ids'], [2, 3, 4, 5])

    def test_nonfinite_is_error(self):
        p = packet(0, 0, 0.1, 1)
        p['actions'][0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_packet(p)

    def test_weights_match_actual_wla_implementation(self):
        sys.path.insert(0, '/home/sl/groot/unifolm-wla')
        try:
            from g1d.native_temporal import TemporalConfig, prepare_chunk
            from g1d.native_temporal import reference as wla_reference
        finally:
            sys.path.pop(0)
        ps = [packet(0, 0, 0.02, 1), packet(1, 0.1, 0.12, 3)]
        wla = []
        for p in ps:
            poses = np.tile(np.eye(4), (16, 2, 1, 1))
            poses[:, :, :3, 3] = p['actions'][:, None, :3]
            wla.append(prepare_chunk(dict(request_id=p['request_id'],
                observed_at=p['observed_at'], poses=poses,
                hands=p['actions'][:, 26:38]), p['received_at']))
        for now in (0.12, 0.16, 0.25, 0.45):
            actual = reference(ps, now)
            expected = wla_reference(wla, now, TemporalConfig())
            np.testing.assert_allclose(actual['weights'], expected['weights'])
            np.testing.assert_array_equal(actual['ids'], expected['ids'])
            np.testing.assert_allclose(actual['action'][:3], expected['poses'][0, :3, 3])

    def test_async_execution_and_segmented_recording_without_dds(self):
        from vla.g1d_joint_temporal_live import run

        class Policy:
            def get_action(self, observation):
                time.sleep(0.01)
                return np.zeros((16, 44)), None

        class Robot:
            count = 0
            closed = False

            def execute_action_interval(self, start, end, **kwargs):
                self.count += 1
                if self.count == 8:
                    raise KeyboardInterrupt()
                time.sleep(0.034)
                return dict(arms=end[:14], left_hand=start[26:32], right_hand=start[32:38]), SimpleNamespace(
                    arm_q=np.zeros(14), hand_q=np.zeros(12)), {}

            def close(self):
                self.closed = True

        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(action_trace_output_root=Path(temp), checkpoint=Path('fake'),
                task='test', frequency=30.0, controller_frequency=200.0, te_replan_frames=4,
                te_model_timeout=2.0, image_timeout=8.0, state_timeout=5.0)
            robot = Robot()
            with patch('vla.eval_g1d_groot._rtc_observation', return_value=({}, None)), patch(
                    'vla.eval_g1d_groot.action_chunk', side_effect=lambda x: x):
                self.assertEqual(run(args, Policy(), None, robot, None, None), 0)
            self.assertTrue(robot.closed)
            output = next(Path(temp).iterdir())
            manifest = json.loads((output / 'control_manifest.json').read_text())
            self.assertEqual(manifest['recorded_rows'], 7)
            self.assertTrue(manifest['finalized'])
            model = json.loads((output / 'model_manifest.json').read_text())
            self.assertGreaterEqual(model['recorded_rows'], 2)
            self.assertTrue(list((output / 'model_chunks').glob('*.npz')))


if __name__ == '__main__':
    unittest.main()
