"""Physical frame/anchor and model identity regressions; never starts DDS."""

import unittest

import numpy as np
from g1d.cartesian_policy import WLACartesianPolicy
from g1d.ee_controller import PROTOCOL, G1DKinematics
from g1d.native_xr_client import validate_metadata
from scipy.spatial.transform import Rotation

from vla.g1d_ee_action import absolute_actions
from vla.g1d_native_cartesian_policy import NativeCartesianPolicy


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.state = np.zeros(77)
        self.state[:14] = [
            0.1,
            0.2,
            0.3,
            0.6,
            0.1,
            -0.2,
            0.4,
            -0.1,
            -0.2,
            -0.3,
            0.7,
            -0.1,
            0.2,
            -0.4,
        ]
        self.state[14:26] = 999  # stale EE slots must be ignored
        self.state[26:38] = 0.25
        self.obs = dict(
            state=self.state,
            images={
                k: np.zeros((16, 16, 3), np.uint8)
                for k in ("head_left", "left_wrist", "right_wrist")
            },
            prompt="put bread into box",
        )
        self.relative = np.zeros((30, 24))
        self.relative[:, :3] = [0.01, 0.02, -0.01]
        self.relative[:, 3:6] = [0.02, -0.03, 0.05]
        self.relative[:, 6:9] = [-0.02, 0.01, 0.03]
        self.relative[:, 9:12] = [0.03, 0.02, -0.04]
        self.relative[:, 12:] = 0.4

    def sampler(self, absolute=False, invalid=False):
        test = self

        class Sample:
            returns_absolute = absolute

            def __call__(self, obs):
                np.testing.assert_allclose(obs["state"][12:], 0.25)
                value = (
                    absolute_actions(test.relative, obs["state"])
                    if absolute
                    else test.relative.copy()
                )
                if invalid:
                    value[0, 0] = np.nan
                return value

        return Sample()

    def test_same_wla_anchor_and_non_cumulative_delta_for_both_models(self):
        native = np.zeros((30, 54))
        native[:, :6] = self.relative[:, :6]
        native[:, 13:19] = self.relative[:, 6:12]
        native[:, 7:13] = self.relative[:, 12:18]
        native[:, 20:26] = self.relative[:, 18:24]
        expected = WLACartesianPolicy(predictor=object()).from_native(native, self.state)
        for model, absolute in (("groot", True), ("pi05", False)):
            result = NativeCartesianPolicy(model, sampler=self.sampler(absolute)).infer(self.obs)
            np.testing.assert_allclose(result["poses"], expected["poses"], atol=2e-7)
            np.testing.assert_allclose(result["hands"], expected["hands"])
            np.testing.assert_allclose(result["poses"][0], result["poses"][-1], atol=2e-7)

    def test_zero_delta_and_180_degree_rotation(self):
        self.relative[:] = 0
        self.relative[:, 3:6] = [np.pi, 0, 0]
        result = NativeCartesianPolicy("pi05", sampler=self.sampler()).infer(self.obs)
        anchors = G1DKinematics().poses(self.state[:14])
        np.testing.assert_allclose(
            result["poses"][0, 0, :3, :3],
            anchors[0, :3, :3] @ Rotation.from_rotvec([np.pi, 0, 0]).as_matrix(),
            atol=1e-8,
        )
        np.testing.assert_allclose(result["poses"][0, :, :3, 3], anchors[:, :3, 3])

    def test_warnings_continue_but_nonfinite_is_error(self):
        self.relative[:, 12:] = 1.2
        result = NativeCartesianPolicy("pi05", sampler=self.sampler()).infer(self.obs)
        self.assertEqual(result["hand_clip_count"], 360)
        self.assertTrue(result["warnings"])
        np.testing.assert_equal(result["hands"], 1)
        with self.assertRaises(ValueError):
            NativeCartesianPolicy("pi05", sampler=self.sampler(invalid=True)).infer(self.obs)

    def test_strict_model_identity_and_legacy_wla_default(self):
        meta = dict(
            protocol=PROTOCOL,
            frame="torso_link",
            action_horizon=30,
            checkpoint="/tmp/ee24",
            model_id="groot",
            replay_only=False,
            source_hz=30,
            execution_horizon=8,
            denoising_steps=4,
            tool_offset_wrist_x_m=0.05,
        )
        validate_metadata(meta, "groot", "/tmp/ee24")
        for key, bad in (
            ("model_id", "pi05"),
            ("action_horizon", 8),
            ("replay_only", True),
            ("execution_horizon", 4),
            ("denoising_steps", 10),
            ("tool_offset_wrist_x_m", 0),
        ):
            with self.assertRaises(ValueError):
                validate_metadata({**meta, key: bad}, "groot", "/tmp/ee24")
        with self.assertRaises(ValueError):
            validate_metadata(meta, "groot", "/tmp/different")
        validate_metadata(
            {
                **meta,
                "checkpoint": "/home/sl/groot/g1d_data_lerobot/runs/unifolm_wla_g1d_revo2_bread_box_6k_20261003/checkpoints/steps_6000_model.safetensors",
            }
        )


if __name__ == "__main__":
    unittest.main()
