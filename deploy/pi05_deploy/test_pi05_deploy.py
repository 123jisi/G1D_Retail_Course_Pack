"""Unit tests for G1-D Pi0.5 Delta-Joint V2.1 deployment contracts (CPU, zero robot)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import unittest

import numpy as np

from g1d.ee_controller import G1DKinematics, PROTOCOL
from g1d.joint_temporal import JointTemporalConfig, joint_reference, prepare_joint_chunk, smooth_arm14_chunk
from g1d.native_temporal import DampedHardwareEnvelope
from pi05_deploy.homing import SmoothHomingRamp, load_train_start_pose
from pi05_deploy.native_client import validate_metadata
from pi05_deploy.policy import (
    ACTION_DIM,
    ACTION_REPRESENTATION,
    CONTROL_MODE,
    LEFT_HAND_IDLE_POSE,
    MODEL_ID,
    ROOT,
    STATE_DIM,
    _build_ds_meta,
    build_rtc_leftover_norm,
    decode_delta_joint_action28,
    extract_joint_state26,
    inspect_state26_ood,
    resolve_lora_dir,
)


class TeaV21DeployTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kin = G1DKinematics(
            urdf=str(ROOT / 'assets/g1_d.urdf'),
            training_urdf=str(ROOT / 'assets/training_g1.urdf'),
        )
        cls.start_arm14, cls.start_hand12 = load_train_start_pose()
        ns_file = ROOT / 'trained_model/norm_stats.json'
        if ns_file.is_file():
            norm_raw = json.loads(ns_file.read_text(encoding='utf-8'))['norm_stats']
            cls.q01 = np.asarray(norm_raw['state']['q01'], dtype=np.float64)
            cls.q99 = np.asarray(norm_raw['state']['q99'], dtype=np.float64)
        else:
            s26 = np.concatenate([cls.start_arm14, cls.start_hand12])
            cls.q01 = np.concatenate([s26[:14] - 0.5, np.zeros(12)])
            cls.q99 = np.concatenate([s26[:14] + 0.5, np.ones(12)])

    def test_train_start_pose_within_urdf_and_in_distribution(self) -> None:
        self.assertTrue(np.all(self.start_arm14 > self.kin.lower + 1e-3))
        self.assertTrue(np.all(self.start_arm14 < self.kin.upper - 1e-3))
        np.testing.assert_allclose(self.start_hand12[:6], LEFT_HAND_IDLE_POSE, atol=1e-6)
        state26 = np.concatenate([self.start_arm14, self.start_hand12])
        issues = inspect_state26_ood(state26, self.q01, self.q99, [f's_{i}' for i in range(STATE_DIM)])
        self.assertEqual(issues, [])

    def test_extract_state28_includes_chassis_vel(self) -> None:
        raw77 = np.zeros(77, dtype=np.float32)
        raw77[:14] = self.start_arm14.astype(np.float32)
        raw77[26:38] = self.start_hand12.astype(np.float32)
        raw77[75] = 0.18
        raw77[76] = -0.12
        _, state28 = extract_joint_state26(raw77, state_dim=28)
        self.assertEqual(state28.shape, (28,))
        np.testing.assert_allclose(state28[26:28], [0.18, -0.12], atol=1e-6)

    def test_extract_state26_ignores_torso_and_chassis(self) -> None:
        raw77 = np.zeros(77, dtype=np.float32)
        raw77[:14] = self.start_arm14.astype(np.float32)
        raw77[26:38] = self.start_hand12.astype(np.float32)
        raw77[73] = -0.15  # torso.height should be ignored
        raw77[75:77] = [-0.5, 0.5]  # chassis vel should be ignored
        _, s26 = extract_joint_state26(raw77)
        self.assertEqual(s26.shape, (STATE_DIM,))
        np.testing.assert_allclose(s26[:14], self.start_arm14, atol=1e-6)
        np.testing.assert_allclose(s26[14:26], self.start_hand12, atol=1e-6)

    def test_decode_locks_left_arm_left_hand_and_chassis(self) -> None:
        raw77 = np.zeros(77, dtype=np.float32)
        raw77[:14] = self.start_arm14.astype(np.float32)
        raw77[26:38] = self.start_hand12.astype(np.float32)
        phys28 = np.zeros((30, ACTION_DIM), dtype=np.float64)
        phys28[:, :14] = self.start_arm14[None, :] + 0.15
        phys28[:, 14:20] = 0.99  # wild left hand prediction
        phys28[:, 20:26] = np.array([0.5, 0.7, 0.8, 0.8, 0.8, 0.8])
        phys28[:, 26:28] = [-0.2, 0.3]  # wild chassis prediction

        pkt = decode_delta_joint_action28(
            phys28, raw77, self.kin,
            execution_horizon=10, lock_left_arm=True, lock_left_hand=True, lock_chassis=True,
        )
        np.testing.assert_allclose(pkt['arm14'][:, :7], np.broadcast_to(self.start_arm14[:7], (30, 7)), atol=1e-6)
        np.testing.assert_allclose(pkt['delta_arm14'][:, :7], 0.0, atol=1e-6)
        self.assertGreater(float(np.mean(np.abs(pkt['delta_arm14'][:, 7:]))), 0.1)
        np.testing.assert_allclose(pkt['hands'][:, :6], np.broadcast_to(LEFT_HAND_IDLE_POSE, (30, 6)), atol=1e-6)
        np.testing.assert_allclose(pkt['mobile'], 0.0, atol=1e-12)
        np.testing.assert_allclose(pkt['raw_mobile'][:, :2], np.broadcast_to([-0.2, 0.3], (30, 2)), atol=1e-6)

    def test_joint_temporal_ensemble_smooth_blend(self) -> None:
        cfg = JointTemporalConfig()
        a0 = np.broadcast_to(self.start_arm14, (30, 14)).copy()
        a1 = a0 + 0.10
        h0 = np.broadcast_to(self.start_hand12, (30, 12)).copy()
        c0 = prepare_joint_chunk(dict(request_id=0, observed_at=10.0, arm14=a0, hands=h0), received_at=10.05)
        c1 = prepare_joint_chunk(dict(request_id=1, observed_at=10.33, arm14=a1, hands=h0), received_at=10.38)
        ref = joint_reference((c0, c1), now=10.45, config=cfg)
        self.assertEqual(ref['arm14'].shape, (14,))
        self.assertTrue(np.all(ref['arm14'] > a0[0]))
        self.assertTrue(np.all(ref['arm14'] < a1[0]))
        self.assertAlmostEqual(float(ref['weights'].sum()), 1.0, places=6)

    def test_chunk_smoother_reduces_roughness_preserving_endpoints(self) -> None:
        t = np.linspace(0.0, 1.0, 30)[:, None]
        clean = self.start_arm14[None, :] + 0.2 * t
        noisy = clean.copy()
        noisy[1:-1] += 0.02 * ((-1.0) ** np.arange(28))[:, None]
        sm = smooth_arm14_chunk(noisy, passes=2)
        np.testing.assert_allclose(sm[0], noisy[0], atol=1e-12)
        np.testing.assert_allclose(sm[-1], noisy[-1], atol=1e-12)
        self.assertLess(float(np.max(np.abs(np.diff(sm, n=2, axis=0)))), 0.25 * float(np.max(np.abs(np.diff(noisy, n=2, axis=0)))))

    def test_rtc_leftover_rebasing_exact(self) -> None:
        ns_file = ROOT / 'trained_model/norm_stats.json'
        if ns_file.is_file():
            norm_raw = json.loads(ns_file.read_text(encoding='utf-8'))['norm_stats']
            aq01 = np.asarray(norm_raw['actions']['q01'], dtype=np.float64)
            aq99 = np.asarray(norm_raw['actions']['q99'], dtype=np.float64)
        else:
            aq01 = np.concatenate([np.full(14, -0.2), np.zeros(12), [-0.25, -0.25]])
            aq99 = np.concatenate([np.full(14, +0.2), np.ones(12), [+0.25, +0.25]])
        prev = np.zeros((30, ACTION_DIM), dtype=np.float64)
        prev[:, :14] = self.start_arm14[None, :] + 0.05
        prev[:, 14:26] = self.start_hand12[None, :]
        cur_arm = self.start_arm14 + 0.02
        norm = build_rtc_leftover_norm(prev, shift_frames=10, current_arm14=cur_arm, action_q01=aq01, action_q99=aq99)
        self.assertEqual(norm.shape, (20, ACTION_DIM))
        # Expected relative delta on arm14 is 0.05 - 0.02 = +0.03
        exp_arm_norm = 2.0 * (0.03 - aq01[:14]) / (aq99[:14] - aq01[:14]) - 1.0
        np.testing.assert_allclose(norm[0, :14], np.clip(exp_arm_norm, -2.0, 2.0), atol=1e-5)

    def test_damped_envelope_enforces_0_8_rad_s(self) -> None:
        env = DampedHardwareEnvelope(self.start_arm14, self.kin, max_velocity=0.8)
        target = np.clip(self.start_arm14 + 0.5, self.kin.lower, self.kin.upper)
        max_v = 0.0
        for _ in range(250):
            env.step(target, 0.004)
            max_v = max(max_v, float(np.max(np.abs(env.v))))
        self.assertLessEqual(max_v, 0.8 + 1e-6)

    def test_homing_ramp_respects_0_25_rad_s(self) -> None:
        start = self.start_arm14 - 0.4
        ramp = SmoothHomingRamp(start, self.start_arm14, self.kin, max_speed_rad_s=0.25)
        prev = ramp.target_at(0.0)
        peak_v = 0.0
        dt = 0.01
        for k in range(1, int(ramp.total_duration_s / dt) + 2):
            cur = ramp.target_at(k * dt)
            peak_v = max(peak_v, float(np.max(np.abs(cur - prev))) / dt)
            prev = cur
        self.assertLessEqual(peak_v, 0.251)
        np.testing.assert_allclose(ramp.target_at(ramp.total_duration_s), self.start_arm14, atol=1e-6)

    def test_metadata_contract_validation(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / 'adapter_model.safetensors'
            ckpt.write_bytes(b'placeholder')
            (Path(td) / 'adapter_config.json').write_text('{"r": 16, "lora_alpha": 16.0}\n', encoding='utf-8')
            meta = dict(
                protocol=PROTOCOL,
                checkpoint=str(ckpt),
                model_id=MODEL_ID,
                model_family='pi05',
                action_representation=ACTION_REPRESENTATION,
                control_mode=CONTROL_MODE,
                source_hz=30.0,
                action_horizon=30,
                execution_horizon=10,
                active_state_dims=28,
                active_action_dims=ACTION_DIM,
                inference_device='cuda',
                image_keys=['head_left', 'left_wrist', 'right_wrist'],
                image_roles=['head_left', 'cam_wrist_left', 'cam_wrist_right'],
                statistics_source='course_g1d_retail_28d',
                swap_wrist_cameras=True,
                left_arm_locked=True,
                left_hand_locked=True,
                chassis_locked=False,
                right_only=False,
            )
            old = {k: os.environ.get(k) for k in ('PI05_SWAP_WRIST_CAMERAS', 'PI05_LOCK_LEFT_ARM', 'PI05_LOCK_LEFT_HAND', 'PI05_LOCK_CHASSIS', 'PI05_STATISTICS_SOURCE')}
            try:
                os.environ['PI05_SWAP_WRIST_CAMERAS'] = '1'
                os.environ['PI05_LOCK_LEFT_ARM'] = '1'
                os.environ['PI05_LOCK_LEFT_HAND'] = '1'
                os.environ['PI05_LOCK_CHASSIS'] = '1'  # client stricter than server is allowed
                os.environ['PI05_STATISTICS_SOURCE'] = 'course_g1d_retail_28d'
                validate_metadata(meta, expected_checkpoint=str(ckpt))
                os.environ['PI05_LOCK_CHASSIS'] = '0'
                validate_metadata(meta, expected_checkpoint=str(ckpt))
                bad = dict(meta, swap_wrist_cameras=False)
                with self.assertRaises(ValueError):
                    validate_metadata(bad, expected_checkpoint=str(ckpt))
            finally:
                for k, v in old.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    def test_ds_meta_and_cross_machine_best_checkpoint(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / '04_train_exports28d'
            pm = run_dir / 'checkpoints/015000/pretrained_model'
            pm.mkdir(parents=True)
            (pm / 'adapter_model.safetensors').write_bytes(b'placeholder')
            (pm / 'adapter_config.json').write_text('{"r": 16, "lora_alpha": 16.0}\n', encoding='utf-8')
            (run_dir / 'best.json').write_text(
                json.dumps({'step': 15000, 'path': '/other_machine/work/04_train_exports28d/checkpoints/015000'}),
                encoding='utf-8',
            )
            ns_path = run_dir / 'norm_stats.json'
            ns_path.write_text(
                json.dumps({
                    'norm_stats': {
                        'state': {k: [0.0] * 28 for k in ('min', 'max', 'mean', 'std', 'q01', 'q99')},
                        'actions': {k: [0.0] * 28 for k in ('min', 'max', 'mean', 'std', 'q01', 'q99')},
                    }
                }),
                encoding='utf-8',
            )
            ds_meta = _build_ds_meta(ns_path, [f's_{i}' for i in range(28)], [f'a_{i}' for i in range(28)])
            self.assertEqual(ds_meta.features['observation.state']['shape'], [28])
            self.assertEqual(ds_meta.features['action']['shape'], [28])

            old_run = os.environ.get('PI05_RUN_DIR')
            try:
                os.environ['PI05_RUN_DIR'] = str(run_dir)
                lora_dir, weight = resolve_lora_dir('best')
                self.assertEqual(lora_dir, pm.resolve())
                self.assertEqual(weight, (pm / 'adapter_model.safetensors').resolve())
            finally:
                if old_run is None:
                    os.environ.pop('PI05_RUN_DIR', None)
                else:
                    os.environ['PI05_RUN_DIR'] = old_run


if __name__ == '__main__':
    unittest.main()
