"""Check G1-D Pi0.5 Delta-Joint V2.1 deployment resources without creating robot publishers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from .policy import (
    ACTION_DIM,
    ACTION_REPRESENTATION,
    CONTROL_MODE,
    MODEL_ID,
    STATE_DIM,
    ensure_lerobot_importable,
    infer_checkpoint_step,
    resolve_base_model_dir,
    resolve_lora_dir,
    resolve_norm_stats_path,
)
from .runtime_paths import control_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--three-camera', action='store_true', default=True)
    parser.add_argument('--two-camera', dest='three_camera', action='store_false')
    args = parser.parse_args()
    image_keys = ['head_left', 'left_wrist', 'right_wrist'] if args.three_camera else ['head_left', 'right_wrist']
    root = Path(__file__).resolve().parents[1]
    adapter = Path(os.environ.get('PI05_ADAPTER_ROOT', str(root / 'robot_adapter')))
    snapshot = Path(os.environ.get('PI05_NATIVE_SNAPSHOT', str(root / 'native_snapshot')))
    python = Path(os.environ.get('PI05_CONTROL_PYTHON', str(root / 'control_environment/bin/python')))
    start_pose = Path(os.environ.get('PI05_HOME_POSE_FILE') or str(root / 'trained_model/train_start_pose.json'))

    required = [
        adapter / 'vla/g1d_brainco_robot.py',
        adapter / 'vla/g1d_image_client.py',
        adapter / 'vla/g1d_observation_builder.py',
        snapshot / 'source_hashes.json',
        snapshot / 'teleop/robot_control/robot_arm.py',
        snapshot / 'teleop/robot_control/robot_arm_ik.py',
        root / 'assets/g1_d.urdf',
        root / 'assets/training_g1.urdf',
        start_pose,
        python,
    ]
    problems = ['Missing: ' + str(p) for p in required if not p.is_file()]
    manifest = snapshot / 'source_hashes.json'
    if manifest.is_file():
        try:
            hashes = json.loads(manifest.read_text())
            if not isinstance(hashes, dict) or not hashes:
                raise ValueError('empty or invalid source hash manifest')
            for name, digest in hashes.items():
                path = (snapshot / name).resolve()
                if not path.is_relative_to(snapshot.resolve()):
                    raise ValueError('manifest path outside snapshot')
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    problems.append('Snapshot hash mismatch: ' + name)
        except Exception as exc:
            problems.append('Snapshot verification: ' + str(exc))

    inference_imports_ok = False
    resolved_lora = None
    resolved_step = None
    resolved_base = None
    resolved_norm = None
    norm_sha256 = None
    lora_r = None
    lora_alpha = None
    resolved_state_dim = STATE_DIM
    resolved_action_dim = ACTION_DIM
    try:
        checkpoint = os.environ.get('PI05_EXPECTED_CHECKPOINT') or 'latest'
        lora_dir, weight = resolve_lora_dir(checkpoint)
        for fname in ('adapter_config.json', 'config.json', 'policy_preprocessor.json', 'policy_postprocessor.json'):
            if not (lora_dir / fname).is_file():
                raise FileNotFoundError(lora_dir / fname)
        acfg = json.loads((lora_dir / 'adapter_config.json').read_text(encoding='utf-8'))
        lora_r = acfg.get('r')
        lora_alpha = acfg.get('lora_alpha')
        base_dir = resolve_base_model_dir(lora_dir)
        tokenizer_dir = Path(
            os.environ.get('PI05_TOKENIZER_PATH')
            or str(base_dir / 'tokenizer')
        ).expanduser().resolve()
        if not tokenizer_dir.is_dir():
            raise FileNotFoundError(tokenizer_dir)
        norm_stats = resolve_norm_stats_path(lora_dir)
        norm_sha256 = hashlib.sha256(norm_stats.read_bytes()).hexdigest()
        norm_raw = json.loads(norm_stats.read_text(encoding='utf-8')).get('norm_stats', {})
        st_q01 = (norm_raw.get('state') or {}).get('q01')
        ac_q01 = (norm_raw.get('actions') or {}).get('q01')
        if isinstance(st_q01, list) and len(st_q01) in (26, 28):
            resolved_state_dim = len(st_q01)
        if isinstance(ac_q01, list) and len(ac_q01) > 0:
            resolved_action_dim = len(ac_q01)
        resolved_lora = str(weight)
        resolved_step = infer_checkpoint_step(lora_dir)
        resolved_base = str(base_dir)
        resolved_norm = str(norm_stats)
    except Exception as exc:
        problems.append('Checkpoint/base_model/norm_stats check: ' + type(exc).__name__ + ': ' + str(exc))

    try:
        sys.path.insert(0, str(adapter))
        ensure_lerobot_importable()
        import cv2, gymnasium, msgpack, peft, termcolor, torch, websockets, zmq  # noqa: F401
        import lerobot  # noqa: F401
        import lerobot.scripts.lerobot_train as _lt  # noqa: F401
        from vla.g1d_image_client import CAMERA_KEYS, G1DImageClient, THREE_CAMERA_KEYS  # noqa: F401
        from vla.g1d_observation_builder import G1DObservationBuilder  # noqa: F401

        camera_keys = THREE_CAMERA_KEYS if args.three_camera else CAMERA_KEYS
        expected_keys = (
            ('head_camera', 'left_wrist_camera', 'right_wrist_camera')
            if args.three_camera
            else ('head_camera', 'right_wrist_camera')
        )
        if camera_keys != expected_keys:
            raise ValueError('camera client subscription does not match selected camera mode')
        inference_imports_ok = True
    except Exception as exc:
        problems.append('Inference/camera/Pi0.5 imports: ' + type(exc).__name__ + ': ' + str(exc))

    control_probe_ok = False
    if python.is_file():
        probe = subprocess.run(
            [
                str(python),
                '-B',
                '-c',
                'import numpy, scipy, casadi, pinocchio, meshcat, matplotlib, cv2, zmq, unitree_sdk2py, osqp; '
                'from pinocchio import casadi; print("control dependencies OK")',
            ],
            capture_output=True,
            text=True,
            timeout=30,
            env=control_environment(),
        )
        if probe.returncode:
            problems.append('Control Python import failed: ' + probe.stderr.strip())
        else:
            control_probe_ok = True

    result = dict(
        resources_ok=not problems,
        robot_commands_sent=False,
        action_send=0,
        model_id=MODEL_ID,
        model_family='pi05',
        action_representation=ACTION_REPRESENTATION,
        control_mode=CONTROL_MODE,
        state_dim=resolved_state_dim,
        action_dim=resolved_action_dim,
        inference_imports_ok=inference_imports_ok,
        control_probe_ok=control_probe_ok,
        camera_keys=image_keys,
        lora_checkpoint=resolved_lora,
        checkpoint_step=resolved_step,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        base_model=resolved_base,
        norm_stats=resolved_norm,
        norm_stats_sha256=norm_sha256,
        train_start_pose=str(start_pose),
        adapter=str(adapter),
        snapshot=str(snapshot),
        control_python=str(python),
        problems=problems,
        note='Resource checks only (action_send=0). Run check before live for actual feedback and model checks.',
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main())
