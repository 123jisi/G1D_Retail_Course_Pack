import argparse
import os
from datetime import datetime
from pathlib import Path
from .policy import DEFAULT_TASK_PROMPT, MODEL_ID
from .native_client import run


if __name__ == '__main__':
    default_iface = os.environ.get('PI05_NETWORK_INTERFACE', 'enp4s0' if Path('/sys/class/net/enp4s0').exists() else 'eno1')
    p = argparse.ArgumentParser()
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--check-model', action='store_true')
    p.add_argument('--server', default='ws://127.0.0.1:29651')
    p.add_argument('--network-interface', default=default_iface)
    p.add_argument('--image-host', default=os.environ.get('PI05_IMAGE_HOST', '192.168.123.164'))
    p.add_argument('--task', default=DEFAULT_TASK_PROMPT)
    p.add_argument('--smoothing', choices=('none', 'te', 'damped', 'te-damped'), default='te-damped')
    p.add_argument('--output-envelope', choices=('on', 'off'), default='on')
    p.add_argument('--arm-max-velocity', type=float, default=float(os.environ.get('PI05_ARM_MAX_VELOCITY', '0.8')))
    p.add_argument('--arm-max-accel', type=float, default=float(os.environ.get('PI05_ARM_MAX_ACCEL', '4.0')))
    p.add_argument('--envelope-gain', type=float, default=float(os.environ.get('PI05_ENVELOPE_GAIN', '10.0')))
    p.add_argument('--target-ema', type=float, default=float(os.environ.get('PI05_TARGET_EMA', '0.45')))
    p.add_argument('--te-age-decay', type=float, default=float(os.environ.get('PI05_TE_AGE_DECAY', '0.50')))
    p.add_argument('--te-arrival-ramp', type=float, default=float(os.environ.get('PI05_TE_ARRIVAL_RAMP', '0.20')))
    p.add_argument('--te-expiration-ramp', type=float, default=float(os.environ.get('PI05_TE_EXPIRATION_RAMP', '0.20')))
    p.add_argument('--lock-left-arm', action='store_true', default=os.environ.get('PI05_LOCK_LEFT_ARM', '1') == '1')
    p.add_argument('--unlock-left-arm', dest='lock_left_arm', action='store_false')
    p.add_argument('--lock-chassis', action='store_true', default=os.environ.get('PI05_LOCK_CHASSIS', '1') == '1')
    p.add_argument('--unlock-chassis', dest='lock_chassis', action='store_false')
    p.add_argument('--record-rgb', action='store_true')
    p.add_argument('--output', default=None)
    p.add_argument('--three-camera', action='store_true', default=True)
    p.add_argument('--two-camera', dest='three_camera', action='store_false')
    p.add_argument('--home-to-train-start', action='store_true')
    p.add_argument('--home-max-speed', type=float, default=float(os.environ.get('PI05_HOME_MAX_SPEED', '0.25')))
    p.add_argument('--home-pose-file', default=os.environ.get('PI05_HOME_POSE_FILE'))
    args = p.parse_args()
    if args.check_model and not args.check_only:
        p.error('--check-model requires --check-only')
    args.output = (
        args.output
        or str(Path(__file__).resolve().parents[1] / 'runtime')
        + '/'
        + ('check_' if args.check_only else 'live_')
        + datetime.now().strftime('%Y%m%d_%H%M%S')
    )
    raise SystemExit(
        run(
            args,
            model_id=MODEL_ID,
            expected_checkpoint=os.environ.get('PI05_EXPECTED_CHECKPOINT') or 'latest',
        )
    )
