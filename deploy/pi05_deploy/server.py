"""Local WebSocket inference server for G1-D Pi0.5 Delta-Joint V2.1 LoRA with RTC."""
from __future__ import annotations

import argparse
import asyncio
import time

from websockets.asyncio.server import serve

from g1d.ee_controller import PROTOCOL
from model_server.tools import msgpack_numpy
from .policy import (
    ACTION_DIM,
    ACTION_REPRESENTATION,
    CHUNK_SIZE,
    CONTROL_MODE,
    DEFAULT_TASK_PROMPT,
    IMAGE_ROLES,
    MODEL_ID,
    STATE_DIM,
    Policy,
)


async def run(args: argparse.Namespace) -> None:
    if args.right_only and args.left_wrist_placeholder:
        raise ValueError('right-only and placeholder modes are mutually exclusive')
    if not args.three_camera and not args.left_wrist_placeholder:
        raise ValueError('G1-D Pi0.5 Delta-Joint V2.1 model requires --three-camera')

    policy = Policy(
        args.checkpoint,
        three_camera=True,
        base_model_dir=args.base_model,
        device=args.device,
        lerobot_src=args.lerobot_src,
        denoising_steps=args.denoising_steps,
        execution_horizon=args.execution_horizon,
        swap_wrist_cameras=args.swap_wrist_cameras,
        lock_left_arm=args.lock_left_arm or args.right_only,
        lock_left_hand=args.lock_left_hand,
        lock_chassis=args.lock_chassis,
        enable_rtc=args.rtc,
        rtc_max_guidance_weight=args.rtc_guidance,
        rtc_schedule=args.rtc_schedule,
        chunk_smooth_passes=args.chunk_smooth_passes,
    )
    lock = asyncio.Lock()
    meta = dict(
        protocol=PROTOCOL,
        checkpoint=str(policy.checkpoint),
        checkpoint_step=policy.checkpoint_step,
        base_model=str(policy.base_model_dir),
        model_id=MODEL_ID,
        model_family='pi05',
        action_representation=ACTION_REPRESENTATION,
        control_mode=CONTROL_MODE,
        frame='torso_link',
        source_hz=30.0,
        action_horizon=CHUNK_SIZE,
        execution_horizon=policy.execution_horizon,
        denoising_steps=policy.denoising_steps,
        lora_r=policy.lora_r,
        lora_alpha=policy.lora_alpha,
        rtc_enabled=policy.enable_rtc,
        rtc_guidance_weight=policy.rtc_max_guidance_weight if policy.enable_rtc else 0.0,
        rtc_schedule=policy.rtc_schedule if policy.enable_rtc else None,
        chunk_smooth_passes=policy.chunk_smooth_passes,
        output='arm14[30,14]+hands[30,12]+mobile[30,3]',
        left_arm_locked=policy.lock_left_arm,
        left_hand_locked=policy.lock_left_hand,
        chassis_locked=policy.lock_chassis,
        lift_velocity_locked=True,
        swap_wrist_cameras=policy.swap_wrist_cameras,
        statistics_source=policy.statistics_source,
        norm_stats_sha256=policy.norm_stats_sha256,
        inference_device=policy.device,
        image_keys=list(policy.image_keys),
        image_roles=[IMAGE_ROLES[key] for key in policy.image_keys],
        default_prompt=DEFAULT_TASK_PROMPT,
        replay_only=False,
        active_action_dims=ACTION_DIM,
        active_state_dims=getattr(policy, 'state_dim', STATE_DIM),
        task_memory=False,
        demo_progress=False,
    )
    if args.right_only:
        meta.update(right_only=True)

    async def handle(ws) -> None:
        async with lock:
            policy.reset_rtc()
        await ws.send(msgpack_numpy.packb(meta))
        async for payload in ws:
            request_id = None
            try:
                obs = msgpack_numpy.unpackb(payload)
                request_id = obs['request_id']
                begin = time.monotonic()
                async with lock:
                    result = await asyncio.to_thread(
                        policy.infer,
                        obs,
                        left_wrist_placeholder=args.left_wrist_placeholder,
                        right_only=args.right_only,
                        controller_packet=True,
                    )
                result.update(
                    request_id=request_id,
                    observed_at=obs['observed_at'],
                    server_inference_seconds=time.monotonic() - begin,
                )
            except Exception as exc:
                result = dict(error=str(exc), error_type=type(exc).__name__, request_id=request_id)
            await ws.send(msgpack_numpy.packb(result))

    try:
        async with serve(handle, args.host, args.port, compression=None, max_size=32 * 1024 * 1024):
            print(
                f'PI05-G1D-V21 READY host={args.host} port={args.port} device={policy.device} '
                f'ckpt_step={policy.checkpoint_step} r={policy.lora_r}/a={policy.lora_alpha:g} '
                f'H{CHUNK_SIZE} exec={policy.execution_horizon} steps={policy.denoising_steps} '
                f'rtc={policy.enable_rtc}(w={policy.rtc_max_guidance_weight:g},{policy.rtc_schedule}) '
                f'smooth={policy.chunk_smooth_passes} swap_wrists={policy.swap_wrist_cameras} '
                f'lock_larm={policy.lock_left_arm} lock_lhand={policy.lock_left_hand} lock_chassis={policy.lock_chassis} '
                f'3CAM DIRECT_JOINT_ARM14 NO_IK NO_DDS',
                flush=True,
            )
            await asyncio.Future()
    finally:
        policy.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', default='latest')
    p.add_argument('--base-model', default=None)
    p.add_argument('--lerobot-src', default=None)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=29651)
    p.add_argument('--device', default=None)
    p.add_argument('--denoising-steps', type=int, default=None)
    p.add_argument('--execution-horizon', type=int, default=10)
    p.add_argument('--rtc', action='store_true', default=True,
                   help='Enable Real-Time Chunking (RTC) prefix guidance across consecutive chunks (default True)')
    p.add_argument('--no-rtc', dest='rtc', action='store_false')
    p.add_argument('--rtc-guidance', type=float, default=5.0,
                   help='RTC max guidance weight (default 5.0)')
    p.add_argument('--rtc-schedule', choices=('EXP', 'LINEAR', 'ONES', 'ZEROS'), default='EXP')
    p.add_argument('--chunk-smooth-passes', type=int, default=2,
                   help='Zero-phase binomial smoothing passes on predicted arm14 chunk (default 2, 0=off)')
    p.add_argument('--swap-wrist-cameras', action='store_true', default=True)
    p.add_argument('--no-swap-wrist-cameras', dest='swap_wrist_cameras', action='store_false')
    p.add_argument('--lock-left-arm', action='store_true', default=True)
    p.add_argument('--unlock-left-arm', dest='lock_left_arm', action='store_false')
    p.add_argument('--lock-left-hand', action='store_true', default=True)
    p.add_argument('--unlock-left-hand', dest='lock_left_hand', action='store_false')
    p.add_argument('--lock-chassis', action='store_true', default=True)
    p.add_argument('--unlock-chassis', dest='lock_chassis', action='store_false')
    p.add_argument('--left-wrist-placeholder', action='store_true')
    p.add_argument('--right-only', action='store_true')
    p.add_argument('--three-camera', action='store_true', default=True)
    p.add_argument('--two-camera', dest='three_camera', action='store_false')
    asyncio.run(run(p.parse_args()))


if __name__ == '__main__':
    main()
