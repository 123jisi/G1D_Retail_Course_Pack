"""GR00T/pi05 H30 service; execution belongs to the existing native XR worker."""

import argparse
import asyncio
from pathlib import Path

import numpy as np
from g1d.cartesian_server import handle
from g1d.ee_controller import PROTOCOL
from g1d.runtime_bus import pin_role
from websockets.asyncio.server import serve

from vla.g1d_native_cartesian_policy import NativeCartesianPolicy


def warmup(policy):
    """Compile sampling before accepting live clients with a 2s watchdog."""
    observation = dict(
        state=np.zeros(77, dtype=np.float32),
        images={
            key: np.zeros((336, 448, 3), dtype=np.uint8)
            for key in ("head_left", "left_wrist", "right_wrist")
        },
        prompt="put bread into box",
    )
    # Discard this prediction. Neither IK nor a physical publisher exists here.
    result = policy.infer(observation)
    if result["poses"].shape != (30, 2, 4, 4) or result["hands"].shape != (30, 12):
        raise ValueError("model warmup contract mismatch")


async def run(args):
    pin_role("model")
    checkpoint = Path(args.checkpoint).resolve(strict=True)
    policy = NativeCartesianPolicy(args.model, checkpoint, config_name=args.config)
    print(f"{args.model}: warming model before exposing live endpoint", flush=True)
    await asyncio.to_thread(warmup, policy)
    meta = dict(
        protocol=PROTOCOL,
        model_id=args.model,
        checkpoint=str(checkpoint),
        training_config=args.config,
        frame="torso_link",
        source_hz=30.0,
        action_horizon=30,
        execution_horizon=8,
        denoising_steps=4,
        replay_only=False,
        ik_solver=False,
        output="poses[30,2,4,4]+hands[30,12]",
        base_and_lift_control=False,
        observation_clock="client monotonic seconds",
        tool_offset_wrist_x_m=0.05,
        sampling_warmed=True,
    )
    async with serve(
        lambda ws: handle(ws, policy, meta),
        "127.0.0.1",
        args.port,
        compression=None,
        max_size=16 * 1024 * 1024,
    ):
        print(
            f"{args.model} NATIVE CARTESIAN SERVER READY port={args.port} NO IK NO DDS",
            flush=True,
        )
        await asyncio.Future()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("groot", "pi05"), required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default="pi05_g1d_bread_box_ee24_wla_compare_6k")
    p.add_argument("--port", type=int, required=True)
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
