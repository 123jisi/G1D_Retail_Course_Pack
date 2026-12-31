"""Thin model identity adapter: execute the SAME WLA native XR client/worker."""

import argparse

from g1d.native_xr_client import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("groot", "pi05"), required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--server", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--network-interface", default="eno1")
    p.add_argument("--image-host", default="192.168.123.164")
    p.add_argument("--task", default="put bread into box")
    p.add_argument(
        "--smoothing",
        choices=("none", "te", "damped", "te-damped"),
        default="te-damped",
    )
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--output-envelope", choices=("on", "off"), default="off")
    p.add_argument("--check-model", action="store_true")
    p.add_argument("--record-rgb", action="store_true")
    args = p.parse_args()
    if args.check_model and not args.check_only:
        p.error("--check-model requires --check-only")
    raise SystemExit(run(args, model_id=args.model, expected_checkpoint=args.checkpoint))


if __name__ == "__main__":
    main()
