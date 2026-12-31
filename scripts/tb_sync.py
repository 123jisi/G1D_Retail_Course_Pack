#!/usr/bin/env python3
"""Sync train_metrics.jsonl and eval_metrics.jsonl into TensorBoard event files."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


def sync_once(run_dir: Path, writer: SummaryWriter, seen: dict[str, int]) -> int:
    added = 0
    for fname, prefix in (("train_metrics.jsonl", "train"), ("eval_metrics.jsonl", "eval")):
        p = run_dir / fname
        if not p.is_file():
            continue
        lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        start = seen.get(fname, 0)
        for line in lines[start:]:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            step = int(row.get("step", 0))
            for k, v in row.items():
                if k == "step" or not isinstance(v, (int, float)):
                    continue
                writer.add_scalar(f"{prefix}/{k}", float(v), step)
            added += 1
        seen[fname] = len(lines)
    if added:
        writer.flush()
    return added


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True, help="Training output directory")
    ap.add_argument("--interval", type=float, default=3.0, help="Polling interval in seconds")
    ap.add_argument("--once", action="store_true", help="Sync once and exit")
    args = ap.parse_args()

    tb_dir = args.run_dir / "tb_logs"
    tb_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(tb_dir))
    seen: dict[str, int] = {}
    try:
        while True:
            sync_once(args.run_dir, writer, seen)
            if args.once:
                break
            time.sleep(max(0.5, args.interval))
    except KeyboardInterrupt:
        pass
    finally:
        writer.close()


if __name__ == "__main__":
    main()
