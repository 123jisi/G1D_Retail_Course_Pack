#!/usr/bin/env python3
"""Automated dataset quality & anomaly auditor for G1-D LeRobot v2.1 datasets.

Detects real-world failure modes observed in G1-D mobile retail collection:
  1. 0-byte or unreadable parquet/mp4 files; NaN/Inf in state or action.
  2. Cross-episode identical/frozen camera videos (SHA-256 duplicate detection).
  3. Within-episode frozen video frames (consecutive sampled frame diff near 0).
  4. Left/right arm pose spread, grasp-onset diversity (flags narrow spatial coverage).
  5. Measured chassis velocity [vx, wz] health check (non-zero ratio & correlation with action).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_video_freeze_check(mp4_path: Path, n_samples: int = 12) -> dict:
    frames = []
    with av.open(str(mp4_path)) as c:
        stream = c.streams.video[0]
        total = stream.frames or 0
        stride = max(1, total // max(1, n_samples)) if total > 0 else 25
        for idx, frame in enumerate(c.decode(video=0)):
            if idx % stride == 0:
                arr = frame.to_ndarray(format="rgb24")
                frames.append(arr[::8, ::8].astype(np.float32))
                if len(frames) >= n_samples:
                    break
    if len(frames) < 2:
        return {"sampled": len(frames), "min_diff": 0.0, "max_diff": 0.0, "frozen": True}
    diffs = [float(np.mean(np.abs(frames[i + 1] - frames[i]))) for i in range(len(frames) - 1)]
    return {
        "sampled": len(frames),
        "min_diff": round(min(diffs), 3),
        "max_diff": round(max(diffs), 3),
        "frozen": max(diffs) < 0.8,
    }


def audit_dataset(dataset_dir: Path, report_path: Path | None = None, check_freeze: bool = True) -> dict:
    info = json.loads((dataset_dir / "meta/info.json").read_text(encoding="utf-8"))
    tasks = {}
    if (dataset_dir / "meta/tasks.jsonl").is_file():
        for line in (dataset_dir / "meta/tasks.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                tasks[int(row["task_index"])] = row["task"]

    total_eps = int(info["total_episodes"])
    cam_keys = [k for k, v in info.get("features", {}).items() if v.get("dtype") == "video"]
    video_hashes: dict[str, dict[str, list[int]]] = {ck: defaultdict(list) for ck in cam_keys}

    anomalies: list[dict] = []
    frozen_videos: list[dict] = []
    task_counts: dict[str, int] = defaultdict(int)
    grasp_r_arm: dict[int, list[np.ndarray]] = defaultdict(list)
    svx_all, avx_all = [], []

    for ep in range(total_eps):
        pq_path = dataset_dir / f"data/chunk-000/episode_{ep:06d}.parquet"
        if not pq_path.is_file() or pq_path.stat().st_size == 0:
            anomalies.append({"ep": ep, "kind": "missing_or_empty_parquet", "file": str(pq_path)})
            continue
        tbl = pq.read_table(pq_path).to_pydict()
        st = np.asarray(tbl["observation.state"], dtype=np.float64)
        act = np.asarray(tbl["action"], dtype=np.float64)
        ti = int(tbl["task_index"][0]) if "task_index" in tbl else 0
        task_counts[tasks.get(ti, f"task_{ti}")] += 1

        if not np.all(np.isfinite(st)) or not np.all(np.isfinite(act)):
            anomalies.append({"ep": ep, "kind": "non_finite_state_or_action"})

        # Check right-arm max joint step jump (>0.35 rad in 1 frame @30Hz is suspicious)
        if st.shape[1] >= 14 and len(st) > 2:
            r_dq = np.max(np.abs(np.diff(st[:, 7:14], axis=0)))
            if r_dq > 0.35:
                anomalies.append({"ep": ep, "kind": "large_joint_jump", "max_step_rad": round(float(r_dq), 4)})

        # Track grasp-onset right-arm pose diversity (right index finger = state[34] in 77D)
        if st.shape[1] >= 38:
            hits = np.where(st[:, 34] > 0.25)[0]
            if hits.size:
                grasp_r_arm[ti].append(st[int(hits[0]), 7:14])
        if st.shape[1] >= 77 and act.shape[1] >= 44:
            svx_all.append(st[:, 75])
            avx_all.append(act[:, 42])

        for ck in cam_keys:
            mp4 = dataset_dir / f"videos/chunk-000/{ck}/episode_{ep:06d}.mp4"
            if not mp4.is_file() or mp4.stat().st_size == 0:
                anomalies.append({"ep": ep, "kind": "missing_or_empty_video", "camera": ck})
                continue
            video_hashes[ck][sha256_file(mp4)].append(ep)
            if check_freeze:
                fz = sample_video_freeze_check(mp4)
                if fz["frozen"]:
                    item = {"ep": ep, "camera": ck, **fz}
                    frozen_videos.append(item)
                    anomalies.append({"ep": ep, "kind": "frozen_video_stream", "camera": ck, **fz})

    duplicate_videos = []
    for ck, hmap in video_hashes.items():
        for digest, eps in hmap.items():
            if len(eps) > 1:
                duplicate_videos.append({"camera": ck, "sha256": digest[:12], "episodes": eps})
                anomalies.append({"ep": eps, "kind": "duplicate_video_across_episodes", "camera": ck})

    diversity = {}
    for ti, poses in grasp_r_arm.items():
        arr = np.asarray(poses)
        span = np.max(arr, axis=0) - np.min(arr, axis=0)
        diversity[tasks.get(ti, f"task_{ti}")] = {
            "n_grasps": len(poses),
            "r_arm_grasp_span_rad": [round(float(x), 3) for x in span],
            "elbow_span_rad": round(float(span[3]), 3),
            "narrow_warning": bool(span[3] < 0.15),
        }

    chassis_health = {}
    if svx_all:
        svx = np.concatenate(svx_all)
        avx = np.concatenate(avx_all)
        corr = float(np.corrcoef(svx, avx)[0, 1]) if np.std(svx) > 1e-8 and np.std(avx) > 1e-8 else 0.0
        chassis_health = {
            "state_vx_nonzero_pct": round(100.0 * float(np.mean(np.abs(svx) > 1e-3)), 1),
            "state_vx_q01_q99": [round(float(np.quantile(svx, 0.01)), 4), round(float(np.quantile(svx, 0.99)), 4)],
            "state_action_vx_corr": round(corr, 4),
        }

    report = {
        "dataset": str(dataset_dir),
        "total_episodes": total_eps,
        "total_frames": int(info.get("total_frames", 0)),
        "fps": int(info.get("fps", 30)),
        "tasks": dict(task_counts),
        "cameras": cam_keys,
        "duplicate_videos": duplicate_videos,
        "frozen_videos": frozen_videos,
        "grasp_spatial_diversity": diversity,
        "chassis_state_health": chassis_health,
        "anomaly_count": len(anomalies),
        "anomalies": anomalies,
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True, help="LeRobot v2.1 dataset directory to audit")
    ap.add_argument("--report", type=Path, default=None, help="Optional JSON report output path")
    ap.add_argument("--no-freeze-check", action="store_true", help="Skip video decoding freeze check (faster)")
    args = ap.parse_args()

    rep = audit_dataset(args.dataset, args.report, check_freeze=not args.no_freeze_check)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
