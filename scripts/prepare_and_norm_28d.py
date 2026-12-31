#!/usr/bin/env python3
"""Clean, merge, split (zero-leakage by episode), optionally unify fixed left arm,
and generate 28D-state (or 26D) / 28D-action norm_stats.json + train_start_pose.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from build_delta_joint_norm_stats import ACTION_JOINT_INDICES, CHUNK_SIZE, STATE_JOINT_INDICES

STATE_JOINT_INDICES_28D = list(STATE_JOINT_INDICES) + [75, 76]
LEFT_HAND_IDLE = np.array([0.0, 0.7, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_episodes(spec_list: list[dict]) -> tuple[list[dict], list[str], dict]:
    """Read episodes from one or more standardized LeRobot v2.1 directories."""
    records = []
    task_prompts: list[str] = []
    template_info = None
    for spec in spec_list:
        ds_dir = Path(spec["dir"])
        info = json.loads((ds_dir / "meta/info.json").read_text(encoding="utf-8"))
        if template_info is None:
            template_info = info
        exclude = set(int(x) for x in spec.get("exclude_episodes", []))
        prompt = spec.get("task_prompt")
        if not prompt:
            t_rows = [json.loads(l) for l in (ds_dir / "meta/tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            prompt = t_rows[0]["task"] if t_rows else spec.get("name", "task")
        if prompt not in task_prompts:
            task_prompts.append(prompt)
        task_index = task_prompts.index(prompt)

        total_eps = int(info["total_episodes"])
        cam_keys = [k for k, v in info.get("features", {}).items() if v.get("dtype") == "video"]
        for ep in range(total_eps):
            if ep in exclude:
                continue
            pq_path = ds_dir / f"data/chunk-000/episode_{ep:06d}.parquet"
            tbl = pq.read_table(pq_path)
            st = np.stack(tbl["observation.state"].to_numpy()).astype(np.float32)
            act = np.stack(tbl["action"].to_numpy()).astype(np.float32)
            ts = tbl["timestamp"].to_numpy().reshape(-1).astype(np.float32)
            videos = {ck: ds_dir / f"videos/chunk-000/{ck}/episode_{ep:06d}.mp4" for ck in cam_keys}
            records.append({
                "source_dir": str(ds_dir),
                "source_ep": ep,
                "task_index": task_index,
                "task_prompt": prompt,
                "state": st,
                "action": act,
                "timestamp": ts,
                "videos": videos,
            })
    if not records:
        raise RuntimeError("No episodes left after applying exclude_episodes!")
    return records, task_prompts, template_info


def write_split(split_dir: Path, records: list[dict], task_prompts: list[str], template_info: dict, q_left_fixed: np.ndarray | None) -> None:
    if split_dir.exists():
        shutil.rmtree(split_dir)
    (split_dir / "data/chunk-000").mkdir(parents=True)
    (split_dir / "meta").mkdir(parents=True)

    cam_keys = list(records[0]["videos"].keys())
    for ck in cam_keys:
        (split_dir / f"videos/chunk-000/{ck}").mkdir(parents=True)

    episodes_meta = []
    total_frames = 0
    gidx = 0
    state_dim_raw = int(records[0]["state"].shape[1])
    action_dim_raw = int(records[0]["action"].shape[1])

    for new_ep, rec in enumerate(records):
        st = rec["state"].copy()
        act = rec["action"].copy()
        if q_left_fixed is not None:
            st[:, :7] = q_left_fixed[None, :]
            act[:, :7] = q_left_fixed[None, :]
            if st.shape[1] >= 32 and act.shape[1] >= 32:
                st[:, 26:32] = LEFT_HAND_IDLE[None, :]
                act[:, 26:32] = LEFT_HAND_IDLE[None, :]
        n = len(st)
        tbl = pa.table({
            "observation.state": pa.array([row.tolist() for row in st], type=pa.list_(pa.float32(), state_dim_raw)),
            "action": pa.array([row.tolist() for row in act], type=pa.list_(pa.float32(), action_dim_raw)),
            "timestamp": pa.array(rec["timestamp"].tolist(), type=pa.float32()),
            "frame_index": pa.array(list(range(n)), type=pa.int64()),
            "episode_index": pa.array([new_ep] * n, type=pa.int64()),
            "index": pa.array(list(range(gidx, gidx + n)), type=pa.int64()),
            "task_index": pa.array([rec["task_index"]] * n, type=pa.int64()),
        })
        pq.write_table(tbl, split_dir / f"data/chunk-000/episode_{new_ep:06d}.parquet")
        for ck, src_mp4 in rec["videos"].items():
            dst_mp4 = split_dir / f"videos/chunk-000/{ck}/episode_{new_ep:06d}.mp4"
            shutil.copyfile(src_mp4, dst_mp4)
        episodes_meta.append({
            "episode_index": new_ep,
            "tasks": [rec["task_prompt"]],
            "length": n,
            "source_dir": rec["source_dir"],
            "source_ep": rec["source_ep"],
        })
        total_frames += n
        gidx += n

    info = json.loads(json.dumps(template_info))
    info["total_episodes"] = len(records)
    info["total_frames"] = total_frames
    info["total_tasks"] = len(task_prompts)
    info["total_videos"] = len(records) * len(cam_keys)
    info["splits"] = {"train": f"0:{len(records)}"}
    (split_dir / "meta/info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (split_dir / "meta/tasks.jsonl").write_text(
        "\n".join(json.dumps({"task_index": i, "task": p}, ensure_ascii=False) for i, p in enumerate(task_prompts)) + "\n",
        encoding="utf-8",
    )
    (split_dir / "meta/episodes.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in episodes_meta) + "\n",
        encoding="utf-8",
    )


def compute_norm_stats(
    train_dir: Path,
    out_dirs: list[Path],
    *,
    include_chassis_state: bool,
    fix_left_arm: bool,
    left_state_span: float,
    left_action_span: float,
) -> dict:
    info = json.loads((train_dir / "meta/info.json").read_text(encoding="utf-8"))
    s_indices = STATE_JOINT_INDICES_28D if include_chassis_state else list(STATE_JOINT_INDICES)
    a_indices = list(ACTION_JOINT_INDICES)
    s_names = [info["features"]["observation.state"]["names"][i] for i in s_indices]
    a_names = [info["features"]["action"]["names"][i] for i in a_indices]

    states_all, actions_rel_all, frame0_arm14, frame0_hand12 = [], [], [], []
    n_eps = int(info["total_episodes"])
    for ep in range(n_eps):
        tbl = pq.read_table(train_dir / f"data/chunk-000/episode_{ep:06d}.parquet")
        s_raw = np.stack(tbl["observation.state"].to_numpy()).astype(np.float64)
        a_raw = np.stack(tbl["action"].to_numpy()).astype(np.float64)
        s = s_raw[:, s_indices]
        a = a_raw[:, a_indices]
        states_all.append(s)
        frame0_arm14.append(s[0, :14])
        frame0_hand12.append(s[0, 14:26])

        # 30-step relative action window for arm14 (indices 0..13), abs for hands+chassis (14..27)
        T = len(s)
        for t in range(T):
            end = min(T, t + CHUNK_SIZE)
            seg = a[t:end].copy()
            seg[:, :14] -= s[t : t + 1, :14]
            if len(seg) < CHUNK_SIZE:
                pad = np.repeat(seg[-1:], CHUNK_SIZE - len(seg), axis=0)
                seg = np.concatenate([seg, pad], axis=0)
            actions_rel_all.append(seg)

    S = np.concatenate(states_all, axis=0)
    A = np.concatenate(actions_rel_all, axis=0)

    def stats_dict(arr: np.ndarray) -> dict[str, list[float]]:
        return {
            "min": [float(x) for x in np.min(arr, axis=0)],
            "max": [float(x) for x in np.max(arr, axis=0)],
            "mean": [float(x) for x in np.mean(arr, axis=0)],
            "std": [float(x) for x in np.std(arr, axis=0)],
            "q01": [float(x) for x in np.quantile(arr, 0.01, axis=0)],
            "q99": [float(x) for x in np.quantile(arr, 0.99, axis=0)],
        }

    st_stats = stats_dict(S)
    ac_stats = stats_dict(A)

    # Protect idle left hand [14..19] and right_ee.thumb_aux [21] to physical [0, 1]
    for idx in (14, 15, 16, 17, 18, 19, 21):
        st_stats["q01"][idx], st_stats["q99"][idx] = 0.0, 1.0
        ac_stats["q01"][idx], ac_stats["q99"][idx] = 0.0, 1.0

    # Protect fixed left arm [0..6] with safe configured spans around center
    if fix_left_arm:
        for idx in range(7):
            c_s = float(np.median(S[:, idx]))
            st_stats["q01"][idx] = c_s - 0.5 * left_state_span
            st_stats["q99"][idx] = c_s + 0.5 * left_state_span
            ac_stats["q01"][idx] = -0.5 * left_action_span
            ac_stats["q99"][idx] = +0.5 * left_action_span

    # Ensure minimum non-degenerate span on any remaining narrow channel
    for d in (st_stats, ac_stats):
        for i in range(len(d["q01"])):
            if d["q99"][i] - d["q01"][i] < 1e-4:
                mid = 0.5 * (d["q01"][i] + d["q99"][i])
                d["q01"][i], d["q99"][i] = mid - 0.05, mid + 0.05

    ns_obj = {"norm_stats": {"state": st_stats, "actions": ac_stats}}
    start_pose = {
        "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "source_train_dir": str(train_dir.resolve()),
        "arm14": [round(float(x), 4) for x in np.median(np.asarray(frame0_arm14), axis=0)],
        "hand12": [round(float(x), 4) for x in np.median(np.asarray(frame0_hand12), axis=0)],
    }

    sha = None
    for od in out_dirs:
        od.mkdir(parents=True, exist_ok=True)
        ns_p = od / "norm_stats.json"
        ns_p.write_text(json.dumps(ns_obj, indent=2) + "\n", encoding="utf-8")
        sha = sha256_file(ns_p)
        meta = {
            "dataset": str(train_dir.resolve()),
            "fit_episodes": n_eps,
            "fit_frames": int(info["total_frames"]),
            "state_dim": len(s_indices),
            "action_dim": len(a_indices),
            "state_names": s_names,
            "action_names": a_names,
            "include_chassis_state": include_chassis_state,
            "fix_left_arm": fix_left_arm,
            "protect_narrow_channels": False,
            "minimum_quantile_spans": None,
            "left_arm_delta_min_span": None,
            "chunk_stride": 1,
            "norm_stats_sha256": sha,
            "audit": {
                "state": {"names": s_names, "dim": len(s_indices)},
                "actions": {"names": a_names, "dim": len(a_indices)},
            },
        }
        (od / "norm_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (od / "train_start_pose.json").write_text(json.dumps(start_pose, indent=2) + "\n", encoding="utf-8")

    return {"state_dim": len(s_indices), "action_dim": len(a_indices), "norm_stats_sha256": sha, "start_pose": start_pose}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--specs-json", type=Path, required=True, help="JSON list of {dir, task_prompt, exclude_episodes}")
    ap.add_argument("--output-dir", type=Path, required=True, help="Prepared dataset output root (creates train/ and val/)")
    ap.add_argument("--also-write-norm-to", type=Path, default=None, help="Optional training run_dir to copy norm_stats.json into")
    ap.add_argument("--val-per-task", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fix-left-arm", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--left-state-span", type=float, default=0.10)
    ap.add_argument("--left-action-span", type=float, default=0.01)
    ap.add_argument("--include-chassis-state", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()

    specs = json.loads(args.specs_json.read_text(encoding="utf-8"))
    records, task_prompts, template_info = load_episodes(specs)

    q_left_fixed = None
    if args.fix_left_arm:
        all_left = np.concatenate([r["state"][:, :7] for r in records], axis=0)
        q_left_fixed = np.median(all_left, axis=0).astype(np.float32)

    rng = random.Random(args.seed)
    by_task: dict[int, list[dict]] = {}
    for r in records:
        by_task.setdefault(r["task_index"], []).append(r)

    train_recs, val_recs = [], []
    for ti in sorted(by_task):
        grp = list(by_task[ti])
        rng.shuffle(grp)
        if len(grp) >= 4:
            n_val = min(args.val_per_task, max(1, len(grp) // 8))
        elif len(grp) >= 2 and args.val_per_task > 0:
            n_val = 1
            print(
                f"WARNING: Task '{task_prompts[ti]}' has only {len(grp)} episodes (<4); "
                "holding out 1 episode for val smoke-testing.",
                flush=True,
            )
        else:
            n_val = 0
        val_recs.extend(grp[:n_val])
        train_recs.extend(grp[n_val:])

    train_dir = args.output_dir / "train"
    val_dir = args.output_dir / "val"
    write_split(train_dir, train_recs, task_prompts, template_info, q_left_fixed)
    if val_recs:
        write_split(val_dir, val_recs, task_prompts, template_info, q_left_fixed)
    else:
        print(
            "WARNING: No validation episodes available (need >=2 episodes in at least one task for bin/04_train.sh).",
            flush=True,
        )

    norm_targets = [args.output_dir]
    if args.also_write_norm_to is not None:
        norm_targets.append(args.also_write_norm_to)
    norm_info = compute_norm_stats(
        train_dir,
        norm_targets,
        include_chassis_state=args.include_chassis_state,
        fix_left_arm=args.fix_left_arm,
        left_state_span=args.left_state_span,
        left_action_span=args.left_action_span,
    )
    summary = {
        "train_episodes": len(train_recs),
        "val_episodes": len(val_recs),
        "tasks": task_prompts,
        "q_left_fixed": [round(float(x), 4) for x in q_left_fixed] if q_left_fixed is not None else None,
        **norm_info,
    }
    (args.output_dir / "prepare_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
