#!/usr/bin/env python3
"""Dual-mode converter & standardizer for G1-D datasets -> LeRobot v2.1.

Automatically detects input type:
  Mode A: Existing LeRobot v2.1 directory or .zip archive (e.g. exported by Unitree platform)
          -> unpacks/copies, validates schema/videos/parquet, rewrites tasks.jsonl if --task-prompt given,
             writes meta/conversion_manifest.json and data.sha256.
  Mode B: Raw Unitree recording directory containing episode_XXXX/data.json + colors/
          -> encodes 30 fps H.264 MP4 videos and 77D/44D parquet tables into LeRobot v2.1,
             recording image repair counts and SHA256 checksums.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import zipfile
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CAMERA_MAPPING = {
    "color_0": "observation.images.head_left",
    "color_1": "observation.images.head_right",
    "color_2": "observation.images.right_wrist",
    "color_3": "observation.images.left_wrist",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sha256_manifest(root: Path) -> int:
    lines: list[str] = []
    for sub in ("data", "videos", "meta"):
        d = root / sub
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file():
                rel = p.relative_to(root).as_posix()
                lines.append(f"{sha256_file(p)}  {rel}")
    (root / "data.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def find_lerobot_root(path: Path) -> Path | None:
    if (path / "meta/info.json").is_file() and (path / "data").is_dir():
        return path
    for child in sorted(path.iterdir()):
        if child.is_dir() and (child / "meta/info.json").is_file() and (child / "data").is_dir():
            return child
    return None


def standardize_existing_lerobot(src_root: Path, dst_root: Path, *, task_prompt: str | None, fps: int) -> dict:
    if dst_root.exists():
        shutil.rmtree(dst_root)
    shutil.copytree(src_root, dst_root)

    info_path = dst_root / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if int(info.get("fps", fps)) != fps:
        print(f"WARNING: dataset fps={info.get('fps')} differs from expected fps={fps}", flush=True)

    # Optionally override single-task prompt cleanly when user explicitly specified one
    tasks_path = dst_root / "meta/tasks.jsonl"
    if task_prompt and tasks_path.is_file():
        rows = [json.loads(l) for l in tasks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(rows) == 1:
            rows[0]["task"] = task_prompt
            tasks_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )
            ep_path = dst_root / "meta/episodes.jsonl"
            if ep_path.is_file():
                ep_rows = [json.loads(l) for l in ep_path.read_text(encoding="utf-8").splitlines() if l.strip()]
                for er in ep_rows:
                    er["tasks"] = [task_prompt]
                ep_path.write_text(
                    "\n".join(json.dumps(r, ensure_ascii=False) for r in ep_rows) + "\n",
                    encoding="utf-8",
                )

    parquets = sorted((dst_root / "data").rglob("*.parquet"))
    mp4s = sorted((dst_root / "videos").rglob("*.mp4"))
    zero_files = [str(p.relative_to(dst_root)) for p in (*parquets, *mp4s) if p.stat().st_size == 0]
    if zero_files:
        raise RuntimeError(f"Found 0-byte corrupted files: {zero_files[:10]}")

    manifest = {
        "converted_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "mode": "lerobot_v21_standardize",
        "source": str(src_root),
        "total_episodes": int(info.get("total_episodes", len(parquets))),
        "total_frames": int(info.get("total_frames", 0)),
        "total_parquets": len(parquets),
        "total_videos": len(mp4s),
        "fps": int(info.get("fps", fps)),
        "task_prompt_override": task_prompt,
        "zero_byte_files": 0,
    }
    (dst_root / "meta/conversion_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    n_hashed = write_sha256_manifest(dst_root)
    manifest["sha256_entries"] = n_hashed
    return manifest


def encode_frames_ffmpeg(frame_paths: list[Path], out_mp4: Path, fps: int) -> int:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    repairs = 0
    with tempfile.TemporaryDirectory(prefix="g1d_vid_") as td:
        tmp = Path(td)
        last_valid: Path | None = None
        for idx, fp in enumerate(frame_paths):
            src = fp if (fp.is_file() and fp.stat().st_size > 0) else last_valid
            if src is None:
                raise RuntimeError(f"First frame missing/corrupt: {fp}")
            if src != fp:
                repairs += 1
            else:
                last_valid = fp
            shutil.copyfile(src, tmp / f"frame_{idx:06d}{src.suffix or '.jpg'}")
        ext = (last_valid.suffix or ".jpg") if last_valid else ".jpg"
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-framerate", str(fps),
            "-i", str(tmp / f"frame_%06d{ext}"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True)
    return repairs


def convert_raw_unitree(src_root: Path, dst_root: Path, *, task_prompt: str, fps: int) -> dict:
    ep_dirs = sorted(p for p in src_root.iterdir() if p.is_dir() and (p / "data.json").is_file())
    if not ep_dirs:
        raise RuntimeError(f"No LeRobot v2.1 meta/info.json or raw episode_XXXX/data.json found in {src_root}")
    if dst_root.exists():
        shutil.rmtree(dst_root)
    (dst_root / "data/chunk-000").mkdir(parents=True)
    (dst_root / "meta").mkdir(parents=True)

    episodes_meta = []
    manifest_eps = []
    total_frames = 0
    global_idx = 0
    state_dim = None
    action_dim = None

    for ep_i, ep_dir in enumerate(ep_dirs):
        raw = json.loads((ep_dir / "data.json").read_text(encoding="utf-8"))
        frames = raw.get("data") or raw.get("frames") or []
        if not frames:
            raise RuntimeError(f"Empty frame list in {ep_dir / 'data.json'}")
        states, actions, timestamps = [], [], []
        cam_lists: dict[str, list[Path]] = {k: [] for k in CAMERA_MAPPING}
        for fr_i, fr in enumerate(frames):
            s_vec = np.asarray(fr.get("states") or fr.get("observation.state"), dtype=np.float32).reshape(-1)
            a_vec = np.asarray(fr.get("actions") or fr.get("action"), dtype=np.float32).reshape(-1)
            states.append(s_vec)
            actions.append(a_vec)
            timestamps.append(float(fr_i) / float(fps))
            colors = fr.get("colors") or {}
            for ck in CAMERA_MAPPING:
                rel = colors.get(ck)
                cam_lists[ck].append((ep_dir / rel) if rel else (ep_dir / "colors" / f"{fr_i:06d}_{ck}.jpg"))

        state_dim = int(states[0].shape[0])
        action_dim = int(actions[0].shape[0])
        n = len(frames)
        tbl = pa.table({
            "observation.state": pa.array([s.tolist() for s in states], type=pa.list_(pa.float32(), state_dim)),
            "action": pa.array([a.tolist() for a in actions], type=pa.list_(pa.float32(), action_dim)),
            "timestamp": pa.array(timestamps, type=pa.float32()),
            "frame_index": pa.array(list(range(n)), type=pa.int64()),
            "episode_index": pa.array([ep_i] * n, type=pa.int64()),
            "index": pa.array(list(range(global_idx, global_idx + n)), type=pa.int64()),
            "task_index": pa.array([0] * n, type=pa.int64()),
        })
        pq.write_table(tbl, dst_root / f"data/chunk-000/episode_{ep_i:06d}.parquet")

        repairs_map = {}
        for ck, lr_key in CAMERA_MAPPING.items():
            if cam_lists[ck] and cam_lists[ck][0].is_file():
                out_mp4 = dst_root / f"videos/chunk-000/{lr_key}/episode_{ep_i:06d}.mp4"
                repairs_map[lr_key] = encode_frames_ffmpeg(cam_lists[ck], out_mp4, fps)

        episodes_meta.append({"episode_index": ep_i, "tasks": [task_prompt], "length": n})
        manifest_eps.append({"episode_index": ep_i, "source_dir": ep_dir.name, "frames": n, "image_repairs": repairs_map})
        total_frames += n
        global_idx += n

    active_cams = [lr_k for lr_k in CAMERA_MAPPING.values() if (dst_root / f"videos/chunk-000/{lr_k}").is_dir()]
    info = {
        "codebase_version": "v2.1",
        "robot_type": "unitree_g1d",
        "total_episodes": len(ep_dirs),
        "total_frames": total_frames,
        "total_tasks": 1,
        "total_videos": len(ep_dirs) * len(active_cams),
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": fps,
        "splits": {"train": f"0:{len(ep_dirs)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [state_dim], "names": [f"s_{i}" for i in range(state_dim)]},
            "action": {"dtype": "float32", "shape": [action_dim], "names": [f"a_{i}" for i in range(action_dim)]},
            **{c: {"dtype": "video", "shape": [480, 640, 3], "names": ["height", "width", "channel"]} for c in active_cams},
        },
    }
    (dst_root / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    (dst_root / "meta/tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": task_prompt}, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (dst_root / "meta/episodes.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in episodes_meta) + "\n", encoding="utf-8"
    )
    manifest = {
        "converted_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "mode": "raw_unitree_to_lerobot_v21",
        "source": str(src_root),
        "total_episodes": len(ep_dirs),
        "total_frames": total_frames,
        "fps": fps,
        "episodes": manifest_eps,
    }
    (dst_root / "meta/conversion_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    manifest["sha256_entries"] = write_sha256_manifest(dst_root)
    return manifest


def convert_one(input_path: Path, output_dir: Path, *, task_prompt: str | None, fps: int) -> dict:
    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory(prefix="g1d_unzip_") as td:
            with zipfile.ZipFile(input_path) as zf:
                zf.extractall(td)
            tmp_root = Path(td)
            lr = find_lerobot_root(tmp_root)
            if lr is not None:
                return standardize_existing_lerobot(lr, output_dir, task_prompt=task_prompt, fps=fps)
            return convert_raw_unitree(tmp_root, output_dir, task_prompt=task_prompt or "pick up item", fps=fps)
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    lr = find_lerobot_root(input_path)
    if lr is not None:
        return standardize_existing_lerobot(lr, output_dir, task_prompt=task_prompt, fps=fps)
    return convert_raw_unitree(input_path, output_dir, task_prompt=task_prompt or "pick up item", fps=fps)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True, help="Raw recording dir OR LeRobot v2.1 dir/.zip")
    ap.add_argument("--output-dir", type=Path, required=True, help="Output LeRobot v2.1 dataset directory")
    ap.add_argument("--task-prompt", default=None, help="Optional task prompt override for single-task dataset")
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    result = convert_one(args.input, args.output_dir, task_prompt=args.task_prompt, fps=args.fps)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
