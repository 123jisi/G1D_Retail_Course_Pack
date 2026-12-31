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
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

PACK_ROOT = Path(__file__).resolve().parents[1]
ADAPTER_ROOT = PACK_ROOT / "deploy/robot_adapter"

# Matches Unitree platform LeRobot v2.1 export camera naming (paired with deploy swap_wrist_cameras=true).
CAMERA_MAPPING = {
    "color_0": "observation.images.head_left",
    "color_1": "observation.images.head_right",
    "color_2": "observation.images.right_wrist",
    "color_3": "observation.images.left_wrist",
}

ARM_JOINTS = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow",
    "wrist_roll",
    "wrist_pitch",
    "wrist_yaw",
)
POSE_AXES = ("x", "y", "z", "roll", "pitch", "yaw")
HAND_AXES = ("thumb", "thumb_aux", "index", "middle", "ring", "pinky")

CANONICAL_STATE_NAMES_77: list[str] = [
    *(f"left_arm.{j}" for j in ARM_JOINTS),
    *(f"right_arm.{j}" for j in ARM_JOINTS),
    *(f"left_arm_pose.{a}" for a in POSE_AXES),
    *(f"right_arm_pose.{a}" for a in POSE_AXES),
    *(f"left_ee.{h}" for h in HAND_AXES),
    *(f"right_ee.{h}" for h in HAND_AXES),
    *(f"body.joint_{i:02d}" for i in range(35)),
    "torso.height",
    "torso.qvel",
    "chassis.forward_velocity",
    "chassis.yaw_velocity",
]

CANONICAL_ACTION_NAMES_44: list[str] = [
    *(f"left_arm.{j}" for j in ARM_JOINTS),
    *(f"right_arm.{j}" for j in ARM_JOINTS),
    *(f"left_arm_pose.{a}" for a in POSE_AXES),
    *(f"right_arm_pose.{a}" for a in POSE_AXES),
    *(f"left_ee.{h}" for h in HAND_AXES),
    *(f"right_ee.{h}" for h in HAND_AXES),
    "base.vx",
    "base.vy",
    "base.vyaw",
    "torso.velocity",
    "chassis.forward_velocity",
    "chassis.yaw_velocity",
]

_GENERIC_NAME_RE = re.compile(r"^(?:s|a|state|action|dim|motor)_?\d+$", re.IGNORECASE)


def _load_pose_fk():
    if ADAPTER_ROOT.is_dir():
        if str(ADAPTER_ROOT) not in sys.path:
            sys.path.insert(0, str(ADAPTER_ROOT))
        try:
            from vla.g1d_observation_builder import G1DTrainingPoseFK

            return G1DTrainingPoseFK()
        except Exception:
            return None
    return None


def _opt_scalar(value: Any, default: float = 0.0) -> float:
    if value is None or value == []:
        return float(default)
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return float(default)
    if arr.size != 1:
        raise ValueError(f"Expected scalar value, got shape {arr.shape}")
    return float(arr[0])


def _require_vec(value: Any, width: int, label: str) -> np.ndarray:
    if value is None:
        raise ValueError(f"Missing required field {label}")
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.size != width:
        raise ValueError(f"Field {label} expected {width} values, got {arr.size}")
    return arr


def _opt_vec(value: Any, width: int, label: str, *, strict_if_present: bool = False) -> np.ndarray:
    if value is None or value == []:
        return np.zeros(width, dtype=np.float32)
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return np.zeros(width, dtype=np.float32)
    if arr.size == width:
        return arr
    if strict_if_present:
        raise ValueError(f"Field {label} expected {width} values (or empty), got {arr.size}")
    out = np.zeros(width, dtype=np.float32)
    n = min(width, arr.size)
    out[:n] = arr[:n]
    return out


def parse_raw_state_77(raw_state: Any, pose_fk: Any = None) -> np.ndarray:
    """Convert raw Unitree frame['states'] (nested dict or flat sequence) into float32 vector."""
    if not isinstance(raw_state, dict):
        vec = np.asarray(raw_state, dtype=np.float32).reshape(-1)
        if vec.size == 0:
            raise ValueError("Empty state vector in frame")
        return vec

    left_arm = _require_vec((raw_state.get("left_arm") or {}).get("qpos"), 7, "states.left_arm.qpos")
    right_arm = _require_vec((raw_state.get("right_arm") or {}).get("qpos"), 7, "states.right_arm.qpos")
    arm14 = np.concatenate([left_arm, right_arm])

    raw_lp = (raw_state.get("left_arm_pose") or {}).get("qpos")
    raw_rp = (raw_state.get("right_arm_pose") or {}).get("qpos")
    if raw_lp is not None and raw_rp is not None and len(raw_lp) == 6 and len(raw_rp) == 6:
        left_pose = np.asarray(raw_lp, dtype=np.float32).reshape(6)
        right_pose = np.asarray(raw_rp, dtype=np.float32).reshape(6)
    elif pose_fk is not None:
        left_pose, right_pose = pose_fk.poses(arm14)
    else:
        left_pose = _opt_vec(raw_lp, 6, "states.left_arm_pose.qpos")
        right_pose = _opt_vec(raw_rp, 6, "states.right_arm_pose.qpos")

    left_ee = _opt_vec((raw_state.get("left_ee") or {}).get("qpos"), 6, "states.left_ee.qpos", strict_if_present=True)
    right_ee = _opt_vec((raw_state.get("right_ee") or {}).get("qpos"), 6, "states.right_ee.qpos", strict_if_present=True)

    raw_body = (raw_state.get("body") or {}).get("qpos")
    if raw_body is None or len(raw_body) == 0:
        body35 = np.zeros(35, dtype=np.float32)
        body35[15:29] = arm14
        waist = (raw_state.get("waist") or {}).get("qpos")
        if waist is not None and len(waist) >= 2:
            w_arr = np.asarray(waist, dtype=np.float32).reshape(-1)
            if w_arr.size == 2:
                body35[12], body35[14] = w_arr[0], w_arr[1]
            else:
                body35[12:15] = w_arr[:3]
    else:
        body35 = _opt_vec(raw_body, 35, "states.body.qpos")

    torso = raw_state.get("torso") or {}
    torso_h = _opt_scalar(torso.get("height", 0.0))
    torso_v = _opt_scalar(torso.get("qvel", 0.0))
    chassis2 = _opt_vec((raw_state.get("chassis") or {}).get("qvel"), 2, "states.chassis.qvel")

    return np.concatenate([
        arm14,
        left_pose,
        right_pose,
        left_ee,
        right_ee,
        body35,
        np.array([torso_h, torso_v], dtype=np.float32),
        chassis2,
    ]).astype(np.float32)


def parse_raw_action_44(raw_action: Any, pose_fk: Any = None) -> np.ndarray:
    """Convert raw Unitree frame['actions'] (nested dict or flat sequence) into float32 vector."""
    if not isinstance(raw_action, dict):
        vec = np.asarray(raw_action, dtype=np.float32).reshape(-1)
        if vec.size == 0:
            raise ValueError("Empty action vector in frame")
        return vec

    left_arm = _require_vec((raw_action.get("left_arm") or {}).get("qpos"), 7, "actions.left_arm.qpos")
    right_arm = _require_vec((raw_action.get("right_arm") or {}).get("qpos"), 7, "actions.right_arm.qpos")
    arm14 = np.concatenate([left_arm, right_arm])

    raw_lp = (raw_action.get("left_arm_pose") or {}).get("qpos")
    raw_rp = (raw_action.get("right_arm_pose") or {}).get("qpos")
    if raw_lp is not None and raw_rp is not None and len(raw_lp) == 6 and len(raw_rp) == 6:
        left_pose = np.asarray(raw_lp, dtype=np.float32).reshape(6)
        right_pose = np.asarray(raw_rp, dtype=np.float32).reshape(6)
    elif pose_fk is not None:
        left_pose, right_pose = pose_fk.poses(arm14)
    else:
        left_pose = _opt_vec(raw_lp, 6, "actions.left_arm_pose.qpos")
        right_pose = _opt_vec(raw_rp, 6, "actions.right_arm_pose.qpos")

    left_ee = _opt_vec((raw_action.get("left_ee") or {}).get("qpos"), 6, "actions.left_ee.qpos", strict_if_present=True)
    right_ee = _opt_vec((raw_action.get("right_ee") or {}).get("qpos"), 6, "actions.right_ee.qpos", strict_if_present=True)

    if isinstance(raw_action.get("body"), dict):
        raw_base = raw_action["body"].get("qpos")
    elif isinstance(raw_action.get("base"), dict):
        raw_base = raw_action["base"].get("qvel") or raw_action["base"].get("qpos")
    else:
        raw_base = None
    base3 = _opt_vec(raw_base, 3, "actions.body.qpos")

    torso = raw_action.get("torso") or {}
    torso_vel = _opt_scalar(torso.get("qvel", torso.get("velocity", 0.0)))
    chassis2 = _opt_vec((raw_action.get("chassis") or {}).get("qvel"), 2, "actions.chassis.qvel")

    return np.concatenate([
        arm14,
        left_pose,
        right_pose,
        left_ee,
        right_ee,
        base3,
        np.array([torso_vel], dtype=np.float32),
        chassis2,
    ]).astype(np.float32)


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


def find_raw_unitree_root(path: Path) -> Path | None:
    if any(p.is_dir() and (p / "data.json").is_file() for p in path.iterdir()):
        return path
    for child in sorted(path.iterdir()):
        if child.is_dir() and any(p.is_dir() and (p / "data.json").is_file() for p in child.iterdir()):
            return child
    return None


def _is_generic_names(names: Any, expected_len: int) -> bool:
    if not isinstance(names, list) or len(names) != expected_len:
        return True
    return all(_GENERIC_NAME_RE.fullmatch(str(n)) is not None for n in names)


def standardize_existing_lerobot(src_root: Path, dst_root: Path, *, task_prompt: str | None, fps: int) -> dict:
    if dst_root.exists():
        shutil.rmtree(dst_root)
    shutil.copytree(src_root, dst_root)

    info_path = dst_root / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if int(info.get("fps", fps)) != fps:
        print(f"WARNING: dataset fps={info.get('fps')} differs from expected fps={fps}", flush=True)

    feats = info.get("features") or {}
    info_updated = False
    st_feat = feats.get("observation.state")
    if isinstance(st_feat, dict) and st_feat.get("shape") == [77] and _is_generic_names(st_feat.get("names"), 77):
        st_feat["names"] = list(CANONICAL_STATE_NAMES_77)
        info_updated = True
    ac_feat = feats.get("action")
    if isinstance(ac_feat, dict) and ac_feat.get("shape") == [44] and _is_generic_names(ac_feat.get("names"), 44):
        ac_feat["names"] = list(CANONICAL_ACTION_NAMES_44)
        info_updated = True
    if info_updated:
        info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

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
    resolved_frames: list[Path] = []
    last_valid: Path | None = None
    for fp in frame_paths:
        src = fp if (fp.is_file() and fp.stat().st_size > 0) else last_valid
        if src is None:
            raise RuntimeError(f"First frame missing/corrupt: {fp}")
        if src != fp:
            repairs += 1
        else:
            last_valid = fp
        resolved_frames.append(src)

    if shutil.which("ffmpeg"):
        with tempfile.TemporaryDirectory(prefix="g1d_vid_") as td:
            tmp = Path(td)
            ext = (last_valid.suffix or ".jpg") if last_valid else ".jpg"
            for idx, src in enumerate(resolved_frames):
                shutil.copyfile(src, tmp / f"frame_{idx:06d}{ext}")
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error",
                "-framerate", str(fps),
                "-i", str(tmp / f"frame_%06d{ext}"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                str(out_mp4),
            ]
            subprocess.run(cmd, check=True)
        return repairs

    import av

    with Image.open(resolved_frames[0]) as im0:
        width, height = im0.size
    with av.open(str(out_mp4), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18"}
        for src in resolved_frames:
            with Image.open(src) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            vframe = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(vframe):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return repairs


def convert_raw_unitree(src_root: Path, dst_root: Path, *, task_prompt: str | None, fps: int) -> dict:
    raw_root = find_raw_unitree_root(src_root)
    if raw_root is None:
        raise RuntimeError(f"No LeRobot v2.1 meta/info.json or raw episode_XXXX/data.json found in {src_root}")
    ep_dirs = sorted(p for p in raw_root.iterdir() if p.is_dir() and (p / "data.json").is_file())
    if dst_root.exists():
        shutil.rmtree(dst_root)
    (dst_root / "data/chunk-000").mkdir(parents=True)
    (dst_root / "meta").mkdir(parents=True)

    pose_fk = _load_pose_fk()
    episodes_meta = []
    manifest_eps = []
    total_frames = 0
    global_idx = 0
    state_dim = None
    action_dim = None
    resolved_prompt: str | None = task_prompt
    cam_shapes: dict[str, list[int]] = {}

    for ep_i, ep_dir in enumerate(ep_dirs):
        json_file = ep_dir / "data.json"
        try:
            raw = json.loads(json_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Malformed JSON in {json_file}: {exc} (if recording was interrupted, remove or repair {ep_dir})"
            ) from exc
        if not resolved_prompt:
            goal = str((raw.get("text") or {}).get("goal") or "").strip()
            resolved_prompt = goal or "pick up item"

        img_info = (raw.get("info") or {}).get("image") or {}
        default_h = int(img_info.get("height", 480))
        default_w = int(img_info.get("width", 640))

        frames = raw.get("data") or raw.get("frames") or []
        if not frames:
            raise RuntimeError(f"Empty frame list in {json_file}")
        states, actions, timestamps = [], [], []
        cam_lists: dict[str, list[Path]] = {k: [] for k in CAMERA_MAPPING}
        for fr_i, fr in enumerate(frames):
            raw_s = fr["states"] if "states" in fr and fr["states"] is not None else fr.get("observation.state")
            raw_a = fr["actions"] if "actions" in fr and fr["actions"] is not None else fr.get("action")
            try:
                s_vec = parse_raw_state_77(raw_s, pose_fk=pose_fk)
                a_vec = parse_raw_action_44(raw_a, pose_fk=pose_fk)
            except Exception as exc:
                raise RuntimeError(f"Failed parsing state/action in {json_file} frame {fr_i}: {exc}") from exc
            states.append(s_vec)
            actions.append(a_vec)
            timestamps.append(float(fr_i) / float(fps))
            colors = fr.get("colors") or {}
            for ck in CAMERA_MAPPING:
                rel = colors.get(ck)
                cam_lists[ck].append((ep_dir / rel) if rel else (ep_dir / "colors" / f"{fr_i:06d}_{ck}.jpg"))

        cur_s_dim = int(states[0].shape[0])
        cur_a_dim = int(actions[0].shape[0])
        if any(s.shape != (cur_s_dim,) for s in states) or any(a.shape != (cur_a_dim,) for a in actions):
            raise RuntimeError(f"Inconsistent state/action dimensions within {json_file}")
        if state_dim is None:
            state_dim, action_dim = cur_s_dim, cur_a_dim
        elif (cur_s_dim, cur_a_dim) != (state_dim, action_dim):
            raise RuntimeError(
                f"Dimension mismatch in {json_file}: got ({cur_s_dim}, {cur_a_dim}), expected ({state_dim}, {action_dim})"
            )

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
                if lr_key not in cam_shapes:
                    try:
                        with Image.open(cam_lists[ck][0]) as im0:
                            w0, h0 = im0.size
                        cam_shapes[lr_key] = [int(h0), int(w0), 3]
                    except Exception:
                        cam_shapes[lr_key] = [default_h, default_w, 3]
                out_mp4 = dst_root / f"videos/chunk-000/{lr_key}/episode_{ep_i:06d}.mp4"
                repairs_map[lr_key] = encode_frames_ffmpeg(cam_lists[ck], out_mp4, fps)

        episodes_meta.append({"episode_index": ep_i, "tasks": [resolved_prompt], "length": n})
        manifest_eps.append({"episode_index": ep_i, "source_dir": ep_dir.name, "frames": n, "image_repairs": repairs_map})
        total_frames += n
        global_idx += n

    assert state_dim is not None and action_dim is not None
    final_prompt = resolved_prompt or "pick up item"
    state_names = list(CANONICAL_STATE_NAMES_77) if state_dim == 77 else [f"s_{i}" for i in range(state_dim)]
    action_names = list(CANONICAL_ACTION_NAMES_44) if action_dim == 44 else [f"a_{i}" for i in range(action_dim)]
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
            "observation.state": {"dtype": "float32", "shape": [state_dim], "names": state_names},
            "action": {"dtype": "float32", "shape": [action_dim], "names": action_names},
            **{
                c: {"dtype": "video", "shape": cam_shapes.get(c, [480, 640, 3]), "names": ["height", "width", "channel"]}
                for c in active_cams
            },
        },
    }
    (dst_root / "meta/info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (dst_root / "meta/tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": final_prompt}, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (dst_root / "meta/episodes.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in episodes_meta) + "\n", encoding="utf-8"
    )
    manifest = {
        "converted_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "mode": "raw_unitree_to_lerobot_v21",
        "source": str(raw_root),
        "total_episodes": len(ep_dirs),
        "total_frames": total_frames,
        "state_dim": state_dim,
        "action_dim": action_dim,
        "task_prompt": final_prompt,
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
            return convert_raw_unitree(tmp_root, output_dir, task_prompt=task_prompt, fps=fps)
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    lr = find_lerobot_root(input_path)
    if lr is not None:
        return standardize_existing_lerobot(lr, output_dir, task_prompt=task_prompt, fps=fps)
    return convert_raw_unitree(input_path, output_dir, task_prompt=task_prompt, fps=fps)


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
