#!/usr/bin/env python3
"""Config-driven full validation open-loop evaluator (auto-detects 26D or 28D state, action_send=0)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

PACK_ROOT = Path(__file__).resolve().parents[1]
LEROBOT_SRC = Path(os.environ.get("LEROBOT_SRC") or (PACK_ROOT / "deploy/third_party/lerobot/src"))
sys.path.insert(0, str(LEROBOT_SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_delta_joint_norm_stats import ACTION_JOINT_INDICES, STATE_JOINT_INDICES

STATE_JOINT_INDICES_28D = list(STATE_JOINT_INDICES) + [75, 76]
CAM_KEYS = (
    "observation.images.head_left",
    "observation.images.left_wrist",
    "observation.images.right_wrist",
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_pointer_json(meta_file: Path, run_dir: Path) -> Path:
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    candidates: list[Path] = []
    if meta.get("rel_path"):
        candidates.append(run_dir / str(meta["rel_path"]))
    if meta.get("path"):
        raw_p = Path(str(meta["path"]))
        candidates.append(raw_p)
        if raw_p.parent.name in ("checkpoints", "best_weights"):
            candidates.append(run_dir / raw_p.parent.name / raw_p.name)
        elif raw_p.name == "pretrained_model" and raw_p.parent.parent.name in ("checkpoints", "best_weights"):
            candidates.append(run_dir / raw_p.parent.parent.name / raw_p.parent.name)
    if meta.get("step") is not None:
        step_dir = f"{int(meta['step']):06d}"
        candidates.extend([run_dir / "checkpoints" / step_dir, run_dir / "best_weights" / step_dir])
    for cand in candidates:
        pm = cand / "pretrained_model" if (cand / "pretrained_model").is_dir() else cand
        if (pm / "adapter_model.safetensors").is_file():
            return pm.resolve()
    raise FileNotFoundError(f"Could not locate checkpoint referenced by {meta_file} under {run_dir}")


def resolve_checkpoint_dir(ckpt_arg: str, run_dir: Path) -> Path:
    if ckpt_arg == "best":
        best_json = run_dir / "best.json"
        if best_json.is_file():
            return _resolve_pointer_json(best_json, run_dir)
        raise FileNotFoundError(f"best.json not found in {run_dir}")
    if ckpt_arg == "latest":
        latest_json = run_dir / "checkpoints/latest.json"
        if latest_json.is_file():
            return _resolve_pointer_json(latest_json, run_dir)
        raise FileNotFoundError(f"checkpoints/latest.json not found in {run_dir}")
    p = Path(ckpt_arg)
    if p.is_file():
        return p.parent
    if (p / "pretrained_model").is_dir():
        return p / "pretrained_model"
    return p


def load_video_frames(mp4_path: Path, frame_indices: list[int]) -> dict[int, "np.ndarray"]:
    import av
    import numpy as np
    wanted = set(frame_indices)
    max_f = max(wanted)
    out = {}
    with av.open(str(mp4_path)) as container:
        for idx, frame in enumerate(container.decode(video=0)):
            if idx in wanted:
                rgb = frame.to_ndarray(format="rgb24")
                out[idx] = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
            if idx >= max_f:
                break
    if len(out) != len(wanted):
        raise RuntimeError(f"Decoded {len(out)}/{len(wanted)} frames from {mp4_path}")
    return out


def safe_corr(a, b) -> float:
    import numpy as np
    if a.size < 2 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--checkpoint", default="best", help="'best', 'latest', or path to checkpoint dir/safetensors")
    ap.add_argument("--val-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--exec-horizon", type=int, default=10)
    ap.add_argument("--chunk-size", type=int, default=30)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from peft import PeftModel
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.processor import PolicyProcessorPipeline
    from lerobot.processor.converters import (
        batch_to_transition,
        policy_action_to_transition,
        transition_to_batch,
        transition_to_policy_action,
    )

    ckpt_dir = resolve_checkpoint_dir(args.checkpoint, args.run_dir)
    norm_stats = args.run_dir / "norm_stats.json"
    ns_raw = json.loads(norm_stats.read_text(encoding="utf-8"))["norm_stats"]
    state_dim = len(ns_raw["state"]["q01"])
    s_indices = STATE_JOINT_INDICES_28D if state_dim == 28 else list(STATE_JOINT_INDICES)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    tokenizer_dir = Path(
        os.environ.get("PI05_TOKENIZER_PATH") or (args.base_model / "tokenizer")
    ).expanduser().resolve()
    if not tokenizer_dir.is_dir():
        raise FileNotFoundError(f"Tokenizer directory not found: {tokenizer_dir}")

    cfg = PreTrainedConfig.from_pretrained(str(ckpt_dir))
    cfg.use_peft = False
    cfg.pretrained_path = str(args.base_model)
    cfg.tokenizer_name = str(tokenizer_dir)
    policy = PI05Policy.from_pretrained(str(args.base_model), config=cfg)
    policy = PeftModel.from_pretrained(policy, str(ckpt_dir))
    policy.eval()
    policy.to(device=device, dtype=torch.bfloat16)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    non_finite_params = 0
    with torch.no_grad():
        for p in policy.parameters():
            flat = p.detach().reshape(-1)
            for s in range(0, flat.numel(), 1_000_000):
                sl = flat[s : s + 1_000_000]
                if not bool(torch.isfinite(sl).all().item()):
                    non_finite_params += int((~torch.isfinite(sl)).sum().item())

    pre_overrides: dict = {"device_processor": {"device": str(device)}}
    prep_cfg_path = ckpt_dir / "policy_preprocessor.json"
    if prep_cfg_path.is_file():
        prep_raw = json.loads(prep_cfg_path.read_text(encoding="utf-8"))
        if any(s.get("registry_name") == "tokenizer_processor" for s in prep_raw.get("steps", [])):
            pre_overrides["tokenizer_processor"] = {"tokenizer_name": str(tokenizer_dir)}

    pre = PolicyProcessorPipeline.from_pretrained(
        str(ckpt_dir),
        config_filename="policy_preprocessor.json",
        to_transition=batch_to_transition,
        to_output=transition_to_batch,
        overrides=pre_overrides,
    )
    post = PolicyProcessorPipeline.from_pretrained(
        str(ckpt_dir),
        config_filename="policy_postprocessor.json",
        to_transition=policy_action_to_transition,
        to_output=transition_to_policy_action,
    )
    rel_step = next((s for s in pre.steps if type(s).__name__ == "RelativeActionsProcessorStep"), None)
    for s in post.steps:
        if type(s).__name__ == "AbsoluteActionsProcessorStep":
            s.relative_step = rel_step

    tasks_map = {}
    for line in (args.val_dir / "meta/tasks.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            tasks_map[int(row["task_index"])] = row["task"]
    episodes_meta = [json.loads(l) for l in (args.val_dir / "meta/episodes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    latencies_ms = []
    non_finite_outputs = 0
    ep_results = []

    def predict_chunk(state_vec, imgs, task_str):
        nonlocal non_finite_outputs
        batch = {
            "observation.state": torch.from_numpy(state_vec.astype(np.float32)).unsqueeze(0),
            "task": [task_str],
            **{k: torch.from_numpy(imgs[k]).unsqueeze(0) for k in CAM_KEYS},
        }
        batch = pre(batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pred_norm = policy.predict_action_chunk(batch)
        with torch.inference_mode():
            pred_phys = post(pred_norm.float())
            if isinstance(pred_phys, dict):
                pred_phys = pred_phys["action"]
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        chunk = pred_phys[0, : args.chunk_size, :28].float().cpu().numpy()
        if not np.all(np.isfinite(chunk)):
            non_finite_outputs += int(np.sum(~np.isfinite(chunk)))
        return chunk, dt_ms

    plotted_per_task: dict[int, int] = {}
    for ep in episodes_meta:
        ep_idx = int(ep["episode_index"])
        tbl = pq.read_table(args.val_dir / f"data/chunk-000/episode_{ep_idx:06d}.parquet").to_pydict()
        states = np.asarray(tbl["observation.state"], dtype=np.float64)[:, s_indices]
        actions_gt = np.asarray(tbl["action"], dtype=np.float64)[:, ACTION_JOINT_INDICES]
        task_idx = int(tbl["task_index"][0])
        task_str = tasks_map[task_idx]
        T = len(states)
        anchors = list(range(0, T, args.exec_horizon))
        vid_frames = {
            k: load_video_frames(args.val_dir / f"videos/chunk-000/{k}/episode_{ep_idx:06d}.mp4", anchors)
            for k in CAM_KEYS
        }

        pred_abs_arm14 = np.zeros((T, 14), dtype=np.float64)
        pred_dq_arm14 = np.zeros((T, 14), dtype=np.float64)
        gt_dq_arm14 = np.zeros((T, 14), dtype=np.float64)
        pred_hands12 = np.zeros((T, 12), dtype=np.float64)
        pred_chassis2 = np.zeros((T, 2), dtype=np.float64)

        for a_idx in anchors:
            imgs_t = {k: vid_frames[k][a_idx] for k in CAM_KEYS}
            chunk, dt_ms = predict_chunk(states[a_idx], imgs_t, task_str)
            latencies_ms.append(dt_ms)
            end = min(T, a_idx + args.exec_horizon)
            seg_len = end - a_idx
            anchor_arm14 = states[a_idx, :14]
            abs_pred = chunk[:seg_len, :14]
            pred_abs_arm14[a_idx:end] = abs_pred
            pred_dq_arm14[a_idx:end] = abs_pred - anchor_arm14[None, :]
            gt_dq_arm14[a_idx:end] = actions_gt[a_idx:end, :14] - anchor_arm14[None, :]
            pred_hands12[a_idx:end] = chunk[:seg_len, 14:26]
            pred_chassis2[a_idx:end] = chunk[:seg_len, 26:28]

        r_err = pred_dq_arm14[:, 7:14] - gt_dq_arm14[:, 7:14]
        mask = np.abs(gt_dq_arm14[:, 7:14]) > 0.02
        dir_acc = float(np.mean(np.sign(pred_dq_arm14[:, 7:14][mask]) == np.sign(gt_dq_arm14[:, 7:14][mask]))) if np.any(mask) else 1.0
        rec = {
            "val_ep": ep_idx,
            "task_index": task_idx,
            "task": task_str,
            "frames": T,
            "r_arm_dq_mae_rad": round(float(np.mean(np.abs(r_err))), 4),
            "r_arm_dir_acc_gt002": round(dir_acc, 4),
            "r_ee_mae": round(float(np.mean(np.abs(pred_hands12[:, 6:12] - actions_gt[:, 20:26]))), 4),
            "l_arm_raw_drift_max_rad": round(float(np.max(np.abs(pred_dq_arm14[:, :7]))), 5),
            "chassis_vx_mae": round(float(np.mean(np.abs(pred_chassis2[:, 0] - actions_gt[:, 26]))), 4),
            "chassis_wz_mae": round(float(np.mean(np.abs(pred_chassis2[:, 1] - actions_gt[:, 27]))), 4),
            "chassis_vx_corr": round(safe_corr(pred_chassis2[:, 0], actions_gt[:, 26]), 4),
        }
        ep_results.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)

        if plotted_per_task.get(task_idx, 0) < 6:
            plotted_per_task[task_idx] = plotted_per_task.get(task_idx, 0) + 1
            t_s = np.arange(T) / 30.0
            fig, axes = plt.subplots(3, 1, figsize=(11, 8.2), sharex=True)
            fig.suptitle(f"Open-Loop Eval (H={args.chunk_size}, exec={args.exec_horizon}, state={state_dim}D, action_send=0)\nval ep{ep_idx}: \"{task_str}\"")
            for j, lbl in [(0, "R_sh_p"), (2, "R_sh_y"), (3, "R_elb"), (5, "R_wr_p")]:
                axes[0].plot(t_s, actions_gt[:, 7 + j], lw=1.4, label=f"GT {lbl}")
                axes[0].plot(t_s, pred_abs_arm14[:, 7 + j], lw=1.1, ls="--", label=f"Pred {lbl}")
            axes[0].set_ylabel("Right Arm (rad)"); axes[0].legend(ncol=4, fontsize=8); axes[0].grid(alpha=0.3)
            axes[1].plot(t_s, actions_gt[:, 22], lw=1.5, label="GT R_index")
            axes[1].plot(t_s, pred_hands12[:, 8], lw=1.3, ls="--", label="Pred R_index")
            axes[1].set_ylabel("Right Hand [0,1]"); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
            axes[2].plot(t_s, actions_gt[:, 26], lw=1.5, label="GT vx (m/s)")
            axes[2].plot(t_s, pred_chassis2[:, 0], lw=1.3, ls="--", label="Pred vx")
            axes[2].plot(t_s, actions_gt[:, 27], lw=1.2, alpha=0.8, label="GT wz (rad/s)")
            axes[2].plot(t_s, pred_chassis2[:, 1], lw=1.1, ls=":", label="Pred wz")
            axes[2].set_ylabel("Chassis Vel"); axes[2].set_xlabel("Time (s)"); axes[2].legend(ncol=4, fontsize=8); axes[2].grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(args.output_dir / f"openloop_task{task_idx}_ep{ep_idx}.png", dpi=150)
            plt.close(fig)

    agg = {
        "n_eps": len(ep_results),
        "r_arm_dq_mae_rad": round(float(np.mean([e["r_arm_dq_mae_rad"] for e in ep_results])), 4),
        "r_arm_dir_acc_gt002": round(float(np.mean([e["r_arm_dir_acc_gt002"] for e in ep_results])), 4),
        "r_ee_mae": round(float(np.mean([e["r_ee_mae"] for e in ep_results])), 4),
        "l_arm_raw_drift_max_rad": round(float(np.max([e["l_arm_raw_drift_max_rad"] for e in ep_results])), 5),
        "chassis_vx_mae": round(float(np.mean([e["chassis_vx_mae"] for e in ep_results])), 4),
        "chassis_wz_mae": round(float(np.mean([e["chassis_wz_mae"] for e in ep_results])), 4),
        "chassis_vx_corr": round(float(np.mean([e["chassis_vx_corr"] for e in ep_results])), 4),
    }
    report = {
        "evaluated_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "action_send": 0,
        "checkpoint": str(ckpt_dir),
        "state_dim": state_dim,
        "adapter_sha256": sha256_file(ckpt_dir / "adapter_model.safetensors"),
        "norm_stats_sha256": sha256_file(norm_stats),
        "non_finite_params": non_finite_params,
        "non_finite_outputs": non_finite_outputs,
        "latency_ms": {
            "n_calls": len(latencies_ms),
            "p50": round(float(np.percentile(latencies_ms, 50)), 2) if latencies_ms else None,
            "p95": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else None,
        },
        "aggregate": agg,
        "episodes": ep_results,
    }
    out_json = args.output_dir / "openloop_eval_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("OPENLOOP_EVAL_DONE:", out_json, flush=True)


if __name__ == "__main__":
    main()
