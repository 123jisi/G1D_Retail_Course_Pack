"""Independent raw tactile/action trace recorder for G1-D tactile inference."""

from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np

from vla.g1d_action_trace import ARM_NAMES, HAND_NAMES
from vla.g1d_observation_builder import ACTION_DIM
from vla.g1d_tactile_features import COMPACT_FEATURE_NAMES, COMPACT_TACTILE_DIM, FINGER_NAMES
from vla.g1d_tactile_observer import TactileSnapshot


class G1DTactileTraceRecorder:
    """Keeps raw 60D/hand samples so all compact aggregates can be redrawn."""
    def __init__(self, output_root: Path | str, run_name: str = "") -> None:
        label = run_name.strip() or datetime.now().strftime("%Y%m%d_%H%M%S")
        if Path(label).name != label: raise ValueError("run name must be one directory name")
        self.output_dir = Path(output_root) / label; self.output_dir.mkdir(parents=True, exist_ok=False)
        self.rows: list[dict[str, Any]] = []; self.chunks: list[dict[str, Any]] = []

    def record_chunk(self, *, chunk: int, action_chunk: Any, timestamp_ns: int) -> None:
        values = np.asarray(action_chunk, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != ACTION_DIM or not np.all(np.isfinite(values)):
            raise ValueError("action chunk must be finite [H,44]")
        self.chunks.append({"chunk": int(chunk), "timestamp_ns": int(timestamp_ns), "action": values.copy()})

    def record(self, *, chunk: int, frame: int, timestamp_ns: int, model_action: Any,
               feedback_arm: Any, feedback_hand: Any, tactile: TactileSnapshot, compact: Any) -> None:
        action = np.asarray(model_action, dtype=np.float32); arm = np.asarray(feedback_arm, dtype=np.float32)
        hand = np.asarray(feedback_hand, dtype=np.float32); feature = np.asarray(compact, dtype=np.float32)
        if action.shape != (44,) or arm.shape != (14,) or hand.shape != (12,) or feature.shape != (COMPACT_TACTILE_DIM,):
            raise ValueError("tactile trace shape mismatch")
        self.rows.append({"chunk": int(chunk), "frame": int(frame), "timestamp_ns": int(timestamp_ns),
            "model_action": action.copy(), "feedback_arm": arm.copy(), "feedback_hand": hand.copy(),
            "raw_left": tactile.left_raw.copy(), "raw_right": tactile.right_raw.copy(), "compact": feature.copy(),
            "valid": tactile.valid.copy(), "age_ms": tactile.age_ms.copy(), "sequence": tactile.sequence.copy(),
            "status_left": tactile.left_status.copy(), "status_right": tactile.right_status.copy(),
            "freshness": tactile.freshness, "status_supported": tactile.status_supported.copy(), "status_ok": tactile.status_ok.copy()})

    def finalize(self) -> dict[str, str | int]:
        if len(self.rows) < 2: raise RuntimeError("need two tactile trace samples")
        keys = ("model_action", "feedback_arm", "feedback_hand", "raw_left", "raw_right", "compact", "valid", "age_ms", "sequence", "status_left", "status_right", "status_supported", "status_ok")
        arrays = {key: np.stack([item[key] for item in self.rows]) for key in keys}
        time_ns = np.asarray([item["timestamp_ns"] for item in self.rows], dtype=np.int64)
        chunks = np.asarray([item["chunk"] for item in self.rows], dtype=np.int64)
        frames = np.asarray([item["frame"] for item in self.rows], dtype=np.int64)
        phase = self._phases(arrays["model_action"], arrays["compact"])
        npz = self.output_dir / "tactile_action_trace.npz"
        np.savez_compressed(npz, timestamp_ns=time_ns, chunk=chunks, frame=frames, **arrays,
                            freshness=np.asarray([item["freshness"] for item in self.rows]),
                            phase=phase,
                            compact_feature_names=np.asarray(COMPACT_FEATURE_NAMES), arm_names=np.asarray(ARM_NAMES), hand_names=np.asarray(HAND_NAMES))
        csv_path = self.output_dir / "tactile_action_trace.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream); writer.writerow(["chunk", "frame", "timestamp_ns"] + [f"action.{i}" for i in range(44)] + [f"arm_feedback.{i}" for i in range(14)] + [f"hand_feedback.{i}" for i in range(12)] + list(COMPACT_FEATURE_NAMES) + ["valid.left", "valid.right", "age_ms.left", "age_ms.right", "sequence.left", "sequence.right", "freshness.left", "freshness.right", "phase"])
            for i, item in enumerate(self.rows): writer.writerow([chunks[i], frames[i], time_ns[i], *arrays["model_action"][i], *arrays["feedback_arm"][i], *arrays["feedback_hand"][i], *arrays["compact"][i], *arrays["valid"][i], *arrays["age_ms"][i], *arrays["sequence"][i], *item["freshness"], phase[i]])
        self._plot_action(chunks, frames, arrays, phase, self.output_dir / "action_feedback_tactile_trace.png")
        self._plot_hand(chunks, frames, arrays, self.output_dir / "hand2_feedback_tactile_trace.png")
        self._plot_tactile(chunks, frames, arrays, phase, self.output_dir / "tactile_trace.png")
        metadata = {"samples": len(self.rows), "chunks": len(self.chunks), "raw_tactile_dim_per_hand": 60, "compact_tactile_dim": 54,
            "dds_topics": {"left": "rt/brainco/left/touch", "right": "rt/brainco/right/touch"}, "files": {"csv": str(csv_path), "npz": str(npz), "action_png": str(self.output_dir / "action_feedback_tactile_trace.png"), "hand_png": str(self.output_dir / "hand2_feedback_tactile_trace.png"), "tactile_png": str(self.output_dir / "tactile_trace.png")}}
        meta = self.output_dir / "metadata.json"; meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        return {**metadata, "metadata": str(meta)}

    @staticmethod
    def _plot_action(chunks, frames, arrays, phase, path: Path) -> None:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        x = chunks + frames / max(1, frames.max() + 1); fig, axes = plt.subplots(7, 2, figsize=(13, 16), sharex=True)
        for i, ax in enumerate(axes.flat):
            ax.plot(x, arrays["model_action"][:, i], label="model action", lw=1.2); ax.plot(x, arrays["feedback_arm"][:, i], label="arm feedback", lw=1.0)
            ax.set_title(ARM_NAMES[i], fontsize=8); ax.grid(alpha=.2); G1DTactileTraceRecorder._annotate(ax, x, phase)
        axes.flat[0].legend(fontsize=7); axes[-1, 0].set_xlabel("inference chunk / frame"); axes[-1, 1].set_xlabel("inference chunk / frame"); fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)

    @staticmethod
    def _plot_tactile(chunks, frames, arrays, phase, path: Path) -> None:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        x = chunks + frames / max(1, frames.max() + 1); fig, axes = plt.subplots(6, 2, figsize=(14, 15), sharex=True)
        for side, col in ((0, 0), (1, 1)):
            compact = arrays["compact"][:, side * 20:(side + 1) * 20].reshape(-1, 5, 4)
            for finger in range(5):
                axes[finger, col].plot(x, compact[:, finger, 0], label="normal L2"); axes[finger, col].plot(x, compact[:, finger, 1], label="tangential L2")
                axes[finger, col].set_title(("left" if side == 0 else "right") + "." + FINGER_NAMES[finger], fontsize=8); axes[finger, col].grid(alpha=.2); G1DTactileTraceRecorder._annotate(axes[finger, col], x, phase)
            axes[5, col].plot(x, arrays["valid"][:, side], label="valid"); axes[5, col].plot(x, arrays["age_ms"][:, side], label="age ms"); axes[5, col].plot(x, arrays["status_supported"][:, side], label="status supported")
            axes[5, col].legend(fontsize=7); axes[5, col].set_xlabel("inference chunk / frame")
        axes[0, 0].legend(fontsize=7); fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)

    @staticmethod
    def _phases(action: np.ndarray, compact: np.ndarray) -> np.ndarray:
        hand_mean = np.mean(action[:, 26:38], axis=1); velocity = np.diff(hand_mean, prepend=hand_mean[0])
        force = np.max(compact[:, :40].reshape(-1, 10, 4)[:, :, 0], axis=1); threshold = np.median(force[:min(10, len(force))]) + max(1.0, float(np.std(force)) * 2.0)
        result = np.full(len(action), "open", dtype="U16")
        result[velocity > 0.003] = "finger_closing"; result[velocity < -0.003] = "release"
        contact = force > threshold; result[contact] = "contact"
        result[contact & (np.abs(velocity) <= 0.003)] = "sustained_grasp"
        return result

    @staticmethod
    def _annotate(axis, x: np.ndarray, phase: np.ndarray) -> None:
        previous = ""; shown = set()
        for index, label in enumerate(phase):
            if label != previous and label in {"finger_closing", "contact", "sustained_grasp", "release"}:
                axis.axvline(x[index], color="#555555", alpha=.25, lw=.7)
                if label not in shown: axis.text(x[index], .98, label, transform=axis.get_xaxis_transform(), fontsize=5, rotation=90, va="top"); shown.add(label)
            previous = label

    @staticmethod
    def _plot_hand(chunks, frames, arrays, path: Path) -> None:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        x = chunks + frames / max(1, frames.max() + 1); fig, axes = plt.subplots(6, 2, figsize=(13, 13), sharex=True)
        for i, ax in enumerate(axes.flat):
            ax.plot(x, arrays["model_action"][:, 26 + i], label="model action", lw=1.2); ax.plot(x, arrays["feedback_hand"][:, i], label="Hand2 feedback", lw=1.0)
            ax.set_title(HAND_NAMES[i], fontsize=8); ax.grid(alpha=.2)
        axes.flat[0].legend(fontsize=7); axes[-1, 0].set_xlabel("inference chunk / frame"); axes[-1, 1].set_xlabel("inference chunk / frame"); fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)
