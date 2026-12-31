"""Record G1-D predicted chunks, runtime targets, feedback, and demonstrations."""

from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from vla.g1d_observation_builder import ACTION_DIM, ARM_JOINT_NAMES

ARM_NAMES = (*ARM_JOINT_NAMES["left"], *ARM_JOINT_NAMES["right"])
ARM_DIM = len(ARM_NAMES)
HAND_NAMES = tuple(f"{side}_{axis}" for side in ("left", "right") for axis in ("thumb", "thumb_aux", "index", "middle", "ring", "pinky"))
HAND_DIM = len(HAND_NAMES)


def mean_episode_trajectory(
    episodes: Sequence[np.ndarray], *, points: int
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate episodes to normalized task progress and return their mean."""
    points = int(points)
    if points < 2:
        raise ValueError("trajectory comparison requires at least two points")
    progress = np.linspace(0.0, 1.0, points, dtype=np.float64)
    aligned: list[np.ndarray] = []
    for episode in episodes:
        values = np.asarray(episode, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != ACTION_DIM:
            raise ValueError(f"dataset action episode must be [T,{ACTION_DIM}], got {values.shape}")
        if len(values) < 2 or not np.all(np.isfinite(values)):
            raise ValueError("dataset action episodes must contain at least two finite frames")
        source_progress = np.linspace(0.0, 1.0, len(values), dtype=np.float64)
        interpolated = np.empty((points, ACTION_DIM), dtype=np.float32)
        for dimension in range(ACTION_DIM):
            interpolated[:, dimension] = np.interp(
                progress, source_progress, values[:, dimension]
            )
        aligned.append(interpolated)
    if not aligned:
        raise ValueError("dataset contains no action episodes")
    return progress, np.mean(np.stack(aligned, axis=0), axis=0, dtype=np.float64).astype(
        np.float32
    )


def load_dataset_action_episodes(dataset_path: Path | str) -> list[np.ndarray]:
    """Load canonical 44D action arrays from a LeRobot dataset."""
    import pyarrow.parquet as parquet

    root = Path(dataset_path)
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no LeRobot parquet episodes under {root / 'data'}")
    episodes: list[np.ndarray] = []
    for path in files:
        column = parquet.read_table(path, columns=["action"])["action"]
        values = np.asarray(column.to_pylist(), dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != ACTION_DIM:
            raise ValueError(f"{path} action must be [T,{ACTION_DIM}], got {values.shape}")
        episodes.append(values)
    return episodes


class G1DActionTraceRecorder:
    """Stream raw runtime samples and create an aligned three-curve figure."""

    def __init__(
        self,
        *,
        output_root: Path | str,
        dataset_path: Path | str,
        source_hz: float,
        run_name: str = "",
        execution_mode: str = "rtc",
    ) -> None:
        self.dataset_path = Path(dataset_path)
        self.source_hz = float(source_hz)
        if execution_mode not in {"rtc", "synchronous"}:
            raise ValueError("action trace execution mode must be rtc or synchronous")
        self.execution_mode = execution_mode
        if not np.isfinite(self.source_hz) or self.source_hz <= 0.0:
            raise ValueError("action trace source_hz must be positive")
        label = run_name.strip() or datetime.now().strftime("%Y%m%d_%H%M%S")
        if Path(label).name != label or label in (".", ".."):
            raise ValueError("action trace run name must be a single directory name")
        self.output_dir = Path(output_root) / label
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.runtime_csv = self.output_dir / "runtime_actions.csv"
        self.chunk_csv = self.output_dir / "predicted_chunks.csv"
        self._stream = self.runtime_csv.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._stream)
        self._writer.writerow(
            ["step", "time_s", "rtc_generation"]
            + [f"model.action_{index:02d}" for index in range(ACTION_DIM)]
            + [f"feedback.{index:02d}.{name}" for index, name in enumerate(ARM_NAMES)]
            + [f"hand_feedback.{index:02d}.{name}" for index, name in enumerate(HAND_NAMES)]
        )
        self._chunk_stream = self.chunk_csv.open("w", newline="", encoding="utf-8")
        self._chunk_writer = csv.writer(self._chunk_stream)
        self._chunk_writer.writerow(
            ["chunk", "rtc_generation", "frame"]
            + [f"action_{index:02d}" for index in range(ACTION_DIM)]
        )
        self._count = 0
        self._chunk_count = 0
        self._chunk_horizon: int | None = None
        self._closed = False

    def record(
        self, *, step: int, rtc_generation: int, model_action: Any, feedback_arm: Any, feedback_hand: Any
    ) -> None:
        action = np.asarray(model_action, dtype=np.float32)
        feedback = np.asarray(feedback_arm, dtype=np.float32)
        hand_feedback = np.asarray(feedback_hand, dtype=np.float32)
        if action.shape != (ACTION_DIM,) or not np.all(np.isfinite(action)):
            raise ValueError(f"recorded model action must be finite {ACTION_DIM}D")
        if feedback.shape != (ARM_DIM,) or not np.all(np.isfinite(feedback)):
            raise ValueError(f"recorded robot feedback must be finite {ARM_DIM}D")
        if hand_feedback.shape != (HAND_DIM,) or not np.all(np.isfinite(hand_feedback)):
            raise ValueError(f"recorded Hand2 feedback must be finite {HAND_DIM}D")
        step = int(step)
        generation = int(rtc_generation)
        self._count += 1
        self._writer.writerow(
            [step, step / self.source_hz, generation]
            + action.tolist()
            + feedback.tolist()
            + hand_feedback.tolist()
        )
        if step % 30 == 0:
            self._stream.flush()

    def record_chunk(self, *, chunk: int, rtc_generation: int, action_chunk: Any) -> None:
        """Persist one complete model prediction before the controller executes it.

        This is deliberately separate from ``record``: an RTC scheduler may
        supersede some tail frames, whereas this file is the unmodified 16-frame
        prediction needed to determine whether a missing motion was predicted.
        """
        values = np.asarray(action_chunk, dtype=np.float32)
        if (
            values.ndim != 2
            or values.shape[1] != ACTION_DIM
            or len(values) < 1
            or not np.all(np.isfinite(values))
        ):
            raise ValueError(f"recorded action chunk must be finite [H,{ACTION_DIM}], got {values.shape}")
        if self._chunk_horizon is None:
            self._chunk_horizon = len(values)
        elif len(values) != self._chunk_horizon:
            raise ValueError("all recorded action chunks must have the same horizon")
        for frame, action in enumerate(values):
            self._chunk_writer.writerow([int(chunk), int(rtc_generation), frame] + action.tolist())
        self._chunk_count += 1
        if self._chunk_count % 10 == 0:
            self._chunk_stream.flush()

    def finalize(self) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("action trace recorder is already finalized")
        self._closed = True
        self._stream.flush()
        self._stream.close()
        self._chunk_stream.flush()
        self._chunk_stream.close()
        if self._count < 2:
            raise RuntimeError(
                f"need at least two runtime samples to plot; raw data is at {self.runtime_csv}"
            )

        raw = np.atleast_2d(np.loadtxt(self.runtime_csv, delimiter=",", skiprows=1))
        expected_columns = 3 + ACTION_DIM + ARM_DIM + HAND_DIM
        if raw.shape != (self._count, expected_columns) or not np.all(np.isfinite(raw)):
            raise RuntimeError(
                f"runtime action trace must be finite [{self._count},{expected_columns}], got {raw.shape}"
            )
        generations = raw[:, 2].astype(np.int64)
        model = raw[:, 3 : 3 + ACTION_DIM].astype(np.float32)
        feedback = raw[:, 3 + ACTION_DIM : 3 + ACTION_DIM + ARM_DIM].astype(np.float32)
        hand_feedback = raw[:, 3 + ACTION_DIM + ARM_DIM :].astype(np.float32)
        if self._chunk_count == 0 or self._chunk_horizon is None:
            raise RuntimeError("no full predicted chunks were recorded")
        chunk_raw = np.atleast_2d(np.loadtxt(self.chunk_csv, delimiter=",", skiprows=1))
        expected_chunk_rows = self._chunk_count * self._chunk_horizon
        if chunk_raw.shape != (expected_chunk_rows, 3 + ACTION_DIM):
            raise RuntimeError(
                "predicted chunk trace shape mismatch: "
                f"expected [{expected_chunk_rows},{3 + ACTION_DIM}], got {chunk_raw.shape}"
            )
        predicted_chunks = chunk_raw[:, 3:].astype(np.float32).reshape(
            self._chunk_count, self._chunk_horizon, ACTION_DIM
        )
        expected_runtime_samples = self._chunk_count * self._chunk_horizon
        if self.execution_mode == "synchronous" and len(model) != expected_runtime_samples:
            raise RuntimeError(
                "synchronous trace must contain one source-rate sample per predicted frame: "
                f"runtime={len(model)} expected={expected_runtime_samples}"
            )
        chunk_position = (
            np.arange(len(model), dtype=np.float64) / self._chunk_horizon
        )
        chunk_span = len(model) / self._chunk_horizon
        episodes = load_dataset_action_episodes(self.dataset_path)
        # The demonstration mean is sampled to the exact same number of 30 Hz
        # source frames as runtime.  A 50 x 16 synchronous run therefore plots
        # all 800 baseline points across the complete 50-chunk x axis.
        progress, dataset_mean = mean_episode_trajectory(episodes, points=len(model))

        comparison_csv = self.output_dir / "action_comparison.csv"
        with comparison_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "step",
                    "time_s",
                    "chunk_position",
                    "chunk_index",
                    "frame_in_chunk",
                    "task_progress_percent",
                ]
                + [f"model.{index:02d}.{name}" for index, name in enumerate(ARM_NAMES)]
                + [f"feedback.{index:02d}.{name}" for index, name in enumerate(ARM_NAMES)]
                + [f"dataset_mean.{index:02d}.{name}" for index, name in enumerate(ARM_NAMES)]
            )
            for index in range(len(model)):
                writer.writerow(
                    [
                        index,
                        index / self.source_hz,
                        chunk_position[index],
                        index // self._chunk_horizon,
                        index % self._chunk_horizon,
                        progress[index] * 100.0,
                    ]
                    + model[index, :ARM_DIM].tolist()
                    + feedback[index].tolist()
                    + dataset_mean[index, :ARM_DIM].tolist()
                )

        archive = self.output_dir / "action_comparison.npz"
        np.savez_compressed(
            archive,
            time_s=np.arange(len(model), dtype=np.float64) / self.source_hz,
            task_progress=progress,
            chunk_position=chunk_position,
            runtime_chunk_span=np.asarray([chunk_span], dtype=np.float64),
            rtc_generation=generations,
            model_action=model,
            robot_feedback_arm=feedback,
            robot_feedback_hand=hand_feedback,
            dataset_mean_action=dataset_mean,
            arm_names=np.asarray(ARM_NAMES),
            dataset_episode_lengths=np.asarray([len(item) for item in episodes]),
            predicted_chunks=predicted_chunks,
        )

        svg_path = self.output_dir / "arm_action_comparison.svg"
        png_path = self.output_dir / "arm_action_comparison.png"
        self._plot(
            chunk_position=chunk_position,
            chunk_span=chunk_span,
            chunk_horizon=self._chunk_horizon,
            model=model[:, :ARM_DIM],
            feedback=feedback,
            dataset_mean=dataset_mean[:, :ARM_DIM],
            svg_path=svg_path,
            png_path=png_path,
        )
        self._plot_hand(
            chunk_position,
            chunk_span,
            self._chunk_horizon,
            model[:, 26:38],
            hand_feedback,
            dataset_mean[:, 26:38],
            self.output_dir / "hand2_action_comparison.svg",
            self.output_dir / "hand2_action_comparison.png",
        )
        error = model[:, :ARM_DIM] - feedback
        metadata = {
            "runtime_samples": len(model),
            "source_hz": self.source_hz,
            "runtime_seconds": (len(model) - 1) / self.source_hz,
            "dataset_path": str(self.dataset_path),
            "dataset_episodes": len(episodes),
            "dataset_episode_lengths": [len(item) for item in episodes],
            "alignment": "each demonstration is linearly interpolated to the runtime source-frame count",
            "comparison_source_frames": len(model),
            "comparison_chunk_horizon": self._chunk_horizon,
            "comparison_chunk_span": chunk_span,
            "dataset_mean_points": len(dataset_mean),
            "execution_mode": self.execution_mode,
            "model_semantics": (
                "RTC scheduled physical 44D action at each 30 Hz source step"
                if self.execution_mode == "rtc"
                else "synchronous full-chunk physical 44D action at each 30 Hz source step"
            ),
            "feedback_semantics": "live LowState arm_q sampled at the same source-step boundary",
            "predicted_chunk_semantics": "unmodified complete model [chunk, frame, 44D] predictions before scheduling/execution",
            "predicted_chunk_count": self._chunk_count,
            "predicted_chunk_horizon": self._chunk_horizon,
            "smoothing": "none",
            "arm_mae_rad": np.mean(np.abs(error), axis=0).tolist(),
            "arm_rmse_rad": np.sqrt(np.mean(np.square(error), axis=0)).tolist(),
            "files": {
                "raw_runtime_csv": str(self.runtime_csv),
                "predicted_chunks_csv": str(self.chunk_csv),
                "comparison_csv": str(comparison_csv),
                "npz": str(archive),
                "svg": str(svg_path),
                "png": str(png_path),
                "hand2_svg": str(self.output_dir / "hand2_action_comparison.svg"),
                "hand2_png": str(self.output_dir / "hand2_action_comparison.png"),
            },
        }
        metadata_path = self.output_dir / "metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return {**metadata, "metadata": str(metadata_path)}

    @staticmethod
    def _plot_hand(
        chunk_position,
        chunk_span,
        chunk_horizon,
        model,
        feedback,
        dataset_mean,
        svg_path,
        png_path,
    ) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        x = chunk_position
        figure, axes = plt.subplots(6, 2, figsize=(11.0, 12.0), sharex=True)
        for index, axis in enumerate(axes.flat):
            axis.plot(x, model[:, index], color="#C96A6A", linewidth=1.6, label="Model target")
            axis.plot(x, feedback[:, index], color="#5A76A8", linewidth=1.4, label="Hand2 feedback")
            axis.plot(x, dataset_mean[:, index], color="#222222", linewidth=1.1, linestyle="--", label="Dataset mean")
            axis.set_title(HAND_NAMES[index], fontsize=8)
            axis.set_ylabel("Normalized position")
            axis.set_xlim(0.0, chunk_span); axis.set_ylim(-0.05, 1.05); axis.tick_params(direction="in", length=3, width=.7)
        for axis in axes[-1, :]: axis.set_xlabel(f"Inference chunk ({chunk_horizon} source frames/chunk)")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
        figure.tight_layout(rect=(0, 0, 1, .97))
        figure.savefig(svg_path, bbox_inches="tight")
        figure.savefig(png_path, dpi=240, bbox_inches="tight")
        plt.close(figure)

    @staticmethod
    def _plot(
        *,
        chunk_position: np.ndarray,
        chunk_span: float,
        chunk_horizon: int,
        model: np.ndarray,
        feedback: np.ndarray,
        dataset_mean: np.ndarray,
        svg_path: Path,
        png_path: Path,
    ) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update(
            {
                "font.family": "serif",
                "font.serif": ["DejaVu Serif"],
                "axes.linewidth": 0.8,
                "axes.labelsize": 9,
                "xtick.labelsize": 7,
                "ytick.labelsize": 7,
                "legend.fontsize": 9,
                "svg.fonttype": "none",
            }
        )
        x = chunk_position
        figure, axes = plt.subplots(7, 2, figsize=(11.0, 14.0), sharex=True)
        for index, axis in enumerate(axes.flat):
            axis.plot(x, model[:, index], color="#C96A6A", linewidth=1.6, label="Model target")
            axis.plot(x, feedback[:, index], color="#5A76A8", linewidth=1.4, label="Robot feedback")
            axis.plot(
                x,
                dataset_mean[:, index],
                color="#222222",
                linewidth=1.1,
                linestyle="--",
                label="Dataset mean",
            )
            side = "L" if index < 7 else "R"
            axis.set_title(f"{side}{index % 7 + 1}  {ARM_NAMES[index]}", fontsize=8)
            axis.set_ylabel("Position (rad)")
            axis.set_xlim(0.0, chunk_span)
            axis.tick_params(direction="in", length=3, width=0.7)
            for spine in axis.spines.values():
                spine.set_color("#333333")
        for axis in axes[-1, :]:
            axis.set_xlabel(f"Inference chunk ({chunk_horizon} source frames/chunk)")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            loc="upper center",
            ncol=3,
            frameon=False,
            bbox_to_anchor=(0.5, 0.997),
        )
        figure.subplots_adjust(top=0.965, bottom=0.055, left=0.09, right=0.985, hspace=0.45, wspace=0.22)
        figure.savefig(svg_path, bbox_inches="tight")
        figure.savefig(png_path, dpi=240, bbox_inches="tight")
        plt.close(figure)
import json
from pathlib import Path
import tempfile
