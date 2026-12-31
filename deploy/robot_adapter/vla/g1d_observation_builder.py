"""The immutable 77D G1-D policy-state contract and camera conversion."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import time
from typing import Any
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

CAMERA_KEYS = ("head_left", "head_right", "left_wrist", "right_wrist")
STATE_DIM = 77
ACTION_DIM = 44
ARM_SLICE = slice(0, 14)
LEFT_HAND_SLICE = slice(26, 32)
RIGHT_HAND_SLICE = slice(32, 38)

ARM_JOINT_NAMES = {
    "left": (
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
        "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    ),
    "right": (
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
        "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    ),
}


def _vector(value: Any, size: int, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float32)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be {size} finite values; got {result.shape}")
    return result


class G1DTrainingPoseFK:
    """Reproduce the exact 6D arm-pose feature used by data collection.

    Collection used the official G1-29 fixed-base URDF, locked all waist
    joints at zero, appended an ``L_ee``/``R_ee`` frame 5 cm along wrist X,
    and serialized translation followed by SciPy ``xyz`` Euler angles.  A
    small URDF-chain evaluator keeps that contract available in the NVIDIA
    inference environment, which does not contain Pinocchio.
    """

    def __init__(self, urdf_path: Path | str | None = None) -> None:
        if urdf_path is None:
            urdf_path = Path(__file__).resolve().parents[1] / "assets" / "g1" / "g1_body29_hand14.urdf"
        self.urdf_path = Path(urdf_path)
        if not self.urdf_path.is_file():
            raise FileNotFoundError(f"training FK URDF is missing: {self.urdf_path}")

        root = ElementTree.parse(self.urdf_path).getroot()
        by_child: dict[str, dict[str, Any]] = {}
        for element in root.findall("joint"):
            origin = element.find("origin")
            axis = element.find("axis")
            joint = {
                "name": str(element.get("name")),
                "type": str(element.get("type")),
                "parent": str(element.find("parent").get("link")),
                "child": str(element.find("child").get("link")),
                "xyz": self._parse_xyz(origin, "xyz", "0 0 0"),
                "rpy": self._parse_xyz(origin, "rpy", "0 0 0"),
                "axis": self._parse_xyz(axis, "xyz", "1 0 0"),
            }
            by_child[joint["child"]] = joint

        self._chains: dict[str, tuple[dict[str, Any], ...]] = {}
        for side in ("left", "right"):
            chain: list[dict[str, Any]] = []
            child = f"{side}_wrist_yaw_link"
            while child in by_child:
                joint = by_child[child]
                chain.append(joint)
                child = joint["parent"]
            chain.reverse()
            names = {joint["name"] for joint in chain}
            missing = set(ARM_JOINT_NAMES[side]) - names
            if child != "pelvis" or missing:
                raise ValueError(f"unexpected {side} arm chain in {self.urdf_path}; root={child}, missing={sorted(missing)}")
            self._chains[side] = tuple(chain)

    @staticmethod
    def _parse_xyz(element: Any, attribute: str, default: str) -> np.ndarray:
        text = default if element is None else element.get(attribute, default)
        value = np.fromstring(text, dtype=np.float64, sep=" ")
        if value.shape != (3,):
            raise ValueError(f"invalid URDF {attribute}: {text!r}")
        return value

    @staticmethod
    def _transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
        result = np.eye(4, dtype=np.float64)
        result[:3, :3] = rotation
        result[:3, 3] = translation
        return result

    def _side_pose(self, side: str, q7: np.ndarray) -> np.ndarray:
        q_by_name = dict(zip(ARM_JOINT_NAMES[side], q7, strict=True))
        transform = np.eye(4, dtype=np.float64)
        for joint in self._chains[side]:
            origin_rotation = Rotation.from_euler("xyz", joint["rpy"]).as_matrix()
            transform = transform @ self._transform(origin_rotation, joint["xyz"])
            position = q_by_name.get(joint["name"], 0.0)
            if joint["type"] in ("revolute", "continuous"):
                motion = Rotation.from_rotvec(joint["axis"] * position).as_matrix()
                transform = transform @ self._transform(motion, np.zeros(3))
            elif joint["type"] == "prismatic":
                transform = transform @ self._transform(np.eye(3), joint["axis"] * position)

        # The collection IK adds L_ee/R_ee 0.05 m along the wrist-yaw X axis.
        transform = transform @ self._transform(np.eye(3), np.array((0.05, 0.0, 0.0)))
        return np.concatenate(
            (transform[:3, 3], Rotation.from_matrix(transform[:3, :3]).as_euler("xyz"))
        ).astype(np.float32)

    def poses(self, arm_q: Any) -> tuple[np.ndarray, np.ndarray]:
        arm = _vector(arm_q, 14, "arm_q")
        return self._side_pose("left", arm[:7]), self._side_pose("right", arm[7:])


class G1DObservationBuilder:
    """Build the 77D order emitted by ``convert_g1d_to_lerobot.py``.

    G1-D LowState supplies body/arm joints.  Arm poses are reconstructed with
    the exact collection-time FK representation when callers omit them.
    """

    def __init__(self, pose_fk: G1DTrainingPoseFK | None = None) -> None:
        self.pose_fk = pose_fk or G1DTrainingPoseFK()

    def build_state(
        self,
        *,
        arm_q: Any,
        hand_q: Any,
        body_q: Any,
        left_arm_pose: Any | None = None,
        right_arm_pose: Any | None = None,
        torso_height: float = 0.0,
        torso_qvel: float = 0.0,
        chassis_qvel: Any | None = None,
    ) -> np.ndarray:
        arm = _vector(arm_q, 14, "arm_q")
        hands = _vector(hand_q, 12, "hand_q")
        body = _vector(body_q, 35, "body_q")
        if (left_arm_pose is None) != (right_arm_pose is None):
            raise ValueError("left_arm_pose and right_arm_pose must be supplied together")
        if left_arm_pose is None:
            left_pose, right_pose = self.pose_fk.poses(arm)
        else:
            left_pose = _vector(left_arm_pose, 6, "left_arm_pose")
            right_pose = _vector(right_arm_pose, 6, "right_arm_pose")
        chassis = _vector(np.zeros(2) if chassis_qvel is None else chassis_qvel, 2, "chassis_qvel")
        scalar = _vector((torso_height, torso_qvel), 2, "torso")
        state = np.concatenate((arm, left_pose, right_pose, hands, body, scalar, chassis)).astype(np.float32)
        if state.shape != (STATE_DIM,):
            raise AssertionError(f"internal G1-D state contract error: {state.shape}")
        return state

    @staticmethod
    def image_to_rgb(image: np.ndarray) -> np.ndarray:
        """Convert official ImageClient BGR images to contiguous RGB uint8."""
        value = np.asarray(image)
        if value.ndim != 3 or value.shape[2] != 3:
            raise ValueError(f"camera image must be HxWx3, got {value.shape}")
        if value.dtype != np.uint8:
            raise ValueError(f"camera image must be uint8, got {value.dtype}")
        return np.ascontiguousarray(value[..., ::-1])

    def build_images_from_client(
        self,
        image_client: Any,
        camera_config: Mapping[str, Any],
        *,
        timeout: float = 5.0,
        required_camera_keys: tuple[str, ...] | None = None,
    ) -> dict[str, np.ndarray]:
        """Use Unitree's ImageClient framing while exposing dataset camera names."""
        timeout = float(timeout)
        if not np.isfinite(timeout) or timeout <= 0:
            raise ValueError("camera timeout must be positive and finite")
        ordered_required = CAMERA_KEYS if required_camera_keys is None else tuple(required_camera_keys)
        if not ordered_required or len(set(ordered_required)) != len(ordered_required):
            raise ValueError("required camera keys must be non-empty and unique")
        unknown = set(ordered_required).difference(CAMERA_KEYS)
        if unknown:
            raise ValueError(f"unknown required camera keys: {sorted(unknown)}")
        deadline = time.monotonic() + timeout
        images: dict[str, np.ndarray] = {}
        required = set(ordered_required)
        while not required.issubset(images):
            missing_head = required.intersection(("head_left", "head_right")).difference(images)
            if missing_head:
                head = image_client.get_head_frame()
                head_bgr = None if head is None else getattr(head, "bgr", None)
                if head_bgr is not None:
                    bgr = np.asarray(head_bgr)
                    if bgr.ndim == 3 and bgr.shape[2] == 3:
                        midpoint = bgr.shape[1] // 2
                        if midpoint > 0:
                            images["head_left"] = self.image_to_rgb(bgr[:, :midpoint])
                            images["head_right"] = self.image_to_rgb(bgr[:, midpoint:])
            for name, getter in (
                ("left_wrist", image_client.get_left_wrist_frame),
                ("right_wrist", image_client.get_right_wrist_frame),
            ):
                if name not in required or name in images:
                    continue
                frame = getter()
                frame_bgr = None if frame is None else getattr(frame, "bgr", None)
                if frame_bgr is not None:
                    bgr = np.asarray(frame_bgr)
                    if bgr.ndim == 3 and bgr.shape[2] == 3:
                        images[name] = self.image_to_rgb(bgr)
            if required.issubset(images):
                break
            if time.monotonic() >= deadline:
                missing = [key for key in ordered_required if key not in images]
                raise TimeoutError(f"official ImageClient timed out waiting for BGR frames: {missing}")
            time.sleep(0.01)
        if not required.issubset(images):
            raise AssertionError("camera contract order changed")
        return {key: images[key] for key in ordered_required}


def split_action(action: Any) -> dict[str, np.ndarray]:
    """Validate and route a model action without transforming any values."""
    values = _vector(action, ACTION_DIM, "action")
    return {
        "arms": values[ARM_SLICE].copy(),
        "left_hand": values[LEFT_HAND_SLICE].copy(),
        "right_hand": values[RIGHT_HAND_SLICE].copy(),
        "eef_record_only": values[14:26].copy(),
        "base_record_only": values[38:44].copy(),
    }
