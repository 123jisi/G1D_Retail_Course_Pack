"""127D tactile-aware G1-D modality for GR00T N1.7 with three cameras.

The raw dataset remains unchanged.  ``head_right`` is intentionally excluded
from policy video input; tactile and numerical state/action contracts match
the four-camera tactile modality exactly.
"""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig


VIDEO_KEYS = ["head_left", "left_wrist", "right_wrist"]
STATE_KEYS = [
    "left_arm.qpos", "right_arm.qpos", "left_arm_pose.qpos", "right_arm_pose.qpos",
    "left_ee.qpos", "right_ee.qpos", "body.qpos", "tactile.compact",
]
STATE_WIDTHS = (7, 7, 6, 6, 6, 6, 35, 54)
ACTION_KEYS = [
    "left_arm.qpos", "right_arm.qpos", "left_arm_pose.qpos", "right_arm_pose.qpos",
    "left_ee.qpos", "right_ee.qpos", "body.qpos", "torso.qvel", "chassis.qvel",
]
ACTION_WIDTHS = (7, 7, 6, 6, 6, 6, 3, 1, 2)

if sum(STATE_WIDTHS) != 127 or sum(ACTION_WIDTHS) != 44:
    raise AssertionError("G1-D tactile modality dimensions changed")

register_modality_config(
    {
        "video": ModalityConfig(delta_indices=[0], modality_keys=VIDEO_KEYS),
        "state": ModalityConfig(delta_indices=[0], modality_keys=STATE_KEYS),
        "action": ModalityConfig(
            delta_indices=list(range(16)),
            modality_keys=ACTION_KEYS,
            action_configs=[
                ActionConfig(
                    rep=ActionRepresentation.ABSOLUTE,
                    type=ActionType.NON_EEF,
                    format=ActionFormat.DEFAULT,
                )
                for _ in ACTION_KEYS
            ],
        ),
        "language": ModalityConfig(
            delta_indices=[0], modality_keys=["annotation.human.task_description"]
        ),
    },
    EmbodimentTag.NEW_EMBODIMENT,
)
