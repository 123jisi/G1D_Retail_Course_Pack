"""GR00T N1.7 modality for the G1-D bread+toy curriculum, using 3 cameras.

The policy receives the original G1-D 77D state and 44D absolute action
layout.  Only the video set differs from the legacy configuration:
``head_right`` is deliberately excluded, while ``head_left``, ``left_wrist``
and ``right_wrist`` remain in a stable, explicit order.
"""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig


# Keep the previously validated G1-D state/action layout unchanged.  This
# training job changes camera inputs only.
STATE_KEYS = [
    "left_arm.qpos", "right_arm.qpos", "left_arm_pose.qpos", "right_arm_pose.qpos",
    "left_ee.qpos", "right_ee.qpos", "body.qpos", "torso.height", "torso.qvel", "chassis.qvel",
]
ACTION_KEYS = [
    "left_arm.qpos", "right_arm.qpos", "left_arm_pose.qpos", "right_arm_pose.qpos",
    "left_ee.qpos", "right_ee.qpos", "body.qpos", "torso.qvel", "chassis.qvel",
]
VIDEO_KEYS = ["head_left", "left_wrist", "right_wrist"]


register_modality_config(
    {
        "video": ModalityConfig(delta_indices=[0], modality_keys=VIDEO_KEYS),
        "state": ModalityConfig(delta_indices=[0], modality_keys=STATE_KEYS),
        "action": ModalityConfig(
            delta_indices=list(range(16)),
            modality_keys=ACTION_KEYS,
            # Dataset actions are absolute physical targets.  Do not apply a
            # second relative-to-absolute transform at training or deployment.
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
