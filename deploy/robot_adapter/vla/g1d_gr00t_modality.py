"""NVIDIA GR00T modality config for the converted G1-D 77D/44D dataset.

Importing this module registers the custom ``NEW_EMBODIMENT`` configuration;
it is passed to both NVIDIA's statistics utility and finetune launcher.
"""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

STATE_KEYS = [
    "left_arm.qpos", "right_arm.qpos", "left_arm_pose.qpos", "right_arm_pose.qpos",
    "left_ee.qpos", "right_ee.qpos", "body.qpos", "torso.height", "torso.qvel", "chassis.qvel",
]
ACTION_KEYS = [
    "left_arm.qpos", "right_arm.qpos", "left_arm_pose.qpos", "right_arm_pose.qpos",
    "left_ee.qpos", "right_ee.qpos", "body.qpos", "torso.qvel", "chassis.qvel",
]

register_modality_config(
    {
        "video": ModalityConfig(delta_indices=[0], modality_keys=["head_left", "head_right", "left_wrist", "right_wrist"]),
        "state": ModalityConfig(delta_indices=[0], modality_keys=STATE_KEYS),
        "action": ModalityConfig(
            delta_indices=list(range(16)),
            modality_keys=ACTION_KEYS,
            # Dataset actions are already absolute physical targets.  Never
            # apply a second relative-to-absolute transform in deployment.
            action_configs=[ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT) for _ in ACTION_KEYS],
        ),
        "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
    },
    EmbodimentTag.NEW_EMBODIMENT,
)
