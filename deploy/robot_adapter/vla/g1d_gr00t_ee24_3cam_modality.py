"""Independent EE24 task; source derived poses are xyz+rotvec, not Euler."""
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

KEYS = ['left_arm_pose.qpos', 'right_arm_pose.qpos', 'left_ee.qpos', 'right_ee.qpos']
register_modality_config({
    'video': ModalityConfig(delta_indices=[0], modality_keys=['head_left', 'left_wrist', 'right_wrist']),
    'state': ModalityConfig(delta_indices=[0], modality_keys=KEYS),
    'action': ModalityConfig(delta_indices=list(range(30)), modality_keys=KEYS,
        action_configs=[
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.EEF,
                         format=ActionFormat.XYZ_ROTVEC, state_key=key) for key in KEYS[:2]
        ] + [ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF,
                         format=ActionFormat.DEFAULT) for _ in KEYS[2:]]),
    'language': ModalityConfig(delta_indices=[0], modality_keys=['annotation.human.task_description']),
}, EmbodimentTag.NEW_EMBODIMENT)
