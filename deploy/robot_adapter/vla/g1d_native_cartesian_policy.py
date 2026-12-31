"""Model-only EE24 adapters for the verified WLA native XR execution chain.

No IK, motor loop, DDS factory, or physical publisher is constructed here.
The observation FK and local SE(3) composition are shared with WLA.
"""

from pathlib import Path

import numpy as np
from g1d.ee_controller import PROTOCOL, G1DKinematics, vector
from scipy.spatial.transform import Rotation

from vla.g1d_ee_action import KEYS, relative_actions


class GrootSampler:
    returns_absolute = True

    def __init__(self, checkpoint):
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy

        self.policy = Gr00tPolicy(
            embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
            model_path=str(checkpoint),
            device="cuda",
        )
        cfg = self.policy.model.config
        if (
            tuple(cfg.temporal_action_indices) != tuple(range(12))
            or cfg.left_hand_action_start != 12
        ):
            raise ValueError(
                "EE24 checkpoint required; joint checkpoints cannot use this entrypoint"
            )
        self.policy.model.action_head.num_inference_timesteps = 4

    def __call__(self, obs):
        data = dict(
            video={k: np.asarray(v)[None, None] for k, v in obs["images"].items()},
            state={k: obs["state"][i * 6 : (i + 1) * 6][None, None] for i, k in enumerate(KEYS)},
            language={"annotation.human.task_description": [[obs["prompt"]]]},
        )
        action = self.policy.get_action(data)[0]
        values = []
        for key in KEYS:
            value = np.asarray(action[key])
            values.append(value[0] if value.ndim == 3 else value)
        # GR00T's official postprocessor has already restored absolute poses.
        return np.concatenate(values, axis=-1)


class Pi05Sampler:
    returns_absolute = False

    def __init__(self, checkpoint, config_name):
        from openpi.policies.policy_config import create_trained_policy
        from openpi.training.config import get_config

        config = get_config(config_name)
        if config.model.action_dim != 24 or config.model.action_horizon != 30:
            raise ValueError("EE24/H30 config required; joint checkpoints are incompatible")
        if (config.policy_metadata or {}).get("action_representation") != "relative_se3_ee24":
            raise ValueError("relative SE(3) EE24 metadata required")
        # Reject a joint checkpoint even when passed with an EE config.
        aligned = (config.policy_metadata or {}).get("action_definition") == "groot_g1d_ee24_v1_20261008"
        asset_id = config.data.assets.asset_id if aligned else "g1d_bread_box_train90_ee24"
        stats = Path(checkpoint) / "assets" / asset_id / "norm_stats.json"
        if not stats.is_file():
            raise ValueError("checkpoint lacks the EE24 training normalization asset")
        self.policy = create_trained_policy(config, checkpoint, sample_kwargs={"num_steps": 4})
        # New task adapter restores absolute targets before the shared runtime,
        # just as GR00T does. Legacy checkpoints retain their relative contract.
        self.returns_absolute = aligned

    def __call__(self, obs):
        return self.policy.infer(obs)["actions"]


class NativeCartesianPolicy:
    def __init__(self, model, checkpoint=None, *, config_name=None, sampler=None, kinematics=None):
        self.kinematics = kinematics or G1DKinematics()
        if sampler is None:
            if model == "groot":
                sampler = GrootSampler(checkpoint)
            elif model == "pi05":
                sampler = Pi05Sampler(checkpoint, config_name)
            else:
                raise ValueError("supported models: groot, pi05")
        self.sampler = sampler

    def infer(self, obs):
        state = vector(obs["state"], (77,), "observed raw77")
        if set(obs["images"]) != {"head_left", "left_wrist", "right_wrist"}:
            raise ValueError("three G1-D RGB cameras required")
        for key, image in obs["images"].items():
            value = np.asarray(image)
            if value.ndim != 3 or value.shape[-1] != 3 or value.dtype != np.uint8:
                raise ValueError(f"{key}: expected HWC uint8 RGB")
        # Never use raw77's potentially stale recorded EE slots as an anchor.
        poses = self.kinematics.training_poses(state[:14])
        anchor = np.concatenate(
            [np.r_[p[:3, 3], Rotation.from_matrix(p[:3, :3]).as_rotvec()] for p in poses]
            + [state[26:38]]
        )
        sampled = vector(
            self.sampler(
                dict(
                    state=anchor.astype(np.float32),
                    images=obs["images"],
                    prompt=obs["prompt"],
                )
            ),
            (30, 24),
            "physical EE24/H30",
        )
        relative = relative_actions(sampled, anchor) if self.sampler.returns_absolute else sampled
        targets, hands = self.kinematics.relative24_to_torso(relative, state[:14])
        clipped = np.clip(hands, 0, 1)
        count = int(np.count_nonzero(hands != clipped))
        warnings = [f"{count} predicted hand axes clipped to physical 0..1"] if count else []
        return dict(
            protocol=PROTOCOL,
            frame="torso_link",
            source_hz=30.0,
            action_horizon=30,
            execution_horizon=8,
            poses=targets,
            hands=clipped,
            relative_actions=relative,
            measured_arm14=state[:14].copy(),
            anchor24=anchor,
            warnings=warnings,
            hand_clip_count=count,
        )
