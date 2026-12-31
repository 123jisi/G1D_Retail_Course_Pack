"""EE24 policies exposing the original G1-D raw77 -> raw44 runtime boundary.

Every infer call keeps its own observed anchor/seed. No mutable cross-request
anchor is stored. Invalid IK is rejected by default; offline scoring opts out.
"""
from pathlib import Path
import sys
import numpy as np
from vla.g1d_ee_action import (KEYS, compact_recorded, absolute_actions,
                             relative_actions, G1DEndEffectorDecoder, validate)


class EE24Runtime:
    def __init__(self, sampler, *, sampler_returns_absolute=False):
        self.sampler=sampler
        self.sampler_returns_absolute=sampler_returns_absolute
        self.decoder=G1DEndEffectorDecoder()

    def infer(self, obs, execution_horizon=8, *, require_valid=True):
        raw_state=validate(obs['state'],77,'runtime raw77 state').copy()
        if raw_state.shape!=(77,):raise ValueError('runtime requires one raw77 observation')
        if set(obs['images'])!={'head_left','left_wrist','right_wrist'}:
            raise ValueError('runtime requires the three G1-D RGB images')
        for name,image in obs['images'].items():
            a=np.asarray(image)
            if a.ndim!=3 or a.shape[-1]!=3 or a.dtype!=np.uint8:
                raise ValueError(f'{name} must be HWC uint8 RGB')
        anchor=compact_recorded(raw_state,77)
        model_obs=dict(state=anchor.copy(),images=obs['images'],prompt=obs['prompt'])
        sampled=validate(self.sampler(model_obs),24,'physical EE24 policy output')
        if sampled.ndim!=2 or not 1<=execution_horizon<=len(sampled):
            raise ValueError('invalid policy output/runtime execution horizon')
        if self.sampler_returns_absolute:
            absolute=sampled[:execution_horizon].astype(np.float32)
            relative=relative_actions(absolute,anchor)
        else:
            relative=sampled[:execution_horizon].astype(np.float32)
            absolute=absolute_actions(relative,anchor)
        actions,diag=self.decoder.decode_absolute(absolute,raw_state[:14],require_valid=require_valid)
        return dict(actions=actions,relative_actions=relative,absolute_actions=absolute,
                    anchor24=anchor,measured_arm14=raw_state[:14],**diag)


class GrootEE24Policy(EE24Runtime):
    def __init__(self,checkpoint,denoising_steps=4):
        from gr00t.policy.gr00t_policy import Gr00tPolicy
        from gr00t.data.embodiment_tags import EmbodimentTag
        self.policy=Gr00tPolicy(embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
                               model_path=str(checkpoint),device='cuda')
        cfg=self.policy.model.config
        if tuple(cfg.temporal_action_indices)!=tuple(range(12)) or cfg.left_hand_action_start!=12:
            raise ValueError('this is not an EE24 checkpoint; joint checkpoints are incompatible')
        self.policy.model.action_head.num_inference_timesteps=denoising_steps
        super().__init__(self.sample,sampler_returns_absolute=True)

    def sample(self,obs):
        data=dict(video={k:np.asarray(v)[None,None] for k,v in obs['images'].items()},
            state={k:obs['state'][i*6:(i+1)*6][None,None] for i,k in enumerate(KEYS)},
            language={'annotation.human.task_description':[[obs['prompt']]]})
        action=self.policy.get_action(data)[0]
        result=[]
        for key in KEYS:
            a=np.asarray(action[key]);a=a[0] if a.ndim==3 else a
            result.append(a)
        return np.concatenate(result,axis=-1)


class Pi05EE24Policy(EE24Runtime):
    def __init__(self,checkpoint,denoising_steps=4):
        from openpi.training.config import get_config
        from openpi.policies.policy_config import create_trained_policy
        config=get_config('pi05_g1d_bread_box_ee24_full_temporal_6k')
        self.policy=create_trained_policy(config,checkpoint,
                    sample_kwargs={'num_steps':denoising_steps})
        super().__init__(lambda obs:self.policy.infer(obs)['actions'])


class WLAEE24Reference(EE24Runtime):
    def __init__(self,checkpoint,denoising_steps=4):
        root='/home/sl/groot/unifolm-wla'
        if root not in sys.path:sys.path.insert(0,root)
        from g1d.policy import Policy
        self.policy=Policy(checkpoint,denoising_steps=denoising_steps)
        # WLA's model needs the original recorded state, not compact rotvecs.
        super().__init__(lambda obs:None)

    def infer(self,obs,execution_horizon=8,*,require_valid=True):
        raw=validate(obs['state'],77,'WLA raw77 state')
        native=self.policy.predict(raw,obs['images'],obs['prompt'])
        physical=np.concatenate([native[:,0:6],native[:,13:19],native[:,7:13],native[:,20:26]],axis=-1)
        anchor=compact_recorded(raw,77);absolute=absolute_actions(physical[:execution_horizon],anchor)
        actions,diag=self.decoder.decode_absolute(absolute,raw[:14],require_valid=require_valid)
        return dict(actions=actions,relative_actions=physical[:execution_horizon],
                    absolute_actions=absolute,anchor24=anchor,measured_arm14=raw[:14],**diag)
