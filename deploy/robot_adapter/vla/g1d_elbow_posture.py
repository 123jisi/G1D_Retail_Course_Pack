"""Optional elbow-aware FK -> IK projection before an arm smoothing pipeline.

GR00T/pi0.5 predict joints, so their own FK defines the task-space target.
No demonstration actions, model pose slots, or future chunks are used.
This module does not publish commands or change any runtime defaults.
"""
from dataclasses import dataclass
from xml.etree import ElementTree
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from vla.g1d_observation_builder import ARM_JOINT_NAMES, G1DTrainingPoseFK


@dataclass(frozen=True)
class ElbowPostureConfig:
    elbow_regularization: float = .10
    other_regularization: float = .03
    rotation_cost_scale: float = .30
    position_tolerance_m: float = .01
    rotation_tolerance_rad: float = .10
    max_nfev: int = 50

    def __post_init__(self):
        values=[self.elbow_regularization,self.other_regularization,
                self.rotation_cost_scale,self.position_tolerance_m,self.rotation_tolerance_rad]
        if not np.isfinite(values).all() or min(values)<=0:
            raise ValueError('posture weights and pose tolerances must be finite and positive')
        if self.max_nfev<1 or int(self.max_nfev)!=self.max_nfev:
            raise ValueError('max_nfev must be a positive integer')


class G1DElbowPostureProjector:
    def __init__(self, config=None):
        self.config=config or ElbowPostureConfig()
        self.fk=G1DTrainingPoseFK()
        xml=ElementTree.parse(self.fk.urdf_path).getroot()
        limits={j.get('name'):(float(j.find('limit').get('lower')),
                              float(j.find('limit').get('upper')))
                for j in xml.findall('joint') if j.find('limit') is not None}
        self.bounds={side:np.array([limits[n] for n in names]).T
                     for side,names in ARM_JOINT_NAMES.items()}
        self.chains={side:[(j['name'],j['type'],self.fk._transform(
            Rotation.from_euler('xyz',j['rpy']).as_matrix(),j['xyz']),j['axis'])
            for j in chain] for side,chain in self.fk._chains.items()}

    def transform(self, side, q):
        values=dict(zip(ARM_JOINT_NAMES[side],q,strict=True))
        t=np.eye(4)
        for name,kind,origin,axis in self.chains[side]:
            t=t@origin
            if name in values:
                t=t@self.fk._transform(Rotation.from_rotvec(axis*values[name]).as_matrix(),np.zeros(3))
        return t@self.fk._transform(np.eye(3),np.array([.05,0.,0.]))

    def project_chunk(self, raw44, measured_arm14):
        """Seed from measured joints at replan, then the previous IK solution.

        Both-arm acceptance is framewise. An invalid proposal preserves that
        frame's original joints and records a fallback; it is never called a
        successful IK solution. Joint bounds of fallback targets are reported.
        Hand and auxiliary slots are passed through exactly.
        """
        raw=np.asarray(raw44,dtype=np.float64)
        measured=np.asarray(measured_arm14,dtype=np.float64)
        if raw.ndim!=2 or raw.shape[1]!=44 or not len(raw) or not np.isfinite(raw).all():
            raise ValueError('raw prediction must be a nonempty finite Hx44 chunk')
        if measured.shape!=(14,) or not np.isfinite(measured).all():
            raise ValueError('measured arm must be finite 14D')
        cfg=self.config
        proposal=raw.copy();residual=np.zeros((len(raw),2,2))
        targets=np.zeros((len(raw),2,4,4))
        for side_i,side in enumerate(('left','right')):
            sl=slice(side_i*7,(side_i+1)*7)
            low,high=self.bounds[side]
            seed=np.clip(measured[sl],low+1e-6,high-1e-6)
            penalty=np.full(7,cfg.other_regularization);penalty[3]=cfg.elbow_regularization
            for i,q in enumerate(raw[:,sl]):
                target=self.transform(side,q);targets[i,side_i]=target
                def error(x):
                    pose=self.transform(side,x)
                    return np.r_[pose[:3,3]-target[:3,3],
                        cfg.rotation_cost_scale*Rotation.from_matrix(target[:3,:3].T@pose[:3,:3]).as_rotvec(),
                        penalty*(x-seed)]
                result=least_squares(error,seed,bounds=(low,high),max_nfev=cfg.max_nfev,
                    ftol=1e-6,xtol=1e-6,gtol=1e-6)
                pose=self.transform(side,result.x)
                residual[i,side_i]=[np.linalg.norm(pose[:3,3]-target[:3,3]),
                    Rotation.from_matrix(target[:3,:3].T@pose[:3,:3]).magnitude()]
                proposal[i,sl]=result.x
                seed=result.x
        valid=(residual[:,:,0].max(1)<=cfg.position_tolerance_m)&(
               residual[:,:,1].max(1)<=cfg.rotation_tolerance_rad)
        output=proposal.copy();output[~valid,:14]=raw[~valid,:14]
        low=np.r_[self.bounds['left'][0],self.bounds['right'][0]]
        high=np.r_[self.bounds['left'][1],self.bounds['right'][1]]
        bounded=((output[:,:14]>=low)&(output[:,:14]<=high)).all(1)
        return output,dict(proposal_prediction=proposal,proposal_ik_residuals=residual,
            proposal_ik_valid=valid,fallback=~valid,raw_fk_targets=targets,
            accepted_joint_bounds_valid=bounded)
