"""Smooth only the accepted predicted horizon, never future measurements.

No delayed queue and no joint-angle postfilter. SO(3) filtering uses local
relative rotation logs, avoiding Euler/rotvec branch averaging.
"""
import numpy as np
from functools import lru_cache
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, RotationSpline
from g1d.ee_controller import CartesianChunk, valid_pose_sequence, rotation_error


@lru_cache(maxsize=64)
def _regularization_weights(n,strength):
    d=np.diff(np.eye(n),n=2,axis=0)
    w=np.linalg.solve(np.eye(n)+strength*d.T@d,np.eye(n));w.setflags(write=False)
    return w


def smooth_predicted_poses(poses,*,strength=2.):
    """Second-difference regularization; affine XYZ paths are exact fixed points.

    Rotations use each sample as its own tangent origin. The smoothing weights
    never average absolute Euler or rotation-vector coordinates across pi.
    """
    p=np.asarray(poses,float).copy()
    valid_pose_sequence(p)
    if not np.isfinite(strength) or strength<0:raise ValueError('invalid smoothing strength')
    n=len(p)
    if n<3 or strength==0:return p
    weights=_regularization_weights(n,float(strength))
    result=p.copy();result[:,:,:3,3]=np.einsum('ij,jsk->isk',weights,p[:,:,:3,3])
    for side in range(2):
        rotations=p[:,side,:3,:3]
        relative=rotations[None,:,:,:]@np.swapaxes(rotations[:,None,:,:],-1,-2)
        tangent=Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec().reshape(n,n,3)
        correction=np.einsum('ij,ijk->ik',weights,tangent)
        result[:,side,:3,:3]=Rotation.from_rotvec(correction).as_matrix()@rotations
    return result


class SmoothCartesianChunk(CartesianChunk):
    """Shape-preserving XYZ and continuous angular-rate/acceleration rotations."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._knots=np.arange(len(self.poses))/self.hz
        self._xyz=None;self._so3=None
        if len(self.poses)>1:
            self._xyz=PchipInterpolator(self._knots,self.poses[:,:,:3,3],axis=0)
            self._so3=[RotationSpline(self._knots,Rotation.from_matrix(self.poses[:,s,:3,:3])) for s in range(2)]

    def _pose(self,now):
        if self._xyz is None:return super()._pose(now)
        local=max(0.,float(now)-self.start);t=min(local,self._knots[-1])
        result=self.poses[0].copy();result[:,:3,3]=self._xyz(t)
        for s in range(2):result[s,:3,:3]=self._so3[s](t).as_matrix()
        if self.previous is not None and self.blend>0 and local<self.blend:
            z=local/self.blend;weight=10*z**3-15*z**4+6*z**5
            result[:,:3,3]=(1-weight)*self.previous[:,:3,3]+weight*result[:,:3,3]
            for s in range(2):
                delta=rotation_error(result[s,:3,:3],self.previous[s,:3,:3])
                result[s,:3,:3]=Rotation.from_rotvec(weight*delta).as_matrix()@self.previous[s,:3,:3]
        return result
