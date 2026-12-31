"""G1-D continuous Cartesian trajectory controller. No DDS/network imports.

Targets live in torso_link, rotations are matrices/quaternions, units m/rad/s.
The recorded virtual-pelvis frame is converted explicitly at the boundary.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from xml.etree import ElementTree
import time
import os
import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

ADAPTER=Path(os.environ.get('PI05_ADAPTER_ROOT', str(Path(__file__).resolve().parents[1]/'robot_adapter')))
SIDES=('left','right')
SUFFIXES=('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')
JOINT_NAMES=tuple(f'{side}_{suffix}_joint' for side in SIDES for suffix in SUFFIXES)
PROTOCOL='g1d-cartesian-trajectory-v1'


def vector(value,shape,label):
    a=np.asarray(value,dtype=np.float64)
    if a.shape!=shape or not np.isfinite(a).all():raise ValueError(f'{label} must be finite {shape}')
    return a


def transform(rotation,position):
    t=np.eye(4);t[:3,:3]=rotation;t[:3,3]=position
    return t


def valid_poses(value):
    a=vector(value,(2,4,4),'torso poses')
    if not np.allclose(a[:,3,:],(0,0,0,1),atol=1e-9):raise ValueError('invalid homogeneous pose')
    r=a[:,:3,:3]
    if not np.allclose(np.swapaxes(r,-1,-2)@r,np.eye(3),atol=1e-7) or np.any(abs(np.linalg.det(r)-1)>1e-7):
        raise ValueError('rotation must belong to SO(3)')
    return a


def valid_pose_sequence(value):
    a=np.asarray(value,dtype=np.float64)
    if a.ndim!=4 or a.shape[1:]!=(2,4,4) or len(a)<1 or not np.isfinite(a).all():raise ValueError('invalid trajectory poses')
    if not np.allclose(a[:,:,3,:],(0,0,0,1),atol=1e-9):raise ValueError('invalid homogeneous pose')
    r=a[:,:,:3,:3]
    if not np.allclose(np.swapaxes(r,-1,-2)@r,np.eye(3),atol=1e-7) or np.any(abs(np.linalg.det(r)-1)>1e-7):
        raise ValueError('rotation must belong to SO(3)')
    return a


def rotation_error(desired,actual):
    """Spatial rotation error, matching the spatial geometric Jacobian."""
    return Rotation.from_matrix(desired@actual.T).as_rotvec()


class G1DKinematics:
    """Analytic 7-axis FK/Jacobian from the actual G1-D arm URDF."""
    def __init__(self,urdf=None,training_urdf=None,tool_offset_m=(.05,0,0)):
        self.urdf=Path(urdf or os.environ.get('PI05_ROBOT_URDF') or Path(__file__).resolve().parents[1]/'assets/g1_d.urdf')
        self.training_urdf=Path(training_urdf or os.environ.get('PI05_TRAINING_URDF') or Path(__file__).resolve().parents[1]/'assets/training_g1.urdf')
        self.tool_offset=vector(tool_offset_m,(3,),'tool offset')
        self.joints=self._read(self.urdf)
        training=self._read(self.training_urdf)
        self.chains={};self.lower=[];self.upper=[];self.geometry_checks=[]
        for side in SIDES:
            chain=self._chain(self.joints,f'{side}_wrist_yaw_link','torso_link')
            if tuple(j['name'] for j in chain)!=tuple(f'{side}_{s}_joint' for s in SUFFIXES):
                raise ValueError('unexpected G1-D arm chain')
            self.chains[side]=chain
            for j in chain:
                old=training[j['name']]
                identical=all(np.allclose(j[k],old[k],atol=1e-10,rtol=0) for k in ('origin','axis','limits'))
                if not identical:raise ValueError(f'training/G1-D arm geometry differs: {j["name"]}')
                self.geometry_checks.append(j['name'])
                self.lower.append(j['limits'][0]);self.upper.append(j['limits'][1])
        self.lower=np.asarray(self.lower);self.upper=np.asarray(self.upper)
        # Collection locked all joints between pelvis and torso at zero.
        prefix=self._chain(training,'torso_link','pelvis')
        self.training_from_torso=np.eye(4)
        for j in prefix:self.training_from_torso=self.training_from_torso@j['origin']
        self.torso_from_training=np.linalg.inv(self.training_from_torso)

    @staticmethod
    def _read(path):
        result={}
        for j in ElementTree.parse(path).getroot().findall('joint'):
            o=j.find('origin');a=j.find('axis');l=j.find('limit')
            xyz=np.fromstring(o.get('xyz','0 0 0') if o is not None else '0 0 0',sep=' ')
            rpy=np.fromstring(o.get('rpy','0 0 0') if o is not None else '0 0 0',sep=' ')
            axis=np.fromstring(a.get('xyz','1 0 0') if a is not None else '1 0 0',sep=' ')
            if j.get('type') in ('revolute','continuous'):
                axis=axis/np.linalg.norm(axis)
            result[j.get('name')]=dict(name=j.get('name'),kind=j.get('type'),parent=j.find('parent').get('link'),
                child=j.find('child').get('link'),origin=transform(Rotation.from_euler('xyz',rpy).as_matrix(),xyz),
                axis=axis,limits=np.array([float(l.get('lower','-inf')),float(l.get('upper','inf'))]) if l is not None else None)
        return result

    @staticmethod
    def _chain(joints,tip,root):
        children={j['child']:j for j in joints.values()};chain=[]
        while tip!=root:
            if tip not in children:raise ValueError(f'cannot find chain to {root}')
            j=children[tip];chain.append(j);tip=j['parent']
        return tuple(reversed(chain))

    def pose_jacobian(self,side,q):
        q=vector(q,(7,),'arm state');t=np.eye(4);origins=[];axes=[]
        for angle,j in zip(q,self.chains[side],strict=True):
            t=t@j['origin'];origins.append(t[:3,3].copy());axes.append(t[:3,:3]@j['axis'])
            t=t@transform(Rotation.from_rotvec(j['axis']*angle).as_matrix(),np.zeros(3))
        t=t@transform(np.eye(3),self.tool_offset)
        angular=np.asarray(axes).T
        linear=np.cross(np.asarray(axes),t[:3,3]-np.asarray(origins)).T
        return t,np.vstack((linear,angular))

    def poses(self,q14):
        q=vector(q14,(14,),'joint state')
        return np.array([self.pose_jacobian(side,q[i*7:(i+1)*7])[0] for i,side in enumerate(SIDES)])

    def training_poses(self,q14):return self.training_from_torso@self.poses(q14)

    def recorded_to_torso(self,raw44):
        raw=np.asarray(raw44,float)
        if raw.ndim!=2 or raw.shape[1]!=44 or not np.isfinite(raw).all():raise ValueError('expected finite Hx44 recording')
        poses=np.tile(np.eye(4),(len(raw),2,1,1))
        for i in range(2):
            pose=raw[:,14+6*i:20+6*i]
            poses[:,i,:3,3]=pose[:,:3];poses[:,i,:3,:3]=Rotation.from_euler('xyz',pose[:,3:]).as_matrix()
        return self.torso_from_training@poses

    def ee24_to_torso(self,absolute24):
        a=np.asarray(absolute24,float)
        if a.ndim!=2 or a.shape[1]!=24 or not np.isfinite(a).all():raise ValueError('expected finite Hx24 xyz/rotvec/hands')
        poses=np.tile(np.eye(4),(len(a),2,1,1))
        for i in range(2):
            poses[:,i,:3,3]=a[:,6*i:6*i+3]
            poses[:,i,:3,:3]=Rotation.from_rotvec(a[:,6*i+3:6*i+6]).as_matrix()
        return self.torso_from_training@poses,a[:,12:24].copy()

    def relative24_to_torso(self,relative24,observed_q14):
        """Compose one measured anchor for the entire chunk, never accumulate."""
        a=np.asarray(relative24,float)
        if a.ndim!=2 or a.shape[1]!=24 or not np.isfinite(a).all():raise ValueError('invalid relative EE24')
        anchors=self.poses(observed_q14);poses=np.tile(np.eye(4),(len(a),2,1,1))
        for i in range(2):
            poses[:,i,:3,3]=a[:,6*i:6*i+3]
            poses[:,i,:3,:3]=Rotation.from_rotvec(a[:,6*i+3:6*i+6]).as_matrix()
            poses[:,i]=anchors[i]@poses[:,i]
        return poses,a[:,12:24].copy()

    def wbc_targets_to_torso(self,payload,*,input_frame,held_hands12=None):
        """Official xyz/rpy target keys + explicit Revo2 extension.

        Frame is mandatory: an official G1 payload is not implicitly a G1-D
        world frame. Dex1 scalar grippers cannot be guessed into six hand axes.
        """
        if input_frame not in ('training_pelvis','torso_link'):raise ValueError('unsupported explicit WBC input frame')
        arms=[];hands=[]
        for side in SIDES:
            pose=np.asarray(payload[f'action.{side}_ee_rpy'],float)
            if pose.ndim==3 and pose.shape[0]==1:pose=pose[0]
            if pose.ndim!=2 or pose.shape[1]!=6 or len(pose)<1 or not np.isfinite(pose).all():
                raise ValueError('invalid official xyz/rpy chunk')
            arms.append(pose)
            key=f'action.{side}_hand6'
            if key in payload:
                hand=np.asarray(payload[key],float)
                if hand.ndim==3 and hand.shape[0]==1:hand=hand[0]
                if hand.shape!=(len(pose),6) or not np.isfinite(hand).all():raise ValueError('invalid Revo2 extension')
                hands.append(hand)
        if len(arms[0])!=len(arms[1]):raise ValueError('left/right chunk lengths differ')
        n=len(arms[0]);poses=np.tile(np.eye(4),(n,2,1,1))
        for i,arm in enumerate(arms):
            poses[:,i,:3,3]=arm[:,:3];poses[:,i,:3,:3]=Rotation.from_euler('xyz',arm[:,3:]).as_matrix()
        if len(hands)==2:hand12=np.concatenate(hands,axis=1)
        elif len(hands)==0 and held_hands12 is not None:
            hand12=np.tile(vector(held_hands12,(12,),'explicit held hands'),(n,1))
        else:raise ValueError('provide both Revo2 hand6 chunks or explicit held_hands12')
        if np.any(hand12<0) or np.any(hand12>1):raise ValueError('Revo2 target outside 0..1')
        return (self.torso_from_training@poses if input_frame=='training_pelvis' else poses),hand12


class CartesianChunk:
    """Timed absolute poses with source-frame hand hold and bounded blending."""
    def __init__(self,poses,hands,*,start_time,source_hz=30.,previous_pose=None,blend_seconds=.04):
        self.poses=np.asarray(poses,float).copy();self.hands=np.asarray(hands,float).copy()
        valid_pose_sequence(self.poses)
        if self.hands.shape!=(len(self.poses),12) or not np.isfinite(self.hands).all():raise ValueError('invalid hand trajectory')
        if np.any(self.hands<0) or np.any(self.hands>1):raise ValueError('hand target outside 0..1')
        if not np.isfinite([start_time,source_hz,blend_seconds]).all() or source_hz<=0 or blend_seconds<0:
            raise ValueError('invalid trajectory clock')
        self.start=float(start_time);self.hz=float(source_hz);self.duration=len(self.poses)/self.hz
        self.previous=None if previous_pose is None else valid_poses(previous_pose).copy()
        self.blend=min(float(blend_seconds),self.duration)
        self.rotations=Rotation.from_matrix(self.poses[:,:,:3,:3].reshape(-1,3,3)).as_quat().reshape(-1,2,4)

    def _pose(self,now):
        local=max(0.,float(now)-self.start);x=min(local*self.hz,len(self.poses)-1)
        i=int(np.floor(x));j=min(i+1,len(self.poses)-1);alpha=x-i
        result=self.poses[i].copy();result[:,:3,3]=(1-alpha)*self.poses[i,:,:3,3]+alpha*self.poses[j,:,:3,3]
        for side in range(2):
            delta=rotation_error(self.poses[j,side,:3,:3],self.poses[i,side,:3,:3])
            result[side,:3,:3]=Rotation.from_rotvec(alpha*delta).as_matrix()@self.poses[i,side,:3,:3]
        if self.previous is not None and self.blend>0 and local<self.blend:
            z=local/self.blend;weight=10*z**3-15*z**4+6*z**5
            result[:,:3,3]=(1-weight)*self.previous[:,:3,3]+weight*result[:,:3,3]
            for side in range(2):
                delta=rotation_error(result[side,:3,:3],self.previous[side,:3,:3])
                result[side,:3,:3]=Rotation.from_rotvec(weight*delta).as_matrix()@self.previous[side,:3,:3]
        return result

    def sample(self,now):
        if not np.isfinite(now) or now<self.start-1e-9:raise ValueError('trajectory sampled before start')
        pose=self._pose(now);epsilon=1e-5
        # Forward derivative follows the same interpolation and SO(3) branch.
        following=self._pose(now+epsilon)
        twist=np.zeros((2,6));twist[:,:3]=(following[:,:3,3]-pose[:,:3,3])/epsilon
        for i in range(2):twist[i,3:]=rotation_error(following[i,:3,:3],pose[i,:3,:3])/epsilon
        index=min(int(np.floor(max(0.,now-self.start)*self.hz+1e-8)),len(self.hands)-1)
        return pose,twist,self.hands[index].copy()


@dataclass(frozen=True)
class ControllerConfig:
    frequency_hz:float=200.
    max_velocity_rad_s:float=1.
    max_acceleration_rad_s2:float=8.
    position_gain:float=18.
    rotation_gain:float=12.
    rotation_scale_m:float=.3
    damping:float=.01
    velocity_continuity_weight:float=1e-4
    posture_gain:float=.5
    elbow_weight:float=4.
    other_posture_weight:float=.1
    blend_seconds:float=.04
    command_lead_limit_rad:float=.08
    position_warning_m:float=.02
    rotation_warning_rad:float=.1
    max_tick_gap_seconds:float=.05
    trajectory_smoothing:float=0.
    smooth_interpolation:bool=False
    command_space_tracking:bool=False
    reference_preview_seconds:float=0.
    measured_correction_gain:float=0.
    streaming_velocity_continuity:bool=False
    cartesian_feedforward_scale:float=1.
    streaming_max_blend_seconds:float=0.
    nullspace_posture_weight:float=0.
    # Explicit opt-in; legacy Unitree and QP entry points retain their behavior.
    unitree_joint_smoothing:bool=False
    unitree_reference_frequency_hz:float=10.
    unitree_tracking_gain:float=20.
    unitree_feedforward_scale:float=.5
    unitree_velocity_filter_seconds:float=.01

    def __post_init__(self):
        vals=asdict(self)
        optional=('blend_seconds','trajectory_smoothing','smooth_interpolation','command_space_tracking',
                  'reference_preview_seconds','measured_correction_gain','streaming_velocity_continuity','cartesian_feedforward_scale','streaming_max_blend_seconds','nullspace_posture_weight',
                  'unitree_joint_smoothing','unitree_feedforward_scale','unitree_velocity_filter_seconds')
        if not np.isfinite(list(vals.values())).all() or any(v<=0 for k,v in vals.items() if k not in optional) or any(vals[k]<0 for k in optional):
            raise ValueError('invalid controller config')
        if self.max_velocity_rad_s>1.:raise ValueError('controller exceeds current official bridge 1 rad/s configuration')
        if self.cartesian_feedforward_scale>1.:raise ValueError('feedforward scale must be in 0..1')
        if self.unitree_feedforward_scale>1.:raise ValueError('Unitree feedforward scale must be in 0..1')
        if self.streaming_max_blend_seconds and self.streaming_max_blend_seconds<self.blend_seconds:
            raise ValueError('streaming maximum blend must cover the minimum blend')


class _ArmQP:
    def __init__(self):
        import osqp
        self.rows=np.array([i for j in range(7) for i in range(j+1)])
        self.cols=np.array([j for j in range(7) for i in range(j+1)])
        p=sparse.csc_matrix((np.ones(len(self.rows)),(self.rows,self.cols)),shape=(7,7))
        p.data[:]=np.eye(7)[self.rows,self.cols]
        self.solver=osqp.OSQP()
        self.solver.setup(P=p,q=np.zeros(7),A=sparse.eye(7,format='csc'),l=-np.ones(7),u=np.ones(7),
            verbose=False,eps_abs=1e-7,eps_rel=1e-7,max_iter=2000,polishing=False,warm_starting=True,
            adaptive_rho_interval=25,rho=.01)

    def solve(self,h,g,lower,upper):
        if np.any(lower>upper+1e-10):raise RuntimeError('infeasible control bounds')
        upper=np.maximum(upper,lower)
        self.solver.update(Px=h[self.rows,self.cols],q=g,l=lower,u=upper)
        result=self.solver.solve(raise_error=False)
        if result.info.status_val not in (1,2) or result.x is None or not np.isfinite(result.x).all():
            raise RuntimeError(f'Cartesian QP error: {result.info.status}')
        violation=max(float(np.max(lower-result.x)),float(np.max(result.x-upper)),0.)
        if violation>2e-5:raise RuntimeError(f'Cartesian QP constraint error {violation}')
        return np.clip(result.x,lower,upper),result.info.status,result.info.iter


class G1DEndEffectorController:
    """Continuous command state + measured-state Cartesian feedback, no publisher."""
    def __init__(self,config=None,kinematics=None):
        self.config=config or ControllerConfig();self.kinematics=kinematics or G1DKinematics()
        self.solvers=[_ArmQP(),_ArmQP()];self.initial=None;self.command=None;self.velocity=None
        self.last_time=None;self.chunk=None;self.last_reference=None;self.last_trajectory_time=None

    def reset(self,measured_q14,*,now=0.):
        q=vector(measured_q14,(14,),'measured joint state')
        if not np.isfinite(now):raise ValueError('invalid clock')
        if np.any(q<self.kinematics.lower-1e-6) or np.any(q>self.kinematics.upper+1e-6):raise ValueError('measured joints outside URDF bounds')
        self.command=np.clip(q,self.kinematics.lower,self.kinematics.upper)
        self.initial=self.command.copy();self.velocity=np.zeros(14);self.last_time=float(now)
        self.chunk=None;self.last_reference=self.kinematics.poses(q);self.last_trajectory_time=None
        for solver in self.solvers:solver.solver.warm_start(x=np.zeros(7),y=np.zeros(7))

    def submit(self,poses,hands,*,now,source_hz=30.,blend=True,trajectory_time=None):
        if self.initial is None:raise RuntimeError('reset controller before submitting')
        if not np.isfinite(now) or now<self.last_time-1e-9:raise ValueError('nonmonotonic submit clock')
        target_clock=now if trajectory_time is None else float(trajectory_time)
        if not np.isfinite(target_clock):raise ValueError('invalid trajectory clock')
        previous=self.last_reference if self.chunk is None else self.chunk.sample(target_clock)[0]
        incoming=valid_poses(np.asarray(poses)[0])
        continuous=(np.linalg.norm(incoming[:,:3,3]-previous[:,:3,3],axis=1).max()<1e-4 and
                    max(np.linalg.norm(rotation_error(incoming[i,:3,:3],previous[i,:3,:3])) for i in range(2))<1e-3)
        chunk_type=CartesianChunk
        if self.config.smooth_interpolation or self.config.trajectory_smoothing:
            from g1d.ee_trajectory_filter import SmoothCartesianChunk, smooth_predicted_poses
            if self.config.trajectory_smoothing:
                poses=smooth_predicted_poses(poses,strength=self.config.trajectory_smoothing)
            if self.config.smooth_interpolation:chunk_type=SmoothCartesianChunk
        self.chunk=chunk_type(poses,hands,start_time=target_clock,source_hz=source_hz,previous_pose=previous,
                                  blend_seconds=self.config.blend_seconds if blend and not continuous else 0.)

    def submit_relative24(self,relative24,observed_q14,*,now,source_hz=30.,trajectory_time=None):
        poses,hands=self.kinematics.relative24_to_torso(relative24,observed_q14)
        self.submit(poses,hands,now=now,source_hz=source_hz,trajectory_time=trajectory_time)

    def submit_wbc_targets(self,payload,*,input_frame,now,source_hz=30.,held_hands12=None,trajectory_time=None):
        poses,hands=self.kinematics.wbc_targets_to_torso(payload,input_frame=input_frame,held_hands12=held_hands12)
        self.submit(poses,hands,now=now,source_hz=source_hz,trajectory_time=trajectory_time)

    def suggested_trajectory_rate(self,measured_q14,*,trajectory_time,maximum_rate=1.,
                                  position_tolerance_m=.004,rotation_tolerance_rad=.035):
        """Causal pacing: preserve path when speed/singularity makes timing hard.

        Depends only on measured state and the currently accepted EE chunk.
        Returns a virtual-time rate, not a joint safety-limit override.
        """
        if self.chunk is None:raise RuntimeError('no trajectory to pace')
        if not np.isfinite(maximum_rate) or not 0<maximum_rate<=1:raise ValueError('invalid maximum trajectory rate')
        if not np.isfinite([position_tolerance_m,rotation_tolerance_rad]).all() or min(position_tolerance_m,rotation_tolerance_rad)<=0:
            raise ValueError('invalid governor tracking tolerances')
        q=vector(measured_q14,(14,),'measured state');target,twist,_=self.chunk.sample(trajectory_time)
        cfg=self.config;rate=maximum_rate
        weight=np.r_[np.ones(3),np.full(3,cfg.rotation_scale_m)]
        for i,side in enumerate(SIDES):
            actual,j=self.kinematics.pose_jacobian(side,q[i*7:(i+1)*7])
            position=np.linalg.norm(target[i,:3,3]-actual[:3,3])
            rotation=np.linalg.norm(rotation_error(target[i,:3,:3],actual[:3,:3]))
            tracking=min(1.,position_tolerance_m/max(position,1e-9),rotation_tolerance_rad/max(rotation,1e-9))**2
            jw=weight[:,None]*j
            feedforward=jw.T@np.linalg.solve(jw@jw.T+cfg.damping**2*np.eye(6),weight*twist[i])
            capacity=min(1.,.75*cfg.max_velocity_rad_s/max(np.max(abs(feedforward)),1e-9))
            rate=min(rate,capacity,tracking)
        # An unreachable target still advances very slowly and warns; it does
        # not make the complete episode hang forever in an offline test.
        return max(.01*maximum_rate,rate)

    def step(self,measured_q14,*,now,trajectory_time=None,trajectory_rate=1.):
        started=time.perf_counter();cfg=self.config;nominal_dt=1/cfg.frequency_hz
        if self.chunk is None:raise RuntimeError('no Cartesian trajectory submitted')
        if not np.isfinite(now) or now<=self.last_time:raise ValueError('nonmonotonic controller clock')
        dt=now-self.last_time
        if dt>cfg.max_tick_gap_seconds:raise RuntimeError('control feedback deadline exceeded')
        q=vector(measured_q14,(14,),'measured joint state');kin=self.kinematics
        if np.any(q<kin.lower-1e-6) or np.any(q>kin.upper+1e-6):raise ValueError('measured joints outside URDF bounds')
        target_clock=now if trajectory_time is None else float(trajectory_time)
        if self.last_trajectory_time is not None and target_clock<self.last_trajectory_time-1e-10:
            raise ValueError('trajectory clock moved backwards')
        if not np.isfinite(trajectory_rate) or not 0<=trajectory_rate<=1:raise ValueError('invalid trajectory rate')
        target,feedforward,hands=self.chunk.sample(target_clock);feedforward=feedforward*trajectory_rate
        control_target=target
        if cfg.reference_preview_seconds:
            control_target,preview_velocity,_=self.chunk.sample(target_clock+cfg.reference_preview_seconds*trajectory_rate)
            feedforward=preview_velocity*trajectory_rate
        feedforward=feedforward*cfg.cartesian_feedforward_scale
        velocities=[];errors=[];statuses=[];iterations=[]
        for index,side in enumerate(SIDES):
            sl=slice(index*7,(index+1)*7);actual,j=kin.pose_jacobian(side,q[sl])
            error=np.r_[target[index,:3,3]-actual[:3,3],rotation_error(target[index,:3,:3],actual[:3,:3])]
            control_pose=actual
            if cfg.command_space_tracking:control_pose,j=kin.pose_jacobian(side,self.command[sl])
            control_error=np.r_[control_target[index,:3,3]-control_pose[:3,3],
                                rotation_error(control_target[index,:3,:3],control_pose[:3,:3])]
            desired=feedforward[index]+np.r_[cfg.position_gain*control_error[:3],cfg.rotation_gain*control_error[3:]]
            if cfg.command_space_tracking and cfg.measured_correction_gain:
                desired+=cfg.measured_correction_gain*error
            weight=np.r_[np.ones(3),np.full(3,cfg.rotation_scale_m)]
            jw=weight[:,None]*j;desired=weight*desired
            # Exact SVD nullspace projection keeps posture preference secondary.
            _,s,vh=np.linalg.svd(jw,full_matrices=True)
            rank=int(np.sum(s>1e-5));null=vh[rank:].T;projector=null@null.T
            posture_weights=np.full(7,cfg.other_posture_weight);posture_weights[3]=cfg.elbow_weight
            preferred=projector@(-cfg.posture_gain*posture_weights*(q[sl]-self.initial[sl]))
            reg=cfg.damping**2;continuity=cfg.velocity_continuity_weight
            h=jw.T@jw+(reg+continuity)*np.eye(7)
            g=-jw.T@desired-reg*preferred-continuity*self.velocity[sl]
            if cfg.nullspace_posture_weight:
                # Explicit secondary velocity objective in J's exact nullspace.
                # The old damping-only preference can lose to velocity memory.
                h+=cfg.nullspace_posture_weight*projector
                g-=cfg.nullspace_posture_weight*preferred
            low=kin.lower[sl];high=kin.upper[sl];command=self.command[sl]
            # Braking bound includes this tick's displacement (discrete stopping).
            a=cfg.max_acceleration_rad_s2
            down=np.sqrt((a*dt)**2+2*a*np.maximum(command-low,0))-a*dt
            up=np.sqrt((a*dt)**2+2*a*np.maximum(high-command,0))-a*dt
            lower=np.maximum.reduce([np.full(7,-cfg.max_velocity_rad_s),self.velocity[sl]-a*dt,
                                      (low-command)/dt,-down])
            upper=np.minimum.reduce([np.full(7,cfg.max_velocity_rad_s),self.velocity[sl]+a*dt,
                                      (high-command)/dt,up])
            # Keep commanded position close to measured position. If lag is
            # already outside the envelope, recover without discontinuous reset.
            lead_low=(q[sl]-cfg.command_lead_limit_rad-command)/dt
            lead_high=(q[sl]+cfg.command_lead_limit_rad-command)/dt
            compatible=(lead_low<=upper)&(lead_high>=lower)
            lower=np.where(compatible,np.maximum(lower,lead_low),lower)
            upper=np.where(compatible,np.minimum(upper,lead_high),upper)
            velocity,status,count=self.solvers[index].solve(h,g,lower,upper)
            velocities.append(velocity);errors.append(error);statuses.append(status);iterations.append(count)
        velocity=np.concatenate(velocities);command=self.command+dt*velocity
        if np.any(command<kin.lower-1e-8) or np.any(command>kin.upper+1e-8):raise RuntimeError('integrated command out of bounds')
        command=np.clip(command,kin.lower,kin.upper)
        warnings=[];errors=np.asarray(errors)
        if abs(dt-nominal_dt)>nominal_dt*.25:warnings.append('control tick jitter; actual dt used')
        for i,side in enumerate(SIDES):
            if np.linalg.norm(errors[i,:3])>cfg.position_warning_m or np.linalg.norm(errors[i,3:])>cfg.rotation_warning_rad:
                warnings.append(f'{side} tracking residual exceeds tolerance')
            if statuses[i]!='solved':warnings.append(f'{side} QP {statuses[i]}')
        action=np.zeros(44);action[:14]=command;action[26:38]=hands
        self.command=command;self.velocity=velocity;self.last_time=float(now);self.last_reference=target
        self.last_trajectory_time=target_clock
        return action,dict(target_poses=target,measured_poses=kin.poses(q),error=errors,
            velocity=velocity.copy(),qp_status=statuses,qp_iterations=iterations,warnings=warnings,
            trajectory_time=target_clock,trajectory_rate=trajectory_rate,
            elapsed_seconds=time.perf_counter()-started)
