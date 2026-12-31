"""Small ABI-neutral, locally locked mmap between control and robot I/O."""
import fcntl
import mmap
import os
from pathlib import Path
import numpy as np

STATE_TIME,HAND_TIME,IO_TIME,IO_STATUS,AUTHORIZED=range(5)
ACTION_TIME,ACTION_ENABLED,WORKER_TIME,WORKER_STATUS,PHASE=range(5,10)
CONTROL_SEQ,SINK_SEQ,SOURCE_FRAME,END_PHASE,STOP,OUTPUT_COUNT,REQUEST_ID=range(10,17)
VERSION=19
STATE=slice(20,97);ACTION=slice(97,141);SIZE=141

def pin_role(role):
    """Local process affinity; does not claim exclusive CPUs or hard realtime."""
    available=sorted(os.sched_getaffinity(0))
    if len(available)>=4:
        os.environ.setdefault('G1D_TRACE_CPU',str(available[-3]))
        chosen={available[-1]} if role=='control' else {available[-2]} if role=='io' else set(available[:-2])
        os.sched_setaffinity(0,chosen)
    return sorted(os.sched_getaffinity(0))

def pin_client_threads_after_spawn(available):
    """Keep decoder/preprocessing threads off the four child-role CPUs.

    Call only after children spawn, so their role affinity uses the original
    CPU set. Future client threads inherit this mask; existing threads need
    their own Linux affinity update. This is scheduling isolation, not RT.
    """
    available=sorted(available)
    chosen=set(available[:-4]) if len(available)>=5 else set(available)
    for thread in os.listdir('/proc/self/task'):
        try:os.sched_setaffinity(int(thread),chosen)
        except ProcessLookupError:pass
    return sorted(chosen)

def restore_client_threads(available):
    for thread in os.listdir('/proc/self/task'):
        try:os.sched_setaffinity(int(thread),set(available))
        except ProcessLookupError:pass

def runtime_fingerprint(config):
    import hashlib
    h=hashlib.sha256();root=Path(__file__).parent
    for name in ('runtime_bus.py','runtime_recorder.py','model_connection.py','cartesian_worker.py','cartesian_io.py','cartesian_runtime.py','cartesian_client.py','cartesian_server.py','cartesian_policy.py','ee_controller.py','ee_trajectory_filter.py','unitree_ik_controller.py'):
        h.update((root/name).read_bytes())
    h.update(Path(config).read_bytes());return h.hexdigest()


class Bus:
    def __init__(self,path,*,create=False):
        self.path=Path(path)
        flags=os.O_RDWR|(os.O_CREAT|os.O_EXCL if create else 0)
        self.fd=os.open(self.path,flags,0o600)
        if create:os.ftruncate(self.fd,SIZE*8)
        if os.fstat(self.fd).st_size!=SIZE*8:raise ValueError('wrong runtime bus size')
        self.map=mmap.mmap(self.fd,SIZE*8)
        self.array=np.ndarray((SIZE,),dtype=np.float64,buffer=self.map)
        if create:
            self.array[:]=0;self.array[VERSION]=1;self.array[END_PHASE]=-1;self.array[REQUEST_ID]=-1
        elif self.array[VERSION]!=1:raise ValueError('wrong runtime bus version')

    def _lock(self):fcntl.flock(self.fd,fcntl.LOCK_EX|fcntl.LOCK_NB)

    def read(self):
        self._lock()
        try:return self.array.copy()
        finally:fcntl.flock(self.fd,fcntl.LOCK_UN)

    def update(self,updates):
        values=[(key,np.asarray(value,dtype=float)) for key,value in updates]
        for key,value in values:
            if not np.isfinite(value).all():raise ValueError('nonfinite shared data')
            if value.shape!=self.array[key].shape:raise ValueError('shared field shape mismatch')
        self._lock()
        try:
            # Each producer writes only its owned fields; reads never see a
            # partially updated state/command. No blocking lock in 200Hz code.
            for key,value in values:self.array[key]=value
        finally:fcntl.flock(self.fd,fcntl.LOCK_UN)

    def close(self):
        del self.array;self.map.close();os.close(self.fd)
