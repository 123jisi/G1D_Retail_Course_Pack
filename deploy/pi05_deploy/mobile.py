"""SSH transport to the unchanged robot mobile/lift worker; no arm control."""
import json,os,subprocess,threading,time
from pathlib import Path
import numpy as np
from g1d.runtime_recorder import TraceRecorder
from g1d.ee_controller import vector

class Mobile:
    def __init__(self,output,*,read_only,authorized):
        self.read_only=read_only;self.authorized=authorized
        self.lock=threading.Lock();self.stop=threading.Event();self.ready=threading.Event()
        self.status={};self.received=0.;self.error=None;self.packet=None;self.sequence=0
        self.trace=TraceRecorder(output,'mobile_trace',('pc_monotonic_s','request_id','model_index','raw_model3','interface_target3','bridge_sent3','measured_vx_yaw_height','remote_monotonic_s','feedback_age_remote2','ipc_age_s','authorized'),batch_size=50)
        self.lift_enabled = os.environ.get('PI05_ENABLE_LIFT_CONTROL', '0') == '1'
        self.ipc_timeout_s = float(os.environ.get('PI05_MOBILE_IPC_TIMEOUT_S', '0.5'))
        command=os.environ.get('PI05_MOBILE_REMOTE_CMD') or 'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/unitree/miniconda3/envs/tv/bin/python -u /home/unitree/g1d_pi05_onboard/g1d_chassis_worker.py'
        if read_only:command+=' --read-only'
        ssh_host=os.environ.get('PI05_MOBILE_SSH_HOST','g1d-current')
        self.process=subprocess.Popen(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=5','-o','ServerAliveInterval=2','-o','ServerAliveCountMax=2',ssh_host,command],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env={k:v for k,v in os.environ.items() if k not in ('LD_LIBRARY_PATH','LD_PRELOAD')})
        self.reader=threading.Thread(target=self._read,daemon=True);self.reader.start()
        if not self.ready.wait(20):
            self.close();raise RuntimeError('Mobile worker did not become ready: '+str(self.error))
        deadline=time.monotonic()+10
        while True:
            if self.error: self.close();raise RuntimeError(self.error)
            with self.lock:good=self.status.get('fresh',False)
            if good:break
            if time.monotonic()>deadline:self.close();raise RuntimeError('No actual mobile/lift feedback')
            time.sleep(.02)
        self.writer=threading.Thread(target=self._run,daemon=True);self.writer.start()
    def _read(self):
        try:
            for line in self.process.stdout:
                if not line.startswith('AUX_JSON '):
                    print('[mobile] '+line.rstrip(),flush=True);continue
                item=json.loads(line[9:])
                if item['kind']=='ready':self.ready.set()
                elif item['kind']=='state':
                    with self.lock:self.status=item;self.received=time.monotonic()
                elif item['kind'] in ('warning','feedback_recovered'):
                    print('[mobile] '+item['kind'].upper()+': '+item['message'],flush=True)
                    self.trace.event(item['kind'],**{k:v for k,v in item.items() if k!='kind'})
                elif item['kind']=='error':self.error=item['error'];self.ready.set()
            if not self.stop.is_set():self.error=self.error or 'Mobile SSH stream closed'
        except Exception as e:self.error=repr(e);self.ready.set()
    def feedback(self):
        if self.error:raise RuntimeError('Mobile chain error: '+self.error)
        with self.lock:d=dict(self.status);received=self.received
        age=time.monotonic()-received
        if self.process.poll() is not None or age>self.ipc_timeout_s or not d.get('usable',d.get('fresh',False)):raise RuntimeError('Mobile/lift feedback stream lost: '+str(dict(ipc_age=age,ipc_timeout_s=self.ipc_timeout_s,status=d)))
        state=vector([d['chassis'][0],d['chassis'][1],d['height'][0]],(3,),'actual vx/yaw/height')
        return state,d,age
    def submit(self,packet):
        mobile=vector(packet['mobile'],(30,3),'H30 mobile')
        raw=vector(packet.get('raw_mobile',mobile),(30,3),'raw H30 mobile')
        with self.lock:self.packet=dict(packet,mobile=mobile.copy(),raw_mobile=raw.copy())
    def select(self,now):
        with self.lock:p=self.packet
        if p is None:return np.zeros(3),np.zeros(3),-1,-1
        index=max(0,int((now-p['observed_at'])*30))
        raw=p['raw_mobile'][min(index,29)]
        # Arm pose holds at the H30 end until the model watchdog; velocities never extend.
        target=p['mobile'][index] if index<30 else np.zeros(3)
        return raw,target,p['request_id'],index
    def _send(self,values):
        self.sequence+=1
        arr=np.asarray(values,dtype=float).copy()
        if not self.lift_enabled:
            arr[2]=0.0
        self.process.stdin.write(json.dumps(dict(op='command',sequence=self.sequence,values=arr.tolist()))+'\n');self.process.stdin.flush()
    def _run(self):
        try:
            while not self.stop.wait(.02):
                now=time.monotonic();feedback,d,age=self.feedback();raw,target,req,index=self.select(now)
                enabled=not self.read_only and self.authorized()
                if not self.read_only:self._send(target if enabled else np.zeros(3))
                self.trace.append((now,req,index,raw.copy(),(target if enabled else np.zeros(3)).copy(),np.asarray(d.get('sent',[0,0,0])),feedback,d['t'],[d['chassis_age_s'],d['height_age_s']],age,int(enabled)))
        except Exception as e:self.error=repr(e)
    def close(self):
        if self.stop.is_set():return
        self.stop.set()
        if hasattr(self,'writer'):self.writer.join(timeout=2)
        try:
            if self.process.poll() is None:
                if not self.read_only:self._send(np.zeros(3))
                self.process.stdin.write('{"op":"stop"}\n');self.process.stdin.flush();self.process.stdin.close()
                self.process.wait(timeout=5)
        except Exception:
            self.process.terminate()
            try:self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
        finally:self.trace.close()
