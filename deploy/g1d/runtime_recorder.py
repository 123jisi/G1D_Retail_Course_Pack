"""Background, bounded-memory trace recording, compatible with robot Python3.10."""
import json,os,queue,threading,time
from pathlib import Path
import numpy as np

class TraceRecorder:
    def __init__(self,output,name,keys,*,batch_size=200):
        self.output=Path(output);self.name=name;self.keys=tuple(keys);self.batch_size=batch_size
        self.directory=self.output/(name+'_chunks');self.directory.mkdir(parents=True,exist_ok=True)
        self.pending=queue.Queue(maxsize=64);self.rows=[];self.error=None;self.count=0;self.written_count=0;self.paths=[];self.closed=False
        self.thread=threading.Thread(target=self._write,daemon=True);self.thread.start()
    def _put(self,item):
        if self.error:raise RuntimeError(f'trajectory recorder error: {self.error}')
        try:self.pending.put_nowait(item)
        except queue.Full:raise RuntimeError('trajectory recorder backlog; durable recording unavailable')
    def append(self,row):
        if self.closed:raise RuntimeError('trajectory recorder is closed')
        if self.error:raise RuntimeError(f'trajectory recorder error: {self.error}')
        if len(row)!=len(self.keys):raise ValueError('trace schema mismatch')
        self.rows.append(row);self.count+=1
        if len(self.rows)>=self.batch_size:
            self._put(('rows',self.rows));self.rows=[]
    def event(self,kind,**payload):self._put(('event',dict(monotonic_s=time.monotonic(),kind=kind,**payload)))
    def _manifest(self):
        temp=self.output/(self.name+'_manifest.json.tmp')
        temp.write_text(json.dumps(dict(schema_version=1,keys=self.keys,chunks=self.paths,recorded_rows=self.written_count,captured_rows=self.count,
            finalized=self.closed,error=self.error),indent=2));os.replace(temp,self.output/(self.name+'_manifest.json'))
    def _write(self):
        try:
            if os.environ.get('G1D_TRACE_CPU'):os.sched_setaffinity(0,{int(os.environ['G1D_TRACE_CPU'])})
            with (self.output/(self.name+'_events.jsonl')).open('a') as events:
                while True:
                    item=self.pending.get()
                    if item is None:break
                    kind,value=item
                    if kind=='event':events.write(json.dumps(value)+'\n');events.flush();continue
                    arrays={key:np.asarray([r[i] for r in value]) for i,key in enumerate(self.keys)}
                    final=self.directory/f'{len(self.paths):06d}.npz';temporary=final.with_suffix('.npz.tmp')
                    with temporary.open('wb') as file:np.savez_compressed(file,**arrays);file.flush();os.fsync(file.fileno())
                    os.replace(temporary,final);self.paths.append(str(final.relative_to(self.output)));self.written_count+=len(value);self._manifest()
                self._manifest()
        except Exception as error:self.error=f'{type(error).__name__}: {error}'
    def close(self,*,aggregate=False):
        if self.closed:return
        if self.error:raise RuntimeError(f'trajectory recorder error: {self.error}')
        if self.rows:self._put(('rows',self.rows));self.rows=[]
        self.closed=True
        try:self.pending.put(None,timeout=3)
        except queue.Full:raise RuntimeError('trajectory recorder shutdown backlog')
        self.thread.join(timeout=10)
        if self.thread.is_alive():raise RuntimeError('trajectory recorder flush timeout; existing chunks retained')
        if self.error:raise RuntimeError(f'trajectory recorder error: {self.error}')
        if aggregate and self.paths:
            arrays=load_trace(self.output,self.name);temporary=self.output/(self.name+'.npz.tmp')
            with temporary.open('wb') as file:np.savez_compressed(file,**arrays)
            os.replace(temporary,self.output/(self.name+'.npz'))

def load_trace(output,name,*,stride=1):
    """Atomic completed chunks survive an interrupted run, even without manifest."""
    output=Path(output);chunks=sorted((output/(name+'_chunks')).glob('*.npz'))
    if chunks:
        collected={};offset=0
        for path in chunks:
            with np.load(path,allow_pickle=False) as z:
                length=len(z[z.files[0]]);start=(-offset)%stride
                for key in z.files:collected.setdefault(key,[]).append(z[key][start::stride])
                offset+=length
        return {key:np.concatenate(values,axis=0) for key,values in collected.items()}
    path=output/(name+'.npz')
    if path.exists():
        with np.load(path,allow_pickle=False) as z:return {k:z[k][::stride] for k in z.files}
    raise FileNotFoundError(f'no recorded samples: {name}')
