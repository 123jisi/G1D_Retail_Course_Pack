"""Keep Python 3.10 control extensions out of the Python 3.11 model process."""
import os
from pathlib import Path


def control_environment():
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    extra = env.get('PI05_CONTROL_EXTRA', str(root / 'control_extra'))
    entries = [str(root), extra, *env.get('PYTHONPATH', '').split(os.pathsep)]
    env['PYTHONPATH'] = os.pathsep.join(dict.fromkeys(x for x in entries if x))
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONNOUSERSITE='1')
    return env
