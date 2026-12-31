"""Wait for the local model to finish loading, before any robot connection."""
from contextlib import contextmanager
import time
from websockets.sync.client import connect
from model_server.tools import msgpack_numpy


@contextmanager
def model_connection(url, startup_timeout=180.):
    if startup_timeout <= 0:
        raise ValueError('model startup timeout must be positive')
    deadline = time.monotonic() + startup_timeout
    next_notice = 0.
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f'Pi0.5 model service unavailable at {url}; start bash run.sh server and check its READY message')
        try:
            ws = connect(url, compression=None, max_size=32*1024*1024,
                         open_timeout=min(10., remaining))
        except (ConnectionRefusedError, TimeoutError) as error:
            if time.monotonic() >= deadline:
                raise TimeoutError(f'Pi0.5 model service unavailable at {url} after {startup_timeout:g}s; check the model server log') from error
            if time.monotonic() >= next_notice:
                print(f'Waiting for Pi0.5 model service {url} (robot not connected yet)', flush=True)
                next_notice = time.monotonic() + 5.
            time.sleep(min(.5, max(0., deadline-time.monotonic())))
            continue
        break
    try:
        metadata = msgpack_numpy.unpackb(ws.recv(timeout=10))
        yield ws, metadata
    finally:
        ws.close()
