"""Opt-in local lifecycle hook; never computes or alters motion targets."""
import json
from pathlib import Path
import threading
import time


def write_status(output, status):
    out = Path(output)
    tmp = out / 'voice_status.tmp'
    tmp.write_text(json.dumps({'status': status, 'monotonic_s': time.monotonic()}))
    tmp.replace(out / 'voice_status.json')


def physical_stop(voice_mode, *, authorized, a_edges, baseline):
    return a_edges >= 1 if voice_mode else baseline


class VoiceControl:
    def __init__(self, output, stop, lock, state, faults, a_edges):
        self.output, self.stop = Path(output), stop
        self.lock, self.state, self.faults, self.a_edges = lock, state, faults, a_edges
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def watch(self):
        try:
            while not self.stop.is_set():
                reason = ('voice stop' if (self.output / 'voice_stop').exists() else
                          'physical A voice-mode stop' if self.a_edges() >= 1 else None)
                if reason:
                    with self.lock:
                        self.state['authorized'] = False
                        self.state['reason'] = reason
                        self.stop.set()
                    return
                self.stop.wait(.01)
        except Exception as exc:
            with self.lock:
                self.faults.append('voice control: ' + str(exc))
                self.state['authorized'] = False
                self.stop.set()
