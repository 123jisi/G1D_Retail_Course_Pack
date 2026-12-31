"""Async joint inference + TE; execution stays in the existing C++ bridge path."""
from collections import deque
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import queue
import threading
import time

import numpy as np

from vla.g1d_joint_temporal import JointTemporalConfig, reference, validate_packet


def run(args, policy, builder, robot, image_client, camera_config):
    # Reuse WLA's bounded-memory background segmented writer, not its IK worker.
    path = Path('/home/sl/groot/unifolm-wla/g1d/runtime_recorder.py')
    spec = importlib.util.spec_from_file_location('joint_te_trace_writer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = args.action_trace_output_root / ('TE_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True)
    model_trace = module.TraceRecorder(output, 'model', (
        'request_id', 'observed_at', 'received_at', 'raw_action44'), batch_size=4)
    control_trace = module.TraceRecorder(output, 'control', (
        'requested_at', 'feedback_received_at', 'raw_action44', 'reference_start44',
        'reference_end44', 'bridge_route_arm14', 'bridge_route_hand12',
        'measured_arm14', 'measured_hand12', 'ids', 'weights', 'held_tail',
        'interval_duration_s'), batch_size=30)
    config = JointTemporalConfig(source_hz=args.frequency)
    (output / 'config.json').write_text(json.dumps(dict(
        checkpoint=str(args.checkpoint), task=args.task, strategy='joint-temporal-ensemble',
        temporal=config.__dict__, replan_frames=args.te_replan_frames,
        model_timeout_s=args.te_model_timeout, source_hz=args.frequency,
        target_hz=args.controller_frequency, ik=False, ema=False,
        timing='monotonic PC receive timestamps, not DDS sensor acquisition timestamps',
        commands='bridge returned route; not post-limit C++ motor commands',
        feedback_rate='one snapshot per source interval; not 200Hz telemetry',
    ), indent=2))
    print(f'JOINT TE output: {output}', flush=True)
    stop = threading.Event()
    results = queue.Queue(maxsize=2)

    def deliver(item):
        while not stop.is_set():
            try:
                results.put(item, timeout=0.05)
                return
            except queue.Full:
                continue

    def predict():
        from vla.eval_g1d_groot import _rtc_observation, action_chunk
        request_id = 0
        try:
            while not stop.is_set():
                observed = time.monotonic()
                observation, _ = _rtc_observation(
                    args=args, policy=policy, builder=builder, robot=robot,
                    image_client=image_client, camera_config=camera_config,
                    snapshot=None, tactile_observer=None)
                actions, _ = policy.get_action(observation)
                packet = validate_packet(dict(request_id=request_id,
                    observed_at=observed, received_at=time.monotonic(),
                    actions=action_chunk(actions)))
                deliver(packet)
                request_id += 1
                stop.wait(max(0.0, args.te_replan_frames / args.frequency
                              - (time.monotonic() - observed)))
        except Exception as error:
            deliver(error)

    thread = threading.Thread(target=predict, name='joint-te-policy', daemon=True)
    history = deque(maxlen=config.history_size)
    thread.start()
    last_response = time.monotonic()
    first = True
    held = False
    interval = 0
    try:
        while True:
            while True:
                try:
                    packet = results.get(timeout=0.05 if not history else 0)
                except queue.Empty:
                    break
                if isinstance(packet, Exception):
                    raise packet
                history.append(packet)
                model_trace.append((packet['request_id'], packet['observed_at'],
                                    packet['received_at'], packet['actions']))
                last_response = packet['received_at']
            now = time.monotonic()
            if now - last_response > (args.image_timeout + args.state_timeout + 30
                                      if first else args.te_model_timeout):
                raise RuntimeError('joint TE model response watchdog')
            if not history:
                continue
            first = False
            start = reference(history, now, config)
            end = reference(history, now + 1.0 / args.frequency, config)
            if start['held_tail'] != held:
                held = start['held_tail']
                control_trace.event('warning' if held else 'prediction_recovered',
                    detail='prediction horizon exhausted; holding tail' if held else 'fresh horizon')
                if held:
                    print('WARNING: joint TE horizon exhausted; holding until fresh prediction/watchdog', flush=True)
            route, snapshot, _ = robot.execute_action_interval(
                start['action'], end['action'], source_hz=args.frequency,
                target_hz=args.controller_frequency, state_timeout=args.state_timeout,
                interval_index=interval, linear_interpolation=True)
            received = time.monotonic()
            control_trace.append((now, received, start['raw'], start['action'], end['action'],
                route['arms'], np.concatenate((route['left_hand'], route['right_hand'])),
                snapshot.arm_q, snapshot.hand_q, start['ids'], start['weights'],
                start['held_tail'], received - now))
            if received - now > 0.25:
                raise RuntimeError('joint TE interval execution timeout (>250ms)')
            interval += 1
    except KeyboardInterrupt:
        control_trace.event('operator_stop')
    except Exception as error:
        control_trace.event('error', detail=f'{type(error).__name__}: {error}')
        raise
    finally:
        stop.set()
        # Close the existing bridge immediately, including on true errors.
        try:
            robot.close()
        finally:
            thread.join(timeout=2.0)
            try:
                model_trace.close()
            finally:
                control_trace.close()
    return 0
