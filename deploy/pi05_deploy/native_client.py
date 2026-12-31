"""Client orchestrator for G1-D Pi0.5 Delta-Joint V2.1 direct joint-space control."""
import argparse, json, os, secrets, signal, subprocess, sys, tempfile, time, traceback
from datetime import datetime
from pathlib import Path
from multiprocessing.connection import Client
import numpy as np
from g1d import runtime_bus as b
from .runtime_paths import control_environment
from g1d.model_connection import model_connection
from g1d.ee_controller import PROTOCOL, ADAPTER
from model_server.tools import msgpack_numpy
from .policy import (
    ACTION_DIM,
    ACTION_REPRESENTATION,
    CONTROL_MODE,
    MODEL_ID,
    STATE_DIM,
    resolve_lora_dir,
)

OBSERVATION_KEYS = (
    'request_id', 'image_read_begin', 'image_read_end', 'observed_at', 'state_monotonic_s',
    'state77', 'prompt', 'head_left', 'right_wrist',
)


def record_observation(recorder, request, image_begin, image_end, state_time, image_keys=OBSERVATION_KEYS[-2:]):
    recorder.append((
        request['request_id'], image_begin, image_end, request['observed_at'], float(state_time),
        request['state'].copy(), request['prompt'],
        *(np.asarray(request['images'][k]).copy() for k in image_keys),
    ))


def snapshot(bus):
    for _ in range(100):
        try:
            return bus.read()
        except BlockingIOError:
            time.sleep(.001)
    raise RuntimeError('feedback bus unavailable')


def rpc(path, token, item):
    with Client(str(path), family='AF_UNIX', authkey=bytes.fromhex(token)) as c:
        c.send(item)
        if not c.poll(3):
            raise TimeoutError('native adapter acknowledgement')
        result = c.recv()
        if not result.get('ok'):
            raise RuntimeError(str(result))
        return result


def worker_error(output, worker):
    if worker is not None and worker.poll() is None:
        try:
            worker.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass
    path = Path(output) / 'result.json'
    if path.exists():
        result = json.loads(path.read_text())
        if result.get('errors'):
            return RuntimeError('native execution: ' + '; '.join(result['errors']))
    return RuntimeError('native execution stopped with an error; see ' + str(Path(output) / 'native_worker.log'))


def validate_metadata(metadata, model_id=MODEL_ID, expected_checkpoint=None, *, allow_placeholder=False, right_only=False, three_camera=True):
    if metadata.get('protocol') != PROTOCOL or metadata.get('action_horizon') != 30:
        raise ValueError('native H30 model contract mismatch')
    if metadata.get('model_id') != MODEL_ID or metadata.get('model_family') != 'pi05':
        raise ValueError(f'expected {MODEL_ID} (pi05) server, got {metadata.get("model_id")}/{metadata.get("model_family")}')
    if model_id not in (MODEL_ID, 'pi05') and metadata.get('model_id') != model_id:
        raise ValueError('unexpected model family')
    if metadata.get('source_hz') != 30 or not (1 <= int(metadata.get('execution_horizon', 0)) <= 30):
        raise ValueError('timing contract mismatch')
    if metadata.get('action_representation') != ACTION_REPRESENTATION or metadata.get('control_mode') != CONTROL_MODE:
        raise ValueError(
            f'Delta-Joint V2.1 requires {ACTION_REPRESENTATION}/{CONTROL_MODE}, '
            f'got {metadata.get("action_representation")}/{metadata.get("control_mode")}'
        )
    if metadata.get('active_action_dims') != ACTION_DIM or metadata.get('active_state_dims') not in (26, 28):
        raise ValueError(f'requires 26D/28D-state / 28D-action contract, got {metadata.get("active_state_dims")}/{metadata.get("active_action_dims")}')
    if bool(metadata.get('right_only')) != right_only:
        raise ValueError('client and server disagree on right-only mode')
    if os.environ.get('PI05_REQUIRE_CUDA', '1') == '1' and not allow_placeholder and metadata.get('inference_device') != 'cuda':
        raise ValueError('real-time check requires a CUDA inference server')
    image_keys = ['head_left', 'left_wrist', 'right_wrist'] if three_camera else ['head_left', 'right_wrist']
    image_roles = ['head_left', 'cam_wrist_left', 'cam_wrist_right'] if three_camera else ['head_left', 'cam_wrist_right']
    if metadata.get('image_keys') != image_keys or metadata.get('image_roles') != image_roles:
        raise ValueError(f'unexpected camera contract: got {metadata.get("image_keys")}, expected {image_keys}')

    source = os.environ.get('PI05_STATISTICS_SOURCE')
    if source and metadata.get('statistics_source') != source:
        raise ValueError(f'unexpected statistics source: got {metadata.get("statistics_source")}, expected {source}')

    for env_key, meta_key in (
        ('PI05_SWAP_WRIST_CAMERAS', 'swap_wrist_cameras'),
        ('PI05_LOCK_LEFT_ARM', 'left_arm_locked'),
        ('PI05_LOCK_LEFT_HAND', 'left_hand_locked'),
        ('PI05_LOCK_CHASSIS', 'chassis_locked'),
    ):
        val = os.environ.get(env_key)
        if val in ('0', '1'):
            server_flag = bool(metadata.get(meta_key, False))
            client_flag = (val == '1')
            # Client locking chassis when server has chassis unlocked is strictly safer
            # (client physically disables mobile worker/output). Reverse is a mismatch.
            if env_key == 'PI05_LOCK_CHASSIS' and client_flag and not server_flag:
                continue
            if server_flag != client_flag:
                raise ValueError(f'client {env_key}={val} disagrees with server {meta_key}={metadata.get(meta_key)}')

    if expected_checkpoint:
        _, exp_weight = resolve_lora_dir(expected_checkpoint)
        if Path(metadata['checkpoint']).resolve() != exp_weight.resolve():
            raise ValueError(f'checkpoint mismatch: server={metadata["checkpoint"]}, expected={exp_weight}')


def run(args, *, model_id=MODEL_ID, expected_checkpoint=None):
    three_camera = getattr(args, 'three_camera', True)
    image_keys = ('head_left', 'left_wrist', 'right_wrist') if three_camera else OBSERVATION_KEYS[-2:]
    right_only = os.environ.get('PI05_RIGHT_ONLY') == '1'
    validate = lambda metadata: validate_metadata(
        metadata,
        model_id,
        expected_checkpoint,
        allow_placeholder=args.check_only and os.environ.get('PI05_PLACEHOLDER_CHECK') == '1',
        right_only=right_only,
        three_camera=three_camera,
    )

    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    error = None
    camera = None
    worker = None
    queries = 0
    observation_recorder = None

    (out / 'session.json').write_text(json.dumps(dict(
        start=datetime.now().isoformat(),
        chain='G1-D Pi0.5 Delta-Joint V2.1 Direct-Joint / 250 Hz / RNEA Gravity (NO IK)',
        check_only=args.check_only,
        warning_policy='record_and_continue',
        model_server=args.server,
        model_id=model_id,
        task=args.task,
        smoothing=args.smoothing,
        output_envelope=getattr(args, 'output_envelope', 'on'),
        arm_max_velocity=getattr(args, 'arm_max_velocity', 0.8),
        lock_left_arm=getattr(args, 'lock_left_arm', True),
        lock_chassis=getattr(args, 'lock_chassis', True),
        home_to_train_start=getattr(args, 'home_to_train_start', True),
        record_rgb=bool(getattr(args, 'record_rgb', False)),
    ), indent=2))

    with tempfile.TemporaryDirectory(prefix='pi05_v21_joint_') as work:
        work = Path(work)
        bus = b.Bus(work / 'bus', create=True)
        token = secrets.token_hex(32)
        sock = work / 'input.sock'
        log = (out / 'native_worker.log').open('w')
        env = control_environment()
        cmd = [
            os.environ.get('PI05_CONTROL_PYTHON', sys.executable), '-B', '-m', 'pi05_deploy.native_worker',
            '--bus', str(work / 'bus'), '--socket', str(sock), '--token', token, '--output', str(out),
            '--network-interface', args.network_interface, '--smoothing', args.smoothing,
            '--output-envelope', getattr(args, 'output_envelope', 'on'),
            '--arm-max-velocity', str(getattr(args, 'arm_max_velocity', 0.8)),
            '--arm-max-accel', str(getattr(args, 'arm_max_accel', 4.0)),
            '--envelope-gain', str(getattr(args, 'envelope_gain', 10.0)),
            '--target-ema', str(getattr(args, 'target_ema', 0.45)),
            '--te-age-decay', str(getattr(args, 'te_age_decay', 0.50)),
            '--te-arrival-ramp', str(getattr(args, 'te_arrival_ramp', 0.20)),
            '--te-expiration-ramp', str(getattr(args, 'te_expiration_ramp', 0.20)),
        ]
        if getattr(args, 'lock_left_arm', True):
            cmd += ['--lock-left-arm']
        else:
            cmd += ['--unlock-left-arm']
        if not getattr(args, 'lock_chassis', True):
            cmd += ['--enable-mobile-worker', '--enable-mobile-output']
        if right_only:
            cmd += ['--right-only']
        if os.environ.get('PI05_ARMS_ONLY') == '1':
            cmd += ['--disable-hands']
        if getattr(args, 'home_to_train_start', False):
            cmd += ['--home-to-train-start', '--home-max-speed', str(getattr(args, 'home_max_speed', 0.25))]
            if getattr(args, 'home_pose_file', None):
                cmd += ['--home-pose-file', str(args.home_pose_file)]
        if args.check_only:
            check_seconds = os.environ.get('PI05_CHECK_SECONDS', '15' if args.check_model else '5')
            cmd += ['--check-only', '--check-seconds', str(check_seconds)]

        try:
            if not args.check_only or args.check_model:
                with model_connection(args.server, 180) as (_, preflight_metadata):
                    validate(preflight_metadata)
            worker = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            until = time.monotonic() + 120
            while not (out / 'ready.json').exists():
                if worker.poll() is not None:
                    raise RuntimeError('native initialization failed; see native_worker.log')
                if time.monotonic() > until:
                    raise TimeoutError('native initialization')
                time.sleep(.05)
            if args.check_only and not args.check_model:
                worker.wait(timeout=30)
                result = json.loads((out / 'result.json').read_text())
                if result['errors'] or result['writes'] != 0:
                    raise RuntimeError(str(result))
                print(json.dumps(result, ensure_ascii=False, indent=2))
                return 0

            sys.path.insert(0, str(ADAPTER))
            sys.path.insert(0, os.environ.get('PI05_LEROBOT_ROOT', str(ADAPTER)))
            from vla.g1d_image_client import G1DImageClient
            from vla.g1d_observation_builder import G1DObservationBuilder

            camera = G1DImageClient(host=args.image_host, three_camera=three_camera)
            cam = camera.get_cam_config()
            builder = G1DObservationBuilder()
            if getattr(args, 'record_rgb', False):
                from g1d.runtime_recorder import TraceRecorder
                observation_recorder = TraceRecorder(out, 'observations', OBSERVATION_KEYS[:-2] + image_keys, batch_size=1)

            with model_connection(args.server, 180) as (ws, metadata):
                validate(metadata)
                (out / 'model_metadata.json').write_text(json.dumps(metadata, indent=2))
                ready_info = json.loads((out / 'ready.json').read_text()) if (out / 'ready.json').exists() else {}
                homing_plan = ready_info.get('homing_plan')
                operator_message = 'CHECK: no physical command publisher. ' if args.check_only else 'WAITING_FOR_REMOTE_A (Physical A starts/stops). '
                print(
                    f'G1-D Pi0.5 V2.1 Direct-Joint ready (ckpt_step={metadata.get("checkpoint_step")}, '
                    f'exec={metadata.get("execution_horizon")}, smoothing={args.smoothing}). '
                    f'{operator_message}Recording: {out}',
                    flush=True,
                )
                if not args.check_only:
                    chassis_str = 'UNLOCKED (mobile active after homing)' if ready_info.get('mobile_output_enabled') else 'LOCKED (mobile disabled)'
                    homing_str = (
                        f"max_delta={homing_plan['max_delta_rad']:.3f} rad, "
                        f"max_speed={homing_plan['max_speed_rad_s']:.2f} rad/s, "
                        f"duration={homing_plan['total_duration_s']:.2f} s (chassis locked 0 during homing)"
                        if isinstance(homing_plan, dict) else 'disabled'
                    )
                    print(
                        '=' * 72 + '\n'
                        f'[WAITING_FOR_REMOTE_A] 真机已就绪，当前未发送任何动作指令 (action_send=0)\n'
                        f'  任务: {args.task} | 左臂锁定: {ready_info.get("lock_left_arm")} | 底盘: {chassis_str}\n'
                        f'  归位计划: {homing_str}\n'
                        '  操作指引: 请确认双臂展开与底盘周围净空后，按一下宇树遥控器 [A] 键开始归位并执行；\n'
                        '           执行中再按一次 [A] 键或 Ctrl+C 立即停止。\n'
                        + '=' * 72,
                        flush=True,
                    )
                exec_horizon = int(metadata.get('execution_horizon', 10))
                next_query = time.monotonic()
                was_authorized = False
                last_wait_notice = time.monotonic()
                while worker.poll() is None:
                    stopped_state = snapshot(bus)
                    if stopped_state[b.STOP]:
                        if stopped_state[b.IO_STATUS] == 2:
                            raise worker_error(out, worker)
                        break
                    if not args.check_only:
                        is_auth = bool(stopped_state[b.AUTHORIZED])
                        if is_auth and not was_authorized:
                            was_authorized = True
                            print(
                                '[AUTHORIZED] 已收到遥控器 A 键授权，开始平滑归位并执行控制（再按 A 键或 Ctrl+C 立即停止）',
                                flush=True,
                            )
                        elif not is_auth and time.monotonic() - last_wait_notice >= 10.0:
                            last_wait_notice = time.monotonic()
                            print(
                                f'[WAITING_FOR_REMOTE_A] 仍在等待宇树遥控器 [A] 键授权... (queries={queries}, writes={int(stopped_state[b.OUTPUT_COUNT])})',
                                flush=True,
                            )
                    delay = next_query - time.monotonic()
                    if delay > 0:
                        time.sleep(min(delay, .02))
                        continue
                    image_begin = time.monotonic()
                    images = builder.build_images_from_client(camera, cam, timeout=8, required_camera_keys=image_keys)
                    image_end = time.monotonic()
                    feedback = snapshot(bus)
                    observed = time.monotonic()
                    if feedback[b.STOP]:
                        if feedback[b.IO_STATUS] == 2:
                            raise worker_error(out, worker)
                        break
                    if observed - feedback[b.STATE_TIME] > .25:
                        raise RuntimeError('model observation feedback stream lost >250ms')
                    request = dict(
                        request_id=queries,
                        observed_at=observed,
                        trajectory_phase=observed,
                        source_frame=queries * exec_horizon,
                        state=feedback[b.STATE].copy(),
                        images=images,
                        prompt=args.task,
                    )
                    if observation_recorder is not None:
                        record_observation(observation_recorder, request, image_begin, image_end, feedback[b.STATE_TIME], image_keys)
                    ws.send(msgpack_numpy.packb(request))
                    result = msgpack_numpy.unpackb(ws.recv(timeout=5))
                    if worker.poll() is not None:
                        stopped = json.loads((out / 'result.json').read_text())
                        if not stopped.get('errors') and (stopped.get('reason') in ('physical A released', 'physical A toggled stop') or args.check_only):
                            break
                        raise worker_error(out, worker)
                    if 'error' in result:
                        raise RuntimeError(result['error'])
                    if result.get('request_id') != queries:
                        raise ValueError('response request id mismatch')
                    for warning in result.get('warnings', []):
                        print('WARNING: ' + warning, flush=True)
                    with (out / 'query_metadata.jsonl').open('a') as f:
                        entry = dict(
                            request_id=queries,
                            observed_at=observed,
                            response_received_at=time.monotonic(),
                            warnings=result.get('warnings', []),
                            max_exec_delta_rad=result.get('max_exec_delta_rad'),
                            rtc_applied=result.get('rtc_applied', False),
                            rtc_shift_frames=result.get('rtc_shift_frames', 0),
                            rtc_delay_frames=result.get('rtc_delay_frames', 0),
                            server_inference_seconds=result.get('server_inference_seconds'),
                        )
                        if result.get('ood_state_issues'):
                            entry['ood_state_issues'] = result['ood_state_issues']
                        f.write(json.dumps(entry) + '\n')
                        f.flush()
                        os.fsync(f.fileno())

                    packet = dict(
                        arm14=np.asarray(result['arm14']).tolist(),
                        hands=np.asarray(result['hands']).tolist(),
                        mobile=np.asarray(result['mobile']).tolist(),
                        raw_mobile=np.asarray(result['raw_mobile']).tolist(),
                        observed_at=observed,
                        request_id=queries,
                        measured_arm14=feedback[b.STATE][:14].tolist(),
                    )
                    extra_arrays = {
                        k: result[k]
                        for k in ('arm14', 'delta_arm14', 'physical28', 'model_state26')
                        if k in result
                    }
                    np.savez_compressed(
                        out / f'query{queries:06d}.npz',
                        poses=result['poses'],
                        hands=result['hands'],
                        mobile=result['mobile'],
                        raw_mobile=result['raw_mobile'],
                        model_state77=result['model_state77'],
                        observed_state77=feedback[b.STATE],
                        observed_at=observed,
                        response_received_at=time.monotonic(),
                        state_monotonic_s=feedback[b.STATE_TIME],
                        **extra_arrays,
                    )
                    try:
                        rpc(sock, token, dict(op='submit', packet=packet))
                    except (OSError, TimeoutError):
                        worker.wait(timeout=12)
                        stopped = json.loads((out / 'result.json').read_text())
                        if not stopped.get('errors') and (stopped.get('reason') in ('physical A released', 'physical A toggled stop') or args.check_only):
                            break
                        raise worker_error(out, worker)
                    queries += 1
                    next_query = observed + exec_horizon / 30.0
                worker.wait(timeout=15)
                if worker.returncode:
                    raise worker_error(out, worker)
                if args.check_model and queries == 0:
                    raise RuntimeError('model input check completed without any model queries')
        except KeyboardInterrupt:
            print('Operator Ctrl+C stop', flush=True)
        except Exception as e:
            error = f'{type(e).__name__}: {e}'
            traceback.print_exc()
        finally:
            if worker and worker.poll() is None:
                os.killpg(worker.pid, signal.SIGTERM)
                try:
                    worker.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    os.killpg(worker.pid, signal.SIGKILL)
                    worker.wait()
            if camera:
                camera.close()
            bus.close()
            log.close()
            if observation_recorder is not None:
                try:
                    observation_recorder.close()
                except Exception as e:
                    error = error or f'{type(e).__name__}: {e}'
                    traceback.print_exc()
            (out / 'client_result.json').write_text(json.dumps(dict(error=error, queries=queries), indent=2))
    if error:
        print('ERROR: Pi0.5 V2.1 run stopped: ' + error + '; logs: ' + str(out), flush=True)
    return int(bool(error))
