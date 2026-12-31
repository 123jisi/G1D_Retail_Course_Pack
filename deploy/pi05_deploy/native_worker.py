"""Direct joint-space 250 Hz G1-D controller worker for Delta-Joint Pi0.5 V2.1.

Preserves the immutable native_snapshot 250 Hz motor loop, Gate publisher wrapper,
DampedHardwareEnvelope (0.8 rad/s, 8 rad/s^2, URDF bounds), quintic pre-start homing,
remote-A start/stop, watchdogs, and Pinocchio RNEA gravity feedforward — while
bypassing inverse kinematics completely by consuming direct arm14 [30, 14] chunks.
--check-only never constructs any physical command publisher.
"""
import argparse, hashlib, importlib, json, os, signal, sys, threading, time, traceback
from pathlib import Path
from multiprocessing.connection import Listener
import numpy as np
from g1d import runtime_bus as b
from g1d.ee_controller import ADAPTER, G1DKinematics, vector
from g1d.runtime_recorder import TraceRecorder
from g1d.native_feedback import FeedbackPolicy
from g1d.joint_temporal import JointTemporalConfig, prepare_joint_chunk, joint_reference
from .voice_control import VoiceControl, write_status, physical_stop

SNAPSHOT = Path(os.environ.get('PI05_NATIVE_SNAPSHOT', str(Path(__file__).resolve().parents[1] / 'native_snapshot')))


class NativeOutputBounds:
    """Bypass the PC rate/acceleration envelope; retain joint position bounds."""
    def __init__(self, initial, kin):
        self.q = vector(initial, (14,), 'initial command').copy()
        self.v = np.zeros(14)
        self.kin = kin

    def step(self, target, dt):
        target = vector(target, (14,), 'native command')
        if not np.isfinite(dt) or not 0 < dt <= .05:
            raise RuntimeError('control cycle timeout')
        sent = np.clip(target, self.kin.lower, self.kin.upper)
        self.v = (sent - self.q) / dt
        self.q = sent.copy()
        return sent.copy()


class HardwareEnvelope:
    """Deployment hard envelope (0.8 rad/s, 8 rad/s^2, URDF joint limits)."""
    def __init__(self, initial, kin, max_velocity=0.8):
        self.q = vector(initial, (14,), 'initial command').copy()
        self.v = np.zeros(14)
        self.kin = kin
        self.max_velocity = float(max_velocity)

    def step(self, target, dt):
        target = vector(target, (14,), 'native command')
        if not 0 < dt <= .05:
            raise RuntimeError('control cycle timeout')
        h = min(dt, .008)
        vmax = self.max_velocity
        desired = np.clip((np.clip(target, self.kin.lower, self.kin.upper) - self.q) / h, -vmax, vmax)
        down = np.sqrt((8 * h) ** 2 + 16 * np.maximum(self.q - self.kin.lower, 0)) - 8 * h
        up = np.sqrt((8 * h) ** 2 + 16 * np.maximum(self.kin.upper - self.q, 0)) - 8 * h
        low = np.maximum.reduce((np.full(14, -vmax), self.v - 8 * h, -down))
        high = np.minimum.reduce((np.full(14, vmax), self.v + 8 * h, up))
        if np.any(low > high + 1e-9):
            raise RuntimeError('hardware envelope infeasible')
        self.v = np.clip(desired, low, high)
        self.q = np.clip(self.q + self.v * h, self.kin.lower, self.kin.upper)
        return self.q.copy()


class SmoothDampedHardwareEnvelope:
    """Position/velocity/acceleration-bounded envelope with tunable damping gain & max accel."""
    def __init__(self, initial, kin, *, gain=10.0, max_velocity=0.8, max_accel=4.0):
        self.q = vector(initial, (14,), 'initial command').copy()
        self.v = np.zeros(14)
        self.kin = kin
        self.gain = float(gain)
        self.max_velocity = float(max_velocity)
        self.max_accel = float(max_accel)
        if not np.isfinite(self.gain) or self.gain <= 0:
            raise ValueError('invalid damping gain')
        if not np.isfinite(self.max_velocity) or self.max_velocity <= 0:
            raise ValueError('invalid max velocity')
        if not np.isfinite(self.max_accel) or self.max_accel <= 0:
            raise ValueError('invalid max accel')

    def step(self, target, dt):
        target = vector(target, (14,), 'native command')
        if not np.isfinite(dt) or not 0 < dt <= .05:
            raise RuntimeError('control cycle timeout')
        h = min(dt, .008)
        accel = self.max_accel
        vmax = self.max_velocity
        e = np.clip(target, self.kin.lower, self.kin.upper) - self.q
        brake = np.sqrt((accel * h) ** 2 + 2.0 * accel * np.abs(e)) - accel * h
        desired = np.sign(e) * np.minimum.reduce((np.full(14, vmax), self.gain * np.abs(e), brake))
        down = np.sqrt((accel * h) ** 2 + 2.0 * accel * np.maximum(self.q - self.kin.lower, 0)) - accel * h
        up = np.sqrt((accel * h) ** 2 + 2.0 * accel * np.maximum(self.kin.upper - self.q, 0)) - accel * h
        low = np.maximum.reduce((np.full(14, -vmax), self.v - accel * h, -down))
        high = np.minimum.reduce((np.full(14, vmax), self.v + accel * h, up))
        if np.any(low > high + 1e-9):
            raise RuntimeError('hardware envelope infeasible')
        self.v = np.clip(desired, low, high)
        self.q = np.clip(self.q + self.v * h, self.kin.lower, self.kin.upper)
        return self.q.copy()


def output_envelope_type(smoothing, output_envelope='on'):
    if output_envelope not in ('on', 'off'):
        raise ValueError('invalid output envelope mode')
    if output_envelope == 'off':
        return NativeOutputBounds
    return SmoothDampedHardwareEnvelope if smoothing in ('damped', 'te-damped') else HardwareEnvelope


def arm_only(msg, held_body35=None):
    """G1-D official packet contract: 0..28 enabled, torso slots 12/14 held."""
    held = None if held_body35 is None else vector(held_body35, (35,), 'handoff body hold')
    for i, m in enumerate(msg.motor_cmd):
        if i < 15:
            m.mode = 1
            m.kp = 60. if i == 12 else 40. if i == 14 else 0.
            m.kd = 1. if i in (12, 14) else 0.
            m.tau = 0.
            m.dq = 0.
            if held is not None:
                m.q = float(held[i])
        elif i >= 29:
            m.mode = 0
            m.kp = 0.
            m.kd = 0.
            m.tau = 0.
            m.dq = 0.
            m.q = 0.
    return msg


class RemoteEdges:
    def __init__(self):
        self.seen = False
        self.previous = False
        self.count = 0

    def update(self, wireless):
        if len(wireless) != 40:
            raise ValueError('remote protocol dimension')
        pressed = bool(wireless[3] & 1)
        if self.seen and pressed and not self.previous:
            self.count += 1
        self.seen = True
        self.previous = pressed
        return self.count


def operator_stop_requested(*, authorized, a_edges, a_pressed):
    del a_pressed
    return bool(a_edges >= 2 and authorized)


class JointPacketStore:
    def __init__(self):
        self.lock = threading.Lock()
        self.packet = None
        self.history = ()

    def submit(self, p):
        arm14 = vector(p['arm14'], (30, 14), 'arm14')
        hands = vector(p['hands'], (30, 12), 'hands')
        if not np.isfinite(p['observed_at']):
            raise ValueError('nonfinite observed_at')
        vector(p['measured_arm14'], (14,), 'anchor')
        age = time.monotonic() - p['observed_at']
        if age > 2 or age < -.01:
            raise RuntimeError('expired/future model response')
        prepared = prepare_joint_chunk(dict(p, arm14=arm14.copy(), hands=np.clip(hands, 0, 1)), time.monotonic())
        with self.lock:
            if self.packet is not None and p['request_id'] <= self.packet['request_id']:
                raise ValueError('out-of-order response')
            self.packet = prepared
            self.history = (*self.history[-3:], prepared)

    def index(self, p, tick):
        return min(29, int(max(0, (tick - p['observed_at']) * 30)))

    def read(self):
        with self.lock:
            return self.packet

    def read_history(self):
        with self.lock:
            return self.history


def run(args):
    right_only = getattr(args, 'right_only', False)
    lock_left_arm = bool(getattr(args, 'lock_left_arm', True) or right_only)
    hand_sides = () if args.disable_hands else (('right',) if right_only else ('left', 'right'))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    bus = b.Bus(args.bus)
    stop = threading.Event()
    faults = []
    packets = JointPacketStore()
    voice_mode = bool(getattr(args, 'voice_authorize', False))
    if voice_mode and args.check_only:
        raise ValueError('voice authorization only supports live mode')

    temporal_config = JointTemporalConfig(
        age_decay_s=float(getattr(args, 'te_age_decay', 0.50)),
        arrival_ramp_s=float(getattr(args, 'te_arrival_ramp', 0.20)),
        expiration_ramp_s=float(getattr(args, 'te_expiration_ramp', 0.20)),
    )
    use_ensemble = args.smoothing in ('te', 'te-damped')
    output_envelope = getattr(args, 'output_envelope', 'on')
    envelope_type = output_envelope_type(args.smoothing, output_envelope)
    max_vel = float(getattr(args, 'arm_max_velocity', 0.8))
    max_accel = float(getattr(args, 'arm_max_accel', 4.0))
    env_gain = float(getattr(args, 'envelope_gain', 10.0))
    target_ema = float(getattr(args, 'target_ema', 0.45))
    if not np.isfinite(max_vel) or not 0.05 <= max_vel <= 1.0:
        raise ValueError(f'arm_max_velocity must be in [0.05, 1.0] rad/s, got {max_vel}')
    if not np.isfinite(max_accel) or not 0.5 <= max_accel <= 12.0:
        raise ValueError(f'arm_max_accel must be in [0.5, 12.0] rad/s^2, got {max_accel}')
    if not np.isfinite(env_gain) or not 1.0 <= env_gain <= 40.0:
        raise ValueError(f'envelope_gain must be in [1.0, 40.0], got {env_gain}')
    if not np.isfinite(target_ema) or not 0.05 <= target_ema <= 1.0:
        raise ValueError(f'target_ema must be in [0.05, 1.0], got {target_ema}')

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    kin = G1DKinematics()
    root = Path(args.snapshot).resolve()
    hashes = json.loads((root / 'source_hashes.json').read_text())
    for name, digest in hashes.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError('native snapshot changed: ' + name)

    sys.path.insert(0, str(ADAPTER))
    from g1d.dds_network import configure_unicast_data
    import unitree_sdk2py.core.channel as sdk_channel

    bind_address = os.environ.get('PI05_DDS_BIND_ADDRESS', '').strip()
    if bind_address:
        sdk_channel.ChannelConfigHasInterface = sdk_channel.ChannelConfigHasInterface.replace(
            'name="$__IF_NAME__$"', f'address="{bind_address}"'
        )
        network_mode = configure_unicast_data() + f':{bind_address}'
    else:
        network_mode = configure_unicast_data() + f':iface={args.network_interface}'

    from vla.g1d_brainco_robot import G1DBrainCoRobot

    class Reader(G1DBrainCoRobot):
        def __init__(self):
            self.arm_stamp = 0.
            self.hand_stamps = {'left': 0., 'right': 0.}
            self.remote = RemoteEdges()
            self.a_edges = 0
            super().__init__(
                network_interface=args.network_interface,
                enable_hardware=False,
                allow_aux_state_fallback=True,
            )

        def _on_lowstate(self, msg):
            super()._on_lowstate(msg)
            self.arm_stamp = time.monotonic()
            try:
                self.a_edges = self.remote.update(msg.wireless_remote)
            except Exception as e:
                faults.append(str(e))
                stop.set()

        def _on_hand(self, side, msg):
            super()._on_hand(side, msg)
            self.hand_stamps[side] = time.monotonic()

    reader = Reader()
    sys.path.insert(0, str(root))
    os.chdir(root / 'teleop')
    native = importlib.import_module('teleop.robot_control.robot_arm')
    ik_module = importlib.import_module('teleop.robot_control.robot_arm_ik')
    for module in (native, ik_module):
        if root not in Path(module.__file__).resolve().parents:
            raise RuntimeError('wrong native source imported')

    from unitree_sdk2py.core.channel import ChannelPublisher
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_
    from unitree_sdk2py.utils.crc import CRC

    native.ChannelFactoryInitialize = lambda *_args, **_kw: None

    trace = TraceRecorder(
        out,
        'native_trace',
        (
            'monotonic_s', 'period_s', 'request_id', 'source_index', 'raw_model_pose',
            'control_reference_pose', 'ik_target14', 'gravity14', 'sent_arm14', 'sent_tau14',
            'feedback_arm14', 'feedback_hand12', 'sent_hand12', 'state_monotonic_s',
            'hand_monotonic_s', 'authorized', 'observed_at', 'ik_updated_at',
            'native_pre_envelope14', 'envelope_velocity14', 'ensemble_ids4', 'ensemble_weights4',
            'reference_compute_s', 'ik_measured_arm14', 'hand_feedback_age2',
            'hand_target_held2', 'hand_command_updated',
        ),
    )

    state = dict(
        authorized=False,
        ever_authorized=False,
        reason=None,
        last_tick=time.monotonic(),
        last_ik=0.,
        reference=None,
        raw=None,
        q=None,
        tau=None,
        hands=None,
        request=-1,
        index=-1,
        writes=0,
        homing_done=not getattr(args, 'home_to_train_start', False),
        homing_completed_at=0.,
    )
    gate_lock = threading.RLock()
    if voice_mode:
        VoiceControl(out, stop, gate_lock, state, faults, lambda: reader.a_edges)
    mobile = None

    def make_envelope(initial_q):
        if output_envelope == 'off':
            return NativeOutputBounds(initial_q, kin)
        if args.smoothing in ('damped', 'te-damped'):
            return SmoothDampedHardwareEnvelope(initial_q, kin, gain=env_gain, max_velocity=max_vel, max_accel=max_accel)
        return HardwareEnvelope(initial_q, kin, max_velocity=max_vel)

    class Gate:
        def __init__(self, topic, kind):
            if topic != 'rt/lowcmd':
                raise ValueError('unexpected native command topic')
            self.publisher = None
            self.envelope = None
            self.crc = CRC()
            self.hand_publishers = {}
            self.feedback_policy = FeedbackPolicy()
            self.sent_hands = None
            if not args.check_only:
                self.publisher = ChannelPublisher(topic, kind)
                self.publisher.Init()
                for side in hand_sides:
                    pub = ChannelPublisher('rt/brainco/' + side + '/cmd', MotorCmds_)
                    pub.Init()
                    self.hand_publishers[side] = pub

        def Init(self):
            pass

        def Write(self, msg):
            try:
                with gate_lock:
                    if stop.is_set():
                        return
                    now = time.monotonic()
                    dt = now - state['last_tick']
                    state['last_tick'] = now
                    arm_stamp = reader.arm_stamp
                    hand_stamp = min(reader.hand_stamps.values())
                    try:
                        snap = reader.read_state(timeout=.001)
                    except TimeoutError:
                        if state['authorized']:
                            raise RuntimeError('feedback unavailable')
                        return
                    raw77 = np.concatenate((
                        snap.arm_q, np.zeros(12), snap.hand_q, snap.body_q,
                        [snap.torso_height, snap.torso_qvel], snap.chassis_qvel,
                    ))
                    if mobile is not None:
                        actual_mobile, _, _ = mobile.feedback()
                        raw77[[75, 76, 73]] = actual_mobile
                    if physical_stop(
                        voice_mode,
                        authorized=state['authorized'],
                        a_edges=reader.a_edges,
                        baseline=operator_stop_requested(
                            authorized=state['authorized'],
                            a_edges=reader.a_edges,
                            a_pressed=reader.remote.previous,
                        ),
                    ):
                        trace.event(
                            'operator_stop',
                            a_edges=reader.a_edges,
                            a_pressed=reader.remote.previous,
                            trigger='A_toggle',
                            successful_arm_writes=state['writes'],
                        )
                        state['authorized'] = False
                        state['reason'] = 'physical A toggled stop'
                        stop.set()
                        return
                    if state['authorized']:
                        hand_stamps = {side: reader.hand_stamps[side] for side in hand_sides}
                        ages, events = self.feedback_policy.inspect(
                            time.monotonic(), arm_stamp, hand_stamps, hands_enabled=bool(hand_sides)
                        )
                        for event in events:
                            kind_ev = event.pop('kind')
                            trace.event(kind_ev, **event)
                            print(f"{kind_ev.upper()}: {event['side']} {event['message']} age={event['age_s']:.3f}s", flush=True)
                        if dt > .05:
                            raise RuntimeError('native control cycle timeout')
                        if now - state['last_ik'] > .15:
                            raise RuntimeError('direct-joint target stream watchdog')
                        p = packets.read()
                        if p is None or now - p['observed_at'] > 2:
                            raise RuntimeError('model stream watchdog')
                        q = vector([msg.motor_cmd[i].q for i in range(15, 29)], (14,), 'native command')
                        tau = vector([msg.motor_cmd[i].tau for i in range(15, 29)], (14,), 'native torque')
                        arm_only(msg, state['initial_body35'])
                        msg.mode_pr = 0
                        msg.mode_machine = reader._last_lowstate.mode_machine
                        if self.envelope is None:
                            self.envelope = make_envelope(snap.arm_q)
                        sent = self.envelope.step(q, dt)
                        for j, i in enumerate(range(15, 29)):
                            msg.motor_cmd[i].q = float(sent[j])
                        msg.crc = self.crc.Crc(msg)
                        if self.publisher is None:
                            raise RuntimeError('check-only cannot authorize')
                        if state['writes'] == 0:
                            writer = self.publisher._ChannelPublisher__channel._Channel__writer
                            matched = writer._Writer__publication_matched_count
                            if matched < 1:
                                raise RuntimeError('LowCmd has no matched robot subscriber')
                            (out / 'first_lowcmd_packet.json').write_text(json.dumps(dict(
                                mode_pr=msg.mode_pr,
                                mode_machine=msg.mode_machine,
                                crc=msg.crc,
                                matched_subscribers=matched,
                                motors=[dict(mode=m.mode, q=m.q, dq=m.dq, tau=m.tau, kp=m.kp, kd=m.kd) for m in msg.motor_cmd],
                            ), indent=2))
                        if self.publisher.Write(msg) is False:
                            raise RuntimeError('DDS arm write failed')
                        hands = state['hands'].copy()
                        if self.sent_hands is None:
                            self.sent_hands = snap.hand_q.copy()
                        hand_updated = False
                        if not args.disable_hands and self.feedback_policy.hand_due(now):
                            hands = self.feedback_policy.hand_target(hands, self.sent_hands)
                            for side in hand_sides:
                                sl = slice(0, 6) if side == 'left' else slice(6, 12)
                                target = hands[sl]
                                if self.hand_publishers[side].Write(reader._brainco_command(target)) is False:
                                    raise RuntimeError('DDS hand write failed: ' + side)
                                self.sent_hands[sl] = target
                            self.feedback_policy.hand_written(now)
                            hand_updated = True
                        hands = self.sent_hands.copy()
                        if state['writes'] == 0 and voice_mode:
                            write_status(out, 'running')
                        state['writes'] += 1
                        trace.append((
                            now, dt, state['request'], state['index'], state['raw'].copy(),
                            state['reference'].copy(), state['q'].copy(), state['tau'].copy(),
                            sent.copy(), tau.copy(), snap.arm_q.copy(), snap.hand_q.copy(),
                            hands, arm_stamp, hand_stamp, 1, state['observed_at'], state['last_ik'],
                            q.copy(), self.envelope.v.copy(), state['ensemble_ids'].copy(),
                            state['ensemble_weights'].copy(), state['reference_compute_s'],
                            state['ik_measured_q'].copy(),
                            [ages.get(side, 0.) for side in ('left', 'right')],
                            [self.feedback_policy.stale[side] for side in ('left', 'right')],
                            hand_updated,
                        ))
                    try:
                        bus.update([
                            (b.STATE, raw77), (b.STATE_TIME, arm_stamp), (b.HAND_TIME, hand_stamp),
                            (b.AUTHORIZED, int(state['authorized'])), (b.IO_STATUS, 1),
                            (b.OUTPUT_COUNT, state['writes']),
                        ])
                    except BlockingIOError:
                        pass
            except Exception as e:
                faults.append(f'{type(e).__name__}: {e}')
                state['authorized'] = False
                stop.set()
                print('ERROR: ' + faults[-1], flush=True)
                trace.event('error', message=faults[-1], arm_stamp=reader.arm_stamp, hand_stamps=reader.hand_stamps.copy())

    native.ChannelPublisher = Gate
    listener = Listener(args.socket, family='AF_UNIX', authkey=bytes.fromhex(args.token))

    def receiver():
        try:
            while not stop.is_set():
                with listener.accept() as c:
                    if not c.poll(3):
                        raise TimeoutError('input IPC timeout')
                    item = c.recv()
                    if item['op'] == 'submit':
                        vector(item['packet']['mobile'], (30, 3), 'mobile packet')
                        packets.submit(item['packet'])
                        if mobile is not None:
                            mobile.submit(item['packet'])
                        c.send({'ok': True})
                    elif item['op'] == 'read_runtime_status':
                        c.send(dict(
                            ok=True, a_edges=reader.a_edges, a_pressed=reader.remote.previous,
                            writes=state['writes'], stopped=stop.is_set(),
                        ))
                    elif item['op'] == 'stop':
                        stop.set()
                        c.send({'ok': True})
                    else:
                        raise ValueError('input IPC operation')
        except Exception as e:
            if not stop.is_set():
                faults.append(str(e))
                stop.set()

    threading.Thread(target=receiver, daemon=True).start()
    arm = None
    try:
        if not getattr(args, 'disable_mobile_worker', True):
            from .mobile import Mobile
            mobile = Mobile(
                out,
                read_only=args.check_only or getattr(args, 'disable_mobile_output', True),
                authorized=lambda: bool(state['authorized'] and state['homing_done'] and state['writes'] > 0 and not stop.is_set()),
            )
        else:
            mobile = None

        # Instantiate native G1_29_ArmIK solely for its verified Pinocchio reduced_robot gravity RNEA model (NO IK calls).
        ik = ik_module.G1_29_ArmIK()
        arm = native.G1_29_ArmController(simulation_mode=False, use_waist=False)
        arm.ctrl_dual_arm(arm.get_current_dual_arm_q(), np.zeros(14), 0.)
        snap = reader.read_state(timeout=5)
        np.save(out / 'initial_arm14.npy', snap.arm_q)
        np.save(out / 'initial_hand12.npy', snap.hand_q)
        arm.arm_velocity_limit = 20.  # PC DampedHardwareEnvelope enforces <= max_vel (0.8 rad/s)

        home_target_arm14 = None
        home_target_hand12 = None
        homing_plan = None
        if getattr(args, 'home_to_train_start', False):
            from .homing import SmoothHomingRamp, load_train_start_pose
            home_target_arm14, home_target_hand12 = load_train_start_pose(getattr(args, 'home_pose_file', None))
            homing_plan = SmoothHomingRamp(snap.arm_q, home_target_arm14, kin, max_speed_rad_s=args.home_max_speed).summary()

        (out / 'ready.json').write_text(json.dumps(dict(
            native_source=str(root),
            control_mode='direct_joint_arm14',
            ik_bypassed=True,
            frequency_hz=250,
            policy_control_hz=30,
            check_only=args.check_only,
            native_gains=True,
            gravity_feedforward=True,
            right_only=right_only,
            lock_left_arm=lock_left_arm,
            hand_output_sides=list(hand_sides),
            hand_output_enabled=not args.disable_hands,
            mobile_output_enabled=False if getattr(args, 'disable_mobile_worker', True) else not (args.check_only or getattr(args, 'disable_mobile_output', True)),
            home_to_train_start=bool(getattr(args, 'home_to_train_start', False)),
            homing_plan=homing_plan,
            feedback_policy=dict(
                arm_timeout_s=FeedbackPolicy.arm_timeout,
                hand_warning_s=FeedbackPolicy.hand_warning,
                hand_timeout_s=FeedbackPolicy.hand_timeout,
                hand_publish_hz_cap=1 / FeedbackPolicy.hand_period,
            ),
            dds_network_mode=network_mode,
            arm_velocity_envelope=max_vel if output_envelope == 'on' else None,
            arm_acceleration_envelope=max_accel if output_envelope == 'on' else None,
            envelope_gain=env_gain if output_envelope == 'on' else None,
            target_ema=target_ema,
            source_hashes=hashes,
            output_envelope=output_envelope,
            near_target_damping=output_envelope == 'on' and args.smoothing in ('damped', 'te-damped'),
            smoothing=args.smoothing,
            temporal_config=temporal_config.to_dict(),
        ), indent=2))
        print(
            'Native Direct-Joint chain ready (NO IK, RNEA gravity on); '
            + ('CHECK ONLY: no physical publishers' if args.check_only else 'WAITING_FOR_REMOTE_A'),
            flush=True,
        )

        start = time.monotonic()
        checked = 0
        homing_ramp = None
        homing_start = 0.
        homing_ramp_finished_at = None
        import pinocchio as pin

        while not stop.is_set():
            tick = time.monotonic()
            if mobile is not None:
                mobile.feedback()
            p = None
            homing_active = False
            q = arm.get_current_dual_arm_q()

            if args.check_only:
                if tick - start >= args.check_seconds:
                    state['reason'] = 'check completed'
                    break
                sol = q.copy()
                raw_arm14 = q.copy()
                hands = reader.read_state(timeout=1).hand_q
                req = -1
                index = -1
                ids = np.full(4, -1, dtype=np.int64)
                weights = np.zeros(4)
                compute_s = 0.
                observed_at = tick
                p = packets.read()
                if p is not None:
                    index = packets.index(p, tick)
                    raw_arm14 = p['arm14'][index].copy()
                    sol = np.clip(raw_arm14, kin.lower, kin.upper)
                    hands = p['hands'][index].copy()
                    req = p['request_id']
                    observed_at = p['observed_at']
                    ids[0] = req
                    weights[0] = 1.
            else:
                p = packets.read()
                if (not voice_mode and reader.a_edges < 1) or p is None:
                    time.sleep(.01)
                    continue
                if not state['homing_done']:
                    homing_active = True
                    if homing_ramp is None:
                        from .homing import SmoothHomingRamp
                        homing_ramp = SmoothHomingRamp(q, home_target_arm14, kin, max_speed_rad_s=args.home_max_speed)
                        homing_start = tick
                        trace.event('homing_start', **homing_ramp.summary())
                        print(
                            f"HOMING TO TEA V2.1 START max_delta={homing_ramp.max_delta_rad:.3f}rad "
                            f"speed<={homing_ramp.max_speed_rad_s:.2f}rad/s duration={homing_ramp.total_duration_s:.2f}s (chassis locked 0)",
                            flush=True,
                        )
                    sol, ramp_done, track_err = homing_ramp.sample(tick - homing_start, q)
                    raw_arm14 = sol.copy()
                    hands = home_target_hand12.copy()
                    req = -2
                    index = 0
                    ids = np.full(4, -1, dtype=np.int64)
                    weights = np.zeros(4)
                    compute_s = 0.
                    observed_at = tick
                    if ramp_done:
                        if homing_ramp_finished_at is None:
                            homing_ramp_finished_at = tick
                            state['homing_completed_at'] = tick
                            print(
                                f"HOMING COMPLETE (track_err={track_err:.4f}rad); waiting for fresh post-homing Pi0.5 V2.1 packet...",
                                flush=True,
                            )
                        elif p is not None and p['observed_at'] >= homing_ramp_finished_at:
                            state['left_hold_q'] = sol[:7].copy()
                            state['homing_done'] = True
                            trace.event('homing_complete', request_id=int(p['request_id']), track_err_rad=float(track_err))
                            print(f"HANDING OFF TO PI05 DELTA-JOINT V2.1 (fresh req={p['request_id']})", flush=True)
                else:
                    ids = np.full(4, -1, dtype=np.int64)
                    weights = np.zeros(4)
                    compute_s = 0.
                    index = packets.index(p, tick)
                    raw_arm14 = p['arm14'][index].copy()
                    sol = raw_arm14.copy()
                    hands = p['hands'][index].copy()
                    req = p['request_id']
                    observed_at = p['observed_at']
                    ids[0] = req
                    weights[0] = 1.
                    if use_ensemble:
                        started = time.perf_counter()
                        history = tuple(h for h in packets.read_history() if h['observed_at'] >= state['homing_completed_at'])
                        if history:
                            selected = joint_reference(history, time.monotonic(), temporal_config)
                            compute_s = time.perf_counter() - started
                            raw_arm14 = selected['raw_arm14']
                            sol = selected['arm14'].copy()
                            hands = selected['hands'].copy()
                            req = selected['request_id']
                            index = selected['index']
                            ids = selected['ids']
                            weights = selected['weights']
                            observed_at = selected['observed_at']
                            if state['request'] != req:
                                jshift = float(np.max(np.abs(sol - raw_arm14)))
                                if jshift > 0.35:
                                    message = f'joint temporal reference differs from latest target by {jshift:.3f} rad'
                                    print('WARNING: ' + message, flush=True)
                                    trace.event('warning', message=message, max_joint_diff_rad=jshift)

            sol = np.clip(vector(sol, (14,), 'direct-joint target14'), kin.lower, kin.upper)
            if not homing_active and not args.check_only and target_ema < 1.0:
                if 'ema_arm14' not in state:
                    state['ema_arm14'] = q.copy()
                state['ema_arm14'] = (1.0 - target_ema) * state['ema_arm14'] + target_ema * sol
                sol = np.clip(state['ema_arm14'].copy(), kin.lower, kin.upper)
            if not homing_active and lock_left_arm:
                if 'left_hold_q' not in state:
                    state['left_hold_q'] = q[:7].copy()
                sol = sol.copy()
                sol[:7] = state['left_hold_q']

            # Exact Pinocchio gravity feedforward for BOTH arms AFTER left-arm hold is applied.
            tau = vector(
                pin.rnea(ik.reduced_robot.model, ik.reduced_robot.data, sol, np.zeros(14), np.zeros(14)),
                (14,),
                'direct-joint gravity torque',
            )
            raw_poses = kin.poses(raw_arm14)
            ref_poses = kin.poses(sol)

            with gate_lock:
                if stop.is_set():
                    break
                arm.ctrl_dual_arm(np.r_[sol, arm.get_current_waist_q()], tau, 0.)
                state.update(
                    reference=ref_poses,
                    raw=raw_poses,
                    q=sol.copy(),
                    tau=tau.copy(),
                    hands=hands.copy(),
                    request=req,
                    index=index,
                    last_ik=time.monotonic(),
                    observed_at=observed_at,
                    ensemble_ids=ids,
                    ensemble_weights=weights,
                    reference_compute_s=compute_s,
                    ik_measured_q=q.copy(),
                )
                if not args.check_only and not state['ever_authorized']:
                    state['initial_body35'] = arm.get_current_motor_q().copy()
                    arm.lowcmd_publisher.envelope = make_envelope(q)
                    state['authorized'] = True
                    state['ever_authorized'] = True
                    (out / 'handoff_packet_contract.json').write_text(json.dumps(dict(
                        mode_machine=reader._last_lowstate.mode_machine,
                        control_mode='direct_joint_arm14',
                        arm_max_velocity_rad_s=max_vel,
                        lock_left_arm=lock_left_arm,
                        enabled_slots=list(range(29)),
                        held_aux_slots=[12, 14],
                        held_body35=state['initial_body35'].tolist(),
                        aux_kp={'12': 60, '14': 40},
                        aux_kd={'12': 1, '14': 1},
                    ), indent=2))
                    print(f'AUTHORIZED Direct-Joint / 250 Hz / RNEA gravity / vmax={max_vel:.2f} rad/s', flush=True)
            checked += 1
            elapsed = time.monotonic() - tick
            if elapsed > .05:
                trace.event('warning', message='30Hz control loop overrun', seconds=elapsed)
            stop.wait(max(0, 1 / 30 - elapsed))
    except Exception as e:
        faults.append(f'{type(e).__name__}: {e}')
        traceback.print_exc()
    finally:
        with gate_lock:
            state['authorized'] = False
            stop.set()
        for _ in range(100):
            try:
                bus.update([(b.STOP, 1), (b.AUTHORIZED, 0), (b.IO_STATUS, 2 if faults else 3)])
                break
            except BlockingIOError:
                time.sleep(.001)
        if mobile is not None:
            mobile.close()
        trace.close()
        reader.close()
        listener.close()
        (out / 'result.json').write_text(json.dumps(dict(
            errors=faults,
            reason=state['reason'],
            writes=state['writes'],
            control_mode='direct_joint_arm14',
            check_cycles=locals().get('checked', 0),
            check_only=args.check_only,
            last_model_request=state['request'],
            feedback_policy=dict(
                arm_timeout_s=FeedbackPolicy.arm_timeout,
                hand_warning_s=FeedbackPolicy.hand_warning,
                hand_timeout_s=FeedbackPolicy.hand_timeout,
                hand_publish_hz_cap=1 / FeedbackPolicy.hand_period,
            ),
            hand_write_batches=arm.lowcmd_publisher.feedback_policy.hand_writes if arm is not None else 0,
        ), indent=2))
        bus.close()
    return int(bool(faults))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('bus', 'socket', 'token', 'output'):
        p.add_argument('--' + k, required=True)
    p.add_argument('--voice-authorize', action='store_true')
    p.add_argument('--snapshot', default=str(SNAPSHOT))
    p.add_argument('--network-interface', default='eno1')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--check-seconds', type=float, default=5.)
    p.add_argument('--disable-mobile-output', action='store_true', default=True)
    p.add_argument('--enable-mobile-output', dest='disable_mobile_output', action='store_false')
    p.add_argument('--disable-mobile-worker', action='store_true', default=True)
    p.add_argument('--enable-mobile-worker', dest='disable_mobile_worker', action='store_false')
    p.add_argument('--home-to-train-start', action='store_true')
    p.add_argument('--home-max-speed', type=float, default=0.25)
    p.add_argument('--home-pose-file', default=None)
    p.add_argument('--arm-max-velocity', type=float, default=0.8)
    p.add_argument('--arm-max-accel', type=float, default=4.0)
    p.add_argument('--envelope-gain', type=float, default=10.0)
    p.add_argument('--target-ema', type=float, default=0.45)
    p.add_argument('--te-age-decay', type=float, default=0.50)
    p.add_argument('--te-arrival-ramp', type=float, default=0.20)
    p.add_argument('--te-expiration-ramp', type=float, default=0.20)
    p.add_argument('--lock-left-arm', action='store_true', default=True)
    p.add_argument('--unlock-left-arm', dest='lock_left_arm', action='store_false')
    p.add_argument('--right-only', action='store_true')
    p.add_argument('--disable-hands', action='store_true')
    p.add_argument('--smoothing', choices=('none', 'te', 'damped', 'te-damped'), default='te-damped')
    p.add_argument('--output-envelope', choices=('on', 'off'), default='on')
    raise SystemExit(run(p.parse_args()))


if __name__ == '__main__':
    main()
