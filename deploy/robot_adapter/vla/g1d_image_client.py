"""Receive head + wrist streams using Unitree ZMQ framing.

Two cameras (head + right wrist) by default; pass ``three_camera=True`` to
also subscribe to the left wrist stream for the 3-camera g1d policy.
"""
from __future__ import annotations
import logging
import zmq
from ._unitree_image_transport import ZMQ_SubscriberManager

logger = logging.getLogger(__name__)
CAMERA_KEYS = ("head_camera", "right_wrist_camera")
THREE_CAMERA_KEYS = ("head_camera", "left_wrist_camera", "right_wrist_camera")

class G1DImageClient:
    def __init__(self, host="192.168.123.164", request_port=60000, timeout_ms=3000, three_camera=False):
        self._host = host
        self._closed = False
        self._subscriber_manager = None
        self._three_camera = bool(three_camera)
        keys = THREE_CAMERA_KEYS if self._three_camera else CAMERA_KEYS
        # Fetch live configuration only; never silently use a stale YAML file.
        context = zmq.Context()
        sock = context.socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        try:
            sock.connect(f"tcp://{host}:{request_port}")
            sock.send(b"GET_DATA")
            if not sock.poll(timeout_ms, zmq.POLLIN):
                raise TimeoutError(f"Camera configuration unavailable: {host}:{request_port}")
            self._cam_config = sock.recv_json()
        finally:
            sock.close()
            context.term()
        if not isinstance(self._cam_config, dict):
            raise ValueError("camera configuration must be a mapping")
        self.camera_sources = dict(head_camera='head_camera', right_wrist_camera='right_wrist_camera')
        if self._three_camera:
            self.camera_sources['left_wrist_camera'] = 'left_wrist_camera'
        self._cam_config['policy_camera_sources'] = dict(self.camera_sources)
        for key in keys:
            camera = self._cam_config.get(key, {})
            port = camera.get("zmq_port")
            if not camera.get("enable_zmq") or not isinstance(port, int) or not 0 < port < 65536:
                raise RuntimeError(f"Required camera ZMQ stream unavailable: {key}; "
                                   f"source={self.camera_sources[key]}, serial={camera.get('serial_number')}")
        try:
            self._subscriber_manager = ZMQ_SubscriberManager.get_instance()
            for key in keys:
                self._frame(key)
        except Exception:
            self.close()
            raise
        if self._three_camera:
            logger.info("Subscribed to head + left_wrist + right_wrist: %s", self.camera_sources)
        else:
            logger.info("Subscribed to head + model right_wrist: %s; no model left_wrist stream", self.camera_sources)

    def _frame(self, key):
        if self._closed:
            raise RuntimeError("camera client closed")
        return self._subscriber_manager.subscribe(self._host, self._cam_config[key]["zmq_port"], request_bgr=True)

    def get_cam_config(self):
        return self._cam_config

    def get_head_frame(self):
        return self._frame("head_camera")

    def get_right_wrist_frame(self):
        return self._frame("right_wrist_camera")

    def get_left_wrist_frame(self):
        if self._three_camera:
            return self._frame("left_wrist_camera")
        return None

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._subscriber_manager is not None:
            self._subscriber_manager.close()
