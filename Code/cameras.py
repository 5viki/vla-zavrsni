"""Camera layer for 2x RealSense D435i + Imaging Source (see README)."""
import threading
import time

import cv2
import numpy as np

import config as C


class ImagingSourceIC4Camera:
    def __init__(self, serial: str, fps=C.CAMERA_FPS, width=C.CAMERA_WIDTH, height=C.CAMERA_HEIGHT):
        self.serial, self.fps, self.width, self.height = serial, fps, width, height
        self._frame = None
        self._t = 0.0
        self._lock = threading.Lock()
        self._running = False

    def connect(self):
        import imagingcontrol4 as ic4
        self.ic4 = ic4
        try:
            ic4.Library.init()
        except Exception:
            pass                          # already initialised
        devs = ic4.DeviceEnum.devices()
        dev = next((d for d in devs if d.serial == self.serial), None)
        if dev is None:
            raise RuntimeError(f"Imaging Source {self.serial} not found. Found: {[d.serial for d in devs]}")
        self.grabber = ic4.Grabber()
        self.grabber.device_open(dev)
        pm = self.grabber.device_property_map
        for prop, val in ((ic4.PropId.PIXEL_FORMAT, ic4.PixelFormat.BGR8),
                          (ic4.PropId.WIDTH, self.width),
                          (ic4.PropId.HEIGHT, self.height),
                          (ic4.PropId.ACQUISITION_FRAME_RATE, float(self.fps))):
            try:
                pm.set_value(prop, val)
            except Exception as exc:          # some models need binning/ROI instead
                print(f"[ImagingSource] could not set {prop}={val}: {exc}")
        self.sink = ic4.SnapSink()
        self.grabber.stream_setup(self.sink)
        self._running = True
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        t0 = time.monotonic()
        while self._frame is None and time.monotonic() - t0 < 3.0:
            time.sleep(0.02)
        if self._frame is None:
            raise RuntimeError("Imaging Source camera delivered no frames")

    def _loop(self):
        while self._running:
            try:
                buf = self.sink.snap_single(1000)
                bgr = buf.numpy_copy()
                buf.release()
            except Exception:
                continue
            if bgr.shape[0] != self.height or bgr.shape[1] != self.width:
                bgr = cv2.resize(bgr, (self.width, self.height), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(bgr[..., :3], cv2.COLOR_BGR2RGB)
            with self._lock:
                self._frame, self._t = rgb, time.monotonic()

    def read_latest(self, max_age_ms: int = 500) -> np.ndarray:
        with self._lock:
            frame, t = self._frame, self._t
        if frame is None or (time.monotonic() - t) * 1000 > max_age_ms:
            raise TimeoutError("Imaging Source frame too old")
        return frame

    def disconnect(self):
        self._running = False
        try:
            self._th.join(timeout=2.0)
            self.grabber.stream_stop()
            self.grabber.device_close()
        except Exception:
            pass


def make_camera(spec: dict):
    kind = spec["type"]
    if kind == "realsense":
        from lerobot.cameras.realsense import RealSenseCamera, RealSenseCameraConfig
        return RealSenseCamera(RealSenseCameraConfig(
            serial_number_or_name=str(spec["serial"]), fps=C.CAMERA_FPS,
            width=C.CAMERA_WIDTH, height=C.CAMERA_HEIGHT))
    if kind == "imagingsource" and spec.get("backend", "ic4") == "ic4":
        return ImagingSourceIC4Camera(str(spec["serial"]))
    if kind in ("imagingsource", "opencv"):
        from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
        return OpenCVCamera(OpenCVCameraConfig(
            index_or_path=spec["index_or_path"], fps=C.CAMERA_FPS,
            width=C.CAMERA_WIDTH, height=C.CAMERA_HEIGHT, fourcc=spec.get("fourcc")))
    raise ValueError(f"unknown camera type {kind}")


def open_all(cameras=C.CAMERAS):
    cams = {}
    try:
        for name, spec in cameras.items():
            print(f"[cameras] connecting {name} ({spec['type']})...")
            cam = make_camera(spec)
            cam.connect()
            cams[name] = cam
    except Exception:
        close_all(cams)
        raise
    return cams


def read_all(cams, max_age_ms=200):
    """Latest RGB frame of every camera. Raises TimeoutError if one is stale."""
    return {name: cam.read_latest(max_age_ms=max_age_ms) for name, cam in cams.items()}


def close_all(cams):
    for cam in cams.values():
        try:
            cam.disconnect()
        except Exception:
            pass
