"""UR3 CB3.1 helpers shared by both teleop methods and the recorder (see README)."""
import socket
import subprocess
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation as R

import config as C


# --------------------------------------------------------------------------------------
# Connection
# --------------------------------------------------------------------------------------
def connect_ur3():
    """Open RTDE control + receive exactly the way your working script does."""
    from rtde_control import RTDEControlInterface
    from rtde_receive import RTDEReceiveInterface

    flags = RTDEControlInterface.FLAG_UPLOAD_SCRIPT
    if C.USE_UPPER_RANGE_REGISTERS:
        flags |= getattr(
            RTDEControlInterface,
            "FLAG_UPPER_REGISTERS",
            getattr(RTDEControlInterface, "FLAG_UPPER_RANGE_REGISTERS", 0),
        )
    rtde_c = RTDEControlInterface(C.ROBOT_IP, C.CONTROL_HZ, flags)
    rtde_r = RTDEReceiveInterface(C.ROBOT_IP)
    try:
        tcp_offset = np.array(rtde_c.getTCPOffset()[:3], dtype=float)
    except Exception:
        tcp_offset = np.zeros(3, dtype=float)
    return rtde_c, rtde_r, tcp_offset


def reset_quest_teleop_app():
    """Force-stop the teleop APK before OculusReader() starts it (unchanged from your script)."""
    try:
        subprocess.run(["adb", "shell", "am", "force-stop", C.QUEST_APP_PACKAGE],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2.0, check=False)
        subprocess.run(["adb", "shell", "am", "broadcast", "-a", "com.oculus.vrpowermanager.prox_close"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2.0, check=False)
        time.sleep(0.8)
    except Exception:
        pass


# --------------------------------------------------------------------------------------
# Pose helpers (unchanged)
# --------------------------------------------------------------------------------------
def get_valid_pose(transforms: dict, preferred_key: str):
    if not transforms:
        return None
    target = preferred_key.strip().lower()
    T = None
    for k, v in transforms.items():
        if str(k).strip().lower() == target:
            T = v
            break
    if T is None:
        return None
    arr = np.asarray(T, dtype=float)
    if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
        return None
    if abs(np.linalg.det(arr[:3, :3]) - 1.0) > 0.05:
        return None
    return arr


def vr_pose_in_robot_frame(T_vr: np.ndarray):
    """Apply your calibrated Quest->robot alignment."""
    pos = C.R_CALIB @ T_vr[:3, 3]
    rot = R.from_matrix(C.R_CALIB @ T_vr[:3, :3] @ C.R_CALIB.T)
    return pos, rot


def clamp_tcp_to_workspace(pos: np.ndarray, rot: R, tcp_offset: np.ndarray, min_z: float):
    clamped = pos.copy()
    reason = ""
    flange_offset_world = rot.apply(tcp_offset)

    if clamped[2] < min_z:
        clamped[2] = min_z
        reason = "floor"
    elif clamped[2] > C.MAX_TCP_Z_M:
        clamped[2] = C.MAX_TCP_Z_M
        reason = "ceiling"

    flange_pos = clamped - flange_offset_world
    xy = flange_pos[:2]
    xy_dist = float(np.linalg.norm(xy))
    if xy_dist < C.MIN_BASE_XY_M:
        if xy_dist > 1e-6:
            flange_pos[:2] = xy * (C.MIN_BASE_XY_M / xy_dist)
        else:
            flange_pos[0] = C.MIN_BASE_XY_M
        clamped = flange_pos + flange_offset_world
        reason = "base"

    flange_pos = clamped - flange_offset_world
    vec = flange_pos - C.UR3_SHOULDER_POS
    dist = float(np.linalg.norm(vec))
    if dist > C.MAX_FLANGE_REACH_M:
        flange_pos = C.UR3_SHOULDER_POS + vec * (C.MAX_FLANGE_REACH_M / dist)
        clamped = flange_pos + flange_offset_world
        clamped[2] = max(clamped[2], min_z)
        reason = "reach"

    return clamped, reason


def limit_step(prev_pos, target_pos, prev_rot: R, target_rot: R):
    dp = target_pos - prev_pos
    dp_norm = float(np.linalg.norm(dp))
    out_pos = prev_pos + dp * (C.MAX_POS_STEP_M / dp_norm) if dp_norm > C.MAX_POS_STEP_M else target_pos

    drot = prev_rot.inv() * target_rot
    ang = float(drot.magnitude())
    if ang > C.MAX_ROT_STEP_RAD:
        out_rot = prev_rot * R.from_rotvec(drot.as_rotvec() * (C.MAX_ROT_STEP_RAD / ang))
    else:
        out_rot = target_rot
    return out_pos, out_rot


# --------------------------------------------------------------------------------------
# Wrist guards, factored out of your main loop so both methods share them
# --------------------------------------------------------------------------------------
def wrist3_out_of_hard_bounds(q5_deg: float) -> bool:
    return (q5_deg < C.WRIST3_MIN_DEG - C.WRIST3_HARD_MARGIN_DEG
            or q5_deg > C.WRIST3_MAX_DEG + C.WRIST3_HARD_MARGIN_DEG)


def wrist_rotation_block(q4_deg: float, q5_deg: float, rz_tool: float) -> str:
    """
    Returns "" if the requested rotation is allowed, else "wrist3" or "w2_sing".
    rz_tool is the tool-Z component of the requested relative rotation (sign decides
    which wrist_3 direction is being asked for).
    """
    if q5_deg <= C.WRIST3_MIN_DEG + C.WRIST3_SOFT_MARGIN_DEG and rz_tool < 0.0:
        return "wrist3"
    if q5_deg >= C.WRIST3_MAX_DEG - C.WRIST3_SOFT_MARGIN_DEG and rz_tool > 0.0:
        return "wrist3"
    w2_mod = abs(q4_deg) % 180.0
    if w2_mod < C.WRIST2_SINGULARITY_MARGIN_DEG or (180.0 - w2_mod) < C.WRIST2_SINGULARITY_MARGIN_DEG:
        return "w2_sing"
    return ""


# --------------------------------------------------------------------------------------
# NEW: rising-edge reader for the cabinet digital inputs (DI4/5/6)
# --------------------------------------------------------------------------------------
class DigitalInputEdges:
    def __init__(self, rtde_r, pins=(C.DI_START, C.DI_SAVE, C.DI_ABORT), debounce_s=C.DI_DEBOUNCE_S):
        self.rtde_r = rtde_r
        self.pins = tuple(pins)
        self.debounce_s = debounce_s
        self._prev = {p: True for p in self.pins}   # assume pressed at start: no edge until released once
        self._last_t = {p: 0.0 for p in self.pins}

    def poll(self):
        """Returns the set of pins that went low->high since the last call."""
        try:
            bits = int(self.rtde_r.getActualDigitalInputBits())
        except Exception:
            return set()
        now = time.monotonic()
        fired = set()
        for p in self.pins:
            state = bool((bits >> p) & 1)
            if state and not self._prev[p] and (now - self._last_t[p]) > self.debounce_s:
                fired.add(p)
                self._last_t[p] = now
            self._prev[p] = state
        return fired


# --------------------------------------------------------------------------------------
# Gripper (unchanged from your script)
# --------------------------------------------------------------------------------------
class DoubleSolenoidGripperController:
    """
    Non-blocking double-solenoid gripper controller using one persistent TCP connection to
    UR3 port 30002, with break-before-make interlock (D1 and D2 never True together).
    """
    def __init__(self, robot_ip, release_pin=1, contract_pin=2, deadtime_s=0.025, debounce_s=0.20):
        if release_pin == contract_pin:
            raise ValueError("release_pin and contract_pin must be distinct pins.")
        self.robot_ip = robot_ip
        self.release_pin = release_pin
        self.contract_pin = contract_pin
        self.deadtime_s = deadtime_s
        self.debounce_s = debounce_s
        self.is_closed = False
        self.last_toggle_t = 0.0
        self._lock = threading.Lock()
        self._desired_closed = False
        self._dirty = True
        self._running = True
        self._sock = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _connect(self):
        sock = socket.create_connection((self.robot_ip, 30002), timeout=2.0)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return sock

    def _drain(self, sock):
        sock.settimeout(0.005)
        try:
            while True:
                data = sock.recv(4096)
                if not data:
                    raise ConnectionResetError("UR3 closed port 30002 connection")
        except socket.timeout:
            pass

    def _send_exclusive(self, sock, d1_release: bool, d2_contract: bool):
        if d1_release and d2_contract:
            raise ValueError("Interlock violation: D1 and D2 cannot both be True.")
        lines = []
        if not d1_release:
            lines.append(f"  set_standard_digital_out({self.release_pin}, False)")
        if not d2_contract:
            lines.append(f"  set_standard_digital_out({self.contract_pin}, False)")
        if d1_release:
            lines.append(f"  set_standard_digital_out({self.release_pin}, True)")
        elif d2_contract:
            lines.append(f"  set_standard_digital_out({self.contract_pin}, True)")
        payload = ("sec gripper_io():\n" + "\n".join(lines) + "\nend\n").encode("utf-8")
        sock.settimeout(1.0)
        sock.sendall(payload)

    def _worker(self):
        while self._running:
            try:
                if self._sock is None:
                    self._sock = self._connect()
                self._drain(self._sock)
                with self._lock:
                    should_send = self._dirty
                    target_closed = self._desired_closed
                    self._dirty = False
                if should_send:
                    self._send_exclusive(self._sock, False, False)
                    t_end = time.monotonic() + self.deadtime_s
                    while time.monotonic() < t_end and self._running:
                        self._drain(self._sock)
                        time.sleep(0.005)
                    if not self._running:
                        break
                    if target_closed:
                        self._send_exclusive(self._sock, False, True)
                    else:
                        self._send_exclusive(self._sock, True, False)
                else:
                    time.sleep(0.005)
            except OSError as exc:
                print(f"\n[Gripper socket warning] {exc} - reconnecting...")
                if self._sock is not None:
                    try:
                        self._sock.close()
                    except OSError:
                        pass
                    self._sock = None
                with self._lock:
                    self._dirty = True
                time.sleep(0.25)

    def update_from_trigger(self, trigger_val: float):
        now = time.monotonic()
        if (now - self.last_toggle_t) < self.debounce_s:
            return
        new_state = self.is_closed
        if not self.is_closed and trigger_val > 0.70:
            new_state = True
        elif self.is_closed and trigger_val < 0.30:
            new_state = False
        if new_state != self.is_closed:
            self.is_closed = new_state
            self.last_toggle_t = now
            with self._lock:
                self._desired_closed = new_state
                self._dirty = True

    def disable_all(self):
        self._running = False
        self._thread.join(timeout=1.0)
        sock = self._sock
        self._sock = None
        try:
            if sock is None:
                sock = self._connect()
            self._send_exclusive(sock, False, False)
        except OSError:
            pass
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
