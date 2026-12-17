import socket
import subprocess
import threading
import time
import numpy as np
from scipy.spatial.transform import Rotation as R
from oculus_reader.reader import OculusReader
from rtde_control import RTDEControlInterface
from rtde_receive import RTDEReceiveInterface

# --- UR3 CB3.1 & QUEST 3 CONFIGURATION ---
ROBOT_IP = "192.168.40.27"

# Quest 3 right-controller keys (change RIGHT_POSE_KEY to "l" only if your APK swaps hands)
RIGHT_POSE_KEY = "r"
RIGHT_GRIP_KEY = "RG"

# Coordinate alignment (Quest Y-up -> User Z-up -> UR3 Base Z-up)
# Adjust USER_TO_ROBOT_YAW_DEG in 90 deg steps (0, 90, 180, -90) until pushing
# toward the VR headset moves the UR3 straight away from you.
USER_TO_ROBOT_YAW_DEG = 90
ENABLE_ROTATION = True       # Set False briefly if you want to verify pure XYZ axes first
ROT_SCALE = 0.65             # Scales down hand rotation (0.5..1.0) for smoother wrist control

# Proper right-handed rotation (det = +1):
#   Quest +Z (toward headset) -> User +X (Forward)
#   Quest +X (user left)      -> User +Y (Left)
#   Quest +Y (up)             -> User +Z (Up)
R_QUEST_TO_USER = np.array([
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
], dtype=float)
R_CALIB = R.from_euler("z", USER_TO_ROBOT_YAW_DEG, degrees=True).as_matrix() @ R_QUEST_TO_USER

# UR3 CB3.1 Standard Digital Outputs (0-indexed: DO0..DO7)
# D1 (DO1) = Gripper Release / Open, D2 (DO2) = Gripper Contraction / Close
GRIPPER_RELEASE_PIN = 1
GRIPPER_CONTRACT_PIN = 2
SOLENOID_DEADTIME_S = 0.025  # 25 ms break-before-make gap (both pins False)

# 125 Hz servoL smoothing & step caps
DT = 0.008                   # 125 Hz CB3.1 native loop (8 ms)
LOOKAHEAD = 0.18             # Smooths hand tremor (0.03 to 0.20)
GAIN = 100                   # Low gain prevents motor buzzing (100 to 2000)
POS_SCALE = 0.40             # Hand-to-robot translation scaling
EMA_ALPHA = 0.25             # Position exponential smoothing factor
MAX_FRAME_JUMP_M = 0.04      # Ignore Quest 3 optical occlusion jumps > 4 cm
MAX_POS_STEP_M = 0.004       # Max 4 mm per 8 ms tick (0.5 m/s ceiling)
MAX_ROT_STEP_RAD = 0.025     # Max ~1.4 deg per 8 ms tick

# UR3 CB3.1 safe reachable envelope (prevents PolyScope "Invalid position" popups)
UR3_SHOULDER_POS = np.array([0.0, 0.0, 0.1519], dtype=float)
MAX_FLANGE_REACH_M = 0.43    # Well inside UR3 0.457 m elbow lockout / 0.50 m max reach
MIN_BASE_XY_M = 0.14         # Keep flange outside base column / shoulder singularity
MIN_TCP_Z_M = -0.015           # Table safety floor (meters in UR3 Base Z; adjust to your table)
MAX_TCP_Z_M = 0.52           # Overhead ceiling

# Wrist 3 (joint index 5) allowed rotation range: [360 deg, 540 deg]
WRIST3_MIN_DEG = 360.0
WRIST3_MAX_DEG = 900
WRIST3_SOFT_MARGIN_DEG = 2.0
WRIST3_HARD_MARGIN_DEG = 3.0
WRIST2_SINGULARITY_MARGIN_DEG = 10.0  # Freeze wrist rot near wrist_2 = 0 or +/-180 deg


def reset_quest_teleop_app():
    """
    Force-stop any already-open teleop APK before OculusReader() calls `am start`
    so Quest 3 Horizon OS does not toggle/exit the app every other run.
    """
    try:
        subprocess.run(
            ["adb", "shell", "am", "force-stop", "com.rail.oculus.teleop"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            check=False,
        )
        subprocess.run(
            ["adb", "shell", "am", "broadcast", "-a", "com.oculus.vrpowermanager.prox_close"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            check=False,
        )
        time.sleep(0.8)
    except Exception:
        pass


def get_valid_pose(transforms: dict, preferred_key: str):
    """Look up preferred_key (case-insensitive) and verify it is a valid 4x4 SE(3) matrix."""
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


def clamp_tcp_to_workspace(pos: np.ndarray, rot: R, tcp_offset: np.ndarray, min_z: float):
    """
    Clamp TCP position so the UR3 CB3.1 flange stays inside its solvable workspace
    (outer reach sphere, inner base cylinder, and table Z-floor).
    Returns (clamped_pos, limit_reason_str).
    """
    clamped = pos.copy()
    reason = ""
    flange_offset_world = rot.apply(tcp_offset)

    # 1. Table floor & ceiling on TCP Z
    if clamped[2] < min_z:
        clamped[2] = min_z
        reason = "floor"
    elif clamped[2] > MAX_TCP_Z_M:
        clamped[2] = MAX_TCP_Z_M
        reason = "ceiling"

    # 2. Inner keep-out cylinder around UR3 base column
    flange_pos = clamped - flange_offset_world
    xy = flange_pos[:2]
    xy_dist = float(np.linalg.norm(xy))
    if xy_dist < MIN_BASE_XY_M:
        if xy_dist > 1e-6:
            flange_pos[:2] = xy * (MIN_BASE_XY_M / xy_dist)
        else:
            flange_pos[0] = MIN_BASE_XY_M
        clamped = flange_pos + flange_offset_world
        reason = "base"

    # 3. Outer spherical reach from UR3 shoulder (prevents elbow-lock IK failure)
    flange_pos = clamped - flange_offset_world
    vec = flange_pos - UR3_SHOULDER_POS
    dist = float(np.linalg.norm(vec))
    if dist > MAX_FLANGE_REACH_M:
        flange_pos = UR3_SHOULDER_POS + vec * (MAX_FLANGE_REACH_M / dist)
        clamped = flange_pos + flange_offset_world
        clamped[2] = max(clamped[2], min_z)
        reason = "reach"

    return clamped, reason


def limit_step(prev_pos: np.ndarray, target_pos: np.ndarray, prev_rot: R, target_rot: R):
    """Limit single-tick linear and angular deltas to prevent abrupt IK jumps."""
    dp = target_pos - prev_pos
    dp_norm = float(np.linalg.norm(dp))
    if dp_norm > MAX_POS_STEP_M:
        out_pos = prev_pos + dp * (MAX_POS_STEP_M / dp_norm)
    else:
        out_pos = target_pos

    drot = prev_rot.inv() * target_rot
    ang = float(drot.magnitude())
    if ang > MAX_ROT_STEP_RAD:
        out_rot = prev_rot * R.from_rotvec(drot.as_rotvec() * (MAX_ROT_STEP_RAD / ang))
    else:
        out_rot = target_rot

    return out_pos, out_rot


class DoubleSolenoidGripperController:
    """
    Non-blocking double-solenoid gripper controller using a single persistent
    background TCP connection to UR3 port 30002 (draining its 10 Hz state stream)
    with strict break-before-make mutual exclusion (D1 and D2 never True together).
    """
    def __init__(
        self,
        robot_ip: str,
        release_pin: int = 1,
        contract_pin: int = 2,
        deadtime_s: float = 0.025,
        debounce_s: float = 0.20,
    ):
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
        self._desired_closed = False  # Initial state: released (D1=True, D2=False)
        self._dirty = True
        self._running = True
        self._sock = None

        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _connect(self) -> socket.socket:
        sock = socket.create_connection((self.robot_ip, 30002), timeout=2.0)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return sock

    def _drain(self, sock: socket.socket):
        sock.settimeout(0.005)
        try:
            while True:
                data = sock.recv(4096)
                if not data:
                    raise ConnectionResetError("UR3 closed port 30002 connection")
        except socket.timeout:
            pass

    def _send_exclusive(self, sock: socket.socket, d1_release: bool, d2_contract: bool):
        if d1_release and d2_contract:
            raise ValueError("Interlock violation: D1 (release) and D2 (contract) cannot both be True.")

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
                    self._send_exclusive(self._sock, d1_release=False, d2_contract=False)
                    t_end = time.monotonic() + self.deadtime_s
                    while time.monotonic() < t_end and self._running:
                        self._drain(self._sock)
                        time.sleep(0.005)

                    if not self._running:
                        break

                    if target_closed:
                        self._send_exclusive(self._sock, d1_release=False, d2_contract=True)
                    else:
                        self._send_exclusive(self._sock, d1_release=True, d2_contract=False)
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
            self._send_exclusive(sock, d1_release=False, d2_contract=False)
        except OSError:
            pass
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass


def main():
    print("Resetting Quest 3 teleop app and connecting to UR3 CB3.1...")
    reset_quest_teleop_app()
    oculus = OculusReader()

    upper_flag = getattr(
        RTDEControlInterface,
        "FLAG_UPPER_REGISTERS",
        getattr(RTDEControlInterface, "FLAG_UPPER_RANGE_REGISTERS", 0),
    )
    rtde_flags = RTDEControlInterface.FLAG_UPLOAD_SCRIPT | upper_flag

    rtde_c = RTDEControlInterface(ROBOT_IP, 125.0, rtde_flags)
    rtde_r = RTDEReceiveInterface(ROBOT_IP)

    try:
        tcp_offset = np.array(rtde_c.getTCPOffset()[:3], dtype=float)
    except Exception:
        tcp_offset = np.zeros(3, dtype=float)

    gripper = DoubleSolenoidGripperController(
        robot_ip=ROBOT_IP,
        release_pin=GRIPPER_RELEASE_PIN,
        contract_pin=GRIPPER_CONTRACT_PIN,
        deadtime_s=SOLENOID_DEADTIME_S,
    )

    init_tcp = np.array(rtde_r.getActualTCPPose(), dtype=float)
    active_min_z = min(MIN_TCP_Z_M, float(init_tcp[2]) - 0.01)
    q_init_deg = float(np.rad2deg(rtde_r.getActualQ()[5]))
    print(
        f"prog={rtde_c.isProgramRunning()} | spd={rtde_r.getSpeedScaling():.2f} | "
        f"init_z={init_tcp[2]:.3f}m (floor={active_min_z:.3f}m) | "
        f"tcp_off={np.round(tcp_offset, 3).tolist()} | wrist_3={q_init_deg:.1f}deg"
    )

    clutch_engaged = False
    vr_origin_pos, vr_origin_rot = None, None
    robot_origin_pos, robot_origin_rot = None, None
    last_vr_pos = None
    smooth_pos = None
    prev_cmd_pos, prev_cmd_rot = None, None
    held_rot = None
    last_status_t = 0.0
    limit_note = "OK"

    print(
        f"Ready! Yaw={USER_TO_ROBOT_YAW_DEG:.0f}deg | Rot={'ON' if ENABLE_ROTATION else 'OFF'}. "
        "Hold Right Grip (RG) to move, Right Trigger (Rtr) for gripper. Ctrl+C to quit."
    )
    try:
        while True:
            t_start = rtde_c.initPeriod()
            transforms, buttons = oculus.get_transformations_and_buttons()

            # 1. Gripper runs outside clutch block
            r_trigger = 0.0
            r_grip_val = 0.0
            grip_pressed = False
            if buttons:
                if "rightTrig" in buttons:
                    trig_raw = buttons["rightTrig"]
                    r_trigger = float(trig_raw[0]) if isinstance(trig_raw, (tuple, list)) else float(trig_raw)
                if buttons.get("Rtr", False) or buttons.get("RTr", False):
                    r_trigger = 1.0

                if "rightGrip" in buttons:
                    grip_raw = buttons["rightGrip"]
                    r_grip_val = float(grip_raw[0]) if isinstance(grip_raw, (tuple, list)) else float(grip_raw)
                grip_pressed = bool(buttons.get(RIGHT_GRIP_KEY, False)) or (r_grip_val > 0.5)
                gripper.update_from_trigger(r_trigger)

            # 2. Live UR3 state & pose check
            q_now = rtde_r.getActualQ()
            q4_deg = float(np.rad2deg(q_now[4]))
            q5_deg = float(np.rad2deg(q_now[5]))
            tcp_now = np.array(rtde_r.getActualTCPPose(), dtype=float)
            T_vr = get_valid_pose(transforms, RIGHT_POSE_KEY)
            has_pose = T_vr is not None

            out_of_hard_bounds = (
                q5_deg < (WRIST3_MIN_DEG - WRIST3_HARD_MARGIN_DEG)
                or q5_deg > (WRIST3_MAX_DEG + WRIST3_HARD_MARGIN_DEG)
            )

            now = time.monotonic()
            if (now - last_status_t) >= 1.0:
                print(
                    f"\rprog={rtde_c.isProgramRunning()} | pose({RIGHT_POSE_KEY})={has_pose} | "
                    f"clutch={clutch_engaged} | tcp_z={tcp_now[2]:.3f}m | "
                    f"wrist3={q5_deg:5.1f}deg | limit={limit_note:<8} | closed={gripper.is_closed}   ",
                    end="",
                    flush=True,
                )
                last_status_t = now

            if out_of_hard_bounds:
                if clutch_engaged:
                    rtde_c.servoStop(2.0)
                    clutch_engaged = False
                limit_note = "wrist3!"
                rtde_c.waitPeriod(t_start)
                continue

            # 3. Relative 6-DoF streaming with workspace wall & singularity guard
            if not grip_pressed or not has_pose:
                if clutch_engaged:
                    rtde_c.servoStop(2.0)
                    clutch_engaged = False
                limit_note = "OK"
            else:
                vr_pos = R_CALIB @ T_vr[:3, 3]
                vr_rot = R.from_matrix(R_CALIB @ T_vr[:3, :3] @ R_CALIB.T)

                if not clutch_engaged:
                    clutch_engaged = True
                    vr_origin_pos, vr_origin_rot = vr_pos.copy(), vr_rot
                    last_vr_pos = vr_pos.copy()
                    robot_origin_pos = tcp_now[:3].copy()
                    robot_origin_rot = R.from_rotvec(tcp_now[3:])
                    smooth_pos = robot_origin_pos.copy()
                    prev_cmd_pos = robot_origin_pos.copy()
                    prev_cmd_rot = robot_origin_rot
                    held_rot = robot_origin_rot
                    limit_note = "OK"
                else:
                    if np.linalg.norm(vr_pos - last_vr_pos) > MAX_FRAME_JUMP_M:
                        last_vr_pos = vr_pos.copy()
                        rtde_c.waitPeriod(t_start)
                        continue
                    last_vr_pos = vr_pos.copy()

                    # Position delta + EMA smoothing
                    raw_target_pos = robot_origin_pos + (vr_pos - vr_origin_pos) * POS_SCALE
                    smooth_pos = EMA_ALPHA * raw_target_pos + (1.0 - EMA_ALPHA) * smooth_pos

                    # Orientation delta (damped) + wrist_2 singularity & wrist_3 limit guards
                    if not ENABLE_ROTATION:
                        target_rot = robot_origin_rot
                        rot_limit = ""
                    else:
                        delta_rot = vr_rot * vr_origin_rot.inv()
                        scaled_delta = R.from_rotvec(delta_rot.as_rotvec() * ROT_SCALE)
                        desired_rot = scaled_delta * robot_origin_rot

                        rel_rotvec = (held_rot.inv() * desired_rot).as_rotvec()
                        rz_tool = float(rel_rotvec[2])
                        blocked_w3_low = q5_deg <= (WRIST3_MIN_DEG + WRIST3_SOFT_MARGIN_DEG) and rz_tool < 0.0
                        blocked_w3_high = q5_deg >= (WRIST3_MAX_DEG - WRIST3_SOFT_MARGIN_DEG) and rz_tool > 0.0

                        w2_mod = abs(q4_deg) % 180.0
                        near_w2_sing = (
                            w2_mod < WRIST2_SINGULARITY_MARGIN_DEG
                            or (180.0 - w2_mod) < WRIST2_SINGULARITY_MARGIN_DEG
                        )

                        if blocked_w3_low or blocked_w3_high:
                            vr_origin_rot = vr_rot
                            robot_origin_rot = held_rot
                            target_rot = held_rot
                            rot_limit = "wrist3"
                        elif near_w2_sing:
                            vr_origin_rot = vr_rot
                            robot_origin_rot = held_rot
                            target_rot = held_rot
                            rot_limit = "w2_sing"
                        else:
                            target_rot = desired_rot
                            held_rot = target_rot
                            rot_limit = ""

                    # Clamp inside UR3 reachable workspace; re-anchor origin on wall contact
                    clamped_pos, ws_limit = clamp_tcp_to_workspace(
                        smooth_pos, target_rot, tcp_offset, active_min_z
                    )
                    if ws_limit:
                        smooth_pos = clamped_pos
                        vr_origin_pos = vr_pos.copy()
                        robot_origin_pos = clamped_pos.copy()

                    limit_note = ws_limit or rot_limit or "OK"

                    # Per-tick step cap for smooth, fault-free servoL
                    cmd_pos, cmd_rot = limit_step(prev_cmd_pos, smooth_pos, prev_cmd_rot, target_rot)
                    prev_cmd_pos, prev_cmd_rot = cmd_pos, cmd_rot

                    target_pose = np.concatenate([cmd_pos, cmd_rot.as_rotvec()]).tolist()
                    rtde_c.servoL(target_pose, 0.0, 0.0, DT, LOOKAHEAD, GAIN)

            rtde_c.waitPeriod(t_start)
    except KeyboardInterrupt:
        print("\nStopping UR3 CB3.1 teleoperation cleanly...")
    finally:
        oculus.stop()
        gripper.disable_all()
        rtde_c.servoStop()
        rtde_c.stopScript()


if __name__ == "__main__":
    main()