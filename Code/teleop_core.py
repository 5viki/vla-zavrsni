"""Shared 125 Hz teleop loop and standalone runner (see README)."""
import queue
import select
import sys
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation as R

import config as C
from quest_input import QuestInput
from ur3_common import (DigitalInputEdges, DoubleSolenoidGripperController, connect_ur3,
                        reset_quest_teleop_app, wrist3_out_of_hard_bounds)


class TeleopBase:
    name = "base"
    uses_watchdog = False

    def __init__(self, rtde_c, rtde_r, tcp_offset, gripper, quest: QuestInput):
        self.rtde_c = rtde_c
        self.rtde_r = rtde_r
        self.tcp_offset = tcp_offset
        self.gripper = gripper
        self.quest = quest

        init_tcp = np.array(rtde_r.getActualTCPPose(), dtype=float)
        self.active_min_z = min(C.MIN_TCP_Z_M, float(init_tcp[2]) - 0.01)

        self.enabled = False
        self.engaged = False             # clutch currently driving the robot
        self.limit_note = "OK"
        self.cmd_tcp = init_tcp.copy()   # last commanded TCP pose (xyz + rotvec)
        self.extra_action = np.zeros(7)  # method-specific action for logging (DROID velocity)

        self._lock = threading.Lock()
        self._requests = []
        self._events = queue.Queue()
        self._status = {}
        self._last_prog_check = 0.0
        self._prog_running = True
        self._loop_hz = 0.0
        self._last_step_t = None

    # ------------------------------------------------------------------ public API
    def enable(self):
        with self._lock:
            self._requests.append("enable")

    def disable(self):
        with self._lock:
            self._requests.append("disable")

    def request_home(self):
        with self._lock:
            self._requests.append("home")

    def get_status(self) -> dict:
        with self._lock:
            return dict(self._status)

    def pop_events(self):
        """Quest button rising edges (e.g. 'A', 'B', 'Y') for the recorder / runner."""
        out = []
        while True:
            try:
                out.append(self._events.get_nowait())
            except queue.Empty:
                return out

    def run(self, stop_event: threading.Event):
        if self.uses_watchdog and C.USE_RTDE_WATCHDOG:
            self.rtde_c.setWatchdog(C.WATCHDOG_MIN_HZ)
        try:
            while not stop_event.is_set():
                t_start = self.rtde_c.initPeriod()
                self.step()
                self.rtde_c.waitPeriod(t_start)
        finally:
            self._halt()

    # ------------------------------------------------------------------ subclass hooks
    def _motion_tick(self, frame, q, tcp, now):
        raise NotImplementedError

    def _halt(self):
        """Stop motion (servoStop or speedStop) and drop the clutch."""
        raise NotImplementedError

    # ------------------------------------------------------------------ loop body
    def step(self):
        now = time.monotonic()
        if self._last_step_t is not None:   # smoothed loop rate, shown in the GUI (should read ~125)
            dt = max(now - self._last_step_t, 1e-4)
            self._loop_hz = 0.98 * self._loop_hz + 0.02 * (1.0 / dt) if self._loop_hz else 1.0 / dt
        self._last_step_t = now
        if self.uses_watchdog and C.USE_RTDE_WATCHDOG:
            self.rtde_c.kickWatchdog()

        frame = self.quest.poll()
        for key in frame.pressed:
            self._events.put(key)

        with self._lock:
            reqs, self._requests = self._requests, []
        for r in reqs:
            if r == "enable":
                if not self.rtde_c.isProgramRunning():
                    print("\n[teleop] RTDE script not running (protective stop?) - re-uploading")
                    self.rtde_c.reuploadScript()
                self.enabled = True
                self.quest.disarm()          # must release + re-squeeze grip after enabling
            elif r == "disable":
                self.enabled = False
                self._halt()
                self.quest.disarm()
            elif r == "home":
                self._go_home()

        if self.enabled:
            self.gripper.update_from_trigger(frame.trigger)

        q = np.array(self.rtde_r.getActualQ(), dtype=float)
        tcp = np.array(self.rtde_r.getActualTCPPose(), dtype=float)

        if now - self._last_prog_check > 1.0:
            self._prog_running = bool(self.rtde_c.isProgramRunning())
            self._last_prog_check = now

        if not self.enabled:
            if self.engaged:
                self._halt()
            self.limit_note = "disabled"
        elif wrist3_out_of_hard_bounds(float(np.rad2deg(q[5]))):
            if self.engaged:
                self._halt()
            self.limit_note = "wrist3!"
        else:
            self._motion_tick(frame, q, tcp, now)

        if not self.engaged:
            self.cmd_tcp = tcp.copy()
            self.extra_action = np.zeros(7)

        with self._lock:
            self._status = {
                "method": self.name,
                "enabled": self.enabled,
                "engaged": self.engaged,
                "clutch": frame.clutch,
                "tracked": frame.T_right is not None,
                "precision": frame.precision,
                "scale": C.POS_SCALE * self.quest.motion_scale(),
                "limit": self.limit_note,
                "gripper_closed": self.gripper.is_closed,
                "prog_running": self._prog_running,
                "q": q,
                "tcp": tcp,
                "cmd_tcp": self.cmd_tcp.copy(),
                "extra_action": self.extra_action.copy(),
                "loop_hz": self._loop_hz,
            }

    def _go_home(self):
        if C.HOME_Q is None:
            print("\n[teleop] HOME_Q not set in config.py - ignoring home request")
            return
        self._halt()
        self.quest.disarm()
        # asynchronous moveJ so the watchdog keeps being kicked
        self.rtde_c.moveJ(list(C.HOME_Q), C.HOME_SPEED, C.HOME_ACCEL, True)
        time.sleep(0.05)
        while self.rtde_c.getAsyncOperationProgress() >= 0:
            if self.uses_watchdog and C.USE_RTDE_WATCHDOG:
                self.rtde_c.kickWatchdog()
            time.sleep(0.02)
        self.cmd_tcp = np.array(self.rtde_r.getActualTCPPose(), dtype=float)


# ======================================================================================
# Standalone runner (terminal keys + UR digital inputs)
# ======================================================================================
class TerminalKeys:
    """Single-key reader for a Linux terminal (no Enter needed)."""
    def __init__(self):
        self._q = queue.Queue()
        self._old = None
        self._running = True
        if sys.stdin.isatty():
            import termios
            import tty
            self._old = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
            threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        while self._running:
            r, _, _ = select.select([sys.stdin], [], [], 0.1)
            if r:
                self._q.put(sys.stdin.read(1))

    def pop(self):
        out = []
        while not self._q.empty():
            out.append(self._q.get_nowait())
        return out

    def restore(self):
        self._running = False
        if self._old is not None:
            import termios
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old)


def build_teleop(teleop_cls, status_cb=None):
    """Connect Quest + UR3 + gripper and return (teleop, oculus). Shared with the recorder."""
    from oculus_reader.reader import OculusReader

    print("Resetting Quest 3 teleop app and connecting to UR3 CB3.1...")
    reset_quest_teleop_app()
    oculus = OculusReader()
    quest = QuestInput(oculus)

    rtde_c, rtde_r, tcp_offset = connect_ur3()
    gripper = DoubleSolenoidGripperController(
        C.ROBOT_IP, C.GRIPPER_RELEASE_PIN, C.GRIPPER_CONTRACT_PIN, C.SOLENOID_DEADTIME_S)

    if not quest.wait_for_registration(status_cb=status_cb):
        oculus.stop()
        gripper.disable_all()
        rtde_c.stopScript()
        raise RuntimeError("Quest controllers did not register")

    teleop = teleop_cls(rtde_c, rtde_r, tcp_offset, gripper, quest)
    return teleop, oculus


def shutdown(teleop, oculus):
    try:
        oculus.stop()
    finally:
        teleop.gripper.disable_all()
        try:
            teleop.rtde_c.stopScript()
        except Exception:
            pass


HELP = ("Keys: [e] enable  [space] disable  [p] precision  [h] home  [q] quit | "
        f"DI{C.DI_START}=enable DI{C.DI_SAVE}=disable DI{C.DI_ABORT}=abort | "
        f"left {C.PRECISION_TOGGLE_BUTTON}=precision, right grip=clutch, right trigger=gripper")


def run_standalone(teleop_cls):
    teleop, oculus = build_teleop(teleop_cls)
    stop = threading.Event()
    th = threading.Thread(target=teleop.run, args=(stop,), daemon=True)
    th.start()
    keys = TerminalKeys()
    di = DigitalInputEdges(teleop.rtde_r)
    print(HELP)
    print("Teleop is DISABLED. Press [e] or DI4 to enable.")
    last_print = 0.0
    try:
        while th.is_alive():
            for k in keys.pop():
                if k == "e":
                    teleop.enable()
                elif k == " ":
                    teleop.disable()
                elif k == "p":
                    teleop.quest.precision = not teleop.quest.precision
                elif k == "h":
                    teleop.request_home()
                elif k == "q":
                    stop.set()
            fired = di.poll()
            if C.DI_START in fired:
                teleop.enable()
            if C.DI_SAVE in fired or C.DI_ABORT in fired:
                teleop.disable()
            teleop.pop_events()       # Quest A/B are only used by the recorder
            now = time.monotonic()
            if now - last_print > 0.5:
                s = teleop.get_status()
                if s:
                    print(f"\r[{s['method']}] en={int(s['enabled'])} clutch={int(s['engaged'])} "
                          f"track={int(s['tracked'])} prec={int(s['precision'])} scale={s['scale']:.2f} "
                          f"z={s['tcp'][2]:.3f} w3={np.rad2deg(s['q'][5]):6.1f} limit={s['limit']:<8} "
                          f"grip={'closed' if s['gripper_closed'] else 'open  '} prog={int(s['prog_running'])}  ",
                          end="", flush=True)
                last_print = now
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        print("\nStopping UR3 teleoperation cleanly...")
        stop.set()
        th.join(timeout=2.0)
        keys.restore()
        shutdown(teleop, oculus)
