"""Quest 3 input layer on top of oculus_reader (see README)."""
import subprocess
import sys
import time
from dataclasses import dataclass, field

import numpy as np

import config as C
from ur3_common import get_valid_pose


def _analog(buttons: dict, key: str) -> float:
    v = buttons.get(key, 0.0)
    if isinstance(v, (tuple, list)):
        return float(v[0]) if len(v) else 0.0
    return float(v)


def wake_headset():
    """Wake the headset and keep it awake without wearing it (proximity sensor override)."""
    for cmd in (["adb", "shell", "input", "keyevent", "KEYCODE_WAKEUP"],
                ["adb", "shell", "am", "broadcast", "-a", "com.oculus.vrpowermanager.prox_close"]):
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2.0, check=False)
        except Exception:
            pass


@dataclass
class QuestFrame:
    fresh: bool = False                 # new packet since the previous poll
    T_right: np.ndarray | None = None   # 4x4, None if not tracked
    right_ok: bool = False              # right controller reporting buttons
    left_ok: bool = False               # left controller reporting buttons
    grip: float = 0.0
    trigger: float = 0.0
    clutch: bool = False                # grip with hysteresis, gated by arm()
    pressed: set = field(default_factory=set)   # rising edges this poll (e.g. {"A", "X"})
    precision: bool = False


class QuestInput:
    def __init__(self, oculus):
        self.oculus = oculus
        self._last_buttons_obj = None
        self._prev_bool = {}
        self._clutch = False
        self._armed = False             # becomes True once grip has been seen released
        self.precision = False

    # ---------------------------------------------------------------- registration
    def wait_for_registration(self, require_left=C.REQUIRE_LEFT_CONTROLLER,
                              stable_frames=C.REGISTRATION_STABLE_FRAMES,
                              timeout_s=C.REGISTRATION_TIMEOUT_S, status_cb=None) -> bool:
        """
        Blocks until the right controller (and left if required) report stable data.
        status_cb(str) lets the GUI show the same message that the terminal shows.
        """
        wake_headset()
        t0 = time.monotonic()
        streak = 0
        last_wake = t0
        while time.monotonic() - t0 < timeout_s:
            f = self.poll(update_clutch=False)
            ok = f.right_ok and f.T_right is not None and (f.left_ok or not require_left)
            if f.fresh:
                streak = streak + 1 if ok else 0
            msg = (f"Registering controllers | right: {'OK' if f.right_ok and f.T_right is not None else 'press any right button'}"
                   f" | left: {'OK' if f.left_ok else ('press any left button' if require_left else 'not needed')}"
                   f" | stable {min(streak, stable_frames)}/{stable_frames}")
            if status_cb:
                status_cb(msg)
            else:
                print("\r" + msg + "    ", end="", flush=True)
            if streak >= stable_frames:
                if not status_cb:
                    print("\nControllers registered. Release the grip, then squeeze it to move.")
                self._armed = False
                self._clutch = False
                return True
            if time.monotonic() - last_wake > 5.0:   # headset may have gone back to sleep
                wake_headset()
                last_wake = time.monotonic()
            time.sleep(0.01)
        if not status_cb:
            print("\nController registration timed out.", file=sys.stderr)
        return False

    # ---------------------------------------------------------------- per-tick
    def poll(self, update_clutch=True) -> QuestFrame:
        transforms, buttons = self.oculus.get_transformations_and_buttons()
        f = QuestFrame(precision=self.precision)
        # oculus_reader builds a new dict for every packet, so identity tells us it is fresh
        f.fresh = buttons is not None and buttons is not self._last_buttons_obj
        self._last_buttons_obj = buttons
        buttons = buttons or {}

        f.right_ok = "rightTrig" in buttons or "A" in buttons
        f.left_ok = "leftTrig" in buttons or "X" in buttons
        f.T_right = get_valid_pose(transforms, C.RIGHT_POSE_KEY)

        f.trigger = _analog(buttons, "rightTrig")
        if buttons.get("RTr", False) or buttons.get("Rtr", False):
            f.trigger = 1.0
        f.grip = _analog(buttons, "rightGrip")
        if "rightGrip" not in buttons and buttons.get("RG", False):
            f.grip = 1.0

        # rising edges of digital buttons
        for key in ("A", "B", "X", "Y", "RJ", "LJ", "RThU", "LThU"):
            now = bool(buttons.get(key, False))
            if now and not self._prev_bool.get(key, False):
                f.pressed.add(key)
            self._prev_bool[key] = now

        if C.PRECISION_TOGGLE_BUTTON in f.pressed:
            self.precision = not self.precision
        f.precision = self.precision

        if update_clutch:
            if not self._armed:
                if f.grip < C.GRIP_RELEASE:
                    self._armed = True
                self._clutch = False
            elif self._clutch:
                self._clutch = f.grip > C.GRIP_RELEASE
            else:
                self._clutch = f.grip > C.GRIP_ENGAGE
        f.clutch = self._clutch
        return f

    def motion_scale(self) -> float:
        return C.MOTION_SCALE_PRECISION if self.precision else C.MOTION_SCALE_NORMAL

    def disarm(self):
        """Require grip release + re-press before moving again (used after abort)."""
        self._armed = False
        self._clutch = False
