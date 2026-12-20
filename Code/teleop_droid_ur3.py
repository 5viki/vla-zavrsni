"""DROID-style velocity teleop for UR3 with speedL (see README)."""
import numpy as np
from scipy.spatial.transform import Rotation as R

import config as C
from teleop_core import TeleopBase, run_standalone
from ur3_common import clamp_tcp_to_workspace, vr_pose_in_robot_frame, wrist_rotation_block


def droid_action(target_pos, target_rot: R, robot_pos, robot_rot: R, trigger: float):
    """DROID VRPolicy._calculate_action with absolute targets. Returns 7-vector in [-1, 1]."""
    pos_action = (np.asarray(target_pos) - np.asarray(robot_pos)) * C.DROID_POS_ACTION_GAIN
    rot_action = (target_rot * robot_rot.inv()).as_rotvec() * C.DROID_ROT_ACTION_GAIN
    n = np.linalg.norm(pos_action)
    if n > C.DROID_MAX_LIN_VEL:
        pos_action *= C.DROID_MAX_LIN_VEL / n
    n = np.linalg.norm(rot_action)
    if n > C.DROID_MAX_ROT_VEL:
        rot_action *= C.DROID_MAX_ROT_VEL / n
    action = np.concatenate([pos_action, rot_action, [trigger]])
    return np.clip(action, -1.0, 1.0)


def action_to_speed(action):
    """Normalised DROID action -> UR speedL vector [m/s, rad/s], with UR3 caps."""
    v = action[:3] * C.DROID_MAX_LIN_DELTA * C.DROID_POLICY_HZ
    w = action[3:6] * C.DROID_MAX_ROT_DELTA * C.DROID_POLICY_HZ
    n = np.linalg.norm(v)
    if n > C.UR3_MAX_LIN_SPEED:
        v *= C.UR3_MAX_LIN_SPEED / n
    n = np.linalg.norm(w)
    if n > C.UR3_MAX_ROT_SPEED:
        w *= C.UR3_MAX_ROT_SPEED / n
    return np.concatenate([v, w])


class DroidTeleop(TeleopBase):
    name = "droid"
    uses_watchdog = True    # speedL keeps moving if the PC stops; the watchdog stops it

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._reset_anchor_state()
        self._last_pose_t = 0.0

    def _reset_anchor_state(self):
        self.vr_origin_pos = self.vr_origin_rot = None
        self.robot_origin_pos = self.robot_origin_rot = None
        self.last_vr_pos = None
        self.anchor_scale = None
        self.need_reanchor = False
        self.speed = np.zeros(6)

    def _halt(self):
        if self.engaged:
            self.rtde_c.speedStop(C.SPEED_STOP_DECEL)
        self.engaged = False
        self._reset_anchor_state()

    def _reanchor(self, vr_pos, vr_rot, tcp, scale):
        self.vr_origin_pos, self.vr_origin_rot = vr_pos.copy(), vr_rot
        self.robot_origin_pos = tcp[:3].copy()
        self.robot_origin_rot = R.from_rotvec(tcp[3:])
        self.last_vr_pos = vr_pos.copy()
        self.anchor_scale = scale
        self.need_reanchor = False

    def _send(self, speed):
        self.speed = speed
        self.rtde_c.speedL(speed.tolist(), C.SPEEDL_ACCEL, 0.0)

    def _motion_tick(self, frame, q, tcp, now):
        if not frame.clutch:
            if self.engaged:
                self._halt()
            self.limit_note = "OK"
            return

        if frame.T_right is None:
            if self.engaged and (now - self._last_pose_t) < C.TRACKING_LOSS_GRACE_S:
                # decay to zero instead of holding a velocity blindly
                self._send(self.speed * 0.8)
                self.need_reanchor = True
                self.limit_note = "no_track"
                return
            if self.engaged:
                self._halt()
            self.limit_note = "no_track"
            return
        self._last_pose_t = now

        vr_pos, vr_rot = vr_pose_in_robot_frame(frame.T_right)
        scale = C.POS_SCALE * self.quest.motion_scale()          # DROID "spatial_coeff"
        rot_scale = C.ROT_SCALE * (self.quest.motion_scale() if C.SCALE_ROTATION_TOO else 1.0)
        robot_pos, robot_rot = tcp[:3], R.from_rotvec(tcp[3:])

        if not self.engaged:
            self.engaged = True
            self._reanchor(vr_pos, vr_rot, tcp, scale)
            return
        if self.need_reanchor or scale != self.anchor_scale:
            self._reanchor(vr_pos, vr_rot, tcp, scale)
        if np.linalg.norm(vr_pos - self.last_vr_pos) > C.MAX_FRAME_JUMP_M:
            self._reanchor(vr_pos, vr_rot, tcp, scale)
            return
        self.last_vr_pos = vr_pos.copy()

        # --- DROID target: robot_origin + scaled VR offset
        target_pos = self.robot_origin_pos + (vr_pos - self.vr_origin_pos) * scale
        if C.ENABLE_ROTATION:
            delta = R.from_rotvec((vr_rot * self.vr_origin_rot.inv()).as_rotvec() * rot_scale)
            target_rot = delta * self.robot_origin_rot
        else:
            target_rot = self.robot_origin_rot

        # --- your guards on the target
        rz_tool = float((robot_rot.inv() * target_rot).as_rotvec()[2])
        rot_limit = wrist_rotation_block(float(np.rad2deg(q[4])), float(np.rad2deg(q[5])), rz_tool) \
            if C.ENABLE_ROTATION else ""
        if rot_limit:
            self.vr_origin_rot = vr_rot
            self.robot_origin_rot = robot_rot
            target_rot = robot_rot
        clamped, ws_limit = clamp_tcp_to_workspace(target_pos, target_rot, self.tcp_offset, self.active_min_z)
        if ws_limit:
            # re-anchor so hand overshoot past the wall is not "stored up"
            self.vr_origin_pos = vr_pos.copy()
            self.robot_origin_pos = clamped.copy()
            target_pos = clamped
        self.limit_note = ws_limit or rot_limit or "OK"

        action = droid_action(target_pos, target_rot, robot_pos, robot_rot, frame.trigger)
        speed = action_to_speed(action)
        speed = C.DROID_VEL_EMA_ALPHA * speed + (1.0 - C.DROID_VEL_EMA_ALPHA) * self.speed

        # do not drive through the table between clamp updates
        if tcp[2] + speed[2] * C.DT < self.active_min_z and speed[2] < 0:
            speed[2] = 0.0

        self.extra_action = action
        self.cmd_tcp = np.concatenate([target_pos, target_rot.as_rotvec()])
        self._send(speed)


if __name__ == "__main__":
    run_standalone(DroidTeleop)
