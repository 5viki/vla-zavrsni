"""Position-based Quest 3 -> UR3 teleop with servoL (see README)."""
import numpy as np
from scipy.spatial.transform import Rotation as R

import config as C
from teleop_core import TeleopBase, run_standalone
from ur3_common import clamp_tcp_to_workspace, limit_step, vr_pose_in_robot_frame, wrist_rotation_block


class PositionTeleop(TeleopBase):
    name = "position"
    uses_watchdog = False   # servoL holds the last target if the PC stalls

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._reset_anchor_state()
        self._last_pose_t = 0.0

    def _reset_anchor_state(self):
        self.vr_origin_pos = self.vr_origin_rot = None
        self.robot_origin_pos = self.robot_origin_rot = None
        self.last_vr_pos = None
        self.smooth_pos = None
        self.prev_cmd_pos = self.prev_cmd_rot = None
        self.held_rot = None
        self.anchor_scale = None
        self.need_reanchor = False

    def _halt(self):
        if self.engaged:
            self.rtde_c.servoStop(2.0)
        self.engaged = False
        self._reset_anchor_state()

    def _reanchor(self, vr_pos, vr_rot, scale):
        """Keep the robot where it is commanded now; make the current hand pose the new origin."""
        self.vr_origin_pos, self.vr_origin_rot = vr_pos.copy(), vr_rot
        self.robot_origin_pos = self.smooth_pos.copy()
        self.robot_origin_rot = self.held_rot
        self.last_vr_pos = vr_pos.copy()
        self.anchor_scale = scale
        self.need_reanchor = False

    def _motion_tick(self, frame, q, tcp, now):
        if not frame.clutch:
            if self.engaged:
                self._halt()
            self.limit_note = "OK"
            return

        if frame.T_right is None:
            # tracking dropout: hold (servoL keeps last target) for a short grace period
            if self.engaged and (now - self._last_pose_t) < C.TRACKING_LOSS_GRACE_S:
                self.need_reanchor = True
                self.limit_note = "no_track"
                return
            if self.engaged:
                self._halt()
            self.limit_note = "no_track"
            return
        self._last_pose_t = now

        vr_pos, vr_rot = vr_pose_in_robot_frame(frame.T_right)
        scale = C.POS_SCALE * self.quest.motion_scale()
        rot_scale = C.ROT_SCALE * (self.quest.motion_scale() if C.SCALE_ROTATION_TOO else 1.0)
        q4_deg, q5_deg = float(np.rad2deg(q[4])), float(np.rad2deg(q[5]))

        if not self.engaged:
            self.engaged = True
            self.smooth_pos = tcp[:3].copy()
            self.held_rot = R.from_rotvec(tcp[3:])
            self.prev_cmd_pos = tcp[:3].copy()
            self.prev_cmd_rot = self.held_rot
            self._reanchor(vr_pos, vr_rot, scale)
            self.limit_note = "OK"
            return

        if self.need_reanchor or scale != self.anchor_scale:
            self._reanchor(vr_pos, vr_rot, scale)

        if np.linalg.norm(vr_pos - self.last_vr_pos) > C.MAX_FRAME_JUMP_M:
            # optical jump: re-anchor so the jump is never executed
            self._reanchor(vr_pos, vr_rot, scale)
            return
        self.last_vr_pos = vr_pos.copy()

        raw_target_pos = self.robot_origin_pos + (vr_pos - self.vr_origin_pos) * scale
        self.smooth_pos = C.EMA_ALPHA * raw_target_pos + (1.0 - C.EMA_ALPHA) * self.smooth_pos

        if not C.ENABLE_ROTATION:
            target_rot = self.robot_origin_rot
            rot_limit = ""
        else:
            delta_rot = vr_rot * self.vr_origin_rot.inv()
            desired_rot = R.from_rotvec(delta_rot.as_rotvec() * rot_scale) * self.robot_origin_rot
            rz_tool = float((self.held_rot.inv() * desired_rot).as_rotvec()[2])
            rot_limit = wrist_rotation_block(q4_deg, q5_deg, rz_tool)
            if rot_limit:
                self.vr_origin_rot = vr_rot
                self.robot_origin_rot = self.held_rot
                target_rot = self.held_rot
            else:
                target_rot = desired_rot
                self.held_rot = target_rot

        clamped_pos, ws_limit = clamp_tcp_to_workspace(self.smooth_pos, target_rot, self.tcp_offset,
                                                       self.active_min_z)
        if ws_limit:
            self.smooth_pos = clamped_pos
            self.vr_origin_pos = vr_pos.copy()
            self.robot_origin_pos = clamped_pos.copy()
        self.limit_note = ws_limit or rot_limit or "OK"

        cmd_pos, cmd_rot = limit_step(self.prev_cmd_pos, self.smooth_pos, self.prev_cmd_rot, target_rot)
        self.prev_cmd_pos, self.prev_cmd_rot = cmd_pos, cmd_rot
        self.cmd_tcp = np.concatenate([cmd_pos, cmd_rot.as_rotvec()])
        self.rtde_c.servoL(self.cmd_tcp.tolist(), 0.0, 0.0, C.DT, C.LOOKAHEAD, C.GAIN)


if __name__ == "__main__":
    run_standalone(PositionTeleop)
