"""Shared configuration for UR3 + Quest 3 teleop and recording (see README)."""
import numpy as np
from scipy.spatial.transform import Rotation as R

# --------------------------------------------------------------------------------------
# Robot connection (from your tuned script)
# --------------------------------------------------------------------------------------
ROBOT_IP = "192.168.40.27"
USE_UPPER_RANGE_REGISTERS = True     # CB3 quirk you rely on (FLAG_UPPER_RANGE_REGISTERS)
CONTROL_HZ = 125.0                   # CB3.1 native RTDE rate
DT = 1.0 / CONTROL_HZ

# --------------------------------------------------------------------------------------
# Quest 3 controller keys (oculus_reader naming)
# --------------------------------------------------------------------------------------
RIGHT_POSE_KEY = "r"
LEFT_POSE_KEY = "l"
QUEST_APP_PACKAGE = "com.rail.oculus.teleop"

# NEW: startup registration. Teleop does not start until both controllers have been
# reporting buttons for this many consecutive frames. Set REQUIRE_LEFT_CONTROLLER=False
# if you ever want to run without the left controller (precision toggle then unavailable).
REQUIRE_LEFT_CONTROLLER = True
REGISTRATION_STABLE_FRAMES = 25      # ~0.3-0.5 s of clean frames from the APK
REGISTRATION_TIMEOUT_S = 60.0

# NEW: clutch hysteresis on the analog right grip, so a slightly relaxed grip does not
# drop the clutch (one of the reasons you had to re-engage so often).
GRIP_ENGAGE = 0.60
GRIP_RELEASE = 0.25
# NEW: keep the clutch for this long when Quest tracking drops for a moment, instead of
# disengaging immediately. Robot holds its last command during the gap.
TRACKING_LOSS_GRACE_S = 0.25

# NEW: button map
PRECISION_TOGGLE_BUTTON = "X"        # left controller, toggles precision mode
SUCCESS_BUTTON = "A"                 # right controller, DROID convention: save episode
FAILURE_BUTTON = "B"                 # right controller, DROID convention: discard episode
START_BUTTON = "Y"                   # left controller: start an episode from your hand

# --------------------------------------------------------------------------------------
# Coordinate alignment (from your tuned script)
# --------------------------------------------------------------------------------------
USER_TO_ROBOT_YAW_DEG = 90
ENABLE_ROTATION = True
ROT_SCALE = 0.65

R_QUEST_TO_USER = np.array([
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
], dtype=float)
R_CALIB = R.from_euler("z", USER_TO_ROBOT_YAW_DEG, degrees=True).as_matrix() @ R_QUEST_TO_USER

# --------------------------------------------------------------------------------------
# Motion scaling
# --------------------------------------------------------------------------------------
POS_SCALE = 0.40                     # your tuned hand-to-robot translation scale
# NEW: multiplier on top of POS_SCALE. Effective scale = POS_SCALE * factor.
#   normal    : 0.40 * 1.5 = 0.60
#   precision : 0.40 * 0.7 = 0.28
# If you meant 1.5 / 0.7 as the absolute hand-to-robot ratio, set POS_SCALE = 1.0.
MOTION_SCALE_NORMAL = 1.5
MOTION_SCALE_PRECISION = 0.7
SCALE_ROTATION_TOO = False           # NEW: True also scales ROT_SCALE by the factor

# --------------------------------------------------------------------------------------
# Position-based servoL tuning (from your tuned script)
# --------------------------------------------------------------------------------------
LOOKAHEAD = 0.18
GAIN = 100
EMA_ALPHA = 0.25
MAX_FRAME_JUMP_M = 0.04
MAX_POS_STEP_M = 0.004
MAX_ROT_STEP_RAD = 0.025

# --------------------------------------------------------------------------------------
# DROID velocity method (NEW). Defaults are DROID's VRPolicy values, then capped for UR3.
# --------------------------------------------------------------------------------------
DROID_POS_ACTION_GAIN = 5.0          # DROID pos_action_gain
DROID_ROT_ACTION_GAIN = 2.0          # DROID rot_action_gain
DROID_MAX_LIN_VEL = 1.0              # DROID max_lin_vel (normalised action units)
DROID_MAX_ROT_VEL = 1.0              # DROID max_rot_vel (normalised action units)
DROID_MAX_LIN_DELTA = 0.075          # DROID robot_ik max_lin_delta [m per policy step]
DROID_MAX_ROT_DELTA = 0.15           # DROID robot_ik max_rot_delta [rad per policy step]
DROID_POLICY_HZ = 15.0               # DROID control_hz; converts normalised action to m/s
# UR3 caps on the resulting Cartesian speed (DROID's raw cap would be 1.125 m/s)
UR3_MAX_LIN_SPEED = 0.25             # m/s
UR3_MAX_ROT_SPEED = 0.8              # rad/s
SPEEDL_ACCEL = 1.0                   # m/s^2 used by speedL
SPEED_STOP_DECEL = 2.0               # m/s^2 used by speedStop
USE_RTDE_WATCHDOG = True             # stops the robot if the PC stops sending (speedL keeps going otherwise)
WATCHDOG_MIN_HZ = 20.0
DROID_VEL_EMA_ALPHA = 0.35           # light smoothing of the velocity command at 125 Hz

# --------------------------------------------------------------------------------------
# UR3 workspace and wrist guards (from your tuned script)
# --------------------------------------------------------------------------------------
UR3_SHOULDER_POS = np.array([0.0, 0.0, 0.1519], dtype=float)
MAX_FLANGE_REACH_M = 0.43
MIN_BASE_XY_M = 0.14
MIN_TCP_Z_M = -0.015
MAX_TCP_Z_M = 0.52
WRIST3_MIN_DEG = 360.0
WRIST3_MAX_DEG = 900
WRIST3_SOFT_MARGIN_DEG = 2.0
WRIST3_HARD_MARGIN_DEG = 3.0
WRIST2_SINGULARITY_MARGIN_DEG = 10.0

# --------------------------------------------------------------------------------------
# Gripper (from your tuned script)
# --------------------------------------------------------------------------------------
GRIPPER_RELEASE_PIN = 1
GRIPPER_CONTRACT_PIN = 2
SOLENOID_DEADTIME_S = 0.025

# --------------------------------------------------------------------------------------
# NEW: run control from the robot cabinet's standard digital inputs (0-indexed DI0..DI7)
# Wire momentary push buttons to 24V -> DI4/DI5/DI6. Rising edge triggers the action.
# --------------------------------------------------------------------------------------
DI_START = 4                         # start teleop (standalone) / start episode (recorder)
DI_SAVE = 5                          # stop and save episode (recorder) / pause teleop (standalone)
DI_ABORT = 6                         # abort: stop motion, discard episode
DI_DEBOUNCE_S = 0.30

# NEW: joint-space home used between episodes (radians). Read it from the pendant or run
#   python -c "import rtde_receive as r; print(r.RTDEReceiveInterface('192.168.40.27').getActualQ())"
# with the robot in your start pose, and paste it here. None disables the Home button.
HOME_Q = None
HOME_SPEED = 0.5                     # rad/s
HOME_ACCEL = 0.5                     # rad/s^2

# --------------------------------------------------------------------------------------
# NEW: cameras. Fill in serial numbers from `python check_cameras.py --list`.
# Names become dataset keys observation.images.<name>.
# --------------------------------------------------------------------------------------
CAMERA_FPS = 30
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERAS = {
    "top":   {"type": "imagingsource", "serial": "CHANGE_ME", "backend": "ic4"},
    "wrist": {"type": "realsense", "serial": "CHANGE_ME"},
    "side":  {"type": "realsense", "serial": "CHANGE_ME"},
}
# Imaging Source fallback for UVC models: {"type": "imagingsource", "backend": "opencv", "index_or_path": "/dev/video4"}

# Mapping from your camera names to the keys smolvla_base was pre-trained with
SMOLVLA_RENAME_MAP = {
    "observation.images.top": "observation.images.camera1",
    "observation.images.wrist": "observation.images.camera2",
    "observation.images.side": "observation.images.camera3",
}

# --------------------------------------------------------------------------------------
# NEW: dataset
# --------------------------------------------------------------------------------------
DATASET_REPO_ID = "local/ur3_pick_place"      # use <hf_user>/<name> only if you want to push to the Hub
DATASET_ROOT = None                            # None -> ~/.cache/huggingface/lerobot/<repo_id>
DATASET_FPS = 30                               # must equal CAMERA_FPS
DEFAULT_TASK = "pick up the cube and place it in the box"
ROBOT_TYPE = "ur3_cb3"
MAX_EPISODE_S = 120.0
AUTO_HOME_AFTER_EPISODE = False                # True: robot returns to HOME_Q after save/discard
PREVIEW_HZ = 10                                # GUI preview rate (keep low, it shares the CPU with the 125 Hz loop)
IMAGE_WRITER_THREADS_PER_CAMERA = 4            # same default as lerobot-record
