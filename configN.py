"""
config.py - Shared Configuration for MARS Robot Control Scripts
"""

# =============================================================================
# ROBOT CONNECTION
# =============================================================================
ROBOT_HOST = '192.168.1.62'
WEBCAM_INDEX = 0

# =============================================================================
# GRIPPER (using setToolDigitalOut)
# =============================================================================
TOOL_OUTPUT_PIN = 0
GRIPPER_WAIT_TIME = 2.0

# =============================================================================
# CALIBRATION FILES
# =============================================================================
CALIBRATION_MATRIX_PATH = 'calibration_matrix.npy'
CALIBRATION_METADATA_PATH = 'calibration_metadata.npy'

# =============================================================================
# CALIBRATION OFFSETS (in METERS)
# =============================================================================
CALIBRATION_OFFSET_X = 0.0
CALIBRATION_OFFSET_Y = 0.19
CALIBRATION_OFFSET_Z = 0.25

# =============================================================================
# MOTION PARAMETERS
# =============================================================================
APPROACH_HEIGHT = 0.23
CARRY_HEIGHT = 0.28      # 5cm higher than approach
PICK_HEIGHT = 0.17
MOVE_SPEED = 0.1
MOVE_ACCEL = 0.3

# =============================================================================
# GOAL/DROP-OFF POSITION [X, Y, Z, Rx, Ry, Rz]
# =============================================================================
GOAL_POSITION = [-0.15, -0.25, 0.55, 0.0, 3.14159, 0.0]

# =============================================================================
# DETECTION SETTINGS
# =============================================================================
TARGET_CLASS = 'Test tube'
CONF_THRESHOLD = 0.35
NMS_THRESHOLD = 0.45
MODEL_PATH = 'best.onnx'

# =============================================================================
# WORKSPACE BOUNDS (meters)
# =============================================================================
WORKSPACE_X_MIN = -0.5
WORKSPACE_X_MAX = 0.5
WORKSPACE_Y_MIN = -0.5
WORKSPACE_Y_MAX = 0.5
WORKSPACE_Z_MIN = 0.3
WORKSPACE_Z_MAX = 0.6

# =============================================================================
# HOME AND CAP POSITIONS [X, Y, Z, Rx, Ry, Rz]
# =============================================================================
HOME_POSITION = [0.0, -0.3, 0.48388, 0.0, 3.14159, 0.0]
CAP_POSITION = [0.1, -0.2, 0.4, 0.0, 3.14159, 0.0]

# =============================================================================
# FILLING PARAMETERS
# =============================================================================
FILLING_OFFSET = 0.08        # 8cm offset in X (backwards from tube)
FILL_HEIGHT_OFFSET = -0.03   # 3cm lower than PICK_HEIGHT for filling

# =============================================================================
# CAPPING PARAMETERS
# =============================================================================
CAPPING_OFFSET_X = -0.005    # X offset: -0.5cm
CAPPING_OFFSET_Y = -0.010    # Y offset: 1.0cm to the right
CAP_ROTATION_ANGLE = 6.28    # 360 degrees = 2*pi radians (full turn)
CAPPING_WAIT_TIME = 1.0      # Wait before capping (seconds)
CAP_HEIGHT = 0.47388         # 1cm below HOME Z (0.48388 - 0.01)

# =============================================================================
# DELIVERY PARAMETERS
# =============================================================================
DELIVERY_OFFSET_Z = 0.02     # Z offset: +2cm higher for delivery

# =============================================================================
# MOVEMENT SPEEDS
# =============================================================================
SLOW_SPEED = 0.05            # Slow speed for safety (m/s)
SLOW_ACCEL = 0.1             # Slow acceleration (m/s^2)
JOINT_SPEED = 0.3            # Wrist rotation speed (rad/s)
JOINT_ACCEL = 0.5            # Wrist rotation acceleration (rad/s^2)

# =============================================================================
# FORCE SENSING PARAMETERS (for capping)
# =============================================================================
FORCE_THRESHOLD = 5.0        # Newtons - contact detection threshold
DESCENT_SPEED = 0.02         # m/s - slow descent speed
DESCENT_STEP = 0.005         # m - 5mm per step
CHECK_INTERVAL = 0.1         # seconds between force checks

# =============================================================================
# AI INFERENCE SETTINGS
# =============================================================================
INPUT_WIDTH = 640
INPUT_HEIGHT = 640

# =============================================================================
# TTA (Test-Time Augmentation) SETTINGS
# =============================================================================
ENABLE_TTA = True
TTA_HFLIP = True
TTA_BRIGHTNESS = True
TTA_BRIGHTNESS_FACTORS = [0.9, 1.0, 1.1]
TTA_MULTI_SCALE = True
TTA_SCALES = [0.9, 1.0, 1.1]

# =============================================================================
# IMAGE ENHANCEMENT SETTINGS
# =============================================================================
ENABLE_ENHANCEMENT = True
ENHANCE_CLAHE = True
ENHANCE_DENOISE = False
ENHANCE_SHARPEN = True

# =============================================================================
# GRAB OFFSET (in pixels)
# =============================================================================
GRAB_OFFSET_X_PIXELS = 0
GRAB_OFFSET_Y_PIXELS = -50   # Grab 50 pixels above center (towards cap)

# =============================================================================
# ASPECT RATIO FILTER
# =============================================================================
MAX_ASPECT_RATIO = 0.7

# =============================================================================
# CLASS LABELS (for AI detection)
# =============================================================================
CLASSES = [
    'Beaker', 'Burette', 'Conical Flask', 'Flat Bottom Flask', 'Funnel',
    'Measuring Cylinder', 'Pear shaped flask', 'Pipette', 'Reagent Bottle',
    'Round Bottom Flask', 'Test tube', 'Titrarion', 'Vial', 'Volumetric flask', 'Wash Bottle'
]

# =============================================================================
# MAXIMUM Z HEIGHT (HOME_POSITION[2])
# =============================================================================
MAX_Z_HEIGHT = 0.48388       # HOME Z - never exceed this
