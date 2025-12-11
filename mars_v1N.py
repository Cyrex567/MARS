
import cv2
import numpy as np
import onnxruntime as ort
import rtde_control
import rtde_receive
import rtde_io
import time
import sys
import os

# =============================================================================
# BOOT ANIMATION
# =============================================================================

def animated_boot():
    """Display animated ASCII boot sequence."""
    try:
        from mars_boot import print_mars_logo
        print_mars_logo()
        time.sleep(1)
    except ImportError:
        pass
    
    # Additional animated startup
    frames = [
        "【▓░░░░░░░░░】 Initializing...",
        "【▓▓░░░░░░░░】 Loading AI...",
        "【▓▓▓░░░░░░░】 Connecting Robot...",
        "【▓▓▓▓░░░░░░】 Calibration Ready...",
        "【▓▓▓▓▓░░░░░】 Vision Online...",
        "【▓▓▓▓▓▓░░░░】 Gripper Ready...",
        "【▓▓▓▓▓▓▓░░░】 Almost There...",
        "【▓▓▓▓▓▓▓▓░░】 Final Checks...",
        "【▓▓▓▓▓▓▓▓▓░】 Warming Up...",
        "【▓▓▓▓▓▓▓▓▓▓】 MARS ONLINE!",
    ]
    
    print("\n" + "="*60)
    for frame in frames:
        sys.stdout.write(f"\r  {frame}")
        sys.stdout.flush()
        time.sleep(0.25)
    print("\n" + "="*60 + "\n")


def filling_animation(duration=5):
    """Display terminal animation for simulated filling."""
    print("\n" + "="*50)
    print("  💧 FILLING IN PROGRESS...")
    print("="*50)
    
    drops = ["💧", "💦", "🌊", "💧"]
    bar_width = 30
    start_time = time.time()
    
    while time.time() - start_time < duration:
        elapsed = time.time() - start_time
        progress = elapsed / duration
        filled = int(bar_width * progress)
        empty = bar_width - filled
        
        drop = drops[int(elapsed * 3) % len(drops)]
        bar = "█" * filled + "░" * empty
        percent = int(progress * 100)
        
        sys.stdout.write(f"\r  {drop} [{bar}] {percent}% ")
        sys.stdout.flush()
        time.sleep(0.1)
    
    print(f"\n  ✅ Filling Complete!")
    print("="*50 + "\n")


# =============================================================================
# IMPORT CONFIG
# =============================================================================

try:
    from config import (
        ROBOT_HOST, WEBCAM_INDEX, TOOL_OUTPUT_PIN, GRIPPER_WAIT_TIME,
        CALIBRATION_MATRIX_PATH, CALIBRATION_METADATA_PATH,
        CALIBRATION_OFFSET_X, CALIBRATION_OFFSET_Y, CALIBRATION_OFFSET_Z,
        APPROACH_HEIGHT, CARRY_HEIGHT, PICK_HEIGHT, MOVE_SPEED, MOVE_ACCEL,
        HOME_POSITION, GOAL_POSITION, CAP_POSITION,
        TARGET_CLASS, CONF_THRESHOLD, NMS_THRESHOLD, MODEL_PATH,
        WORKSPACE_X_MIN, WORKSPACE_X_MAX, WORKSPACE_Y_MIN, WORKSPACE_Y_MAX,
        WORKSPACE_Z_MIN, WORKSPACE_Z_MAX
    )
    CONFIG_LOADED = True
except ImportError as e:
    print(f"⚠️  Config import error: {e}")
    CONFIG_LOADED = False
    # Fallbacks
    ROBOT_HOST = '192.168.1.62'
    WEBCAM_INDEX = 0
    TOOL_OUTPUT_PIN = 0
    GRIPPER_WAIT_TIME = 2.0
    CALIBRATION_MATRIX_PATH = 'calibration_matrix.npy'
    CALIBRATION_METADATA_PATH = 'calibration_metadata.npy'
    CALIBRATION_OFFSET_X = 0.0
    CALIBRATION_OFFSET_Y = 0.16
    CALIBRATION_OFFSET_Z = 0.25
    APPROACH_HEIGHT = 0.23
    CARRY_HEIGHT = 0.28
    PICK_HEIGHT = 0.17
    MOVE_SPEED = 0.1
    MOVE_ACCEL = 0.3
    HOME_POSITION = [0.0, -0.3, 0.4, 0.0, 3.14159, 0.0]
    GOAL_POSITION = [-0.15, -0.25, 0.55, 0.0, 3.14159, 0.0]
    CAP_POSITION = [0.1, -0.2, 0.4, 0.0, 3.14159, 0.0]
    TARGET_CLASS = 'Test tube'
    CONF_THRESHOLD = 0.35
    NMS_THRESHOLD = 0.45
    MODEL_PATH = 'best.onnx'
    WORKSPACE_X_MIN, WORKSPACE_X_MAX = -0.5, 0.5
    WORKSPACE_Y_MIN, WORKSPACE_Y_MAX = -0.5, 0.5
    WORKSPACE_Z_MIN, WORKSPACE_Z_MAX = 0.1, 0.6

# Try to import FILLING_OFFSET, default to 0.08m (8cm offset)
try:
    from config import FILLING_OFFSET
except ImportError:
    FILLING_OFFSET = 0.08  # 8cm offset in X


# =============================================================================
# LOCAL SETTINGS
# =============================================================================

INPUT_WIDTH = 640
INPUT_HEIGHT = 640
SLOW_SPEED = 0.05  # Slower for safety
SLOW_ACCEL = 0.1
FILL_HEIGHT = PICK_HEIGHT - 0.03  # 3cm lower than pick height for filling

# Capping parameters (separate from filling)
CAPPING_OFFSET_X = -0.005    # X offset: -0.5cm
CAPPING_OFFSET_Y = -0.010    # Y offset: 1.0cm to the right
CAP_ROTATION_ANGLE = 6.28    # 360 degrees = 2*pi radians (full turn)
CAPPING_WAIT_TIME = 1.0      # Wait before capping (seconds)
CAP_HEIGHT = 0.48388 - 0.01  # 1cm below HOME Z (home_z = 0.48388)

# Delivery parameters
DELIVERY_OFFSET_Z = 0.02     # Z offset: +2cm higher for delivery

# TTA Settings
ENABLE_TTA = True
TTA_HFLIP = True
TTA_BRIGHTNESS = True
TTA_BRIGHTNESS_FACTORS = [0.9, 1.0, 1.1]

# Class labels
CLASSES = [
    'Beaker', 'Burette', 'Conical Flask', 'Flat Bottom Flask', 'Funnel',
    'Measuring Cylinder', 'Pear shaped flask', 'Pipette', 'Reagent Bottle',
    'Round Bottom Flask', 'Test tube', 'Titrarion', 'Vial', 'Volumetric flask', 'Wash Bottle'
]


# =============================================================================
# GLOBAL STATE
# =============================================================================

class RobotState:
    def __init__(self):
        self.rtde_c = None
        self.rtde_r = None
        self.rtde_io = None
        self.onnx_session = None
        self.calibration_matrix = None
        self.tube_position = None  # (robot_x, robot_y) of detected tube
        self.is_manual_selection = False  # True if user drew manual rectangle
        self.connected = False

state = RobotState()

# Maximum allowed Z height (HOME Z)
MAX_Z_HEIGHT = 0.48388  # HOME_POSITION[2]

def safe_z(z):
    """Clamp Z value to never exceed HOME height (prevents protective stop)."""
    if z > MAX_Z_HEIGHT:
        print(f"   ⚠️ Z clamped: {z*1000:.0f}mm → {MAX_Z_HEIGHT*1000:.0f}mm (HOME limit)")
        return MAX_Z_HEIGHT
    return z


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def load_calibration_matrix():
    """Load calibration matrix from file."""
    if not os.path.exists(CALIBRATION_MATRIX_PATH):
        print(f"❌ Calibration not found: {CALIBRATION_MATRIX_PATH}")
        return None
    matrix = np.load(CALIBRATION_MATRIX_PATH)
    print(f"✅ Calibration loaded: {matrix.shape}")
    return matrix


def pixel_to_robot(pixel_x, pixel_y, matrix):
    """Convert pixel to robot coordinates with offset."""
    pixel_pt = np.array([pixel_x, pixel_y, 1.0], dtype=np.float32)
    
    if matrix.shape == (2, 3):
        robot_coords = matrix @ pixel_pt
    elif matrix.shape == (3, 3):
        result = matrix @ pixel_pt
        robot_coords = result[:2] / result[2]
    else:
        raise ValueError(f"Unknown matrix shape: {matrix.shape}")
    
    # Apply offsets
    robot_coords[0] += CALIBRATION_OFFSET_X
    robot_coords[1] += CALIBRATION_OFFSET_Y
    
    return robot_coords[0], robot_coords[1]


def open_gripper():
    """Open RG2 gripper via setToolDigitalOut."""
    print("   ✋ Opening gripper...")
    state.rtde_io.setToolDigitalOut(TOOL_OUTPUT_PIN, False)
    time.sleep(GRIPPER_WAIT_TIME)
    print("   ✅ Gripper open.")


def close_gripper():
    """Close RG2 gripper via setToolDigitalOut."""
    print("   👊 Closing gripper...")
    state.rtde_io.setToolDigitalOut(TOOL_OUTPUT_PIN, True)
    time.sleep(GRIPPER_WAIT_TIME)
    print("   ✅ Gripper closed.")


def move_to(pose, speed=None, accel=None, label="position"):
    """Move robot to a pose."""
    if speed is None:
        speed = SLOW_SPEED
    if accel is None:
        accel = SLOW_ACCEL
    
    print(f"   🚀 Moving to {label}...")
    state.rtde_c.moveL(pose, speed, accel)
    print(f"   ✅ Arrived at {label}.")


def move_to_xy_z(robot_x, robot_y, z, label="target"):
    """Move to XY at specified Z, preserving orientation. Z is clamped to HOME height."""
    current = state.rtde_r.getActualTCPPose()
    final_z = safe_z(z + CALIBRATION_OFFSET_Z)  # Clamp to never exceed HOME
    target = [robot_x, robot_y, final_z, 
              current[3], current[4], current[5]]
    move_to(target, label=label)
    return target


def rotate_wrist_3(delta_angle):
    """
    Rotate ONLY wrist 3 (joint 6) by delta_angle radians.
    Uses joint-space movement to isolate the rotation to the end effector,
    keeping all other joints fixed and the arm pointing straight down.
    """
    print(f"   🔄 Rotating wrist 3 by {np.degrees(delta_angle):.1f}°...")
    
    # Get current joint positions (q0-q5 for joints 1-6)
    current_joints = state.rtde_r.getActualQ()
    target_joints = list(current_joints)
    
    # Only modify joint 6 (wrist 3) - index 5
    target_joints[5] += delta_angle
    
    # Move in joint space - only wrist 3 rotates
    joint_speed = 0.3  # rad/s (slow and controlled)
    joint_accel = 0.5  # rad/s^2
    state.rtde_c.moveJ(target_joints, joint_speed, joint_accel)
    
    print("   ✅ Wrist 3 rotation complete.")


# =============================================================================
# IMAGE ENHANCEMENT (Full from main_v2)
# =============================================================================

# Enhancement settings
ENABLE_ENHANCEMENT = True
ENHANCE_CLAHE = True
ENHANCE_DENOISE = False
ENHANCE_SHARPEN = True

# TTA Settings
TTA_MULTI_SCALE = True
TTA_SCALES = [0.9, 1.0, 1.1]

# Grab offset (pixels)
GRAB_OFFSET_X_PIXELS = 0
GRAB_OFFSET_Y_PIXELS = -50  # Grab 50 pixels above center (towards cap)

# Aspect ratio filter
MAX_ASPECT_RATIO = 0.7


def enhance_image(image_bgr):
    """
    Apply image enhancements to improve detection in challenging conditions.
    - CLAHE: Improves contrast in poorly lit areas
    - Sharpening: Makes edges more distinct
    - Denoising: Removes camera noise (slow)
    """
    if not ENABLE_ENHANCEMENT:
        return image_bgr
    
    enhanced = image_bgr.copy()
    
    # CLAHE (Contrast Limited Adaptive Histogram Equalization)
    if ENHANCE_CLAHE:
        lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    # Sharpening kernel
    if ENHANCE_SHARPEN:
        kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ], dtype=np.float32)
        enhanced = cv2.filter2D(enhanced, -1, kernel)
    
    # Denoising (slow but effective)
    if ENHANCE_DENOISE:
        enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 6, 6, 7, 21)
    
    return enhanced


def adjust_brightness(image, factor):
    """Adjust image brightness by a factor (1.0 = no change)."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv = hsv.astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
    hsv = hsv.astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


# =============================================================================
# AI DETECTION (Full TTA from main_v2)
# =============================================================================

def preprocess(image_bgr):
    """Preprocess image for YOLO inference."""
    h, w, _ = image_bgr.shape
    scale = min(INPUT_WIDTH / w, INPUT_HEIGHT / h)
    new_w, new_h = int(w * scale), int(h * scale)
    image_resized = cv2.resize(image_bgr, (new_w, new_h))
    
    padded_image = np.full((INPUT_HEIGHT, INPUT_WIDTH, 3), 114, dtype=np.uint8)
    dx, dy = (INPUT_WIDTH - new_w) // 2, (INPUT_HEIGHT - new_h) // 2
    padded_image[dy:dy + new_h, dx:dx + new_w] = image_resized
    image_rgb = cv2.cvtColor(padded_image, cv2.COLOR_BGR2RGB)
    image_normalized = image_rgb.astype(np.float32) / 255.0
    image_chw = np.transpose(image_normalized, (2, 0, 1))
    return np.expand_dims(image_chw, axis=0), scale, dx, dy


def postprocess(output, original_image, scale, dx, dy):
    """Postprocess YOLO output to get detections."""
    outputs = np.transpose(np.squeeze(output), (1, 0))
    boxes = []
    scores = []
    class_ids = []
    orig_h, orig_w = original_image.shape[:2]
    
    for row in outputs:
        class_scores = row[4:]
        class_id = np.argmax(class_scores)
        max_score = class_scores[class_id]
        
        if max_score > CONF_THRESHOLD:
            cx, cy, w, h = row[0:4]
            
            # Filter test tubes by aspect ratio
            if h > 0 and CLASSES[class_id] == TARGET_CLASS:
                aspect_ratio = w / h
                if aspect_ratio >= MAX_ASPECT_RATIO:
                    continue
            
            # Convert back to original image coordinates
            cx_unpad = cx - dx
            cy_unpad = cy - dy
            cx_orig = cx_unpad / scale
            cy_orig = cy_unpad / scale
            w_orig = w / scale
            h_orig = h / scale
            
            left = int(cx_orig - w_orig / 2)
            top = int(cy_orig - h_orig / 2)
            width = int(w_orig)
            height = int(h_orig)
            center_x = int(cx_orig)
            center_y = int(cy_orig)
            
            boxes.append({
                'box': [left, top, width, height],
                'center': (center_x, center_y),
                'score': float(max_score),
                'class_id': class_id
            })
            scores.append(float(max_score))
            class_ids.append(class_id)
    
    # Apply NMS
    if len(boxes) > 0:
        nms_boxes = [[b['box'][0], b['box'][1], b['box'][2], b['box'][3]] for b in boxes]
        indices = cv2.dnn.NMSBoxes(nms_boxes, scores, CONF_THRESHOLD, NMS_THRESHOLD)
        
        if len(indices) > 0:
            return [boxes[i] for i in indices.flatten()]
    
    return []


def run_single_inference(image, orig_shape):
    """Run inference on a single image and return raw detections."""
    input_tensor, scale, dx, dy = preprocess(image)
    input_name = state.onnx_session.get_inputs()[0].name
    output_name = state.onnx_session.get_outputs()[0].name
    outputs = state.onnx_session.run([output_name], {input_name: input_tensor})
    return postprocess(outputs[0], image, scale, dx, dy)


def calculate_iou(box1, box2):
    """Calculate Intersection over Union between two boxes [x, y, w, h]."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    box1_x1, box1_y1, box1_x2, box1_y2 = x1, y1, x1 + w1, y1 + h1
    box2_x1, box2_y1, box2_x2, box2_y2 = x2, y2, x2 + w2, y2 + h2
    
    inter_x1 = max(box1_x1, box2_x1)
    inter_y1 = max(box1_y1, box2_y1)
    inter_x2 = min(box1_x2, box2_x2)
    inter_y2 = min(box1_y2, box2_y2)
    
    if inter_x2 < inter_x1 or inter_y2 < inter_y1:
        return 0.0
    
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    box1_area = w1 * h1
    box2_area = w2 * h2
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0


def merge_detections(all_detections, iou_threshold=0.5):
    """Merge detections from multiple TTA passes."""
    if not all_detections:
        return []
    
    flat_detections = []
    for dets in all_detections:
        flat_detections.extend(dets)
    
    if not flat_detections:
        return []
    
    by_class = {}
    for det in flat_detections:
        cid = det['class_id']
        if cid not in by_class:
            by_class[cid] = []
        by_class[cid].append(det)
    
    merged = []
    for class_id, class_dets in by_class.items():
        boxes = [[d['box'][0], d['box'][1], d['box'][2], d['box'][3]] for d in class_dets]
        scores = [d['score'] for d in class_dets]
        
        indices = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRESHOLD * 0.8, iou_threshold)
        
        if len(indices) > 0:
            for i in indices.flatten():
                det = class_dets[i].copy()
                
                overlap_count = 1
                for j, other_det in enumerate(class_dets):
                    if i != j:
                        iou = calculate_iou(det['box'], other_det['box'])
                        if iou > 0.3:
                            overlap_count += 1
                
                det['score'] = min(det['score'] * (1 + 0.1 * (overlap_count - 1)), 0.99)
                det['tta_count'] = overlap_count
                merged.append(det)
    
    return merged


def detect_with_tta(frame):
    """
    Test-Time Augmentation: Run multiple augmented inferences and merge results.
    """
    all_detections = []
    orig_shape = frame.shape
    augmentation_log = []
    
    # Base detection
    enhanced = enhance_image(frame)
    base_dets = run_single_inference(enhanced, orig_shape)
    all_detections.append(base_dets)
    augmentation_log.append(f"Base: {len(base_dets)}")
    
    if not ENABLE_TTA:
        return base_dets
    
    # Horizontal flip
    if TTA_HFLIP:
        flipped = cv2.flip(enhanced, 1)
        flip_dets = run_single_inference(flipped, orig_shape)
        
        for det in flip_dets:
            det['center'] = (orig_shape[1] - det['center'][0], det['center'][1])
            det['box'][0] = orig_shape[1] - det['box'][0] - det['box'][2]
        
        all_detections.append(flip_dets)
        augmentation_log.append(f"HFlip: {len(flip_dets)}")
    
    # Brightness variations
    if TTA_BRIGHTNESS:
        for factor in TTA_BRIGHTNESS_FACTORS:
            if factor == 1.0:
                continue
            bright_img = adjust_brightness(enhanced, factor)
            bright_dets = run_single_inference(bright_img, orig_shape)
            all_detections.append(bright_dets)
            augmentation_log.append(f"Bright({factor}): {len(bright_dets)}")
    
    # Multi-scale
    if TTA_MULTI_SCALE:
        for scale_factor in TTA_SCALES:
            if scale_factor == 1.0:
                continue
            
            h, w = enhanced.shape[:2]
            new_h, new_w = int(h * scale_factor), int(w * scale_factor)
            scaled = cv2.resize(enhanced, (new_w, new_h))
            
            scale_dets = run_single_inference(scaled, scaled.shape)
            
            for det in scale_dets:
                det['center'] = (
                    int(det['center'][0] / scale_factor),
                    int(det['center'][1] / scale_factor)
                )
                det['box'] = [
                    int(det['box'][0] / scale_factor),
                    int(det['box'][1] / scale_factor),
                    int(det['box'][2] / scale_factor),
                    int(det['box'][3] / scale_factor)
                ]
            
            all_detections.append(scale_dets)
            augmentation_log.append(f"Scale({scale_factor}): {len(scale_dets)}")
    
    print(f"   TTA passes: {' | '.join(augmentation_log)}")
    
    merged = merge_detections(all_detections)
    return merged


def detect_tube():
    """Capture and detect test tube with TTA."""
    print("\n📷 Capturing frame...")
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        print("   ❌ Webcam failed to open.")
        return None, None
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    # Warm up camera
    for _ in range(10):
        cap.read()
        time.sleep(0.05)
    
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("   ❌ Failed to capture frame.")
        return None, None
    
    print(f"   Frame size: {frame.shape[1]}x{frame.shape[0]}")
    print("🧠 Running AI inference with TTA..." if ENABLE_TTA else "🧠 Running AI inference...")
    
    detections = detect_with_tta(frame)
    
    # Filter for target class
    target_detections = [d for d in detections if CLASSES[d['class_id']] == TARGET_CLASS]
    print(f"   Found {len(target_detections)} {TARGET_CLASS}(s)")
    
    return target_detections, frame


# =============================================================================
# CONFIRMATION UI (Full from main_v2 with manual selection)
# =============================================================================

# Global variables for rectangle drawing
rect_start = None
rect_end = None
drawing = False
manual_selection = None


def apply_grab_offset(target):
    """Apply grab offset to target center."""
    adjusted = target.copy()
    cx, cy = target['center']
    new_cx = cx + GRAB_OFFSET_X_PIXELS
    new_cy = cy + GRAB_OFFSET_Y_PIXELS
    adjusted['center'] = (new_cx, new_cy)
    adjusted['original_center'] = (cx, cy)
    return adjusted


def confirm_target(detections, frame):
    """
    Show LIVE detection results and get user confirmation.
    ALWAYS opens the selection UI - even with zero detections, user can draw manual selection.
    Keys:
      ENTER/Y = Accept highlighted target
      Click on detection = Select that detection
      DRAG = Draw rectangle for manual selection
      TAB = Cycle through detected tubes
      N/ESC = Cancel
    """
    global rect_start, rect_end, drawing, manual_selection
    
    # Always open UI - even with no detections, user can draw manual selection
    if not detections:
        print("   ℹ️ No auto-detections. Draw a rectangle to manually select target.")
    
    rect_start = None
    rect_end = None
    drawing = False
    manual_selection = None
    
    # Initialize webcam for live view
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        cap = None
        live_mode = False
    else:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        live_mode = True
        for _ in range(5):
            cap.read()
    
    window_name = "MARS - Select Target (LIVE)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1024, 768)
    
    selected_idx = 0 if detections else -1
    target_detections = detections.copy()
    
    def mouse_callback(event, x, y, flags, param):
        global manual_selection, rect_start, rect_end, drawing
        nonlocal selected_idx
        
        if event == cv2.EVENT_LBUTTONDOWN:
            for i, det in enumerate(target_detections):
                bx, by, bw, bh = det['box']
                if bx <= x <= bx + bw and by <= y <= by + bh:
                    selected_idx = i
                    manual_selection = None
                    return
            
            rect_start = (x, y)
            rect_end = (x, y)
            drawing = True
            manual_selection = None
        
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            rect_end = (x, y)
        
        elif event == cv2.EVENT_LBUTTONUP and drawing:
            rect_end = (x, y)
            drawing = False
            
            x1, y1 = min(rect_start[0], rect_end[0]), min(rect_start[1], rect_end[1])
            x2, y2 = max(rect_start[0], rect_end[0]), max(rect_start[1], rect_end[1])
            w, h = x2 - x1, y2 - y1
            
            if w > 10 and h > 10:
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                manual_selection = {
                    'box': [x1, y1, w, h],
                    'center': (center_x, center_y),
                    'score': 1.0,
                    'class_id': CLASSES.index(TARGET_CLASS) if TARGET_CLASS in CLASSES else 0
                }
                selected_idx = -1
    
    cv2.setMouseCallback(window_name, mouse_callback)
    
    print("\n" + "="*60)
    print("  🎯 TARGET SELECTION (LIVE VIEW)")
    print("="*60)
    print("  ENTER/Y     = Accept highlighted target")
    print("  LEFT CLICK  = Click on a tube to select it")
    print("  DRAG        = Draw rectangle for manual selection")
    print("  TAB         = Cycle through detected tubes")
    print("  N/ESC       = Cancel operation")
    print("="*60)
    
    confirmed_target = None
    
    while True:
        if live_mode and cap:
            ret, display = cap.read()
            if not ret:
                display = frame.copy()
        else:
            display = frame.copy()
        
        # Draw all detections
        for i, det in enumerate(target_detections):
            x, y, w, h = det['box']
            
            if i == selected_idx:
                color = (0, 255, 0)
                thickness = 3
            else:
                color = (255, 255, 0)
                thickness = 2
            
            cv2.rectangle(display, (x, y), (x + w, y + h), color, thickness)
            cv2.circle(display, det['center'], 5, (0, 255, 255), -1)
            
            tta_count = det.get('tta_count', 1)
            tta_info = f" [TTA:{tta_count}]" if ENABLE_TTA and tta_count > 1 else ""
            label = f"[{i+1}] {det['score']:.2f}{tta_info}"
            cv2.putText(display, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            if i == selected_idx:
                grab_x = det['center'][0] + GRAB_OFFSET_X_PIXELS
                grab_y = det['center'][1] + GRAB_OFFSET_Y_PIXELS
                cv2.circle(display, (grab_x, grab_y), 8, (0, 0, 255), -1)
                cv2.line(display, det['center'], (grab_x, grab_y), (0, 0, 255), 2)
                cv2.putText(display, "GRAB", (grab_x + 10, grab_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        # Draw rectangle being drawn
        if drawing and rect_start and rect_end:
            cv2.rectangle(display, rect_start, rect_end, (255, 0, 255), 2)
        
        # Draw manual selection
        if manual_selection:
            x, y, w, h = manual_selection['box']
            cv2.rectangle(display, (x, y), (x + w, y + h), (255, 0, 255), 3)
            grab_x = manual_selection['center'][0] + GRAB_OFFSET_X_PIXELS
            grab_y = manual_selection['center'][1] + GRAB_OFFSET_Y_PIXELS
            cv2.circle(display, manual_selection['center'], 5, (0, 255, 255), -1)
            cv2.circle(display, (grab_x, grab_y), 8, (0, 0, 255), -1)
            cv2.putText(display, "MANUAL", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        
        # Instructions overlay
        overlay = display.copy()
        cv2.rectangle(overlay, (0, 0), (display.shape[1], 70), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, display, 0.4, 0, display)
        
        status = "LIVE" if live_mode else "STATIC"
        cv2.putText(display, f"[{status}] ENTER=Confirm | Click=Select | TAB=Next | ESC=Cancel", 
                   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        if manual_selection:
            cv2.putText(display, "Manual selection ready - Press ENTER to confirm", 
                       (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        elif selected_idx >= 0 and selected_idx < len(target_detections):
            cv2.putText(display, f"Selected: Tube #{selected_idx + 1} - Press ENTER to confirm", 
                       (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            cv2.putText(display, f"Found {len(target_detections)} tubes - Click to select or draw rectangle", 
                       (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        cv2.imshow(window_name, display)
        
        key = cv2.waitKey(33) & 0xFF
        
        if key == 13 or key == ord('y') or key == ord('Y'):
            if manual_selection:
                confirmed_target = apply_grab_offset(manual_selection)
                print("   ✅ Manual selection confirmed!")
            elif selected_idx >= 0 and selected_idx < len(target_detections):
                confirmed_target = apply_grab_offset(target_detections[selected_idx])
                print(f"   ✅ Selected tube #{selected_idx + 1} confirmed!")
            else:
                print("   ⚠️ Nothing selected! Click a tube or draw a rectangle.")
                continue
            break
        
        elif key == 9:  # TAB
            if len(target_detections) > 0:
                selected_idx = (selected_idx + 1) % len(target_detections)
                manual_selection = None
                print(f"   Switched to tube #{selected_idx + 1}")
        
        elif key == 27 or key == ord('n') or key == ord('N'):
            print("   ❌ Cancelled by user.")
            break
    
    if cap:
        cap.release()
    cv2.destroyWindow(window_name)
    cv2.waitKey(1)
    
    return confirmed_target


# =============================================================================
# MAIN WORKFLOW PHASES
# =============================================================================

def phase_0_init():
    """Initialize all systems."""
    print("\n" + "="*60)
    print("  PHASE 0: INITIALIZATION")
    print("="*60)
    
    # Load calibration
    print("\n[1/3] Loading calibration...")
    state.calibration_matrix = load_calibration_matrix()
    if state.calibration_matrix is None:
        return False
    
    # Load AI model
    print("\n[2/3] Loading AI model...")
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model not found: {MODEL_PATH}")
        return False
    state.onnx_session = ort.InferenceSession(MODEL_PATH)
    print(f"✅ Model loaded: {MODEL_PATH}")
    
    # Connect robot
    print(f"\n[3/3] Connecting to robot ({ROBOT_HOST})...")
    try:
        state.rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_HOST)
        state.rtde_c = rtde_control.RTDEControlInterface(ROBOT_HOST)
        state.rtde_io = rtde_io.RTDEIOInterface(ROBOT_HOST)
        state.connected = True
        print("✅ Robot connected!")
        
        # Go to HOME
        print("\n🏠 Moving to HOME position...")
        move_to(HOME_POSITION, label="HOME")
        open_gripper()
        
    except Exception as e:
        print(f"❌ Connection failed: {e}")
        return False
    
    return True


def phase_1_detect():
    """Detect and confirm test tube."""
    print("\n" + "="*60)
    print("  PHASE 1: DETECT TEST TUBE")
    print("="*60)
    
    detections, frame = detect_tube()
    target = confirm_target(detections, frame)
    
    if target is None:
        return False
    
    # Check if this was a manual selection (score == 1.0 means manually drawn)
    state.is_manual_selection = (target.get('score', 0) == 1.0)
    
    # Convert to robot coordinates
    px, py = target['center']
    rx, ry = pixel_to_robot(px, py, state.calibration_matrix)
    
    # Auto-detection gets 5cm higher offset (more cautious approach)
    if not state.is_manual_selection:
        print(f"   📍 Auto-detected: applying +5cm height offset")
    else:
        print(f"   📍 Manual selection: using standard offsets")
    
    state.tube_position = (rx, ry)
    
    print(f"\n   📍 Tube Location:")
    print(f"      Pixel: ({px}, {py})")
    print(f"      Robot: ({rx*1000:.1f}mm, {ry*1000:.1f}mm)")
    print(f"      Mode: {'Manual' if state.is_manual_selection else 'Auto-detected'}")
    
    return True


def phase_2_filling():
    """Simulate filling the test tube."""
    print("\n" + "="*60)
    print("  PHASE 2: SIMULATED FILLING")
    print("="*60)
    
    rx, ry = state.tube_position
    fill_x = rx + FILLING_OFFSET  # Apply filling offset (backwards)
    
    # Auto-detection gets 2.5cm higher offset
    auto_z_offset = 0.025 if not state.is_manual_selection else 0.0
    approach_z = APPROACH_HEIGHT + auto_z_offset
    fill_z = FILL_HEIGHT + auto_z_offset
    
    print(f"\n   Moving to fill position (X offset: {FILLING_OFFSET*1000:.0f}mm)...")
    if auto_z_offset > 0:
        print(f"   (Auto-detect: +{auto_z_offset*1000:.0f}mm height offset)")
    
    # Move to approach height above fill position
    move_to_xy_z(fill_x, ry, approach_z, "approach (fill)")
    
    # Lower to fill height
    move_to_xy_z(fill_x, ry, fill_z, "fill height")
    
    # Simulate filling
    filling_animation(duration=5)
    
    # Lift back up
    move_to_xy_z(fill_x, ry, approach_z, "approach (post-fill)")
    
    return True


def phase_3_cap_pickup():
    """Pick up the cap from CAP_POSITION (raw coordinates, no modifications)."""
    print("\n" + "="*60)
    print("  PHASE 3: CAP PICKUP")
    print("="*60)
    
    # Move directly to CAP_POSITION (same as waypoint_cycle - raw coordinates)
    move_to(CAP_POSITION, label="CAP_POSITION")
    
    # Grab the cap
    close_gripper()
    
    # Lift cap just 5cm above current position (not too high)
    lift_z = CAP_POSITION[2] + 0.05  # 5cm above cap position
    cap_lift = list(CAP_POSITION)
    cap_lift[2] = lift_z
    move_to(cap_lift, label="CAP lift (5cm)")
    
    # Go to HOME X,Y at HOME Z height (keep current height until at home base)
    home_z = HOME_POSITION[2]  # Use exact home height
    home_xy_at_home_z = [HOME_POSITION[0], HOME_POSITION[1], home_z,
                         HOME_POSITION[3], HOME_POSITION[4], HOME_POSITION[5]]
    move_to(home_xy_at_home_z, label="HOME base (X,Y,Z)")
    
    return True


def phase_4_capping():
    """Cap the test tube with force-sensitive contact detection."""
    print("\n" + "="*60)
    print("  PHASE 4: CAPPING THE TUBE (Force-Sensitive)")
    print("="*60)
    
    rx, ry = state.tube_position
    
    # Use same Y as filling, with capping-specific offsets
    cap_x = rx + CAPPING_OFFSET_X  # Same X base as filling
    cap_y = ry + CAPPING_OFFSET_Y  # Same Y base as filling + 1cm offset
    
    # Auto-detection gets 5cm higher offset (only affects descent limit)
    auto_z_offset = 0.05 if not state.is_manual_selection else 0.0
    
    # Step 1: Go to HOME_POSITION first (raw, no modifiers)
    print("   🏠 Going to HOME position first...")
    move_to(HOME_POSITION, label="HOME (raw)")
    
    home_z = safe_z(HOME_POSITION[2])  # Clamp to never exceed HOME
    
    # Step 2: Move XY only (stay at HOME Z height) - no diagonal movement
    print(f"   📍 Moving to capping XY position (staying at HOME Z)...")
    print(f"      X offset: {CAPPING_OFFSET_X*1000:.0f}mm, Y offset: {CAPPING_OFFSET_Y*1000:.0f}mm")
    if auto_z_offset > 0:
        print(f"      (Auto-detect mode: +{auto_z_offset*1000:.0f}mm height offset)")
    move_to_xy_z(cap_x, cap_y, home_z - CALIBRATION_OFFSET_Z, "tube XY (at HOME Z)")
    
    # Wait before capping
    print(f"   ⏳ Waiting {CAPPING_WAIT_TIME}s before capping...")
    time.sleep(CAPPING_WAIT_TIME)
    
    # Force-sensitive lowering: descend slowly until contact detected
    print("   📉 Lowering cap with force sensing...")
    
    # Force sensing parameters
    FORCE_THRESHOLD = 5.0     # Newtons - contact detection threshold
    DESCENT_SPEED = 0.02      # m/s - slow descent
    DESCENT_STEP = 0.005      # m - 5mm per step
    approach_z = APPROACH_HEIGHT + CALIBRATION_OFFSET_Z
    MAX_DESCEND = approach_z - CAP_HEIGHT  # Max descent: from approach to CAP_HEIGHT (1cm below HOME)
    CHECK_INTERVAL = 0.1      # seconds between force checks
    
    total_descended = 0
    contact_detected = False
    
    while total_descended < MAX_DESCEND:
        # Read current TCP force (Fx, Fy, Fz, Tx, Ty, Tz)
        tcp_force = state.rtde_r.getActualTCPForce()
        z_force = abs(tcp_force[2])  # Z-axis force (downward)
        
        if z_force > FORCE_THRESHOLD:
            print(f"   ✅ Contact detected! Z-force: {z_force:.1f}N")
            contact_detected = True
            break
        
        # Get current position and descend one step
        current_pose = state.rtde_r.getActualTCPPose()
        next_z = current_pose[2] - DESCENT_STEP
        
        # Safety: don't go below CAP_HEIGHT
        if next_z < CAP_HEIGHT:
            print(f"   ⚠️ Reached CAP_HEIGHT limit ({CAP_HEIGHT*1000:.0f}mm)")
            break
        
        # Small movement down
        target_pose = list(current_pose)
        target_pose[2] = next_z
        state.rtde_c.moveL(target_pose, DESCENT_SPEED, 0.1)
        
        total_descended += DESCENT_STEP
        print(f"   📉 Z: {next_z*1000:.1f}mm | Force: {z_force:.1f}N", end='\r')
        time.sleep(CHECK_INTERVAL)
    
    print()  # New line after progress
    
    if not contact_detected:
        print("   ⚠️ Cap height limit reached - proceeding with rotation")
    
    # Lower 1.5cm more before starting to rotate
    print("   📉 Lowering 1.5cm before rotation...")
    current_pose = state.rtde_r.getActualTCPPose()
    lower_pose = list(current_pose)
    lower_pose[2] = current_pose[2] - 0.015  # 1.5cm lower
    state.rtde_c.moveL(lower_pose, DESCENT_SPEED, 0.1)
    
    # Rotate wrist 3 COUNTER-CLOCKWISE to screw cap ON (360°)
    print(f"   🔄 Tightening cap (360° counter-clockwise)...")
    rotate_wrist_3(CAP_ROTATION_ANGLE)  # Positive = counter-clockwise (screw ON)
    
    # Release cap
    open_gripper()
    
    # NOTE: Wrist reset removed - it was messing with attachment
    
    # Lift away
    move_to_xy_z(cap_x, cap_y, APPROACH_HEIGHT, "post-cap lift")
    
    return True


def phase_5_pickup():
    """Pick up the capped tube (uses same offsets as capping)."""
    print("\n" + "="*60)
    print("  PHASE 5: PICKUP CAPPED TUBE")
    print("="*60)
    
    rx, ry = state.tube_position
    
    # Use same offsets as capping phase
    pick_x = rx + CAPPING_OFFSET_X
    pick_y = ry + CAPPING_OFFSET_Y
    
    # Start from HOME position (same as capping)
    print("   🏠 Going to HOME position first...")
    move_to(HOME_POSITION, label="HOME (raw)")
    
    home_z = safe_z(HOME_POSITION[2])
    
    # Move XY only at HOME Z (no diagonal)
    print(f"   📍 Moving to pickup XY position...")
    move_to_xy_z(pick_x, pick_y, home_z - CALIBRATION_OFFSET_Z, "tube XY (at HOME Z)")
    
    # Lower to pick
    move_to_xy_z(pick_x, pick_y, PICK_HEIGHT, "tube pick")
    
    # Grab
    close_gripper()
    
    # Lift STRAIGHT UP first (same X,Y)
    print("   ⬆️ Lifting straight up...")
    move_to_xy_z(pick_x, pick_y, home_z - CALIBRATION_OFFSET_Z, "lift straight up")
    
    # Then go to HOME
    print("   🏠 Moving to HOME position...")
    move_to(HOME_POSITION, label="HOME (with tube)")
    
    return True


def phase_6_delivery():
    """Deliver tube to goal position."""
    print("\n" + "="*60)
    print("  PHASE 6: DELIVERY")
    print("="*60)
    
    # Step 1: Go to HOME height first (avoid collisions)
    print("   🏠 Moving to HOME height first...")
    move_to(HOME_POSITION, label="HOME height")
    
    # Step 2: Move to delivery position with Z offset
    delivery_pos = list(GOAL_POSITION)
    delivery_pos[2] = GOAL_POSITION[2] + DELIVERY_OFFSET_Z  # +5cm higher
    print(f"   📦 Moving to delivery position (Z offset: +{DELIVERY_OFFSET_Z*1000:.0f}mm)...")
    move_to(delivery_pos, label="GOAL")
    
    # Release
    open_gripper()
    
    return True


def phase_7_home():
    """Return to home position."""
    print("\n" + "="*60)
    print("  PHASE 7: RETURN HOME")
    print("="*60)
    
    move_to(HOME_POSITION, label="HOME")
    
    print("\n" + "🎉"*20)
    print("  ✅ WORKFLOW COMPLETE!")
    print("🎉"*20 + "\n")
    
    return True


def cleanup():
    """Clean up resources."""
    print("\n🧹 Cleaning up...")
    if state.rtde_c:
        try:
            state.rtde_c.stopScript()
            state.rtde_c.disconnect()
        except:
            pass
    print("   ✅ Done.")


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Run complete MARS workflow."""
    animated_boot()
    
    try:
        # Phase 0: Init
        if not phase_0_init():
            print("❌ Initialization failed!")
            return
        
        # Phase 1: Detect
        if not phase_1_detect():
            print("❌ Detection failed!")
            return
        
        # Phase 2: Filling
        if not phase_2_filling():
            print("❌ Filling failed!")
            return
        
        # Phase 3: Cap Pickup
        if not phase_3_cap_pickup():
            print("❌ Cap pickup failed!")
            return
        
        # Phase 4: Capping
        if not phase_4_capping():
            print("❌ Capping failed!")
            return
        
        # Phase 5: Pickup
        if not phase_5_pickup():
            print("❌ Tube pickup failed!")
            return
        
        # Phase 6: Delivery
        if not phase_6_delivery():
            print("❌ Delivery failed!")
            return
        
        # Phase 7: Home
        phase_7_home()
        
    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupted by user!")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cleanup()


if __name__ == "__main__":
    main()
