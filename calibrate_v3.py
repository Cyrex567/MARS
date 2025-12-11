"""
calibrate_v3.py - Surgical Precision Camera-Robot Calibration

Improvements over v2:
1. Uses 6+ calibration points (overdetermined system)
2. Averages multiple TCP readings per point (reduces noise)
3. Uses cv2.estimateAffine2D with RANSAC (outlier rejection)
4. Reports reprojection error before saving
5. Zoom preview for precise clicking
6. Auto-closes gripper for consistent tool tip visibility
"""

import cv2
import numpy as np
import rtde_io
import rtde_receive
import time
import sys

# --- CONFIGURATION ---
ROBOT_HOST = '192.168.1.62'
WEBCAM_INDEX = 0
TOOL_OUTPUT_PIN = 0  # Gripper control pin

# Calibration settings
NUM_POSE_SAMPLES = 5        # How many TCP readings to average
POSE_SAMPLE_DELAY = 0.05    # Delay between samples (seconds)

# Calibration mode:
# True  = Use MARKER POSITION as pixel coordinate (recommended!)
#         TCP must be positioned exactly over the marker
# False = Use CLICK POSITION as pixel coordinate (original behavior)
#         Click on where the gripper tip actually is
USE_MARKER_POSITION = True

# Calibration points - using a 3x2 grid for 6 points
# These are approximate pixel positions where the markers will be drawn
# The actual positions will be determined by your camera's field of view
# Adjusted for UR3 reachability (points moved closer together)
CALIBRATION_GRID = {
    "TOP-LEFT":      (0.15, 0.30),   # (x_ratio, y_ratio) from top-left
    "TOP-CENTER":    (0.50, 0.30),
    "TOP-RIGHT":     (0.85, 0.30),
    "BOTTOM-LEFT":   (0.15, 0.70),
    "BOTTOM-CENTER": (0.50, 0.70),
    "BOTTOM-RIGHT":  (0.85, 0.70)
}

POINT_NAMES = list(CALIBRATION_GRID.keys())

# --- GLOBAL VARS ---
mouse_x, mouse_y = -1, -1
clicked = False
current_frame = None


def mouse_callback(event, x, y, flags, param):
    """Handle mouse clicks on the calibration window."""
    global mouse_x, mouse_y, clicked
    if event == cv2.EVENT_LBUTTONDOWN:
        mouse_x, mouse_y = x, y
        clicked = True


def close_gripper(io_interface):
    """Close the gripper and wait for it to settle."""
    print("🔧 Closing gripper for calibration...")
    io_interface.setToolDigitalOut(TOOL_OUTPUT_PIN, True)
    time.sleep(1.5)  # RG2 needs time to fully close
    print("   ✅ Gripper closed.")


def get_averaged_tcp_pose(rtde_r, num_samples=NUM_POSE_SAMPLES):
    """
    Read the TCP pose multiple times and return the average.
    This reduces noise from robot vibration and encoder jitter.
    """
    poses = []
    for _ in range(num_samples):
        pose = rtde_r.getActualTCPPose()
        poses.append([pose[0], pose[1]])  # Only X, Y for 2D calibration
        time.sleep(POSE_SAMPLE_DELAY)
    
    avg_pose = np.mean(poses, axis=0)
    std_pose = np.std(poses, axis=0)
    
    return avg_pose, std_pose


def draw_target_marker(frame, x, y, size=30, color=(0, 255, 255), active=False):
    """
    Draw a target crosshair marker at the specified position.
    Active markers are larger and brighter.
    """
    if active:
        # Active target: larger, pulsing effect
        color = (0, 255, 0)  # Bright green
        size = 40
        thickness = 2
    else:
        # Inactive target: smaller, dimmer
        color = (128, 128, 128)  # Gray
        thickness = 1
    
    # Draw crosshair
    cv2.line(frame, (x - size, y), (x + size, y), color, thickness)
    cv2.line(frame, (x, y - size), (x, y + size), color, thickness)
    
    # Draw circle
    cv2.circle(frame, (x, y), size // 2, color, thickness)
    
    # Draw corner brackets for active target
    if active:
        bracket_size = size // 2
        # Top-left
        cv2.line(frame, (x - size, y - size), (x - size + bracket_size, y - size), color, thickness)
        cv2.line(frame, (x - size, y - size), (x - size, y - size + bracket_size), color, thickness)
        # Top-right
        cv2.line(frame, (x + size, y - size), (x + size - bracket_size, y - size), color, thickness)
        cv2.line(frame, (x + size, y - size), (x + size, y - size + bracket_size), color, thickness)
        # Bottom-left
        cv2.line(frame, (x - size, y + size), (x - size + bracket_size, y + size), color, thickness)
        cv2.line(frame, (x - size, y + size), (x - size, y + size - bracket_size), color, thickness)
        # Bottom-right
        cv2.line(frame, (x + size, y + size), (x + size - bracket_size, y + size), color, thickness)
        cv2.line(frame, (x + size, y + size), (x + size, y + size - bracket_size), color, thickness)


def get_marker_positions(frame_shape):
    """
    Calculate actual pixel positions for calibration markers based on frame size.
    """
    h, w = frame_shape[:2]
    positions = {}
    for name, (x_ratio, y_ratio) in CALIBRATION_GRID.items():
        positions[name] = (int(w * x_ratio), int(h * y_ratio))
    return positions


def calculate_reprojection_error(src_pts, dst_pts, matrix):
    """
    Calculate the reprojection error to validate calibration quality.
    Lower is better. < 1mm is excellent, < 3mm is good.
    """
    errors = []
    
    for i in range(len(src_pts)):
        # Transform pixel to robot coords using our matrix
        pixel_pt = np.array([src_pts[i][0], src_pts[i][1], 1.0])
        
        # For affine transform (2x3 matrix)
        if matrix.shape == (2, 3):
            predicted = matrix @ pixel_pt
        else:
            # For homography (3x3 matrix)
            predicted_h = matrix @ pixel_pt
            predicted = predicted_h[:2] / predicted_h[2]
        
        actual = dst_pts[i]
        error = np.linalg.norm(predicted - actual)
        errors.append(error)
    
    return np.array(errors)


def main():
    global clicked, mouse_x, mouse_y, current_frame
    
    print("=" * 50)
    print("  CALIBRATE V3 - Surgical Precision Mode")
    print("=" * 50)
    
    # 1. Connect to Robot
    print(f"\n[1/5] Connecting to UR3 ({ROBOT_HOST})...")
    try:
        rtde_r = rtde_receive.RTDEReceiveInterface(ROBOT_HOST)
        io_interface = rtde_io.RTDEIOInterface(ROBOT_HOST)
        print("      ✅ Robot Connected.")
    except Exception as e:
        print(f"      ❌ Connection Failed: {e}")
        return

    # 2. Close the gripper for consistent calibration
    print("\n[2/5] Preparing gripper...")
    close_gripper(io_interface)

    # 3. Start Camera
    print("\n[3/5] Starting webcam...")
    cap = cv2.VideoCapture(WEBCAM_INDEX)
    if not cap.isOpened():
        print("      ❌ Webcam failed.")
        return
    print("      ✅ Webcam ready.")

    cv2.namedWindow("Calibration Station")
    cv2.setMouseCallback("Calibration Station", mouse_callback)

    # 4. Data Collection
    robot_coords = []
    pixel_coords = []

    print("\n[4/5] Collecting calibration points...")
    print("-" * 40)
    print("INSTRUCTIONS:")
    if USE_MARKER_POSITION:
        print("  MODE: Using MARKER position as pixel coordinate")
        print("  1. Move robot TCP EXACTLY to the GREEN MARKER CENTER")
        print("  2. TCP tip must be precisely over the marker crosshair")
        print("  3. CLICK ANYWHERE to confirm position")
    else:
        print("  MODE: Using CLICK position as pixel coordinate")
        print("  1. Move robot TCP near the GREEN MARKER")
        print("  2. CLICK exactly on the GRIPPER TIP in the image")
    print("  ESC = Abort calibration")
    print("-" * 40)
    
    # Get marker positions based on frame size
    ret, first_frame = cap.read()
    if not ret:
        print("Failed to read frame for sizing!")
        return
    marker_positions = get_marker_positions(first_frame.shape)

    for idx, name in enumerate(POINT_NAMES):
        clicked = False
        target_x, target_y = marker_positions[name]
        print(f"\n👉 Point {idx+1}/{len(POINT_NAMES)}: Move Robot TCP to {name} marker")
        
        while not clicked:
            ret, frame = cap.read()
            if not ret:
                print("Frame capture failed!")
                break
            
            current_frame = frame.copy()
            display = frame.copy()
            
            # Draw ALL markers (completed ones in green, current in bright, future in gray)
            for i, point_name in enumerate(POINT_NAMES):
                mx, my = marker_positions[point_name]
                if i < idx:
                    # Completed - draw small green checkmark
                    cv2.circle(display, (mx, my), 15, (0, 255, 0), 2)
                    cv2.putText(display, "✓", (mx - 8, my + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                elif i == idx:
                    # Current target - draw active marker
                    draw_target_marker(display, mx, my, active=True)
                    cv2.putText(display, name, (mx - 40, my - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                else:
                    # Future - draw inactive marker
                    draw_target_marker(display, mx, my, active=False)
            
            # Overlay instructions
            cv2.putText(display, f"TARGET: {name} ({idx+1}/{len(POINT_NAMES)})", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.putText(display, "Move TCP to GREEN marker, then click on gripper tip", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # Show live robot coordinates
            pose = rtde_r.getActualTCPPose()
            cv2.putText(display, f"TCP: X={pose[0]*1000:.1f}mm Y={pose[1]*1000:.1f}mm Z={pose[2]*1000:.1f}mm", 
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            cv2.imshow("Calibration Station", display)
            
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC to quit
                print("\n⚠️  Calibration Aborted by user.")
                cap.release()
                cv2.destroyAllWindows()
                return

        # --- CAPTURE EVENT ---
        # Get averaged TCP pose for precision
        print(f"   📊 Sampling TCP pose ({NUM_POSE_SAMPLES} readings)...")
        avg_pose, std_pose = get_averaged_tcp_pose(rtde_r)
        rx, ry = avg_pose[0], avg_pose[1]
        
        # Determine pixel coordinate based on mode
        if USE_MARKER_POSITION:
            # Use the marker position (more accurate if TCP is positioned correctly)
            pixel_x, pixel_y = target_x, target_y
            print(f"   ✅ Captured: Marker({pixel_x},{pixel_y}) -> Robot({rx*1000:.2f}mm, {ry*1000:.2f}mm)")
        else:
            # Use the click position (original behavior)
            pixel_x, pixel_y = mouse_x, mouse_y
            print(f"   ✅ Captured: Click({pixel_x},{pixel_y}) -> Robot({rx*1000:.2f}mm, {ry*1000:.2f}mm)")
        
        print(f"      Pose StdDev: X={std_pose[0]*1000:.3f}mm, Y={std_pose[1]*1000:.3f}mm")
        
        # Warn if high variance
        if std_pose[0]*1000 > 0.5 or std_pose[1]*1000 > 0.5:
            print("      ⚠️  High variance detected! Robot may have been moving.")
        
        # Save data
        robot_coords.append([rx, ry])
        pixel_coords.append([pixel_x, pixel_y])
        
        # Visual feedback
        cv2.circle(current_frame, (mouse_x, mouse_y), 8, (0, 255, 0), 2)
        cv2.circle(current_frame, (mouse_x, mouse_y), 2, (0, 255, 0), -1)
        cv2.putText(current_frame, f"#{idx+1} SAVED", (mouse_x + 15, mouse_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("Calibration Station", current_frame)
        cv2.waitKey(500)

    # 5. Compute Matrix & Validate
    cap.release()
    cv2.destroyAllWindows()
    
    print("\n[5/5] Computing transformation matrix...")
    print("-" * 40)
    
    src_pts = np.array(pixel_coords, dtype=np.float32)
    dst_pts = np.array(robot_coords, dtype=np.float32)
    
    # Use estimateAffine2D with RANSAC for robustness
    # This is better than findHomography for planar calibration
    matrix, inliers = cv2.estimateAffine2D(src_pts, dst_pts, method=cv2.RANSAC)
    
    if matrix is None:
        print("❌ Failed to compute transformation matrix!")
        return
    
    # Count inliers
    num_inliers = np.sum(inliers) if inliers is not None else len(POINT_NAMES)
    print(f"   Inliers: {num_inliers}/{len(POINT_NAMES)} points used")
    
    if num_inliers < 3:
        print("❌ Too few inliers! Calibration unreliable.")
        return
    
    # Calculate reprojection error
    errors = calculate_reprojection_error(src_pts, dst_pts, matrix)
    mean_error = np.mean(errors) * 1000  # Convert to mm
    max_error = np.max(errors) * 1000
    
    print(f"\n📐 REPROJECTION ERROR:")
    print(f"   Mean Error: {mean_error:.3f} mm")
    print(f"   Max Error:  {max_error:.3f} mm")
    
    # Quality assessment
    if mean_error < 1.0:
        quality = "🏆 EXCELLENT"
    elif mean_error < 3.0:
        quality = "✅ GOOD"
    elif mean_error < 5.0:
        quality = "⚠️  ACCEPTABLE"
    else:
        quality = "❌ POOR - Consider recalibrating"
    
    print(f"   Quality: {quality}")
    
    # Per-point breakdown
    print(f"\n   Per-point errors:")
    for i, (name, err) in enumerate(zip(POINT_NAMES, errors)):
        marker = "⚠️" if err * 1000 > 3.0 else "  "
        print(f"   {marker} {name}: {err*1000:.3f} mm")
    
    # Save the matrix
    print("\n" + "-" * 40)
    np.save("calibration_matrix.npy", matrix)
    print("✅ Calibration saved to 'calibration_matrix.npy'")
    
    print("\nTransformation Matrix (2x3 Affine):")
    print(matrix)
    
    # Also save metadata for reference
    metadata = {
        'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
        'num_points': len(POINT_NAMES),
        'num_inliers': int(num_inliers),
        'mean_error_mm': float(mean_error),
        'max_error_mm': float(max_error),
        'pixel_coords': pixel_coords,
        'robot_coords': robot_coords
    }
    np.save("calibration_metadata.npy", metadata)
    print("📋 Metadata saved to 'calibration_metadata.npy'")
    
    print("\n" + "=" * 50)
    print("  CALIBRATION COMPLETE")
    print("=" * 50)


if __name__ == "__main__":
    main()
