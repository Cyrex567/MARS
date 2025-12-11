# MARS - Medical Autonomous Robotic System

<p align="center">
  <img src="mars_logo.png" alt="MARS Logo" width="300"/>
</p>

**MARS** is an autonomous robotic cell that uses AI vision (LEVI) to perform vision-guided pick-and-place operations with a Universal Robots UR3 arm. Designed for laboratory automation, MARS can detect, fill, cap, and deliver test tubes without human intervention.

## ✨ Features

- 🧠 **AI Vision System (LEVI)** - YOLOv12n object detection with 93.3% mAP accuracy
- 🔬 **Test-Time Augmentation (TTA)** - Multi-scale, brightness, and flip augmentation for robust detection
- 🤖 **UR3 Robot Control** - Real-time control via RTDE interface
- 🎯 **Camera-Robot Calibration** - Pixel-to-world coordinate transformation
- 🔧 **Force-Sensitive Capping** - Contact detection for precise cap placement
- 📹 **Live Preview UI** - Real-time target selection with manual override

## 🔄 Workflow

1. **Boot** - Animated initialization sequence
2. **Detect** - AI identifies test tubes in workspace
3. **Fill** - Simulated dispensing operation
4. **Cap Pickup** - Gripper retrieves cap from staging position
5. **Capping** - Force-sensitive placement with wrist rotation
6. **Pickup** - Gripper picks up capped tube
7. **Delivery** - Transport to goal position
8. **Home** - Return to safe position

## 🛠️ Hardware

- **Robot**: Universal Robots UR3
- **Gripper**: RG2 (controlled via Tool Digital Out)
- **Vision**: USB Webcam (1280x720)
- **Controller**: Raspberry Pi 5 8GB

## 📦 Dependencies

```bash
pip install opencv-python numpy onnxruntime ur-rtde
