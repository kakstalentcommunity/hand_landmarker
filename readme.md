# 🖐️👁️ Hand + Eye Cursor Controller

A Python-based computer vision application that allows you to control your mouse using **hand gestures** or **eye tracking** with a standard webcam.

Built using **MediaPipe**, **OpenCV**, and **PyAutoGUI**, this project provides an alternative, touch-free way to interact with your computer without any specialized hardware.

---

# Features

## 🖐️ Hand Control Mode

Control your mouse using natural hand gestures.

### Cursor Control

* Move your index finger to move the cursor
* Smooth cursor movement
* Configurable active tracking area

### Mouse Actions

* 🤏 Thumb + Index Finger → Left Click / Drag
* 🤏 Thumb + Middle Finger → Right Click
* ☝️✌️ Index + Middle Finger spacing → Scroll
* ✊ Closed Fist → Pause Tracking
* ✋ Hold Open Palm (~1 second) → Enable/Disable Cursor Control

### Gesture Shortcuts

* 👉 Fast Swipe Left → Browser Back
* 👈 Fast Swipe Right → Browser Forward
* ⬆️ Fast Swipe Up → Windows Task View

---

## 👁️ Eye Tracking Mode

Move the cursor using your gaze after a quick calibration process.

### Eye Features

* 5-point gaze calibration
* Smooth gaze-based cursor movement
* Blink detection for left-click
* Webcam-only tracking (no infrared hardware required)

> **Note:** Webcam eye tracking is intended for accessibility and experimentation. It is naturally less precise than dedicated IR eye-tracking hardware.

---

## 🛰 Face Scan HUD

A cosmetic science-fiction style overlay that includes:

* Face mesh visualization
* Animated scan line
* Tracking brackets
* Live facial landmark rendering

The overlay is **purely visual**.

It **does not**:

* Perform facial recognition
* Identify users
* Store biometric data
* Save images

It simply visualizes the landmarks already being tracked for gaze estimation.

---

# Keyboard Controls

| Key   | Action                                |
| ----- | ------------------------------------- |
| **M** | Switch between Hand Mode and Eye Mode |
| **C** | Toggle Hand Control                   |
| **G** | Start Eye Calibration (Eye Mode)      |
| **S** | Toggle Face Scan HUD                  |
| **Q** | Quit the application                  |

---

# Requirements

* Python 3.10+
* Webcam
* Windows (recommended)

---

# Installation

## 1. Clone the repository

```bash
git clone https://github.com/yourusername/hand-eye-cursor-controller.git

cd hand-eye-cursor-controller
```

---

## 2. Create a virtual environment

Windows

```bash
python -m venv venv
venv\Scripts\activate
```

Linux / macOS

```bash
python3 -m venv venv

source venv/bin/activate
```

---

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

or manually

```bash
pip install opencv-python mediapipe pyautogui numpy
```

---

## 4. Run

```bash
python main.py
```

On the first launch, the required MediaPipe models are automatically downloaded:

* `hand_landmarker.task`
* `face_landmarker.task`

---

# How It Works

## Hand Mode

MediaPipe Hand Landmarker detects 21 hand landmarks in real time.

The application:

* Tracks the index fingertip
* Detects finger extensions
* Calculates pinch distances
* Recognizes gestures
* Maps movements to operating system mouse events

---

## Eye Mode

MediaPipe Face Landmarker tracks 478 facial landmarks, including iris positions.

The application:

1. Performs a five-point calibration
2. Builds an affine mapping between gaze direction and screen coordinates
3. Smooths cursor movement
4. Detects blinks using Eye Aspect Ratio (EAR)
5. Converts blinks into mouse clicks

---

# Technologies Used

* Python
* OpenCV
* MediaPipe Tasks
* NumPy
* PyAutoGUI

---

# Project Structure

```
project/
│
├── main.py
├── requirements.txt
├── README.md
├── hand_landmarker.task
└── face_landmarker.task
```

The `.task` model files are downloaded automatically if they are not already present.

---

# Safety Features

* Cursor smoothing
* Detection confidence filtering
* Maximum jump protection
* Automatic drag release
* PyAutoGUI failsafe support
* Gesture cooldown timers

---

# Limitations

* Requires good lighting.
* Only one hand is tracked at a time.
* Eye tracking accuracy depends on webcam quality and calibration.
* Glasses, reflections, or poor lighting may reduce tracking performance.
* Currently optimized for Windows.

---

# Future Improvements

* Multi-monitor support
* Custom gesture mapping
* Gesture recording and training
* Voice command integration
* Head tracking
* Eye dwell clicking
* Custom sensitivity settings
* Profile saving
* Linux and macOS optimization

---

# License

This project is licensed under the MIT License.

---

# Acknowledgements

This project is built using:

* **MediaPipe** for hand and face landmark detection
* **OpenCV** for webcam processing
* **PyAutoGUI** for mouse automation
* **NumPy** for mathematical operations

Special thanks to the MediaPipe team for providing state-of-the-art real-time computer vision models.

---

# Demo

Add screenshots or a GIF here showing:

* Hand cursor movement
* Pinch click
* Dragging
* Eye tracking
* Blink clicking
* Face Scan HUD

Example:

```
docs/demo.gif
```

---

# Contributing

Contributions are welcome!

If you'd like to improve the project:

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Open a Pull Request

---

⭐ If you found this project useful, consider giving it a star on GitHub!
![alt text](image.png)
![alt text](image-1.png)