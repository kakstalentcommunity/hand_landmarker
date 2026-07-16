"""
Hand + Eye Cursor Controller (v6 -- face-mesh HUD without legacy mp.solutions)
=====================================================================
Two independent control modes, switched with 'm' (not run simultaneously,
since fusing two trackers on one webcam feed would fight over the cursor
and cost more compute for no real benefit):

  HAND MODE (default) -- everything from v2:
    Move hand              -> move cursor (index fingertip)
    Pinch thumb+index       -> mouse down/up (click or drag)
    Pinch thumb+middle      -> right click
    Index+middle spacing    -> scroll
    Fist                    -> pause tracking
    Open palm held ~1s      -> toggle control on/off
    Fast flick L/R/Up       -> back / forward / task view

  EYE MODE -- gaze + blink, now with a fuller face-mesh HUD:
    Press 'g' to calibrate (5-point, fullscreen dots -- look at each one).
    After calibration, gaze moves the cursor and a blink clicks.
    This is a genuinely different accuracy tier than hand tracking: a
    webcam-only gaze estimate (no IR illumination like dedicated eye
    trackers use) is coarse compared to pixel-precise hand tracking, so
    treat this as an accessibility-focused option, not a replacement.

  FACE-MESH HUD -- press 's' to toggle at any time, in either mode.
    Drawn from face landmarks that are detected every frame regardless
    of which control mode is active -- purely cosmetic, no extra
    tracking or identification is done. In EYE mode this reuses the
    same landmarks already driving gaze; in HAND mode the face
    landmarker just runs alongside the hand landmarker so the overlay
    can still show up while you're moving the cursor with your hand.
    The overlay layers three pieces:
      - a thin, translucent tessellation, generated at runtime via
        Delaunay triangulation of the detected landmark points (no
        dependency on mediapipe's legacy `mp.solutions` connection
        tables, which were removed from recent mediapipe pip releases)
      - bold contour lines (face oval, eyebrows, eyes, lips), built from
        hardcoded, version-stable landmark-index loops
      - iris rings (small loops around each iris landmark ring) plus a
        center dot on each iris

Keyboard: 'm' switch mode, 'g' calibrate (eye mode), 'c' toggle hand
control, 's' toggle face-mesh HUD (either mode), 'q' quit.

Requirements
------------
    pip install opencv-python mediapipe pyautogui numpy

Note on mediapipe versions
---------------------------
    Recent mediapipe pip releases (roughly 0.10.14+) dropped the legacy
    `mp.solutions` API entirely -- only the newer Tasks API
    (HandLandmarker / FaceLandmarker, used throughout this script) is
    shipped. The face-mesh HUD below was rewritten to not depend on
    `mp.solutions.face_mesh` at all, so it works on any mediapipe version
    that has the Tasks API (which is all versions currently on PyPI).
"""

import os
import time
import urllib.request
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
import mediapipe as mp
import pyautogui
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python import BaseOptions

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

HAND_MODEL_FILENAME = "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
FACE_MODEL_FILENAME = "face_landmarker.task"
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

# --- hand landmark indices ---
WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# --- face landmark indices (478-point mesh, includes iris) ---
RIGHT_EYE_OUTER, RIGHT_EYE_INNER = 33, 133
RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM = 159, 145
RIGHT_IRIS_CENTER = 468
RIGHT_EAR_IDXS = [33, 160, 158, 133, 153, 144]

LEFT_EYE_OUTER, LEFT_EYE_INNER = 263, 362
LEFT_EYE_TOP, LEFT_EYE_BOTTOM = 386, 374
LEFT_IRIS_CENTER = 473
LEFT_EAR_IDXS = [362, 385, 387, 263, 373, 380]

# --- hardcoded landmark index groups for the face-mesh HUD contours/iris
# rings. These are the standard MediaPipe face-mesh topology indices --
# stable across versions -- kept here directly since recent mediapipe pip
# releases no longer expose them via the legacy `mp.solutions` API. ---
FACE_OVAL_IDXS = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                  397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                  172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
LEFT_EYE_LOOP_IDXS = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_LOOP_IDXS = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LEFT_EYEBROW_IDXS = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336]
RIGHT_EYEBROW_IDXS = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107]
LIPS_OUTER_IDXS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
                    409, 270, 269, 267, 0, 37, 39, 40, 185]
IRIS_LOOP_LEFT_IDXS = [474, 475, 476, 477]
IRIS_LOOP_RIGHT_IDXS = [469, 470, 471, 472]

# --- active zone (normalized 0-1 camera coords) mapped to full screen -- hand mode ---
ZONE_X_MIN, ZONE_X_MAX = 0.15, 0.85
ZONE_Y_MIN, ZONE_Y_MAX = 0.15, 0.85

SMOOTHING = 0.35
PINCH_RATIO = 0.35
SCROLL_RATIO_SENSITIVITY = 6.0
RIGHT_CLICK_COOLDOWN = 0.6
OPEN_PALM_HOLD_SECONDS = 1.0
SWIPE_MIN_DISTANCE = 0.18
SWIPE_MAX_WINDOW = 0.35
SWIPE_COOLDOWN = 0.8
MIN_CONFIDENCE = 0.7
MAX_JUMP_PER_FRAME = 0.25
FINGER_EXTENDED_MARGIN = 1.05

# --- eye mode tuning ---
GAZE_SMOOTHING = 0.5
CALIBRATION_POINTS_NORM = [(0.1, 0.1), (0.9, 0.1), (0.5, 0.5), (0.1, 0.9), (0.9, 0.9)]
CALIBRATION_SECONDS_PER_POINT = 1.8
CALIBRATION_SETTLE_SECONDS = 0.8  # ignore samples before this, let eyes settle on the dot
EAR_BLINK_THRESHOLD = 0.19
BLINK_MIN_CLOSED_FRAMES = 2
BLINK_CLICK_COOLDOWN = 0.6

# --- face-mesh HUD tuning (purely cosmetic overlay, no new tracking) ---
FACE_SCAN_BRACKET_COLOR = (255, 170, 0)
FACE_SCAN_BRACKET_MARGIN = 0.12            # extra space around face bbox, as a fraction of bbox size
FACE_SCAN_BRACKET_LEN_FRAC = 0.18          # each corner bracket arm length, as a fraction of bbox size
FACE_SCAN_SCAN_LINE_PERIOD = 2.2           # seconds for the sweeping scan-line to cross the face once

# full-point tessellation: thin, translucent, drawn underneath everything else.
# Generated at runtime via Delaunay triangulation (see _delaunay_tessellation_edges)
# rather than a fixed MediaPipe connection table.
FACE_MESH_TESSELLATION_COLOR = (255, 200, 80)   # BGR, light cyan-ish blue like the reference look
FACE_MESH_TESSELLATION_THICKNESS = 1
FACE_MESH_TESSELLATION_ALPHA = 0.35

# feature contours (face oval, eyebrows, eyes, lips): bold, drawn on top so
# the key features read clearly through the tessellation
FACE_MESH_CONTOUR_COLOR = (80, 220, 255)
FACE_MESH_CONTOUR_THICKNESS = 2

# iris rings: small ring + center dot per eye
FACE_MESH_IRIS_COLOR = (0, 255, 255)
FACE_MESH_IRIS_THICKNESS = 2
FACE_MESH_IRIS_CENTER_RADIUS = 3

MODE_HAND, MODE_EYE = "HAND", "EYE"


def ensure_model_downloaded(path: str, url: str):
    if os.path.exists(path):
        return
    print(f"[setup] Downloading model to {path} ...")
    try:
        urllib.request.urlretrieve(url, path)
        print("[setup] Download complete.")
    except Exception as exc:
        raise RuntimeError(
            f"Could not download the model from {url}.\n"
            f"Check your internet connection, or manually download it and "
            f"place it next to this script as '{os.path.basename(path)}'.\n"
            f"Original error: {exc}"
        )


def dist(a, b):
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


# ============================================================================
# HAND MODE (unchanged from v2)
# ============================================================================

@dataclass
class HandPose:
    hand_span: float
    index_ext: bool
    middle_ext: bool
    ring_ext: bool
    pinky_ext: bool
    thumb_index_dist: float
    thumb_middle_dist: float
    index_middle_dist: float

    @property
    def extended_count(self):
        return sum([self.index_ext, self.middle_ext, self.ring_ext, self.pinky_ext])

    @property
    def is_fist(self):
        return self.extended_count <= 1

    @property
    def is_open_palm(self):
        return self.extended_count == 4

    @property
    def is_scroll_pose(self):
        return self.index_ext and self.middle_ext and not self.ring_ext and not self.pinky_ext


def compute_hand_pose(landmarks) -> HandPose:
    wrist = landmarks[WRIST]
    hand_span = dist(wrist, landmarks[MIDDLE_MCP]) or 1e-6

    def extended(tip_idx, pip_idx):
        return dist(wrist, landmarks[tip_idx]) > dist(wrist, landmarks[pip_idx]) * FINGER_EXTENDED_MARGIN

    return HandPose(
        hand_span=hand_span,
        index_ext=extended(INDEX_TIP, INDEX_PIP),
        middle_ext=extended(MIDDLE_TIP, MIDDLE_PIP),
        ring_ext=extended(RING_TIP, RING_PIP),
        pinky_ext=extended(PINKY_TIP, PINKY_PIP),
        thumb_index_dist=dist(landmarks[THUMB_TIP], landmarks[INDEX_TIP]),
        thumb_middle_dist=dist(landmarks[THUMB_TIP], landmarks[MIDDLE_TIP]),
        index_middle_dist=dist(landmarks[INDEX_TIP], landmarks[MIDDLE_TIP]),
    )


class SmoothedCursor:
    def __init__(self, screen_w, screen_h, smoothing=SMOOTHING):
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.smoothing = smoothing
        self.smoothed_x = None
        self.smoothed_y = None

    def update(self, x, y):
        if self.smoothed_x is None:
            self.smoothed_x, self.smoothed_y = x, y
        else:
            self.smoothed_x = self.smoothing * self.smoothed_x + (1 - self.smoothing) * x
            self.smoothed_y = self.smoothing * self.smoothed_y + (1 - self.smoothing) * y

        norm_x = (self.smoothed_x - ZONE_X_MIN) / (ZONE_X_MAX - ZONE_X_MIN)
        norm_y = (self.smoothed_y - ZONE_Y_MIN) / (ZONE_Y_MAX - ZONE_Y_MIN)
        norm_x = min(max(norm_x, 0.0), 1.0)
        norm_y = min(max(norm_y, 0.0), 1.0)
        return int(norm_x * self.screen_w), int(norm_y * self.screen_h)

    def reset(self):
        self.smoothed_x = None
        self.smoothed_y = None


class GestureStateMachine:
    """Owns all gesture -> action logic and the pyautogui side effects."""

    def __init__(self):
        self.paused = False
        self.dragging = False
        self.last_right_click = 0.0
        self.open_palm_since = None
        self.open_palm_triggered = False
        self.last_scroll_dist = None
        self.raw_history = deque(maxlen=6)
        self.last_swipe_time = 0.0

    def reset_on_hand_lost(self):
        if self.dragging:
            pyautogui.mouseUp(button="left")
        self.dragging = False
        self.paused = False
        self.open_palm_since = None
        self.open_palm_triggered = False
        self.last_scroll_dist = None
        self.raw_history.clear()

    def _maybe_swipe(self, now, raw_x, raw_y):
        self.raw_history.append((now, raw_x, raw_y))
        if now - self.last_swipe_time < SWIPE_COOLDOWN:
            return None
        for t, x, y in self.raw_history:
            if now - t <= SWIPE_MAX_WINDOW:
                dx, dy = raw_x - x, raw_y - y
                if abs(dx) < SWIPE_MIN_DISTANCE and abs(dy) < SWIPE_MIN_DISTANCE:
                    continue
                self.last_swipe_time = now
                self.raw_history.clear()
                if abs(dx) > abs(dy):
                    return "RIGHT" if dx > 0 else "LEFT"
                else:
                    return "UP" if dy < 0 else None
        return None

    def process(self, pose: HandPose, control_enabled: bool, now: float, raw_x: float, raw_y: float):
        if pose.is_fist:
            if self.dragging:
                pyautogui.mouseUp(button="left")
                self.dragging = False
            self.paused = True
            self.open_palm_since = None
            self.open_palm_triggered = False
            return control_enabled, "PAUSED (fist)"
        self.paused = False

        if pose.is_open_palm:
            if self.open_palm_since is None:
                self.open_palm_since = now
                self.open_palm_triggered = False
            held = now - self.open_palm_since
            if held >= OPEN_PALM_HOLD_SECONDS and not self.open_palm_triggered:
                control_enabled = not control_enabled
                self.open_palm_triggered = True
                return control_enabled, f"CONTROL {'ENABLED' if control_enabled else 'DISABLED'} (palm hold)"
            elif not self.open_palm_triggered:
                return control_enabled, f"Hold palm to toggle... {held:.1f}s"
        else:
            self.open_palm_since = None
            self.open_palm_triggered = False

        if not control_enabled:
            return control_enabled, "Control OFF"

        pinch_threshold = pose.hand_span * PINCH_RATIO

        pinched = pose.thumb_index_dist < pinch_threshold
        if pinched and not self.dragging:
            pyautogui.mouseDown(button="left")
            self.dragging = True
            return control_enabled, "PINCH (down)"
        elif not pinched and self.dragging:
            pyautogui.mouseUp(button="left")
            self.dragging = False
            return control_enabled, "RELEASE"
        elif self.dragging:
            return control_enabled, "DRAGGING"

        if pose.thumb_middle_dist < pinch_threshold and (now - self.last_right_click) > RIGHT_CLICK_COOLDOWN:
            pyautogui.click(button="right")
            self.last_right_click = now
            return control_enabled, "RIGHT CLICK"

        if pose.is_scroll_pose:
            if self.last_scroll_dist is not None:
                delta = pose.index_middle_dist - self.last_scroll_dist
                scroll_amount = delta * SCROLL_RATIO_SENSITIVITY / max(pose.hand_span, 1e-6)
                if abs(scroll_amount) > 0.05:
                    pyautogui.scroll(int(-scroll_amount * 40))
            self.last_scroll_dist = pose.index_middle_dist
            return control_enabled, "SCROLL"
        else:
            self.last_scroll_dist = None

        swipe = self._maybe_swipe(now, raw_x, raw_y)
        if swipe == "LEFT":
            pyautogui.hotkey("alt", "left")
            return control_enabled, "SWIPE -> BACK"
        elif swipe == "RIGHT":
            pyautogui.hotkey("alt", "right")
            return control_enabled, "SWIPE -> FORWARD"
        elif swipe == "UP":
            pyautogui.hotkey("win", "tab")
            return control_enabled, "SWIPE -> TASK VIEW"

        return control_enabled, "TRACKING"


# ============================================================================
# EYE MODE
# ============================================================================

def eye_aspect_ratio(landmarks, idxs):
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in idxs]
    return (dist(p2, p6) + dist(p3, p5)) / (2 * dist(p1, p4) + 1e-6)


def compute_gaze_ratio(landmarks):
    """Average both eyes' iris position within the eye socket -> (gx, gy)
    in a small, roughly-consistent-but-uncalibrated range. Calibration
    maps this range to actual screen coordinates per user."""

    def eye_ratio(outer_i, inner_i, top_i, bottom_i, iris_i):
        outer, inner = landmarks[outer_i], landmarks[inner_i]
        top, bottom = landmarks[top_i], landmarks[bottom_i]
        iris = landmarks[iris_i]
        hx = (iris.x - min(outer.x, inner.x)) / (abs(outer.x - inner.x) + 1e-6)
        vy = (iris.y - min(top.y, bottom.y)) / (abs(bottom.y - top.y) + 1e-6)
        return hx, vy

    rx, ry = eye_ratio(RIGHT_EYE_OUTER, RIGHT_EYE_INNER, RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, RIGHT_IRIS_CENTER)
    lx, ly = eye_ratio(LEFT_EYE_OUTER, LEFT_EYE_INNER, LEFT_EYE_TOP, LEFT_EYE_BOTTOM, LEFT_IRIS_CENTER)
    return (rx + lx) / 2.0, (ry + ly) / 2.0


def fit_gaze_affine(samples):
    """samples: list of (gx, gy, screen_x, screen_y). Fits two linear
    models (least squares) mapping (gx, gy, 1) -> screen_x and -> screen_y.
    A full affine fit (vs. simple min/max scaling) also absorbs some head
    position offset, which is why we ask for 5 points, not 2."""
    A = np.array([[gx, gy, 1.0] for gx, gy, _, _ in samples])
    bx = np.array([sx for _, _, sx, _ in samples])
    by = np.array([sy for _, _, _, sy in samples])
    coeff_x, *_ = np.linalg.lstsq(A, bx, rcond=None)
    coeff_y, *_ = np.linalg.lstsq(A, by, rcond=None)
    return coeff_x, coeff_y


def apply_gaze_affine(coeff_x, coeff_y, gx, gy):
    v = np.array([gx, gy, 1.0])
    return float(v @ coeff_x), float(v @ coeff_y)


class GazeSmoother:
    def __init__(self, smoothing=GAZE_SMOOTHING):
        self.smoothing = smoothing
        self.sx = None
        self.sy = None

    def update(self, x, y):
        if self.sx is None:
            self.sx, self.sy = x, y
        else:
            self.sx = self.smoothing * self.sx + (1 - self.smoothing) * x
            self.sy = self.smoothing * self.sy + (1 - self.smoothing) * y
        return self.sx, self.sy

    def reset(self):
        self.sx = None
        self.sy = None


class BlinkClicker:
    def __init__(self):
        self.closed_frames = 0
        self.last_click = 0.0

    def update(self, ear, now):
        if ear < EAR_BLINK_THRESHOLD:
            self.closed_frames += 1
            return False
        clicked = False
        if self.closed_frames >= BLINK_MIN_CLOSED_FRAMES and (now - self.last_click) > BLINK_CLICK_COOLDOWN:
            pyautogui.click(button="left")
            self.last_click = now
            clicked = True
        self.closed_frames = 0
        return clicked


def run_calibration(cap, face_landmarker, screen_w, screen_h, start_time):
    """Fullscreen 5-point calibration. Returns (coeff_x, coeff_y) or None
    if aborted (ESC) or too few points were captured."""
    win = "Gaze Calibration -- look at each dot, press ESC to cancel"
    cv2.namedWindow(win, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    samples = []
    for nx, ny in CALIBRATION_POINTS_NORM:
        target_x, target_y = int(nx * screen_w), int(ny * screen_h)
        point_samples = []
        t0 = time.time()
        while time.time() - t0 < CALIBRATION_SECONDS_PER_POINT:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = int((time.time() - start_time) * 1000)
            result = face_landmarker.detect_for_video(mp_image, ts)

            canvas = np.full((screen_h, screen_w, 3), 30, dtype=np.uint8)
            cv2.circle(canvas, (target_x, target_y), 22, (0, 140, 255), -1)
            cv2.circle(canvas, (target_x, target_y), 22, (255, 255, 255), 2)
            cv2.putText(canvas, "Look at the dot...", (40, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.imshow(win, canvas)

            if result.face_landmarks and (time.time() - t0) > CALIBRATION_SETTLE_SECONDS:
                gx, gy = compute_gaze_ratio(result.face_landmarks[0])
                point_samples.append((gx, gy))

            if (cv2.waitKey(1) & 0xFF) == 27:  # ESC
                cv2.destroyWindow(win)
                return None

        if point_samples:
            arr = np.array(point_samples)
            mgx, mgy = float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))
            samples.append((mgx, mgy, target_x, target_y))

    cv2.destroyWindow(win)
    if len(samples) < 3:
        print("[warning] Calibration failed -- not enough valid samples. Try again with better lighting.")
        return None
    return fit_gaze_affine(samples)


# ============================================================================
# FACE-MESH HUD (cosmetic overlay -- reuses the face landmarks that already
# drive gaze tracking above; adds no new tracking, storage, or identification)
#
# This no longer depends on mediapipe's legacy `mp.solutions.face_mesh`
# connection tables (removed from recent mediapipe pip releases). Contours
# and iris rings are built from the hardcoded index loops defined near the
# top of this file; the full tessellation is generated at runtime via
# Delaunay triangulation, which needs no fixed topology table at all.
# ============================================================================

_FACE_MESH_CONNECTION_SETS = None


def _loop_edges(idxs):
    """Turns an ordered list of landmark indices into a closed loop of
    (a, b) index pairs, e.g. [1, 2, 3] -> [(1, 2), (2, 3), (3, 1)]."""
    return [(idxs[i], idxs[(i + 1) % len(idxs)]) for i in range(len(idxs))]


def _get_face_mesh_connection_sets():
    """Builds the contour and iris-ring edge lists once, from the
    hardcoded landmark-index loops -- stable across mediapipe versions."""
    global _FACE_MESH_CONNECTION_SETS
    if _FACE_MESH_CONNECTION_SETS is None:
        contour_edges = (
            _loop_edges(FACE_OVAL_IDXS)
            + _loop_edges(LEFT_EYE_LOOP_IDXS)
            + _loop_edges(RIGHT_EYE_LOOP_IDXS)
            + _loop_edges(LEFT_EYEBROW_IDXS)
            + _loop_edges(RIGHT_EYEBROW_IDXS)
            + _loop_edges(LIPS_OUTER_IDXS)
        )
        iris_edges = _loop_edges(IRIS_LOOP_LEFT_IDXS) + _loop_edges(IRIS_LOOP_RIGHT_IDXS)
        _FACE_MESH_CONNECTION_SETS = {"contours": contour_edges, "irises": iris_edges}
    return _FACE_MESH_CONNECTION_SETS


def _delaunay_tessellation_edges(pts, w, h):
    """Builds the full translucent tessellation at runtime via Delaunay
    triangulation of the detected landmark points. Returns a list of
    ((x1, y1), (x2, y2)) point pairs -- unlike the contour/iris sets
    above, these are raw pixel coordinates, not landmark indices, since
    triangulation doesn't preserve a fixed index-based topology."""
    rect = (0, 0, w, h)
    subdiv = cv2.Subdiv2D(rect)
    valid_pts = [p for p in pts if 0 <= p[0] < w and 0 <= p[1] < h]
    if len(valid_pts) < 4:
        return []
    for p in valid_pts:
        subdiv.insert(p)
    edges = []
    for tri in subdiv.getTriangleList():
        a = (int(tri[0]), int(tri[1]))
        b = (int(tri[2]), int(tri[3]))
        c = (int(tri[4]), int(tri[5]))
        edges.extend([(a, b), (b, c), (c, a)])
    return edges


def draw_face_scan_overlay(frame, landmarks, w, h, elapsed):
    """Draws a face-mesh HUD in three layers, all sourced from the same
    landmarks already used for gaze -- purely visual, no identity/biometric
    embedding is computed or stored:

      1. tessellation -- Delaunay-triangulated at runtime, thin and
         alpha-blended so it reads as a translucent scan pattern
      2. contours -- bold lines for face oval, eyebrows, eyes, and lips,
         drawn on top so the key features are legible
      3. iris rings -- a ring around each iris plus a center dot

    Corner tracking brackets and a sweeping scan-line are added around
    the face bounding box for the sci-fi "scan in progress" feel.
    """
    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    bw, bh = x_max - x_min, y_max - y_min

    x_min -= bw * FACE_SCAN_BRACKET_MARGIN
    x_max += bw * FACE_SCAN_BRACKET_MARGIN
    y_min -= bh * FACE_SCAN_BRACKET_MARGIN
    y_max += bh * FACE_SCAN_BRACKET_MARGIN
    x_min, y_min = max(0, int(x_min)), max(0, int(y_min))
    x_max, y_max = min(w - 1, int(x_max)), min(h - 1, int(y_max))

    connection_sets = _get_face_mesh_connection_sets()
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    # 1. tessellation -- drawn onto an overlay and alpha-blended so it
    # reads as a translucent scan pattern rather than a solid wireframe
    overlay = frame.copy()
    for (x1, y1), (x2, y2) in _delaunay_tessellation_edges(pts, w, h):
        cv2.line(overlay, (x1, y1), (x2, y2), FACE_MESH_TESSELLATION_COLOR,
                  FACE_MESH_TESSELLATION_THICKNESS, cv2.LINE_AA)
    cv2.addWeighted(overlay, FACE_MESH_TESSELLATION_ALPHA, frame, 1 - FACE_MESH_TESSELLATION_ALPHA, 0, dst=frame)

    # 2. contours -- bold, drawn straight onto the frame (not blended) so
    # the face oval / eyebrows / eyes / lips stand out clearly
    for a, b in connection_sets["contours"]:
        if a < len(pts) and b < len(pts):
            cv2.line(frame, pts[a], pts[b], FACE_MESH_CONTOUR_COLOR,
                      FACE_MESH_CONTOUR_THICKNESS, cv2.LINE_AA)

    # 3. iris rings -- ring around each iris plus a small center dot on
    # each iris landmark
    for a, b in connection_sets["irises"]:
        if a < len(pts) and b < len(pts):
            cv2.line(frame, pts[a], pts[b], FACE_MESH_IRIS_COLOR,
                      FACE_MESH_IRIS_THICKNESS, cv2.LINE_AA)
    for iris_idx in (RIGHT_IRIS_CENTER, LEFT_IRIS_CENTER):
        if iris_idx < len(pts):
            cv2.circle(frame, pts[iris_idx], FACE_MESH_IRIS_CENTER_RADIUS,
                        FACE_MESH_IRIS_COLOR, -1, cv2.LINE_AA)

    # corner tracking brackets, like a camera autofocus / scan-lock reticle
    arm = int(max(bw, bh) * FACE_SCAN_BRACKET_LEN_FRAC)
    corners = [(x_min, y_min, 1, 1), (x_max, y_min, -1, 1),
               (x_min, y_max, 1, -1), (x_max, y_max, -1, -1)]
    for cx, cy, dx, dy in corners:
        cv2.line(frame, (cx, cy), (cx + dx * arm, cy), FACE_SCAN_BRACKET_COLOR, 2, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx, cy + dy * arm), FACE_SCAN_BRACKET_COLOR, 2, cv2.LINE_AA)

    # a slow sweeping scan-line for the "scanning in progress" feel
    phase = (elapsed % FACE_SCAN_SCAN_LINE_PERIOD) / FACE_SCAN_SCAN_LINE_PERIOD
    scan_y = int(y_min + phase * (y_max - y_min))
    cv2.line(frame, (x_min, scan_y), (x_max, scan_y), FACE_SCAN_BRACKET_COLOR, 1, cv2.LINE_AA)

    cv2.putText(frame, "FACE SCAN", (x_min, max(20, y_min - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, FACE_SCAN_BRACKET_COLOR, 2, cv2.LINE_AA)


# ============================================================================
# MAIN
# ============================================================================

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    hand_model_path = os.path.join(base_dir, HAND_MODEL_FILENAME)
    face_model_path = os.path.join(base_dir, FACE_MODEL_FILENAME)
    ensure_model_downloaded(hand_model_path, HAND_MODEL_URL)
    ensure_model_downloaded(face_model_path, FACE_MODEL_URL)

    hand_landmarker = mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=hand_model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    )
    face_landmarker = mp_vision.FaceLandmarker.create_from_options(
        mp_vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=face_model_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    )

    screen_w, screen_h = pyautogui.size()
    cursor = SmoothedCursor(screen_w, screen_h)
    gestures = GestureStateMachine()
    gaze_smoother = GazeSmoother()
    blink_clicker = BlinkClicker()
    gaze_calibration = None  # (coeff_x, coeff_y) once calibrated

    mode = MODE_HAND
    control_enabled = False
    hand_was_present = False
    last_raw_pos = None
    face_scan_enabled = True

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[error] Could not open webcam.")
        return

    print("'m' switch HAND/EYE mode, 'g' calibrate gaze (eye mode), "
          "'c' toggle hand control, 's' toggle face-mesh HUD (either mode), 'q' quit.")
    start_time = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[error] Failed to read frame from camera.")
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.time() - start_time) * 1000)
            now = time.time()
            h, w, _ = frame.shape
            status_text = ""

            # Face landmarks are detected every frame regardless of control
            # mode, so the face-mesh HUD can be toggled on in HAND mode too.
            face_result = face_landmarker.detect_for_video(mp_image, timestamp_ms)
            face_landmarks = face_result.face_landmarks[0] if face_result.face_landmarks else None
            if face_landmarks is not None and face_scan_enabled:
                draw_face_scan_overlay(frame, face_landmarks, w, h, now - start_time)

            if mode == MODE_HAND:
                result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
                hand_present = bool(result.hand_landmarks)
                status_text = "No hand detected"

                if hand_present and not hand_was_present:
                    cursor.reset()
                    gestures.reset_on_hand_lost()
                    last_raw_pos = None
                elif not hand_present and hand_was_present:
                    gestures.reset_on_hand_lost()

                if hand_present:
                    landmarks = result.hand_landmarks[0]
                    confidence = 1.0
                    if result.handedness and result.handedness[0]:
                        confidence = result.handedness[0][0].score

                    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
                    for a, b in HAND_CONNECTIONS:
                        cv2.line(frame, pts[a], pts[b], (0, 200, 0), 2)
                    for p in pts:
                        cv2.circle(frame, p, 4, (0, 255, 0), -1)

                    index_tip = landmarks[INDEX_TIP]
                    raw_x, raw_y = index_tip.x, index_tip.y
                    jump = 0.0 if last_raw_pos is None else (
                        (raw_x - last_raw_pos[0]) ** 2 + (raw_y - last_raw_pos[1]) ** 2
                    ) ** 0.5
                    unreliable = confidence < MIN_CONFIDENCE or (last_raw_pos is not None and jump > MAX_JUMP_PER_FRAME)

                    if unreliable:
                        status_text = "Low confidence -- holding position"
                    else:
                        last_raw_pos = (raw_x, raw_y)
                        pose = compute_hand_pose(landmarks)
                        cv2.circle(frame, pts[INDEX_TIP], 10, (0, 165, 255), -1)

                        if control_enabled and not pose.is_fist:
                            screen_x, screen_y = cursor.update(raw_x, raw_y)
                            try:
                                pyautogui.moveTo(screen_x, screen_y, _pause=False)
                            except pyautogui.FailSafeException:
                                print("[safety] Cursor hit a screen corner -- control disabled.")
                                control_enabled = False
                                cursor.reset()

                        control_enabled, status_text = gestures.process(pose, control_enabled, now, raw_x, raw_y)

                cv2.rectangle(
                    frame,
                    (int(ZONE_X_MIN * w), int(ZONE_Y_MIN * h)),
                    (int(ZONE_X_MAX * w), int(ZONE_Y_MAX * h)),
                    (255, 0, 0), 1,
                )
                control_status = "CONTROL: ON" if control_enabled else "CONTROL: OFF"
                control_status += " | MESH HUD ON" if face_scan_enabled else " | MESH HUD OFF"
                color = (0, 255, 0) if control_enabled else (0, 0, 255)

            else:  # MODE_EYE
                face_present = face_landmarks is not None

                if not face_present:
                    status_text = "No face detected"
                else:
                    landmarks = face_landmarks

                    if gaze_calibration is None:
                        status_text = "Not calibrated -- press 'g' to calibrate"
                    else:
                        for i in (RIGHT_IRIS_CENTER, LEFT_IRIS_CENTER):
                            p = landmarks[i]
                            cv2.circle(frame, (int(p.x * w), int(p.y * h)), 4, (0, 165, 255), -1)

                        gx, gy = compute_gaze_ratio(landmarks)
                        coeff_x, coeff_y = gaze_calibration
                        raw_screen_x, raw_screen_y = apply_gaze_affine(coeff_x, coeff_y, gx, gy)
                        smooth_x, smooth_y = gaze_smoother.update(raw_screen_x, raw_screen_y)
                        smooth_x = min(max(smooth_x, 0), screen_w - 1)
                        smooth_y = min(max(smooth_y, 0), screen_h - 1)

                        try:
                            pyautogui.moveTo(int(smooth_x), int(smooth_y), _pause=False)
                        except pyautogui.FailSafeException:
                            print("[safety] Cursor hit a screen corner.")

                        ear = (eye_aspect_ratio(landmarks, RIGHT_EAR_IDXS) +
                               eye_aspect_ratio(landmarks, LEFT_EAR_IDXS)) / 2.0
                        clicked = blink_clicker.update(ear, now)
                        status_text = "BLINK CLICK" if clicked else f"Gazing (EAR {ear:.2f})"

                control_status = "MODE: EYE" + (" (calibrated)" if gaze_calibration else " (not calibrated)")
                control_status += " | MESH HUD ON" if face_scan_enabled else " | MESH HUD OFF"
                color = (0, 255, 0) if gaze_calibration else (0, 0, 255)

            cv2.putText(frame, f"[{mode}] {control_status}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(frame, status_text, (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
            cv2.putText(
                frame,
                "'m' switch mode  |  hand: pinch=click/drag fist=pause palm-hold=toggle  |  "
                "eye: 'g' calibrate, blink=click  |  's' mesh HUD (either mode)",
                (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1,
            )

            cv2.imshow("Hand + Eye Cursor Controller", frame)
            if mode == MODE_HAND:
                hand_was_present = hand_present

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c"):
                control_enabled = not control_enabled
                cursor.reset()
                gestures.reset_on_hand_lost()
                print(f"[info] Hand control {'ENABLED' if control_enabled else 'DISABLED'}")
            elif key == ord("m"):
                if gestures.dragging:
                    pyautogui.mouseUp(button="left")
                    gestures.dragging = False
                mode = MODE_EYE if mode == MODE_HAND else MODE_HAND
                cursor.reset()
                gaze_smoother.reset()
                print(f"[info] Switched to {mode} mode")
            elif key == ord("g") and mode == MODE_EYE:
                print("[info] Starting calibration -- look at each dot as it appears.")
                fit = run_calibration(cap, face_landmarker, screen_w, screen_h, start_time)
                if fit is not None:
                    gaze_calibration = fit
                    gaze_smoother.reset()
                    print("[info] Calibration complete.")
                else:
                    print("[info] Calibration cancelled or failed.")
            elif key == ord("s"):
                face_scan_enabled = not face_scan_enabled
                print(f"[info] Face-mesh HUD {'ENABLED' if face_scan_enabled else 'DISABLED'}")
    finally:
        if gestures.dragging:
            pyautogui.mouseUp(button="left")
        hand_landmarker.close()
        face_landmarker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()