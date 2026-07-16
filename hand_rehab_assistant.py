"""
Hand Cursor Controller (v2 -- expanded gesture vocabulary + adaptive tracking)
================================================================================
Turns your webcam + MediaPipe hand tracking into a virtual mouse with a
richer gesture set, tuned to avoid fatigue (no gesture requires holding
an awkward pose for long) and to feel "adaptive" rather than fiddly.

Gestures
--------
  Move hand              -> move cursor (tracks index fingertip)
  Pinch thumb+index       -> mouse down (quick pinch = click, held +
                             moved = drag; release = mouse up / drop)
  Pinch thumb+middle      -> right click (debounced, discrete)
  Index+middle extended,
  ring+pinky curled,
  change their spacing    -> scroll (spread = scroll down, close = up)
  Fist (fingers curled)   -> pause tracking (freeze cursor, releases any
                             active drag) -- lets you reposition your
                             hand without dragging the cursor with it
  Open palm, held ~1s     -> toggle cursor control ON/OFF (no keyboard
                             needed -- important for accessibility use)
  Fast flick left/right   -> browser back / forward
  Fast flick up           -> task view / mission control

Keyboard fallback: 'c' also toggles control, 'q' quits.

Adaptive behavior
------------------
- Pinch/scroll thresholds scale with the hand's own apparent size each
  frame (wrist-to-middle-knuckle span), so sensitivity self-adjusts as
  your hand moves closer to or farther from the camera -- no manual
  calibration step needed.
- Low detection-confidence frames and physically-impossible position
  jumps are treated as noise: the cursor freezes rather than following
  a bad reading, instead of jittering or teleporting.
- Losing and regaining the hand resets smoothing and gesture state
  cleanly (no jump, no stuck drag/pause state).

Requirements
------------
    pip install opencv-python mediapipe pyautogui
"""

import os
import time
import urllib.request
from collections import deque
from dataclasses import dataclass

import cv2
import mediapipe as mp
import pyautogui
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python import BaseOptions

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

MODEL_FILENAME = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# --- landmark indices ---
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

# --- active zone (normalized 0-1 camera coords) mapped to full screen ---
ZONE_X_MIN, ZONE_X_MAX = 0.15, 0.85
ZONE_Y_MIN, ZONE_Y_MAX = 0.15, 0.85

SMOOTHING = 0.35                # cursor position smoothing (0=raw, 1=frozen)
PINCH_RATIO = 0.35              # pinch threshold as a fraction of hand span (adaptive)
SCROLL_RATIO_SENSITIVITY = 6.0  # how much a change in two-finger spacing scrolls
RIGHT_CLICK_COOLDOWN = 0.6      # seconds between right-clicks
OPEN_PALM_HOLD_SECONDS = 1.0    # how long to hold an open palm to toggle control
SWIPE_MIN_DISTANCE = 0.18       # normalized distance to count as a flick
SWIPE_MAX_WINDOW = 0.35         # seconds -- flick must happen within this window
SWIPE_COOLDOWN = 0.8            # seconds before another swipe can fire
MIN_CONFIDENCE = 0.7            # handedness classification confidence floor
MAX_JUMP_PER_FRAME = 0.25       # normalized distance -- bigger jumps are treated as noise
FINGER_EXTENDED_MARGIN = 1.05   # tip must be this much farther from wrist than the pip joint


def ensure_model_downloaded(path: str):
    if os.path.exists(path):
        return
    print(f"[setup] Downloading hand tracking model to {path} ...")
    try:
        urllib.request.urlretrieve(MODEL_URL, path)
        print("[setup] Download complete.")
    except Exception as exc:
        raise RuntimeError(
            f"Could not download the hand tracking model from {MODEL_URL}.\n"
            f"Check your internet connection, or manually download the file "
            f"and place it next to this script as '{MODEL_FILENAME}'.\n"
            f"Original error: {exc}"
        )


def dist(a, b):
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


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
        self.raw_history = deque(maxlen=6)  # (time, x, y) for swipe detection
        self.last_swipe_time = 0.0
        self.last_prompt = ""

    def reset_on_hand_lost(self):
        """Called when the hand disappears -- clear any state that would
        otherwise be stale/wrong when it reappears."""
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
        # look for the oldest sample still within the swipe time window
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
                    return "UP" if dy < 0 else None  # only care about upward flicks
        return None

    def process(self, pose: HandPose, control_enabled: bool, now: float, raw_x: float, raw_y: float):
        """Returns (new_control_enabled, status_text_for_hud)."""
        # --- fist: pause, release any drag, don't process other gestures ---
        if pose.is_fist:
            if self.dragging:
                pyautogui.mouseUp(button="left")
                self.dragging = False
            self.paused = True
            self.open_palm_since = None
            self.open_palm_triggered = False
            return control_enabled, "PAUSED (fist)"
        self.paused = False

        # --- open palm hold: toggle control ---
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

        # --- pinch thumb+index: real mouse down/up (click or drag) ---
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

        # --- pinch thumb+middle: discrete right click ---
        if pose.thumb_middle_dist < pinch_threshold and (now - self.last_right_click) > RIGHT_CLICK_COOLDOWN:
            pyautogui.click(button="right")
            self.last_right_click = now
            return control_enabled, "RIGHT CLICK"

        # --- scroll pose: two-finger spacing drives scroll ---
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

        # --- swipe: fast flick while hand is open/idle ---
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


def main():
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_FILENAME)
    ensure_model_downloaded(model_path)

    options = mp_vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(options)

    screen_w, screen_h = pyautogui.size()
    cursor = SmoothedCursor(screen_w, screen_h)
    gestures = GestureStateMachine()

    control_enabled = False
    hand_was_present = False
    last_raw_pos = None

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[error] Could not open webcam.")
        return

    print("Press 'c' to toggle control, 'q' to quit. Open palm ~1s also toggles control.")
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

            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            h, w, _ = frame.shape
            status_text = "No hand detected"

            hand_present = bool(result.hand_landmarks)

            if hand_present and not hand_was_present:
                # hand just reappeared -- clear stale state, avoid a jump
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

                if last_raw_pos is None:
                    jump = 0.0
                else:
                    jump = ((raw_x - last_raw_pos[0]) ** 2 + (raw_y - last_raw_pos[1]) ** 2) ** 0.5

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
            color = (0, 255, 0) if control_enabled else (0, 0, 255)
            cv2.putText(frame, control_status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            cv2.putText(frame, status_text, (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
            cv2.putText(
                frame,
                "pinch=click/drag  thumb+middle=right-click  2-finger spread=scroll  fist=pause  palm 1s=toggle",
                (10, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1,
            )

            cv2.imshow("Hand Cursor Controller", frame)
            hand_was_present = hand_present

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c"):
                control_enabled = not control_enabled
                cursor.reset()
                gestures.reset_on_hand_lost()
                print(f"[info] Cursor control {'ENABLED' if control_enabled else 'DISABLED'}")
    finally:
        if gestures.dragging:
            pyautogui.mouseUp(button="left")
        landmarker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()