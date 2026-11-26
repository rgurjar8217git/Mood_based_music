"""
MoodSync - Webcam Face-Detection Module (face_detector.py)
==========================================================
This module implements real-time webcam face detection using OpenCV and the
existing Haar Cascade XML file (`haarcascade_frontalface_default.xml`).

Key Features Implemented:
1. Reliable Project-Relative XML Path:
   Automatically locates `song/haarcascade_frontalface_default.xml` (or
   `assets/haarcascade_frontalface_default.xml`) relative to this script's
   directory, regardless of where the terminal command is launched from.
2. Grayscale Conversion & Local Contrast Normalization (CLAHE):
   Converts each BGR webcam frame to Grayscale (`cv2.cvtColor`) and applies
   CLAHE (`cv2.createCLAHE`) so facial features remain clear in uneven lighting.
3. Frame-Skipping for Performance:
   Runs the Haar Cascade detector every Nth frame (`detection_interval = 2`)
   and reuses the cached face coordinates on intermediate frames so the live
   video stream stays smooth with low CPU usage.
4. Complete Edge-Case Handling:
   - No face visible      -> Displays a clear 'No face detected' warning banner.
   - Multiple faces       -> Sorts faces by size, highlights the primary (largest)
                             face in green and secondary faces in cyan.
   - Webcam unavailable   -> Safely catches camera errors and prints troubleshooting steps.
   - XML load failure     -> Validates file existence and `CascadeClassifier.empty()`.
   - Proper camera release-> Uses a `try ... finally` block so the webcam hardware
                             is always released when the window closes.
"""

# ============================================================================
# SECTION 1: IMPORTS AND CONFIGURATION CONSTANTS
# ============================================================================

import argparse
import os
import platform
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

# Directory where `face_detector.py` is located (used to build reliable relative paths)
PROJECT_ROOT_DIR: str = os.path.dirname(os.path.abspath(__file__))

# Candidate project-relative paths for the Haar Cascade XML file.
# Checks `song/haarcascade_frontalface_default.xml` first, then `assets/`.
RELATIVE_XML_CANDIDATES: Tuple[str, ...] = (
    os.path.join(PROJECT_ROOT_DIR, "song", "haarcascade_frontalface_default.xml"),
    os.path.join(PROJECT_ROOT_DIR, "assets", "haarcascade_frontalface_default.xml"),
)

# Haar Cascade tuning parameters:
# - `DEFAULT_SCALE_FACTOR = 1.10`: Reduces image size by 10% at each pyramid level.
# - `DEFAULT_MIN_NEIGHBORS = 5`: Requires 5 overlapping detections to confirm a face.
# - `DEFAULT_MIN_FACE_SIZE = (60, 60)`: Ignores tiny false-positive patches (< 60x60 px).
DEFAULT_SCALE_FACTOR: float = 1.10
DEFAULT_MIN_NEIGHBORS: int = 5
DEFAULT_MIN_FACE_SIZE: Tuple[int, int] = (60, 60)

# Run face detection every 2nd video frame to keep FPS high and CPU usage low.
DEFAULT_DETECTION_INTERVAL: int = 2

# Default webcam settings
DEFAULT_CAMERA_INDEX: int = 0
CAPTURE_WIDTH: int = 1280
CAPTURE_HEIGHT: int = 720
WINDOW_TITLE: str = "MoodSync - Haar Cascade Webcam Face Detection"


# ============================================================================
# SECTION 2: HAAR CASCADE FACE DETECTOR CLASS
# ============================================================================

# FaceDetector loads the Haar Cascade XML file, converts frames to grayscale,
# detects single or multiple faces, and draws bounding boxes on video frames.
class FaceDetector:
    """
    OpenCV Haar Cascade face detector with project-relative XML loading,
    grayscale preprocessing, frame-skipping cache, and multi-face sorting.
    """

    # Initializes the detector and loads the Haar Cascade XML file into memory.
    def __init__(
        self,
        xml_path: Optional[str] = None,
        scale_factor: float = DEFAULT_SCALE_FACTOR,
        min_neighbors: int = DEFAULT_MIN_NEIGHBORS,
        min_face_size: Tuple[int, int] = DEFAULT_MIN_FACE_SIZE,
    ) -> None:
        # Store Haar Cascade detection parameters
        self.scale_factor: float = scale_factor
        self.min_neighbors: int = min_neighbors
        self.min_face_size: Tuple[int, int] = min_face_size

        # Attribute kept for compatibility with the desktop UI header
        self.detector_backend_name: str = "HaarCascade"

        # Resolve the reliable project-relative path to the Haar Cascade XML file
        self.cascade_xml_path: str = self._resolve_xml_path(xml_path)

        # Load the XML file using OpenCV's CascadeClassifier
        self.face_cascade = cv2.CascadeClassifier(self.cascade_xml_path)

        # Handle the case where the XML file is corrupted or cannot be parsed by OpenCV
        if self.face_cascade.empty():
            raise RuntimeError(
                f"[XML Load Error] OpenCV could not load Haar Cascade classifier from: "
                f"{self.cascade_xml_path}"
            )

        # Create a CLAHE (Contrast Limited Adaptive Histogram Equalization) helper.
        # Applying CLAHE to the grayscale image improves face detection in dim rooms
        # without over-brightening background walls.
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        # Cache variables used to avoid running detection on every single frame
        # and to smooth bounding-box coordinates across consecutive frames.
        self.cached_faces: List[Dict[str, Any]] = []
        self.previous_primary_box: Optional[Dict[str, Any]] = None

    # Locates the Haar Cascade XML file using project-relative paths and raises
    # a clear FileNotFoundError if the file is missing.
    @staticmethod
    def _resolve_xml_path(custom_xml_path: Optional[str] = None) -> str:
        """
        Find a valid Haar Cascade XML file path relative to the MoodSync project folder.
        """
        if custom_xml_path is not None:
            resolved = os.path.abspath(custom_xml_path)
            if os.path.isfile(resolved):
                return resolved
            raise FileNotFoundError(
                f"[XML Not Found] Custom Haar Cascade file does not exist: {resolved}"
            )

        for candidate_path in RELATIVE_XML_CANDIDATES:
            if os.path.isfile(candidate_path):
                return candidate_path

        searched_locations = "\n  - ".join(RELATIVE_XML_CANDIDATES)
        raise FileNotFoundError(
            f"[XML Not Found] Could not find 'haarcascade_frontalface_default.xml' "
            f"in any project-relative location:\n  - {searched_locations}"
        )

    # ========================================================================
    # SECTION 3: GRAYSCALE CONVERSION & FACE DETECTION LOGIC
    # ========================================================================

    # Converts a BGR frame to grayscale, detects all visible faces using the
    # Haar Cascade classifier, removes overlapping duplicates, and sorts faces
    # from largest (primary) to smallest.
    def detect_faces(
        self,
        bgr_frame: np.ndarray,
        detection_scale: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """
        Convert a BGR frame to grayscale and detect all human faces.

        Args:
            bgr_frame: 3-channel BGR image array captured from OpenCV webcam.
            detection_scale: Factor (0.5 = half width/height) used to resize the
                grayscale image before scanning so detection runs 4x faster.

        Returns:
            A list of face dictionaries sorted from largest face to smallest.
            Each dictionary has keys: `'x'`, `'y'`, `'w'`, `'h'`, `'confidence'`, `'detector'`.
        """
        # Guard against empty or invalid frames
        if (
            bgr_frame is None
            or not isinstance(bgr_frame, np.ndarray)
            or bgr_frame.size == 0
        ):
            self.previous_primary_box = None
            return []

        orig_height, orig_width = bgr_frame.shape[:2]

        # Step 1: Convert the BGR color frame to a 1-channel Grayscale image.
        # Haar Cascade classifiers evaluate light-and-dark intensity patterns
        # (such as the darker eye sockets compared to the nose bridge), so
        # converting to grayscale is required and reduces data size by 3x.
        if bgr_frame.ndim == 3:
            gray_frame: np.ndarray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        else:
            gray_frame = bgr_frame

        # Step 2: Downscale the grayscale frame for faster multi-scale scanning
        if 0.25 <= detection_scale < 1.0:
            scaled_w = max(64, int(round(orig_width * detection_scale)))
            scaled_h = max(64, int(round(orig_height * detection_scale)))
            small_gray = cv2.resize(
                gray_frame, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR
            )
            scaled_min_size: Tuple[int, int] = (
                max(24, int(round(self.min_face_size[0] * detection_scale))),
                max(24, int(round(self.min_face_size[1] * detection_scale))),
            )
        else:
            detection_scale = 1.0
            scaled_w, scaled_h = orig_width, orig_height
            small_gray = gray_frame
            scaled_min_size = self.min_face_size

        # Step 3: Apply local contrast enhancement (CLAHE) to the grayscale image
        enhanced_gray: np.ndarray = self.clahe.apply(small_gray)

        # Step 4: Run OpenCV's Haar Cascade classifier (`detectMultiScale`)
        raw_rectangles = self.face_cascade.detectMultiScale(
            enhanced_gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=scaled_min_size,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        # If no faces were found at half scale, try one full-resolution grayscale pass
        # so smaller faces farther from the webcam can still be detected.
        if len(raw_rectangles) == 0 and detection_scale < 1.0:
            full_enhanced_gray = self.clahe.apply(gray_frame)
            raw_rectangles = self.face_cascade.detectMultiScale(
                full_enhanced_gray,
                scaleFactor=self.scale_factor,
                minNeighbors=self.min_neighbors,
                minSize=self.min_face_size,
                flags=cv2.CASCADE_SCALE_IMAGE,
            )
            scale_x, scale_y = 1.0, 1.0
        else:
            scale_x = float(orig_width) / float(scaled_w)
            scale_y = float(orig_height) / float(scaled_h)

        if len(raw_rectangles) == 0:
            self.previous_primary_box = None
            return []

        # Step 5: Scale bounding-box coordinates back to the original webcam resolution
        candidate_boxes: List[Dict[str, Any]] = []
        for rx, ry, rw, rh in raw_rectangles:
            x1 = max(0, min(int(round(rx * scale_x)), orig_width - 1))
            y1 = max(0, min(int(round(ry * scale_y)), orig_height - 1))
            w_full = max(1, min(orig_width - x1, int(round(rw * scale_x))))
            h_full = max(1, min(orig_height - y1, int(round(rh * scale_y))))

            candidate_boxes.append(
                {
                    "x": x1,
                    "y": y1,
                    "w": w_full,
                    "h": h_full,
                    "confidence": None,  # Haar Cascade does not output probability scores
                    "detector": "HaarCascade",
                }
            )

        # Step 6: Suppress overlapping duplicate boxes on the same face
        unique_faces = self._suppress_overlapping_boxes(candidate_boxes, iou_threshold=0.35)

        # Step 7: Sort faces by area (`w * h`) descending so index 0 is the primary/closest face
        unique_faces.sort(key=lambda box: box["w"] * box["h"], reverse=True)

        # Step 8: Smooth the primary face box (index 0) to reduce frame-to-frame jitter
        unique_faces[0] = self._smooth_primary_box(unique_faces[0])

        return unique_faces

    # Helper method that crops a detected face box from the BGR frame without
    # unnecessary outer padding, preserving the exact Haar Cascade face region.
    @staticmethod
    def crop_face_region(
        bgr_frame: np.ndarray,
        face_box: Dict[str, Any],
        padding_ratio: float = 0.0,
    ) -> Optional[np.ndarray]:
        """
        Crop a face region from `bgr_frame` using `face_box` coordinates.
        By default `padding_ratio=0.0` is used because Haar Cascade's rectangle
        already spans eyebrow-to-chin and cheekbone-to-cheekbone, matching the
        exact crop used by DeepFace's OpenCV detector without adding background clutter.
        """
        if bgr_frame is None or bgr_frame.size == 0 or not face_box:
            return None

        fh, fw = bgr_frame.shape[:2]
        pad_x = int(round(face_box["w"] * padding_ratio))
        pad_y = int(round(face_box["h"] * padding_ratio))

        x1 = max(0, int(face_box["x"]) - pad_x)
        y1 = max(0, int(face_box["y"]) - pad_y)
        x2 = min(fw, int(face_box["x"]) + int(face_box["w"]) + pad_x)
        y2 = min(fh, int(face_box["y"]) + int(face_box["h"]) + pad_y)

        if x2 <= x1 or y2 <= y1:
            return None

        return bgr_frame[y1:y2, x1:x2].copy()

    # Helper method that detects faces and returns the primary (largest) face crop
    # with zero outer padding by default (`padding_ratio=0.0`).
    def extract_primary_face(
        self,
        bgr_frame: np.ndarray,
        padding_ratio: float = 0.0,
    ) -> Tuple[Optional[np.ndarray], Optional[Dict[str, Any]]]:
        """
        Detect faces and return `(cropped_face_bgr, primary_face_box)` for the largest face.
        """
        detected_faces = self.detect_faces(bgr_frame)
        if not detected_faces:
            return None, None

        primary_box = detected_faces[0]
        cropped = self.crop_face_region(
            bgr_frame=bgr_frame,
            face_box=primary_box,
            padding_ratio=padding_ratio,
        )
        return cropped, primary_box

    # Resets cached face detections and bounding-box smoothing state when no face
    # is visible or when switching between separate images.
    def reset_tracking(self) -> None:
        """
        Clear cached face boxes and previous primary box state.
        """
        self.cached_faces = []
        self.previous_primary_box = None

    # ========================================================================
    # SECTION 4: OVERLAP SUPPRESSION & BOUNDING-BOX SMOOTHING
    # ========================================================================

    # Removes duplicate boxes when Haar Cascade detects two nested rectangles on one face.
    @staticmethod
    def _suppress_overlapping_boxes(
        boxes: List[Dict[str, Any]],
        iou_threshold: float = 0.35,
    ) -> List[Dict[str, Any]]:
        """
        Merge or remove overlapping face rectangles using Intersection-over-Union (IoU).
        """
        if len(boxes) <= 1:
            return boxes

        sorted_by_area = sorted(
            boxes, key=lambda b: b["w"] * b["h"], reverse=True
        )
        kept: List[Dict[str, Any]] = []

        for candidate in sorted_by_area:
            cx1, cy1 = candidate["x"], candidate["y"]
            cx2, cy2 = cx1 + candidate["w"], cy1 + candidate["h"]
            c_area = float(candidate["w"] * candidate["h"])

            is_duplicate = False
            for existing in kept:
                ex1, ey1 = existing["x"], existing["y"]
                ex2, ey2 = ex1 + existing["w"], ey1 + existing["h"]
                e_area = float(existing["w"] * existing["h"])

                inter_w = max(0, min(cx2, ex2) - max(cx1, ex1))
                inter_h = max(0, min(cy2, ey2) - max(cy1, ey1))
                inter_area = float(inter_w * inter_h)
                union_area = c_area + e_area - inter_area

                if union_area > 0 and (inter_area / union_area) > iou_threshold:
                    is_duplicate = True
                    break

            if not is_duplicate:
                kept.append(candidate)

        return kept

    # Blends the current primary box with the previous frame's box to reduce jitter
    # while snapping immediately when the user moves their head significantly.
    def _smooth_primary_box(self, current_box: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply an adaptive exponential moving average to the primary face bounding box.
        If the face center shifts by more than 8% of its width, snap immediately
        so the emotion crop never lags behind a moving head.
        """
        if self.previous_primary_box is None:
            self.previous_primary_box = dict(current_box)
            return current_box

        prev = self.previous_primary_box
        curr_cx = current_box["x"] + current_box["w"] * 0.5
        curr_cy = current_box["y"] + current_box["h"] * 0.5
        prev_cx = prev["x"] + prev["w"] * 0.5
        prev_cy = prev["y"] + prev["h"] * 0.5

        displacement = ((curr_cx - prev_cx) ** 2 + (curr_cy - prev_cy) ** 2) ** 0.5
        if displacement > max(1.0, current_box["w"] * 0.08):
            self.previous_primary_box = dict(current_box)
            return current_box

        alpha = 0.80  # 80% current frame, 20% previous frame for tiny stationary tremors
        smoothed = {
            "x": int(round(alpha * current_box["x"] + (1.0 - alpha) * prev["x"])),
            "y": int(round(alpha * current_box["y"] + (1.0 - alpha) * prev["y"])),
            "w": int(round(alpha * current_box["w"] + (1.0 - alpha) * prev["w"])),
            "h": int(round(alpha * current_box["h"] + (1.0 - alpha) * prev["h"])),
            "confidence": current_box.get("confidence"),
            "detector": "HaarCascade",
        }
        self.previous_primary_box = dict(smoothed)
        return smoothed

    # ========================================================================
    # SECTION 5: BOUNDING-BOX & STATUS DRAWING HELPERS
    # ========================================================================

    # Draws a bounding box and text badge around a single detected face.
    @staticmethod
    def draw_face_box(
        bgr_frame: np.ndarray,
        face_box: Dict[str, Any],
        label_text: str = "Face Detected",
        box_color_bgr: Tuple[int, int, int] = (0, 220, 110),
    ) -> np.ndarray:
        """
        Draw a bounding box and label banner around a detected face in-place.
        """
        frame_h, frame_w = bgr_frame.shape[:2]
        x1 = max(0, int(face_box["x"]))
        y1 = max(0, int(face_box["y"]))
        x2 = min(frame_w - 1, x1 + int(face_box["w"]))
        y2 = min(frame_h - 1, y1 + int(face_box["h"]))

        # Draw the outer bounding box
        cv2.rectangle(bgr_frame, (x1, y1), (x2, y2), box_color_bgr, thickness=2)

        # Draw text banner above the rectangle
        font_face = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.60
        font_thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(
            label_text, font_face, font_scale, font_thickness
        )

        banner_h = text_h + baseline + 10
        banner_y1 = max(0, y1 - banner_h)
        banner_x2 = min(frame_w - 1, x1 + text_w + 14)

        cv2.rectangle(
            bgr_frame,
            (x1, banner_y1),
            (banner_x2, y1),
            box_color_bgr,
            thickness=cv2.FILLED,
        )
        cv2.putText(
            bgr_frame,
            label_text,
            (x1 + 7, max(text_h + 2, y1 - 7)),
            font_face,
            font_scale,
            (18, 18, 22),
            font_thickness,
            lineType=cv2.LINE_AA,
        )
        return bgr_frame


# ============================================================================
# SECTION 6: STANDALONE WEBCAM FACE-DETECTION LOOP
# ============================================================================

# Opens the MacBook webcam, runs Haar Cascade face detection with frame skipping,
# draws bounding boxes for single or multiple faces, handles no-face states,
# and releases the camera cleanly when closed.
def run_webcam_face_detection(
    camera_index: int = DEFAULT_CAMERA_INDEX,
    detection_interval: int = DEFAULT_DETECTION_INTERVAL,
    max_frames: Optional[int] = None,
) -> int:
    """
    Run the standalone Haar Cascade webcam face-detection loop (without emotion
    recognition or song recommendations).

    Args:
        camera_index: OpenCV camera device index (0 = built-in MacBook webcam).
        detection_interval: Run `detect_faces()` every Nth frame to save CPU.
        max_frames: Optional frame limit for automated verification tests.

    Returns:
        Exit code (0 on success, 1 on camera or XML load error).
    """
    print("=" * 70)
    print("MoodSync - Starting Haar Cascade Webcam Face Detection")
    print("=" * 70)

    # 1. Load Haar Cascade XML using project-relative path (with error handling)
    try:
        detector = FaceDetector()
        print(f"[OK] Loaded Haar Cascade XML: {detector.cascade_xml_path}")
    except (FileNotFoundError, RuntimeError) as xml_error:
        print(f"{xml_error}")
        return 1

    # 2. Open the webcam (with error handling if unavailable)
    if platform.system() == "Darwin":
        video_capture = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)
    else:
        video_capture = cv2.VideoCapture(camera_index)

    if not video_capture.isOpened():
        print(
            f"[Webcam Error] Could not open camera at index {camera_index}.\n"
            "  -> Check that no other app is using the webcam.\n"
            "  -> Check macOS System Settings > Privacy & Security > Camera."
        )
        return 1

    # Set 1280x720 HD resolution
    video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
    video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)

    # Warm up camera sensor (3 frames) so macOS auto-exposure stabilizes
    initial_ok = False
    for _ in range(3):
        ok, warm_frame = video_capture.read()
        if ok and warm_frame is not None and warm_frame.size > 0:
            initial_ok = True

    if not initial_ok:
        print("[Webcam Error] Camera opened, but failed to read video frames.")
        video_capture.release()
        return 1

    print(
        f"[Ready] Webcam active! Processing every {detection_interval} frame(s). "
        "Press 'q' or ESC to quit."
    )

    frame_counter: int = 0
    detected_faces: List[Dict[str, Any]] = []
    frames_with_faces: int = 0
    prev_time: float = time.perf_counter()
    smoothed_fps: float = 30.0

    # 3. Main frame capture loop wrapped in `try ... finally` for guaranteed release
    try:
        while True:
            read_ok, raw_frame = video_capture.read()
            if not read_ok or raw_frame is None or raw_frame.size == 0:
                print("[Warning] Empty frame received from webcam. Stopping.")
                break

            frame_counter += 1

            # Mirror frame horizontally for natural user feedback
            mirrored_frame: np.ndarray = cv2.flip(raw_frame, 1)

            # Avoid unnecessarily processing every frame: run Haar Cascade every
            # `detection_interval` frames and reuse cached boxes on intermediate frames.
            if frame_counter == 1 or frame_counter % max(1, detection_interval) == 0:
                detected_faces = detector.detect_faces(
                    mirrored_frame, detection_scale=0.5
                )

            if detected_faces:
                frames_with_faces += 1

            # Calculate smoothed FPS
            now = time.perf_counter()
            dt = max(1e-6, now - prev_time)
            prev_time = now
            smoothed_fps = (0.85 * smoothed_fps) + (0.15 * (1.0 / dt))

            # Draw top status bar
            fh, fw = mirrored_frame.shape[:2]
            cv2.rectangle(mirrored_frame, (0, 0), (fw, 52), (22, 22, 30), thickness=cv2.FILLED)

            # Handle 3 visibility cases: No face, Single face, or Multiple faces
            num_faces = len(detected_faces)
            if num_faces == 0:
                status_text = "No face detected - Please look at the camera"
                status_color = (60, 175, 255)  # Amber warning color
            elif num_faces == 1:
                status_text = "Face detected (1 face visible)"
                status_color = (0, 230, 115)   # Green active color
            else:
                status_text = f"Multiple faces detected ({num_faces} faces visible)"
                status_color = (255, 210, 0)   # Cyan multi-face indicator

            # Draw bounding boxes around all detected faces
            for idx, face_box in enumerate(detected_faces):
                if idx == 0:
                    # Primary (largest) face in bright green
                    FaceDetector.draw_face_box(
                        mirrored_frame,
                        face_box,
                        label_text="Primary Face #1",
                        box_color_bgr=(0, 225, 110),
                    )
                else:
                    # Additional faces in cyan
                    FaceDetector.draw_face_box(
                        mirrored_frame,
                        face_box,
                        label_text=f"Face #{idx + 1}",
                        box_color_bgr=(255, 200, 0),
                    )

            cv2.putText(
                mirrored_frame,
                f"MoodSync Haar Cascade  |  {status_text}",
                (18, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                status_color,
                2,
                lineType=cv2.LINE_AA,
            )
            cv2.putText(
                mirrored_frame,
                f"FPS: {smoothed_fps:.1f}  |  [Q] Quit",
                (fw - 230, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (220, 220, 220),
                1,
                lineType=cv2.LINE_AA,
            )

            cv2.imshow(WINDOW_TITLE, mirrored_frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                print("[Exit] Quit key pressed by user.")
                break

            if max_frames is not None and frame_counter >= max_frames:
                print(
                    f"[Test Summary] Processed {frame_counter} frames | "
                    f"Frames with face detected: {frames_with_faces}/{frame_counter} | "
                    f"Avg FPS: {smoothed_fps:.1f}"
                )
                break

    except KeyboardInterrupt:
        print("\n[Interrupt] Stopping webcam face detection...")

    finally:
        # 4. Always release webcam hardware and close OpenCV windows
        if video_capture.isOpened():
            video_capture.release()
            print("[Cleanup] Webcam released successfully.")
        cv2.destroyAllWindows()
        for _ in range(4):
            cv2.waitKey(1)

    return 0


# ============================================================================
# SECTION 7: COMMAND-LINE INTERFACE
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MoodSync - Standalone Haar Cascade Webcam Face Detection"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=DEFAULT_CAMERA_INDEX,
        help="Webcam device index (default: 0)",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=DEFAULT_DETECTION_INTERVAL,
        help="Run Haar Cascade every N frames (default: 2)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Automatically exit after N frames (for testing)",
    )
    cli_args = parser.parse_args()

    sys.exit(
        run_webcam_face_detection(
            camera_index=cli_args.camera,
            detection_interval=cli_args.interval,
            max_frames=cli_args.max_frames,
        )
    )
