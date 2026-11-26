"""
MoodSync - Pretrained Facial Expression Recognition Module (emotion_detector.py)
================================================================================
IMPORTANT SCIENTIFIC NOTE:
This system estimates visible *facial expressions* (surface muscle movements in
a camera frame), NOT a person's objectively verified internal emotional state.

How This Module Works:
1. Model Loading & Local Caching:
   Uses DeepFace's pretrained ONNX emotion recognition model
   (`facial_expression_model_weights.onnx`). On first run, the ~6 MB pretrained
   weight file is automatically downloaded and cached locally inside
   `assets/.deepface/weights/` so future launches load offline in milliseconds.
2. Image Preprocessing (inside DeepFace + ONNX):
   The cropped BGR face region is resized to 224x224 for DeepFace's pipeline,
   converted to 1-channel grayscale, resized to 48x48 pixels, and normalized
   into a 4D tensor `(1, 48, 48, 1)` expected by the pretrained neural network.
3. ONNX Runtime Inference & Confidence Calculation:
   The ONNX model outputs raw probability weights across 7 expression classes:
   `angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, and `neutral`.
   DeepFace normalizes each class score by dividing it by the sum of all 7
   outputs and multiplying by 100, producing a confidence percentage (0–100%).
4. Temporal Prediction Smoothing:
   Single-frame predictions can flicker when a user blinks, speaks, or turns
   their head. We maintain a sliding window (`deque`) of recent predictions and
   compute a weighted majority vote so the displayed expression stays stable.
"""

# ============================================================================
# SECTION 1: IMPORTS AND DEEPFACE ENVIRONMENT CONFIGURATION
# ============================================================================

import os
from collections import Counter, deque
from typing import Any, Deque, Dict, List, Optional, Tuple
import cv2
import numpy as np
import requests

# Force DeepFace to use its lightweight, Apple-Silicon-native ONNX Runtime backend
os.environ.setdefault("DEEPFACE_BACKEND", "onnx")

# Configure `DEEPFACE_HOME` to point to our project's `assets/` directory so
# pretrained weights are cached locally inside `MoodSync/assets/.deepface/weights/`.
PROJECT_ROOT_DIR: str = os.path.dirname(os.path.abspath(__file__))
LOCAL_CACHE_ROOT: str = os.path.join(PROJECT_ROOT_DIR, "assets")
LOCAL_WEIGHTS_DIR: str = os.path.join(LOCAL_CACHE_ROOT, ".deepface", "weights")
os.makedirs(LOCAL_WEIGHTS_DIR, exist_ok=True)
os.environ["DEEPFACE_HOME"] = LOCAL_CACHE_ROOT

from deepface import DeepFace
from deepface.commons import backend_utils
from deepface.modules import modeling


# ============================================================================
# SECTION 2: EXPRESSION CATEGORIES, WEIGHT URLS, AND UI COLORS
# ============================================================================

# The 7 facial expression categories recognized by DeepFace's pretrained model
EXPRESSION_CATEGORIES: Tuple[str, ...] = (
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral",
)

# The 4 priority expressions used in MoodSync's snapshot-based workflow
PRIORITY_EXPRESSIONS: Tuple[str, ...] = (
    "happy",
    "sad",
    "angry",
    "neutral",
)

# Confidence-aware decision parameters for snapshot mode:
# - `MIN_PRIORITY_TOP_PROBABILITY`: Minimum probability (40.0%) required for the
#   leading priority expression (`happy`, `sad`, `angry`, or `neutral`).
# - `MIN_PRIORITY_TOTAL_MASS`: Minimum combined probability (50.0%) across the 4
#   priority classes out of the 7-class model distribution.
# - `AMBIGUOUS_MARGIN_CEILING` & `MIN_CLEAR_MARGIN`: When the top priority
#   probability is moderate (< 55.0%), it must lead the 2nd-place priority
#   expression by at least 12.0 percentage points to avoid ambiguous guesses.
MIN_PRIORITY_TOP_PROBABILITY: float = 40.0
MIN_PRIORITY_TOTAL_MASS: float = 50.0
AMBIGUOUS_MARGIN_CEILING: float = 55.0
MIN_CLEAR_MARGIN: float = 12.0
UNCERTAIN_EXPRESSION_MESSAGE: str = "Expression uncertain. Please capture again."

# Filename and official mirror URLs for DeepFace's pretrained ONNX emotion model
ONNX_WEIGHTS_FILENAME: str = "facial_expression_model_weights.onnx"
PRETRAINED_WEIGHT_URLS: Tuple[str, ...] = (
    "https://huggingface.co/serengil/deepface/resolve/main/facial_expression_model_weights.onnx",
    "https://github.com/serengil/deepface_models/releases/download/v1.0/facial_expression_model_weights.onnx",
)

# OpenCV BGR (Blue, Green, Red) color palette for each detected facial expression
EXPRESSION_BGR_COLORS: Dict[str, Tuple[int, int, int]] = {
    "happy": (0, 215, 255),      # Warm Gold
    "sad": (235, 140, 65),       # Soft Ocean Blue
    "angry": (65, 65, 240),      # Crimson Red
    "surprise": (255, 210, 0),   # Bright Cyan
    "fear": (200, 110, 255),     # Lavender Purple
    "disgust": (85, 195, 120),   # Forest Green
    "neutral": (210, 210, 210),  # Neutral Silver
}


# ============================================================================
# SECTION 3: EMOTION DETECTOR CLASS & AUTOMATIC MODEL WEIGHT CACHING
# ============================================================================

# EmotionDetector manages automatic weight caching, ONNX model loading,
# periodic frame inference, confidence extraction, and temporal smoothing.
class EmotionDetector:
    """
    Pretrained facial-expression recognizer powered by DeepFace and ONNX Runtime.
    Estimates 7 facial expressions from cropped face images without any CNN training.
    """

    # Initializes the emotion detector, ensures pretrained ONNX weights are cached
    # locally, loads the model into memory, and sets up the smoothing buffers.
    def __init__(self, smoothing_window_size: int = 3) -> None:
        # Store the active DeepFace computation engine name (expected: 'onnx')
        self.active_backend: str = backend_utils.get_backend_engine()

        # Full path where the pretrained ONNX model file is cached on disk
        self.cached_weights_path: str = os.path.join(
            LOCAL_WEIGHTS_DIR, ONNX_WEIGHTS_FILENAME
        )

        # Flag tracking whether the pretrained ONNX model loaded without error
        self.model_ready: bool = False
        self.model_error_message: str = ""

        # Gentle CLAHE helper used to normalize uneven indoor webcam lighting on
        # the luminance channel while keeping the 3-channel uint8 BGR format intact.
        self.contrast_clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))

        # Number of recent inference frames used to smooth out expression flickering.
        # Using a compact 3-frame recency-weighted window reduces prediction lag
        # while still smoothing out single-frame blinks or mouth movements.
        self.smoothing_window_size: int = max(1, smoothing_window_size)

        # Sliding-window queues storing recent expressions and their confidence scores
        self.recent_expressions: Deque[str] = deque(maxlen=self.smoothing_window_size)
        self.recent_score_vectors: Deque[Dict[str, float]] = deque(
            maxlen=self.smoothing_window_size
        )

        # Load (and download if missing) the pretrained DeepFace Emotion model
        self._initialize_pretrained_model()

    # ========================================================================
    # SECTION 4: MODEL LOADING & AUTOMATIC WEIGHT DOWNLOADING
    # ========================================================================

    # Ensures the pretrained `.onnx` weights exist in `assets/.deepface/weights/`
    # and warms up DeepFace's singleton Emotion model in ONNX Runtime.
    def _initialize_pretrained_model(self) -> None:
        """
        Download pretrained emotion weights if not cached locally, then build the ONNX session.
        """
        try:
            # Step 1: Check if the pretrained ONNX weight file is already cached on disk.
            # We also verify file size (> 1 MB) so an incomplete download is never used.
            if (
                not os.path.isfile(self.cached_weights_path)
                or os.path.getsize(self.cached_weights_path) < 1_000_000
            ):
                self._download_pretrained_weights()

            # Step 2: Build and cache DeepFace's pretrained Emotion model in memory
            modeling.build_model(task="facial_attribute", model_name="Emotion")
            self.model_ready = True
            print(
                f"[EmotionDetector] Pretrained Emotion model loaded "
                f"(Backend: {self.active_backend.upper()}, Cache: {self.cached_weights_path})"
            )

        except Exception as load_error:
            self.model_ready = False
            self.model_error_message = str(load_error)
            print(f"[EmotionDetector Error] Could not load emotion model: {load_error}")

    # Downloads `facial_expression_model_weights.onnx` from the official DeepFace
    # HuggingFace / GitHub mirrors with a fast streaming timeout and atomic file save.
    def _download_pretrained_weights(self) -> None:
        """
        Download DeepFace's pretrained ONNX emotion weights into the local cache directory.
        """
        temp_download_path = self.cached_weights_path + ".part"
        last_exception: Optional[Exception] = None

        for source_url in PRETRAINED_WEIGHT_URLS:
            try:
                print(
                    f"[EmotionDetector] Downloading pretrained weights from:\n  {source_url}"
                )
                with requests.get(source_url, stream=True, timeout=20) as response:
                    response.raise_for_status()
                    with open(temp_download_path, "wb") as weight_file:
                        for data_chunk in response.iter_content(chunk_size=65536):
                            if data_chunk:
                                weight_file.write(data_chunk)

                # Atomically rename `.part` file to `.onnx` once download is complete
                os.replace(temp_download_path, self.cached_weights_path)
                print(
                    f"[EmotionDetector] Cached weights locally at: {self.cached_weights_path}"
                )
                return

            except Exception as download_error:
                last_exception = download_error
                if os.path.isfile(temp_download_path):
                    os.remove(temp_download_path)
                print(
                    f"[EmotionDetector Warning] Mirror failed ({download_error}), trying next..."
                )

        raise RuntimeError(
            f"Failed to download pretrained emotion weights: {last_exception}"
        )

    # ========================================================================
    # SECTION 5: FACIAL EXPRESSION INFERENCE & CONFIDENCE CALCULATION
    # ========================================================================

    # Applies gentle, validated local contrast normalization on the luminance
    # channel (LAB color space) while preserving the exact 3-channel uint8 BGR
    # image format expected by DeepFace.analyze.
    def _preprocess_face_contrast(self, cropped_face_bgr: np.ndarray) -> np.ndarray:
        """
        Apply a subtle 35% CLAHE luminance blend in LAB color space so facial
        features (eyebrows, eyes, mouth corners) remain clear in dim or uneven
        room lighting without introducing harsh contrast artifacts.
        Returns a 3-channel uint8 BGR array of identical shape.
        """
        if cropped_face_bgr.ndim != 3 or cropped_face_bgr.shape[2] != 3:
            return cropped_face_bgr

        lab_img = cv2.cvtColor(cropped_face_bgr, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab_img)
        l_clahe = self.contrast_clahe.apply(l_channel)

        # Blend 65% original luminance with 35% CLAHE-equalized luminance
        l_balanced = cv2.addWeighted(l_channel, 0.65, l_clahe, 0.35, 0)
        merged_lab = cv2.merge((l_balanced, a_channel, b_channel))
        return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)

    # Runs a cropped BGR face image through DeepFace's pretrained Emotion model,
    # extracts model output probabilities for all 7 expressions, and applies smoothing.
    def recognize_expression(
        self,
        cropped_face_bgr: np.ndarray,
        update_smoothing: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """
        Estimate the facial expression from a cropped BGR face image.

        IMPORTANT NOTE ON MODEL CONFIDENCE:
        The confidence percentages returned by the model represent the neural
        network's normalized output distribution across the 7 visual expression
        classes (adding up to 100%). They measure how strongly the 48x48 pixel
        pattern resembles each training category, NOT a clinical or objective
        proof of a person's internal emotional state.

        How Preprocessing & Confidence Work:
        1. `_preprocess_face_contrast` gently normalizes luminance contrast while
           preserving a 3-channel `uint8` BGR image `(H, W, 3)`.
        2. `DeepFace.analyze(..., actions=['emotion'], detector_backend='skip')`
           resizes the BGR face to 224x224, converts it to grayscale, and resizes
           to 48x48 pixels `(1, 48, 48, 1)` `float32` in `[0.0, 1.0]`.
        3. The ONNX network outputs 7 class scores (`angry`, `disgust`, `fear`,
           `happy`, `sad`, `surprise`, `neutral`), normalized to 0–100%.

        Args:
            cropped_face_bgr: Cropped BGR face array from `FaceDetector`.
            update_smoothing: Whether to append this frame to the temporal smoothing
                buffer (can be set False if the caller inspects raw probabilities first).

        Returns:
            Dictionary containing:
              - 'raw_expression' (str): Single-frame top expression.
              - 'raw_confidence' (float): Single-frame top probability (0–100%).
              - 'smoothed_expression' (str): Stabilized expression across recent frames.
              - 'smoothed_confidence' (float): Recency-weighted probability (0–100%).
              - 'all_scores' (dict): Raw model probabilities for all 7 expressions.
              - 'smoothed_scores' (dict): Smoothed probabilities for all 7 expressions.
            Returns `None` if the input image is invalid or inference fails.
        """
        # Guard against empty face crops or uninitialized model
        if cropped_face_bgr is None or cropped_face_bgr.size == 0:
            return None

        if not self.model_ready:
            return None

        try:
            # Step 1: Apply validated gentle contrast normalization while keeping
            # the exact 3-channel uint8 BGR format expected by DeepFace.analyze.
            preprocessed_bgr = self._preprocess_face_contrast(cropped_face_bgr)

            # Step 2: Run DeepFace emotion inference on the tight face crop.
            analysis_results = DeepFace.analyze(
                img_path=preprocessed_bgr,
                actions=["emotion"],
                detector_backend="skip",
                enforce_detection=False,
                align=False,
                silent=True,
            )

            # DeepFace returns a list of dictionaries (one per face); unpack index 0
            face_result: Dict[str, Any] = (
                analysis_results[0]
                if isinstance(analysis_results, list)
                else analysis_results
            )

            # Extract all 7 expression output probabilities (0.0 to 100.0)
            raw_emotion_dict: Dict[str, Any] = face_result.get("emotion", {})
            expression_scores: Dict[str, float] = {
                category: round(float(raw_emotion_dict.get(category, 0.0)), 2)
                for category in EXPRESSION_CATEGORIES
            }

            # Single-frame dominant expression is purely the model's highest probability class
            raw_dominant_expression: str = max(
                expression_scores, key=expression_scores.get
            )
            raw_confidence_pct: float = expression_scores.get(
                raw_dominant_expression, 0.0
            )

            # Step 3: Smooth the prediction across our compact sliding window
            if update_smoothing:
                smoothed_expression, smoothed_confidence, smoothed_scores = (
                    self._compute_smoothed_prediction(
                        latest_expression=raw_dominant_expression,
                        latest_scores=expression_scores,
                    )
                )
            else:
                smoothed_expression = raw_dominant_expression
                smoothed_confidence = raw_confidence_pct
                smoothed_scores = dict(expression_scores)

            return {
                "raw_expression": raw_dominant_expression,
                "raw_confidence": raw_confidence_pct,
                "smoothed_expression": smoothed_expression,
                "smoothed_confidence": smoothed_confidence,
                "all_scores": expression_scores,
                "smoothed_scores": smoothed_scores,
                "backend": self.active_backend,
            }

        except Exception as inference_error:
            print(f"[EmotionDetector Warning] Frame inference error: {inference_error}")
            return None

    # ========================================================================
    # SECTION 6: SNAPSHOT 4-PRIORITY EXPRESSION DECISION LOGIC
    # ========================================================================

    # Inspects the full 7-class DeepFace output distribution and applies
    # confidence-aware decision logic for the 4 priority expressions:
    # Happy, Sad, Angry, and Neutral.
    @staticmethod
    def evaluate_priority_decision(
        all_scores: Dict[str, float],
    ) -> Dict[str, Any]:
        """
        Evaluate a 7-class model probability dictionary against the 4 priority
        expressions (`happy`, `sad`, `angry`, `neutral`) using confidence-aware
        decision rules (without any arbitrary 28% threshold).

        Decision Rules:
        1. Extract the 4 priority probabilities (`priority_scores`) from `all_scores`.
        2. Rank the 4 priority classes from highest (`top_expr`, `top_prob`) to
           second highest (`second_expr`, `second_prob`).
        3. Flag the prediction as uncertain (`is_uncertain = True`) if ANY of
           the following holds:
           a. A non-priority class (`surprise`, `fear`, `disgust`) has a higher
              probability than `top_prob`, or the combined probability of the 4
              priority classes (`priority_total_mass`) is below 50.0%.
           b. `top_prob` is below `MIN_PRIORITY_TOP_PROBABILITY` (40.0%).
           c. `top_prob` is moderate (< 55.0%) AND the margin (`top_prob - second_prob`)
              is narrower than `MIN_CLEAR_MARGIN` (12.0%), indicating an ambiguous split.
        """
        priority_scores: Dict[str, float] = {
            expr: round(float(all_scores.get(expr, 0.0)), 2)
            for expr in PRIORITY_EXPRESSIONS
        }
        priority_total_mass: float = round(sum(priority_scores.values()), 2)

        sorted_priority: List[Tuple[str, float]] = sorted(
            priority_scores.items(), key=lambda kv: kv[1], reverse=True
        )
        top_expr, top_prob = sorted_priority[0]
        second_expr, second_prob = sorted_priority[1]
        margin: float = round(top_prob - second_prob, 2)

        overall_top_expr: str = (
            max(all_scores, key=all_scores.get) if all_scores else "neutral"
        )
        overall_top_prob: float = round(
            float(all_scores.get(overall_top_expr, 0.0)), 2
        )

        # Evaluate confidence-aware uncertainty conditions
        uncertainty_reason: str = ""
        if (
            overall_top_expr not in PRIORITY_EXPRESSIONS
            and overall_top_prob > top_prob
        ) or priority_total_mass < MIN_PRIORITY_TOTAL_MASS:
            is_uncertain = True
            uncertainty_reason = (
                f"Non-priority expression '{overall_top_expr}' ({overall_top_prob:.1f}%) "
                f"exceeded priority classes (total priority mass: {priority_total_mass:.1f}%)."
            )
        elif top_prob < MIN_PRIORITY_TOP_PROBABILITY:
            is_uncertain = True
            uncertainty_reason = (
                f"Top priority probability ({top_expr.capitalize()}: {top_prob:.1f}%) "
                f"is below the {MIN_PRIORITY_TOP_PROBABILITY:.0f}% confidence minimum."
            )
        elif top_prob < AMBIGUOUS_MARGIN_CEILING and margin < MIN_CLEAR_MARGIN:
            is_uncertain = True
            uncertainty_reason = (
                f"Ambiguous split between {top_expr.capitalize()} ({top_prob:.1f}%) "
                f"and {second_expr.capitalize()} ({second_prob:.1f}%), margin={margin:.1f}%."
            )
        else:
            is_uncertain = False

        if is_uncertain:
            return {
                "is_uncertain": True,
                "predicted_expression": "uncertain",
                "confidence": top_prob,
                "top_candidate": top_expr,
                "second_candidate": second_expr,
                "margin": margin,
                "status_message": UNCERTAIN_EXPRESSION_MESSAGE,
                "uncertainty_reason": uncertainty_reason,
                "priority_scores": priority_scores,
                "all_scores": dict(all_scores),
            }

        return {
            "is_uncertain": False,
            "predicted_expression": top_expr,
            "confidence": top_prob,
            "top_candidate": top_expr,
            "second_candidate": second_expr,
            "margin": margin,
            "status_message": f"{top_expr.capitalize()} ({top_prob:.1f}%)",
            "uncertainty_reason": "",
            "priority_scores": priority_scores,
            "all_scores": dict(all_scores),
        }

    # Runs single-frame facial expression analysis on a captured snapshot face crop
    # and returns the 4-priority confidence-aware decision along with all probabilities.
    def analyze_snapshot(
        self,
        cropped_face_bgr: np.ndarray,
    ) -> Optional[Dict[str, Any]]:
        """
        Analyze a single captured face snapshot using the pretrained DeepFace ONNX
        emotion model and evaluate the 4 priority expressions (`Happy`, `Sad`,
        `Angry`, `Neutral`) with confidence-aware decision logic.
        """
        raw_result = self.recognize_expression(
            cropped_face_bgr=cropped_face_bgr,
            update_smoothing=False,
        )
        if raw_result is None:
            return None

        all_scores: Dict[str, float] = raw_result.get("all_scores", {})
        decision = self.evaluate_priority_decision(all_scores)
        decision["backend"] = self.active_backend
        return decision

    # ========================================================================
    # SECTION 7: TEMPORAL PREDICTION SMOOTHING LOGIC
    # ========================================================================

    # Combines the last N probability vectors using recency weights so new facial
    # expressions register quickly while momentary single-frame noise is stabilized.
    def _compute_smoothed_prediction(
        self,
        latest_expression: str,
        latest_scores: Dict[str, float],
    ) -> Tuple[str, float, Dict[str, float]]:
        """
        Smooth recent expression predictions using recency-weighted probability
        averaging across a compact window (default 3 frames, weights 1, 2, ..., N).
        Does not force any artificial probability threshold.

        Returns:
            Tuple of (smoothed_expression_label, smoothed_confidence_pct, smoothed_scores_dict).
        """
        self.recent_expressions.append(latest_expression)
        self.recent_score_vectors.append(latest_scores)

        # Assign linearly increasing weights (e.g., [1.0, 2.0, 3.0]) so the most
        # recent frame has the strongest influence, reducing prediction lag.
        window_length = len(self.recent_score_vectors)
        weights = [float(i + 1) for i in range(window_length)]
        total_weight = sum(weights)

        smoothed_scores: Dict[str, float] = {}
        for category in EXPRESSION_CATEGORIES:
            weighted_sum = sum(
                w * frame_scores.get(category, 0.0)
                for w, frame_scores in zip(weights, self.recent_score_vectors)
            )
            smoothed_scores[category] = round(weighted_sum / total_weight, 2)

        # Pick the expression with the highest recency-weighted probability
        smoothed_expression = max(smoothed_scores, key=smoothed_scores.get)
        smoothed_confidence = round(smoothed_scores.get(smoothed_expression, 0.0), 1)
        return smoothed_expression, smoothed_confidence, smoothed_scores

    # Clears the smoothing history whenever no face is detected in the webcam frame
    # so stale predictions from an earlier face do not carry over.
    def clear_smoothing_history(self) -> None:
        """
        Reset the sliding window when the user leaves the camera view.
        """
        self.recent_expressions.clear()
        self.recent_score_vectors.clear()

    # Returns the BGR color tuple corresponding to an expression name.
    @staticmethod
    def get_expression_color(expression_label: str) -> Tuple[int, int, int]:
        """
        Return the OpenCV BGR color tuple for a given expression category.
        """
        return EXPRESSION_BGR_COLORS.get(
            expression_label.strip().lower(), (210, 210, 210)
        )
