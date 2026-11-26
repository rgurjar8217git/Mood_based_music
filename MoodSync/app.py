"""
MoodSync - Snapshot-Based Facial Expression & CSV Music Recommender (app.py)
============================================================================
This file connects all MoodSync modules into a responsive dark-mode Tkinter GUI
using a **SNAPSHOT-BASED FACIAL EXPRESSION RECOGNITION WORKFLOW**:

1. STEP 1 — Live Camera Observation (`FaceDetector` in `face_detector.py`):
   - Opens the webcam when the user starts the camera and keeps the live video
     preview running continuously.
   - Detects whether a face is visible in real time using `song/haarcascade_frontalface_default.xml`.
   - Does NOT continuously run emotion inference on every frame and does NOT
     continuously change the expression or song recommendations.

2. STEP 2 — Snapshot Capture Button (`"CAPTURE MY EXPRESSION"`):
   - Captures the current webcam frame only when the user clicks `"CAPTURE MY EXPRESSION"`.
   - Detects the face in that captured frame. If no face is visible, displays:
     `"No face detected. Please position your face and try again."`
   - Extracts the exact face region and runs DeepFace emotion recognition on
     that single captured image only.

3. STEP 3 — Four Priority Expressions (`EmotionDetector` in `emotion_detector.py`):
   - Prioritises: **1. Happy**, **2. Sad**, **3. Angry**, **4. Neutral**.
   - Inspects the pretrained DeepFace ONNX model's 7-class output and extracts
     the probabilities for `Happy`, `Sad`, `Angry`, and `Neutral`.
   - Uses confidence-aware decision logic (no arbitrary 28% threshold). If the
     prediction is ambiguous or confidence is insufficient, displays:
     `"Expression uncertain. Please capture again."`
   - Displays the 4 priority probabilities in the interface and notes clearly
     that visual expression probabilities do not prove actual internal mood.

4. STEP 4 — Freeze Capture Result:
   - Displays the captured snapshot image, the estimated facial expression,
     its confidence percentage, and the 4 priority probabilities.
   - Keeps the captured result and song recommendations completely fixed even
     when the live camera preview changes.

5. STEP 5 — CSV Song Recommendations (`MoodRecommender` in `recommender.py`):
   - Reads the existing `song/song.csv` dataset and maps:
       * Happy   -> Happy / Energetic
       * Sad     -> Depression / Heartbreak
       * Angry   -> Angry / Frustrated
       * Neutral -> Calm / Relaxed
   - Displays song title, artist, language, YouTube search link, and Spotify search link.

6. STEP 6 — New Capture (`"CAPTURE AGAIN"`):
   - Clears the previous captured result and previous song recommendations,
     allows capturing a new frame, and runs a fresh snapshot analysis when
     a live frame is ready.
"""

# ============================================================================
# SECTION 1: IMPORTS AND THEME CONFIGURATION CONSTANTS
# ============================================================================

import argparse
import os
import platform
import sys
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

from emotion_detector import (
    PRIORITY_EXPRESSIONS,
    UNCERTAIN_EXPRESSION_MESSAGE,
    EmotionDetector,
)
from face_detector import FaceDetector
from recommender import (
    ALL_CSV_MOOD_CATEGORIES,
    EXPRESSION_TO_CSV_MOOD_MAP,
    SUPPORTED_LANGUAGES,
    MoodRecommender,
)

# Dark Theme Color Palette
COLOR_BG_MAIN: str = "#0F111A"
COLOR_BG_CARD: str = "#181B28"
COLOR_BG_CARD_ALT: str = "#212536"
COLOR_BORDER: str = "#2C324B"
COLOR_TEXT_PRIMARY: str = "#F3F4F8"
COLOR_TEXT_MUTED: str = "#9BA1B8"
COLOR_ACCENT_BLUE: str = "#4F8CFF"
COLOR_ACCENT_GREEN: str = "#22C55E"
COLOR_ACCENT_RED: str = "#EF4444"
COLOR_ACCENT_AMBER: str = "#F59E0B"

EXPRESSION_HEX_COLORS: Dict[str, str] = {
    "happy": "#FACC15",
    "sad": "#38BDF8",
    "angry": "#F87171",
    "neutral": "#94A3B8",
    "uncertain": "#F59E0B",
}

# Webcam & Display Dimensions
CAPTURE_FRAME_WIDTH: int = 1280
CAPTURE_FRAME_HEIGHT: int = 720
VIDEO_DISPLAY_WIDTH: int = 540
VIDEO_DISPLAY_HEIGHT: int = 304
SNAPSHOT_THUMB_WIDTH: int = 160
SNAPSHOT_THUMB_HEIGHT: int = 120
UI_REFRESH_INTERVAL_MS: int = 30

# Exact messages required by the snapshot workflow specification
NO_FACE_CAPTURE_MESSAGE: str = (
    "No face detected. Please position your face and try again."
)
AWAITING_CAPTURE_MESSAGE: str = (
    "Awaiting Capture — Click 'CAPTURE MY EXPRESSION'"
)

AUTO_MODE_LABEL: str = "Auto (From Captured Expression)"


# ============================================================================
# SECTION 2: MAIN SNAPSHOT TKINTER APPLICATION CLASS
# ============================================================================

class MoodSyncDesktopApp:
    """
    Snapshot-Based Facial Expression Recognition & CSV Music Recommendation GUI.
    Keeps the live webcam preview and face detection active while running emotion
    recognition and song recommendations ONLY when the user captures a snapshot.
    """

    def __init__(
        self,
        root: tk.Tk,
        camera_index: int = 0,
        suppress_dialogs: bool = False,
    ) -> None:
        self.root: tk.Tk = root
        self.camera_index: int = camera_index
        self.suppress_dialogs: bool = suppress_dialogs

        self.root.title(
            "MoodSync — Snapshot Facial Expression & CSV Music Recommender"
        )
        self.root.geometry("1260x830")
        self.root.minsize(1140, 750)
        self.root.configure(bg=COLOR_BG_MAIN)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close_window)

        # Initialize FaceDetector, EmotionDetector, and CSV MoodRecommender
        self.face_detector: Optional[FaceDetector] = None
        self.emotion_detector: Optional[EmotionDetector] = None
        self.recommender: Optional[MoodRecommender] = None
        self.initialization_error: str = ""

        try:
            self.face_detector = FaceDetector()
            self.emotion_detector = EmotionDetector()
            self.recommender = MoodRecommender()
        except Exception as module_error:
            self.initialization_error = str(module_error)
            print(f"[App Error] Module initialization warning: {module_error}")

        # Live webcam observation state (no continuous emotion inference)
        self.video_capture: Optional[cv2.VideoCapture] = None
        self.is_camera_running: bool = False
        self.scheduled_loop_id: Optional[str] = None
        self.frame_counter: int = 0
        self.latest_live_bgr_frame: Optional[np.ndarray] = None
        self.live_detected_faces: List[Dict[str, Any]] = []
        self.current_photo_image: Optional[ImageTk.PhotoImage] = None
        self.captured_photo_image: Optional[ImageTk.PhotoImage] = None

        # Frozen snapshot result state (remains fixed until 'CAPTURE AGAIN' or new capture)
        self.has_frozen_capture: bool = False
        self.captured_frame_bgr: Optional[np.ndarray] = None
        self.captured_face_crop_bgr: Optional[np.ndarray] = None
        self.captured_result_data: Optional[Dict[str, Any]] = None
        self.frozen_expression: Optional[str] = None
        self.displayed_expression: str = ""

        # UI widgets for the 4 priority expression probability bars
        # (Happy, Sad, Angry, Neutral)
        self.prob_bar_canvases: Dict[str, tk.Canvas] = {}
        self.prob_bar_rects: Dict[str, int] = {}
        self.prob_value_labels: Dict[str, tk.Label] = {}

        # UI control variables for Language Filter ('All', 'Hindi', 'English')
        # and Category Mode ('Auto (From Captured Expression)' or manual CSV categories)
        self.language_var: tk.StringVar = tk.StringVar(value="All")
        self.category_mode_var: tk.StringVar = tk.StringVar(value=AUTO_MODE_LABEL)

        self._configure_dark_styles()
        self._build_user_interface()

        # Start in a clean, un-captured state (no continuous recommendations)
        self.clear_captured_state()
        self._render_placeholder_screen(
            "Camera is Stopped — Click 'Start Camera' Below"
        )

    # ========================================================================
    # SECTION 3: DARK THEME STYLING & UI CONSTRUCTION
    # ========================================================================

    def _configure_dark_styles(self) -> None:
        self.style = ttk.Style(self.root)
        self.style.theme_use("clam")

        self.style.configure(
            "Start.TButton",
            background=COLOR_ACCENT_GREEN,
            foreground="#081C0F",
            font=("Helvetica", 11, "bold"),
            padding=(12, 8),
            borderwidth=0,
        )
        self.style.map(
            "Start.TButton",
            background=[("active", "#16A34A"), ("disabled", "#2A3042")],
            foreground=[("disabled", "#6B7280")],
        )

        self.style.configure(
            "Stop.TButton",
            background=COLOR_ACCENT_RED,
            foreground="#FFFFFF",
            font=("Helvetica", 11, "bold"),
            padding=(12, 8),
            borderwidth=0,
        )
        self.style.map(
            "Stop.TButton",
            background=[("active", "#DC2626"), ("disabled", "#2A3042")],
            foreground=[("disabled", "#6B7280")],
        )

        # Prominent Capture Button Style ("CAPTURE MY EXPRESSION")
        self.style.configure(
            "Capture.TButton",
            background=COLOR_ACCENT_BLUE,
            foreground="#FFFFFF",
            font=("Helvetica", 12, "bold"),
            padding=(16, 9),
            borderwidth=0,
        )
        self.style.map(
            "Capture.TButton",
            background=[("active", "#2563EB"), ("disabled", "#2A3042")],
            foreground=[("disabled", "#6B7280")],
        )

        # Capture Again Button Style ("CAPTURE AGAIN")
        self.style.configure(
            "CaptureAgain.TButton",
            background=COLOR_ACCENT_AMBER,
            foreground="#1A1200",
            font=("Helvetica", 11, "bold"),
            padding=(14, 9),
            borderwidth=0,
        )
        self.style.map(
            "CaptureAgain.TButton",
            background=[("active", "#D97706"), ("disabled", "#2A3042")],
            foreground=[("disabled", "#6B7280")],
        )

        self.style.configure(
            "YouTube.TButton",
            background="#FF0033",
            foreground="#FFFFFF",
            font=("Helvetica", 10, "bold"),
            padding=(9, 5),
            borderwidth=0,
        )
        self.style.map("YouTube.TButton", background=[("active", "#CC0029")])

        self.style.configure(
            "Spotify.TButton",
            background="#1DB954",
            foreground="#061F0E",
            font=("Helvetica", 10, "bold"),
            padding=(9, 5),
            borderwidth=0,
        )
        self.style.map("Spotify.TButton", background=[("active", "#179443")])

        self.style.configure(
            "Confidence.Horizontal.TProgressbar",
            troughcolor=COLOR_BG_MAIN,
            background=COLOR_ACCENT_BLUE,
            thickness=12,
            borderwidth=0,
        )

    def _build_user_interface(self) -> None:
        # 1. TOP HEADER BAR
        header_frame = tk.Frame(
            self.root,
            bg=COLOR_BG_CARD,
            highlightthickness=1,
            highlightbackground=COLOR_BORDER,
        )
        header_frame.pack(side=tk.TOP, fill=tk.X, padx=16, pady=(12, 6))

        title_row = tk.Frame(header_frame, bg=COLOR_BG_CARD)
        title_row.pack(fill=tk.X, padx=18, pady=(10, 2))

        tk.Label(
            title_row,
            text="MoodSync",
            font=("Helvetica", 22, "bold"),
            fg=COLOR_TEXT_PRIMARY,
            bg=COLOR_BG_CARD,
        ).pack(side=tk.LEFT)

        tk.Label(
            title_row,
            text="  Snapshot-Based Facial Expression & CSV Music Recommender",
            font=("Helvetica", 13, "bold"),
            fg=COLOR_ACCENT_BLUE,
            bg=COLOR_BG_CARD,
        ).pack(side=tk.LEFT, padx=(6, 0), pady=(4, 0))

        tk.Label(
            header_frame,
            text=(
                "1. Start the camera and position your face in the live preview.   "
                "2. Click 'CAPTURE MY EXPRESSION' to freeze a snapshot and get song recommendations.   "
                "3. Click 'CAPTURE AGAIN' anytime for a fresh capture. "
                "(Note: Visual facial expression estimate only — not proof of internal mood.)"
            ),
            font=("Helvetica", 10),
            fg=COLOR_TEXT_MUTED,
            bg=COLOR_BG_CARD,
            anchor="w",
            justify=tk.LEFT,
        ).pack(fill=tk.X, padx=18, pady=(2, 10))

        # MAIN TWO-COLUMN CONTENT AREA
        main_content = tk.Frame(self.root, bg=COLOR_BG_MAIN)
        main_content.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=16, pady=6)
        main_content.columnconfigure(0, weight=5)
        main_content.columnconfigure(1, weight=5)
        main_content.rowconfigure(0, weight=1)

        # LEFT COLUMN: Live Webcam Observation + Capture Buttons + Frozen Snapshot Result
        left_panel = tk.Frame(
            main_content,
            bg=COLOR_BG_CARD,
            highlightthickness=1,
            highlightbackground=COLOR_BORDER,
        )
        left_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        video_header = tk.Frame(left_panel, bg=COLOR_BG_CARD)
        video_header.pack(fill=tk.X, padx=16, pady=(10, 4))

        tk.Label(
            video_header,
            text="STEP 1: Live Camera Observation (Preview Remains Running)",
            font=("Helvetica", 12, "bold"),
            fg=COLOR_TEXT_PRIMARY,
            bg=COLOR_BG_CARD,
        ).pack(side=tk.LEFT)

        self.detection_status_label = tk.Label(
            video_header,
            text="● Camera Offline",
            font=("Helvetica", 11, "bold"),
            fg=COLOR_TEXT_MUTED,
            bg=COLOR_BG_CARD,
        )
        self.detection_status_label.pack(side=tk.RIGHT)

        self.video_display_label = tk.Label(
            left_panel,
            bg="#090A0F",
            width=VIDEO_DISPLAY_WIDTH,
            height=VIDEO_DISPLAY_HEIGHT,
            bd=0,
            highlightthickness=1,
            highlightbackground=COLOR_BORDER,
        )
        self.video_display_label.pack(padx=16, pady=4)

        # Camera Start/Stop & Prominent Snapshot Capture Controls
        controls_row = tk.Frame(left_panel, bg=COLOR_BG_CARD)
        controls_row.pack(fill=tk.X, padx=16, pady=(6, 6))

        self.start_camera_button = ttk.Button(
            controls_row,
            text="▶ Start Camera",
            style="Start.TButton",
            command=self.start_camera,
        )
        self.start_camera_button.pack(side=tk.LEFT, padx=(0, 6))

        self.stop_camera_button = ttk.Button(
            controls_row,
            text="■ Stop Camera",
            style="Stop.TButton",
            command=self.stop_camera,
            state=tk.DISABLED,
        )
        self.stop_camera_button.pack(side=tk.LEFT, padx=(0, 12))

        self.capture_expression_button = ttk.Button(
            controls_row,
            text="📸 CAPTURE MY EXPRESSION",
            style="Capture.TButton",
            command=self.capture_my_expression,
        )
        self.capture_expression_button.pack(side=tk.LEFT, padx=(0, 8))

        self.capture_again_button = ttk.Button(
            controls_row,
            text="↺ CAPTURE AGAIN",
            style="CaptureAgain.TButton",
            command=self.capture_again,
        )
        self.capture_again_button.pack(side=tk.LEFT)

        # STEP 3 & 4: Frozen Snapshot Result Card (Captured Image + Expression + 4 Priority Probabilities)
        metrics_card = tk.Frame(
            left_panel,
            bg=COLOR_BG_CARD_ALT,
            highlightthickness=1,
            highlightbackground=COLOR_BORDER,
        )
        metrics_card.pack(fill=tk.BOTH, expand=True, padx=16, pady=(4, 12))

        snapshot_header = tk.Frame(metrics_card, bg=COLOR_BG_CARD_ALT)
        snapshot_header.pack(fill=tk.X, padx=14, pady=(8, 4))

        tk.Label(
            snapshot_header,
            text="STEP 4: FROZEN CAPTURE RESULT (Fixed Until 'CAPTURE AGAIN')",
            font=("Helvetica", 10, "bold"),
            fg=COLOR_ACCENT_BLUE,
            bg=COLOR_BG_CARD_ALT,
            anchor="w",
        ).pack(side=tk.LEFT)

        self.freeze_badge_label = tk.Label(
            snapshot_header,
            text="○ Awaiting Capture",
            font=("Helvetica", 10, "bold"),
            fg=COLOR_TEXT_MUTED,
            bg=COLOR_BG_CARD_ALT,
        )
        self.freeze_badge_label.pack(side=tk.RIGHT)

        # Two-part body inside metrics_card: Left = Captured Snapshot Image, Right = Expression & Confidence
        snapshot_body = tk.Frame(metrics_card, bg=COLOR_BG_CARD_ALT)
        snapshot_body.pack(fill=tk.X, padx=14, pady=(2, 6))

        thumb_col = tk.Frame(snapshot_body, bg=COLOR_BG_CARD_ALT)
        thumb_col.pack(side=tk.LEFT, padx=(0, 14))

        tk.Label(
            thumb_col,
            text="Captured Image:",
            font=("Helvetica", 9, "bold"),
            fg=COLOR_TEXT_MUTED,
            bg=COLOR_BG_CARD_ALT,
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 2))

        self.captured_image_label = tk.Label(
            thumb_col,
            bg="#090A0F",
            width=SNAPSHOT_THUMB_WIDTH,
            height=SNAPSHOT_THUMB_HEIGHT,
            bd=0,
            highlightthickness=1,
            highlightbackground=COLOR_BORDER,
        )
        self.captured_image_label.pack()

        details_col = tk.Frame(snapshot_body, bg=COLOR_BG_CARD_ALT)
        details_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        metrics_top_row = tk.Frame(details_col, bg=COLOR_BG_CARD_ALT)
        metrics_top_row.pack(fill=tk.X, pady=(2, 4))

        expr_col = tk.Frame(metrics_top_row, bg=COLOR_BG_CARD_ALT)
        expr_col.pack(side=tk.LEFT, fill=tk.X, expand=True)

        tk.Label(
            expr_col,
            text="CAPTURED EXPRESSION  →  MAPPED CSV MOOD",
            font=("Helvetica", 9, "bold"),
            fg=COLOR_TEXT_MUTED,
            bg=COLOR_BG_CARD_ALT,
            anchor="w",
        ).pack(fill=tk.X)

        self.expression_value_label = tk.Label(
            expr_col,
            text=AWAITING_CAPTURE_MESSAGE,
            font=("Helvetica", 13, "bold"),
            fg=COLOR_TEXT_PRIMARY,
            bg=COLOR_BG_CARD_ALT,
            anchor="w",
            wraplength=280,
            justify=tk.LEFT,
        )
        self.expression_value_label.pack(fill=tk.X, pady=(2, 0))

        conf_col = tk.Frame(metrics_top_row, bg=COLOR_BG_CARD_ALT)
        conf_col.pack(side=tk.RIGHT, padx=(6, 0))

        tk.Label(
            conf_col,
            text="CONFIDENCE",
            font=("Helvetica", 9, "bold"),
            fg=COLOR_TEXT_MUTED,
            bg=COLOR_BG_CARD_ALT,
            anchor="e",
        ).pack(fill=tk.X)

        self.confidence_value_label = tk.Label(
            conf_col,
            text="0.0%",
            font=("Helvetica", 15, "bold"),
            fg=COLOR_ACCENT_BLUE,
            bg=COLOR_BG_CARD_ALT,
            anchor="e",
        )
        self.confidence_value_label.pack(fill=tk.X, pady=(2, 0))

        self.confidence_progressbar = ttk.Progressbar(
            details_col,
            style="Confidence.Horizontal.TProgressbar",
            orient=tk.HORIZONTAL,
            mode="determinate",
            maximum=100.0,
            value=0.0,
        )
        self.confidence_progressbar.pack(fill=tk.X, pady=(4, 6))

        # 4 Priority Expression Probabilities (Happy, Sad, Angry, Neutral)
        tk.Label(
            details_col,
            text="FOUR PRIORITY PROBABILITIES (Happy, Sad, Angry, Neutral):",
            font=("Helvetica", 9, "bold"),
            fg=COLOR_TEXT_MUTED,
            bg=COLOR_BG_CARD_ALT,
            anchor="w",
        ).pack(fill=tk.X, pady=(2, 2))

        probs_grid = tk.Frame(details_col, bg=COLOR_BG_CARD_ALT)
        probs_grid.pack(fill=tk.X, pady=(0, 4))

        for expr_key in PRIORITY_EXPRESSIONS:
            row_f = tk.Frame(probs_grid, bg=COLOR_BG_CARD_ALT)
            row_f.pack(fill=tk.X, pady=1)

            expr_color = EXPRESSION_HEX_COLORS.get(expr_key, COLOR_TEXT_PRIMARY)
            tk.Label(
                row_f,
                text=expr_key.capitalize(),
                width=8,
                anchor="w",
                font=("Helvetica", 10, "bold"),
                fg=expr_color,
                bg=COLOR_BG_CARD_ALT,
            ).pack(side=tk.LEFT)

            bar_canvas = tk.Canvas(
                row_f,
                height=10,
                bg=COLOR_BG_MAIN,
                bd=0,
                highlightthickness=0,
            )
            bar_canvas.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
            rect_id = bar_canvas.create_rectangle(
                0, 0, 0, 10, fill=expr_color, width=0
            )

            pct_lbl = tk.Label(
                row_f,
                text="0.0%",
                width=7,
                anchor="e",
                font=("Helvetica", 10),
                fg=COLOR_TEXT_PRIMARY,
                bg=COLOR_BG_CARD_ALT,
            )
            pct_lbl.pack(side=tk.RIGHT)

            self.prob_bar_canvases[expr_key] = bar_canvas
            self.prob_bar_rects[expr_key] = rect_id
            self.prob_value_labels[expr_key] = pct_lbl

        # RIGHT COLUMN: Snapshot CSV Song Recommendations
        right_panel = tk.Frame(
            main_content,
            bg=COLOR_BG_CARD,
            highlightthickness=1,
            highlightbackground=COLOR_BORDER,
        )
        right_panel.grid(row=0, column=1, sticky="nsew", padx=(8, 0))

        rec_header = tk.Frame(right_panel, bg=COLOR_BG_CARD)
        rec_header.pack(fill=tk.X, padx=18, pady=(12, 4))

        tk.Label(
            rec_header,
            text="STEP 5: Snapshot Song Recommendations (from song.csv)",
            font=("Helvetica", 14, "bold"),
            fg=COLOR_TEXT_PRIMARY,
            bg=COLOR_BG_CARD,
        ).pack(side=tk.LEFT)

        # Category Selection Row: Auto (From Captured Expression) or Manual CSV category
        category_row = tk.Frame(right_panel, bg=COLOR_BG_CARD)
        category_row.pack(fill=tk.X, padx=18, pady=(6, 4))

        tk.Label(
            category_row,
            text="Mood Category:",
            font=("Helvetica", 11, "bold"),
            fg=COLOR_TEXT_MUTED,
            bg=COLOR_BG_CARD,
        ).pack(side=tk.LEFT, padx=(0, 8))

        available_csv_moods = (
            self.recommender.available_moods
            if self.recommender is not None
            else list(ALL_CSV_MOOD_CATEGORIES)
        )
        dropdown_options = [AUTO_MODE_LABEL] + available_csv_moods

        self.category_selector = ttk.Combobox(
            category_row,
            textvariable=self.category_mode_var,
            values=dropdown_options,
            state="readonly",
            width=30,
        )
        self.category_selector.pack(side=tk.LEFT)
        self.category_selector.bind(
            "<<ComboboxSelected>>", lambda _e: self._on_mode_or_filter_changed()
        )

        # Language Filter Row ('All', 'Hindi', 'English')
        lang_filter_row = tk.Frame(right_panel, bg=COLOR_BG_CARD)
        lang_filter_row.pack(fill=tk.X, padx=18, pady=(4, 6))

        tk.Label(
            lang_filter_row,
            text="Language Filter:",
            font=("Helvetica", 11, "bold"),
            fg=COLOR_TEXT_MUTED,
            bg=COLOR_BG_CARD,
        ).pack(side=tk.LEFT, padx=(0, 8))

        for lang_option in SUPPORTED_LANGUAGES:
            rb = tk.Radiobutton(
                lang_filter_row,
                text=lang_option,
                variable=self.language_var,
                value=lang_option,
                command=self._on_mode_or_filter_changed,
                bg=COLOR_BG_CARD,
                fg=COLOR_TEXT_PRIMARY,
                selectcolor=COLOR_BG_CARD_ALT,
                activebackground=COLOR_BG_CARD,
                activeforeground=COLOR_ACCENT_BLUE,
                font=("Helvetica", 11),
            )
            rb.pack(side=tk.LEFT, padx=4)

        # Debugging Line: Detected Expression → Mapped Mood Category → Matching Songs Count
        debug_banner = tk.Frame(
            right_panel,
            bg=COLOR_BG_CARD_ALT,
            highlightthickness=1,
            highlightbackground=COLOR_BORDER,
        )
        debug_banner.pack(fill=tk.X, padx=18, pady=(4, 6))

        self.debug_trace_label = tk.Label(
            debug_banner,
            text="Detected Expression: None  →  Mapped Mood Category: None  →  Matching Songs Count: 0",
            font=("Helvetica", 10, "bold"),
            fg=COLOR_ACCENT_GREEN,
            bg=COLOR_BG_CARD_ALT,
            anchor="w",
            justify=tk.LEFT,
            wraplength=500,
            padx=10,
            pady=6,
        )
        self.debug_trace_label.pack(fill=tk.X)

        # Active CSV Mood & Description Banner
        self.vibe_category_label = tk.Label(
            right_panel,
            text="CSV Category: None (Capture Your Expression)",
            font=("Helvetica", 12, "bold"),
            fg=COLOR_ACCENT_BLUE,
            bg=COLOR_BG_CARD,
            anchor="w",
        )
        self.vibe_category_label.pack(fill=tk.X, padx=18, pady=(2, 2))

        self.vibe_description_label = tk.Label(
            right_panel,
            text="",
            font=("Helvetica", 10),
            fg=COLOR_TEXT_MUTED,
            bg=COLOR_BG_CARD,
            anchor="w",
            wraplength=490,
            justify=tk.LEFT,
        )
        self.vibe_description_label.pack(fill=tk.X, padx=18, pady=(0, 6))

        # Scrollable Song Recommendation Container (Canvas + Scrollbar)
        scroll_wrapper = tk.Frame(right_panel, bg=COLOR_BG_CARD)
        scroll_wrapper.pack(fill=tk.BOTH, expand=True, padx=18, pady=(2, 14))

        self.songs_canvas = tk.Canvas(
            scroll_wrapper,
            bg=COLOR_BG_CARD,
            bd=0,
            highlightthickness=0,
        )
        self.songs_scrollbar = ttk.Scrollbar(
            scroll_wrapper,
            orient=tk.VERTICAL,
            command=self.songs_canvas.yview,
        )
        self.songs_list_container = tk.Frame(self.songs_canvas, bg=COLOR_BG_CARD)

        self.songs_canvas_window = self.songs_canvas.create_window(
            (0, 0), window=self.songs_list_container, anchor="nw"
        )
        self.songs_canvas.configure(yscrollcommand=self.songs_scrollbar.set)

        self.songs_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.songs_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.songs_list_container.bind(
            "<Configure>",
            lambda _e: self.songs_canvas.configure(
                scrollregion=self.songs_canvas.bbox("all")
            ),
        )
        self.songs_canvas.bind(
            "<Configure>",
            lambda event: self.songs_canvas.itemconfigure(
                self.songs_canvas_window, width=event.width
            ),
        )

    # Updates the 4 priority expression probability bars in the UI.
    def _update_priority_probability_bars(
        self, priority_scores: Optional[Dict[str, float]]
    ) -> None:
        """
        Update the horizontal bars and percentage text for the 4 priority
        expressions: Happy, Sad, Angry, and Neutral.
        """
        for expr_key in PRIORITY_EXPRESSIONS:
            prob_val = (
                float(priority_scores.get(expr_key, 0.0))
                if priority_scores is not None
                else 0.0
            )
            prob_val = max(0.0, min(100.0, prob_val))

            canvas = self.prob_bar_canvases.get(expr_key)
            rect_id = self.prob_bar_rects.get(expr_key)
            lbl = self.prob_value_labels.get(expr_key)

            if canvas is not None and rect_id is not None:
                c_width = max(1, canvas.winfo_width())
                if c_width <= 1:
                    c_width = 200
                fill_w = int(round((prob_val / 100.0) * c_width))
                canvas.coords(rect_id, 0, 0, fill_w, 10)

            if lbl is not None:
                lbl.configure(text=f"{prob_val:5.1f}%")

    # ========================================================================
    # SECTION 4: WEBCAM START / STOP & LIVE CAMERA OBSERVATION (STEP 1)
    # ========================================================================

    # Opens the webcam and starts the live observation preview without running
    # continuous emotion inference.
    def start_camera(self) -> None:
        if self.is_camera_running:
            return

        if self.face_detector is None:
            self._report_error(
                "Initialization Error",
                f"FaceDetector failed to load:\n{self.initialization_error}",
            )
            return

        try:
            if platform.system() == "Darwin":
                capture = cv2.VideoCapture(self.camera_index, cv2.CAP_AVFOUNDATION)
            else:
                capture = cv2.VideoCapture(self.camera_index)

            if not capture.isOpened():
                self._report_error(
                    "Camera Access Error",
                    f"Could not open webcam at index {self.camera_index}.",
                )
                return

            capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_FRAME_WIDTH)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_FRAME_HEIGHT)

            initial_frame: Optional[np.ndarray] = None
            for _ in range(3):
                read_ok, frame = capture.read()
                if (
                    read_ok
                    and frame is not None
                    and frame.size > 0
                    and frame.ndim == 3
                ):
                    initial_frame = frame

            if initial_frame is None:
                capture.release()
                self._report_error(
                    "Camera Read Error",
                    "Webcam opened, but returned empty frames.",
                )
                return

            if self.face_detector is not None:
                self.face_detector.reset_tracking()

            self.video_capture = capture
            self.is_camera_running = True
            self.frame_counter = 0
            self.latest_live_bgr_frame = cv2.flip(initial_frame, 1)

            self.start_camera_button.configure(state=tk.DISABLED)
            self.stop_camera_button.configure(state=tk.NORMAL)
            self.detection_status_label.configure(
                text="● Live Preview Active", fg=COLOR_ACCENT_BLUE
            )

            self._update_video_loop()

        except Exception as start_error:
            self._report_error(
                "Camera Startup Error",
                f"Unexpected error starting the camera:\n{start_error}",
            )

    def stop_camera(self) -> None:
        self.is_camera_running = False

        if self.scheduled_loop_id is not None:
            try:
                self.root.after_cancel(self.scheduled_loop_id)
            except Exception:
                pass
            self.scheduled_loop_id = None

        if self.video_capture is not None:
            try:
                if self.video_capture.isOpened():
                    self.video_capture.release()
            except Exception as release_error:
                print(f"[Cleanup Warning] Error releasing webcam: {release_error}")
            self.video_capture = None

        if self.face_detector is not None:
            self.face_detector.reset_tracking()

        self.live_detected_faces = []
        self.start_camera_button.configure(state=tk.NORMAL)
        self.stop_camera_button.configure(state=tk.DISABLED)
        self.detection_status_label.configure(
            text="● Camera Stopped", fg=COLOR_TEXT_MUTED
        )
        self._render_placeholder_screen(
            "Camera is Stopped — Click 'Start Camera' Below"
        )

    def on_close_window(self) -> None:
        self.stop_camera()
        self.root.destroy()

    def _report_error(self, title: str, message: str) -> None:
        print(f"[{title}] {message}")
        if not self.suppress_dialogs:
            messagebox.showerror(title, message)

    # STEP 1 — Live camera observation loop:
    # Displays the live video feed and detects whether a face is visible,
    # WITHOUT running continuous emotion recognition or changing frozen results!
    def _update_video_loop(self) -> None:
        if not self.is_camera_running or self.video_capture is None:
            return

        frame_ok, raw_bgr_frame = self.video_capture.read()
        if (
            not frame_ok
            or raw_bgr_frame is None
            or raw_bgr_frame.size == 0
            or raw_bgr_frame.ndim != 3
        ):
            self.scheduled_loop_id = self.root.after(
                UI_REFRESH_INTERVAL_MS, self._update_video_loop
            )
            return

        self.frame_counter += 1
        mirrored_bgr: np.ndarray = cv2.flip(raw_bgr_frame, 1)

        # Store a clean copy of the latest mirrored frame for snapshot capture
        self.latest_live_bgr_frame = mirrored_bgr.copy()

        # Detect whether a face is visible in the live preview (every 2nd frame)
        if self.face_detector is not None:
            if self.frame_counter == 1 or self.frame_counter % 2 == 0:
                detected_faces = self.face_detector.detect_faces(
                    mirrored_bgr, detection_scale=0.5
                )
                self.face_detector.cached_faces = detected_faces
            else:
                detected_faces = self.face_detector.cached_faces
        else:
            detected_faces = []

        self.live_detected_faces = detected_faces

        # Draw live face-visibility feedback on the preview canvas only.
        # Notice: We NEVER call EmotionDetector or _refresh_recommendations here!
        preview_bgr = mirrored_bgr
        if detected_faces:
            self.detection_status_label.configure(
                text=f"● Face Visible ({len(detected_faces)}) — Ready to Capture",
                fg=COLOR_ACCENT_GREEN,
            )
            FaceDetector.draw_face_box(
                bgr_frame=preview_bgr,
                face_box=detected_faces[0],
                label_text="Face Visible - Ready to Capture",
                box_color_bgr=(0, 225, 110),
            )
            for idx, extra_box in enumerate(detected_faces[1:], start=2):
                FaceDetector.draw_face_box(
                    bgr_frame=preview_bgr,
                    face_box=extra_box,
                    label_text=f"Face #{idx}",
                    box_color_bgr=(255, 200, 0),
                )
        else:
            self.detection_status_label.configure(
                text="● No Face Visible in Live Feed", fg=COLOR_ACCENT_AMBER
            )
            fh, fw = preview_bgr.shape[:2]
            banner_msg = "No face visible - Position your face in frame"
            (tw, th), _ = cv2.getTextSize(
                banner_msg, cv2.FONT_HERSHEY_SIMPLEX, 0.70, 2
            )
            bx1 = max(10, (fw - tw) // 2 - 20)
            by1 = fh - 75
            bx2 = min(fw - 10, bx1 + tw + 40)
            by2 = by1 + th + 22
            cv2.rectangle(
                preview_bgr,
                (bx1, by1),
                (bx2, by2),
                (24, 24, 34),
                thickness=cv2.FILLED,
            )
            cv2.rectangle(
                preview_bgr, (bx1, by1), (bx2, by2), (0, 175, 255), thickness=2
            )
            cv2.putText(
                preview_bgr,
                banner_msg,
                (bx1 + 20, by2 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.70,
                (0, 185, 255),
                2,
                lineType=cv2.LINE_AA,
            )

        self._display_bgr_frame_on_canvas(preview_bgr)

        if self.is_camera_running:
            self.scheduled_loop_id = self.root.after(
                UI_REFRESH_INTERVAL_MS, self._update_video_loop
            )

    # ========================================================================
    # SECTION 5: SNAPSHOT CAPTURE, 4-PRIORITY ANALYSIS & FREEZING (STEPS 2–4, 6)
    # ========================================================================

    # STEP 2, 3, 4 — Triggered when the user clicks "CAPTURE MY EXPRESSION".
    # Captures a single frame, detects the face, evaluates the 4 priority
    # expressions (Happy, Sad, Angry, Neutral), freezes the result, and loads
    # CSV song recommendations once.
    def capture_my_expression(
        self, custom_frame: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Capture a single webcam snapshot, detect the face, run 4-priority
        expression analysis on that captured image only, freeze the result,
        and update CSV song recommendations if the prediction is confident.
        """
        # Step 1: Obtain the frame to analyze
        snapshot_bgr: Optional[np.ndarray] = None
        if custom_frame is not None:
            snapshot_bgr = custom_frame.copy()
        elif self.latest_live_bgr_frame is not None:
            snapshot_bgr = self.latest_live_bgr_frame.copy()
        elif self.video_capture is not None and self.video_capture.isOpened():
            ok, raw = self.video_capture.read()
            if ok and raw is not None and raw.size > 0:
                snapshot_bgr = cv2.flip(raw, 1)

        if snapshot_bgr is None or snapshot_bgr.size == 0:
            msg = "Camera is not running. Please click 'Start Camera' first."
            self.expression_value_label.configure(
                text=msg, fg=COLOR_ACCENT_AMBER
            )
            self.freeze_badge_label.configure(
                text="⚠ No Frame Captured", fg=COLOR_ACCENT_AMBER
            )
            return {"status": "no_camera", "message": msg}

        if self.face_detector is None or self.emotion_detector is None:
            return {
                "status": "error",
                "message": "Detector modules are not initialized.",
            }

        # Step 2: Detect face in the captured snapshot at full resolution (scale=1.0)
        self.face_detector.reset_tracking()
        detected_faces = self.face_detector.detect_faces(
            snapshot_bgr, detection_scale=1.0
        )

        # Handle No-Face Capture (STEP 2 requirement)
        if not detected_faces:
            self.has_frozen_capture = False
            self.frozen_expression = None
            self.displayed_expression = ""
            self.captured_frame_bgr = snapshot_bgr.copy()
            self.captured_face_crop_bgr = None
            self.captured_result_data = {
                "status": "no_face",
                "message": NO_FACE_CAPTURE_MESSAGE,
                "priority_scores": {k: 0.0 for k in PRIORITY_EXPRESSIONS},
            }

            annotated_no_face = snapshot_bgr.copy()
            self._render_captured_thumbnail(annotated_no_face)
            self.freeze_badge_label.configure(
                text="⚠ No Face in Snapshot", fg=COLOR_ACCENT_AMBER
            )
            self.expression_value_label.configure(
                text=NO_FACE_CAPTURE_MESSAGE, fg=COLOR_ACCENT_AMBER
            )
            self.confidence_value_label.configure(
                text="0.0%", fg=COLOR_TEXT_MUTED
            )
            self.confidence_progressbar["value"] = 0.0
            self._update_priority_probability_bars(None)
            self._clear_recommendations_ui(reason_text=NO_FACE_CAPTURE_MESSAGE)
            return self.captured_result_data

        # Step 3: Extract the exact face region (0% outer padding)
        primary_box = detected_faces[0]
        cropped_face = FaceDetector.crop_face_region(
            bgr_frame=snapshot_bgr,
            face_box=primary_box,
            padding_ratio=0.0,
        )
        if cropped_face is None or cropped_face.size == 0:
            self.expression_value_label.configure(
                text=NO_FACE_CAPTURE_MESSAGE, fg=COLOR_ACCENT_AMBER
            )
            return {"status": "no_face", "message": NO_FACE_CAPTURE_MESSAGE}

        # Step 4: Run facial-expression recognition on this captured image ONLY
        decision = self.emotion_detector.analyze_snapshot(cropped_face)
        if decision is None:
            err_msg = "Expression analysis failed. Please capture again."
            self.expression_value_label.configure(
                text=err_msg, fg=COLOR_ACCENT_RED
            )
            return {"status": "error", "message": err_msg}

        priority_scores: Dict[str, float] = decision.get("priority_scores", {})
        self._update_priority_probability_bars(priority_scores)

        # Annotate the captured snapshot image with the detected face box
        annotated_snapshot = snapshot_bgr.copy()

        # Check Confidence-Aware Decision (STEP 3 requirement)
        if decision.get("is_uncertain", False):
            self.has_frozen_capture = False
            self.frozen_expression = None
            self.displayed_expression = ""
            self.captured_frame_bgr = annotated_snapshot
            self.captured_face_crop_bgr = cropped_face.copy()
            self.captured_result_data = {
                "status": "uncertain",
                "message": UNCERTAIN_EXPRESSION_MESSAGE,
                "decision": decision,
                "priority_scores": priority_scores,
            }

            FaceDetector.draw_face_box(
                bgr_frame=annotated_snapshot,
                face_box=primary_box,
                label_text="Uncertain Expression",
                box_color_bgr=(0, 175, 255),
            )
            self._render_captured_thumbnail(annotated_snapshot)
            self.freeze_badge_label.configure(
                text="⚠ Uncertain — Capture Again", fg=COLOR_ACCENT_AMBER
            )
            self.expression_value_label.configure(
                text=UNCERTAIN_EXPRESSION_MESSAGE, fg=COLOR_ACCENT_AMBER
            )
            top_cand_prob = float(decision.get("confidence", 0.0))
            self.confidence_value_label.configure(
                text=f"{top_cand_prob:.1f}%", fg=COLOR_ACCENT_AMBER
            )
            self.confidence_progressbar["value"] = top_cand_prob
            self._clear_recommendations_ui(
                reason_text=UNCERTAIN_EXPRESSION_MESSAGE
            )
            return self.captured_result_data

        # STEP 4 — Confident Priority Expression: Freeze the Capture Result!
        predicted_expr: str = decision["predicted_expression"]
        confidence_pct: float = float(decision["confidence"])
        mapped_csv_mood: str = EXPRESSION_TO_CSV_MOOD_MAP.get(
            predicted_expr, "Calm / Relaxed"
        )

        self.has_frozen_capture = True
        self.frozen_expression = predicted_expr
        self.displayed_expression = predicted_expr
        self.captured_face_crop_bgr = cropped_face.copy()

        box_color_bgr = EmotionDetector.get_expression_color(predicted_expr)
        FaceDetector.draw_face_box(
            bgr_frame=annotated_snapshot,
            face_box=primary_box,
            label_text=f"{predicted_expr.capitalize()} ({confidence_pct:.0f}%)",
            box_color_bgr=box_color_bgr,
        )
        self.captured_frame_bgr = annotated_snapshot
        self._render_captured_thumbnail(annotated_snapshot)

        expr_hex = EXPRESSION_HEX_COLORS.get(predicted_expr, COLOR_TEXT_PRIMARY)
        self.freeze_badge_label.configure(
            text="🔒 Result Frozen", fg=COLOR_ACCENT_GREEN
        )
        self.expression_value_label.configure(
            text=f"{predicted_expr.capitalize()}  →  {mapped_csv_mood}",
            fg=expr_hex,
        )
        self.confidence_value_label.configure(
            text=f"{confidence_pct:.1f}%", fg=expr_hex
        )
        self.confidence_progressbar["value"] = confidence_pct

        # STEP 5 — Load matching songs from `song/song.csv` once for this frozen capture
        self._refresh_recommendations()

        self.captured_result_data = {
            "status": "confident",
            "predicted_expression": predicted_expr,
            "confidence": confidence_pct,
            "mapped_mood": mapped_csv_mood,
            "priority_scores": priority_scores,
            "decision": decision,
        }
        return self.captured_result_data

    # STEP 6 — Triggered when the user clicks "CAPTURE AGAIN".
    # 1. Clears the previous captured result.
    # 2. Clears the previous song recommendations.
    # 3. Allows the user to capture a new frame.
    # 4. If a live camera frame (or `custom_frame`) is ready, runs expression
    #    recognition again and generates a fresh recommendation list.
    def capture_again(
        self,
        custom_frame: Optional[np.ndarray] = None,
        clear_only: bool = False,
    ) -> Dict[str, Any]:
        """
        Clear the previous captured result and previous recommendations, allow a
        new capture, and (when a live frame or `custom_frame` is available and
        `clear_only=False`) run expression recognition on the new frame to
        generate a fresh recommendation list.
        """
        # Step 1 & 2: Clear previous captured result and previous recommendations
        self.clear_captured_state()
        self.root.update_idletasks()

        # Step 3: Ensure the Capture button is enabled for a new capture
        self.capture_expression_button.configure(state=tk.NORMAL)

        # Step 4 & 5: If a new frame is available and not clear_only, capture and analyze it
        if not clear_only and (
            custom_frame is not None
            or (self.is_camera_running and self.latest_live_bgr_frame is not None)
        ):
            return self.capture_my_expression(custom_frame=custom_frame)

        return {"status": "cleared", "message": AWAITING_CAPTURE_MESSAGE}

    # Resets the captured snapshot state and clears recommendations.
    def clear_captured_state(self) -> None:
        """
        Clear the frozen snapshot image, expression label, confidence, 4 priority
        probability bars, and song recommendations.
        """
        self.has_frozen_capture = False
        self.captured_frame_bgr = None
        self.captured_face_crop_bgr = None
        self.captured_result_data = None
        self.frozen_expression = None
        self.displayed_expression = ""

        self.freeze_badge_label.configure(
            text="○ Awaiting Capture", fg=COLOR_TEXT_MUTED
        )
        self.expression_value_label.configure(
            text=AWAITING_CAPTURE_MESSAGE, fg=COLOR_TEXT_PRIMARY
        )
        self.confidence_value_label.configure(
            text="0.0%", fg=COLOR_TEXT_MUTED
        )
        self.confidence_progressbar["value"] = 0.0
        self._update_priority_probability_bars(None)
        self._render_captured_placeholder("No Snapshot\nCaptured Yet")
        self._clear_recommendations_ui()

    # ========================================================================
    # SECTION 6: CSV SONG RECOMMENDATIONS & EXTERNAL SEARCH LINKS (STEP 5)
    # ========================================================================

    def _on_mode_or_filter_changed(self) -> None:
        """
        Handle user changes to the Mood Category combobox or Language Filter.
        In Auto mode, recommendations only display if a confident snapshot has
        been captured and frozen.
        """
        selected_mode = self.category_mode_var.get()
        if selected_mode == AUTO_MODE_LABEL and not self.has_frozen_capture:
            self._clear_recommendations_ui()
            return
        self._refresh_recommendations()

    def _switch_language_filter(self, new_lang: str) -> None:
        """
        Switch the active language filter when the user clicks one of the explicit
        filter-switch buttons ('Switch Filter to All' or 'Switch Filter to Hindi').
        """
        self.language_var.set(new_lang)
        self._on_mode_or_filter_changed()

    def _clear_recommendations_ui(self, reason_text: str = "") -> None:
        """
        Clear the song recommendation list when awaiting a capture, after clicking
        'CAPTURE AGAIN', or when a capture has no face / uncertain expression.
        """
        if self.recommender is not None:
            empty_bundle = self.recommender.clear_recommendations()
        else:
            empty_bundle = {
                "category_name": "None (Capture Your Expression)",
                "source_label": "Awaiting Snapshot",
                "description": (
                    reason_text
                    or "Click 'CAPTURE MY EXPRESSION' to analyze your facial expression and load matching songs from song.csv."
                ),
                "debug_trace": "Detected Expression: None  →  Mapped Mood Category: None  →  Matching Songs Count: 0",
                "songs": [],
            }

        if reason_text:
            empty_bundle["description"] = reason_text

        self.debug_trace_label.configure(
            text=empty_bundle.get("debug_trace", "")
        )
        self.vibe_category_label.configure(
            text=f"CSV Category: {empty_bundle.get('category_name', 'None')}"
        )
        self.vibe_description_label.configure(
            text=empty_bundle.get("description", "")
        )

        for existing_widget in self.songs_list_container.winfo_children():
            existing_widget.destroy()

        self.songs_canvas.yview_moveto(0.0)

        info_box = tk.Frame(
            self.songs_list_container,
            bg=COLOR_BG_CARD_ALT,
            highlightthickness=1,
            highlightbackground=COLOR_BORDER,
        )
        info_box.pack(fill=tk.X, pady=12, padx=4, ipady=14)

        tk.Label(
            info_box,
            text=(
                reason_text
                or "No snapshot recommendations active.\nPosition your face in the camera preview and click '📸 CAPTURE MY EXPRESSION'."
            ),
            font=("Helvetica", 11),
            fg=COLOR_TEXT_MUTED,
            bg=COLOR_BG_CARD_ALT,
            wraplength=460,
            justify=tk.CENTER,
            padx=14,
            pady=8,
        ).pack(fill=tk.X)

    def _refresh_recommendations(self) -> None:
        """
        Query `MoodRecommender` using either the frozen captured facial expression
        (in Auto mode) or the manually selected CSV category.
        """
        if self.recommender is None:
            return

        selected_mode = self.category_mode_var.get()
        selected_lang = self.language_var.get()

        if selected_mode == AUTO_MODE_LABEL:
            if not self.has_frozen_capture or not self.frozen_expression:
                self._clear_recommendations_ui()
                return
            bundle = self.recommender.recommend_songs(
                expression=self.frozen_expression,
                language_filter=selected_lang,
            )
        else:
            bundle = self.recommender.recommend_by_category(
                mood_category=selected_mode,
                language_filter=selected_lang,
            )

        self._update_song_cards(bundle)

    def _update_song_cards(self, recommendation_bundle: Dict[str, Any]) -> None:
        """
        Render song cards displaying `title` (`song_name`), `artist`, `language`,
        `mood`, optional `context`, and external YouTube/Spotify search buttons.
        """
        cat_name = recommendation_bundle.get("category_name", "")
        source_label = recommendation_bundle.get("source_label", "")
        cat_desc = recommendation_bundle.get("description", "")
        debug_trace = recommendation_bundle.get("debug_trace", "")
        songs_list: List[Dict[str, str]] = recommendation_bundle.get("songs", [])

        if debug_trace:
            self.debug_trace_label.configure(text=debug_trace)

        self.vibe_category_label.configure(
            text=f"CSV Category: {cat_name}   ({source_label})"
        )
        self.vibe_description_label.configure(text=cat_desc)

        for existing_widget in self.songs_list_container.winfo_children():
            existing_widget.destroy()

        self.songs_canvas.yview_moveto(0.0)

        if not songs_list:
            empty_box = tk.Frame(
                self.songs_list_container,
                bg=COLOR_BG_CARD_ALT,
                highlightthickness=1,
                highlightbackground=COLOR_ACCENT_AMBER,
            )
            empty_box.pack(fill=tk.X, pady=10, padx=4, ipady=10)

            tk.Label(
                empty_box,
                text=(
                    cat_desc
                    or f"No {self.language_var.get()} songs are available in song.csv for '{cat_name}'."
                ),
                font=("Helvetica", 11, "bold"),
                fg=COLOR_ACCENT_AMBER,
                bg=COLOR_BG_CARD_ALT,
                wraplength=460,
                justify=tk.LEFT,
                padx=14,
                pady=8,
            ).pack(fill=tk.X)

            switch_btn_row = tk.Frame(empty_box, bg=COLOR_BG_CARD_ALT)
            switch_btn_row.pack(fill=tk.X, padx=14, pady=(4, 8))

            ttk.Button(
                switch_btn_row,
                text="Switch Filter to All",
                style="Start.TButton",
                command=lambda: self._switch_language_filter("All"),
            ).pack(side=tk.LEFT, padx=(0, 10))

            ttk.Button(
                switch_btn_row,
                text="Switch Filter to Hindi",
                style="Spotify.TButton",
                command=lambda: self._switch_language_filter("Hindi"),
            ).pack(side=tk.LEFT)
            return

        for song in songs_list:
            card = tk.Frame(
                self.songs_list_container,
                bg=COLOR_BG_CARD_ALT,
                highlightthickness=1,
                highlightbackground=COLOR_BORDER,
            )
            card.pack(fill=tk.X, pady=4, ipady=4)

            info_col = tk.Frame(card, bg=COLOR_BG_CARD_ALT)
            info_col.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=12, pady=4)

            context_suffix = (
                f"  •  Context: {song['context']}" if song.get("context") else ""
            )
            title_line = f"{song['title']}   •   [{song['language']}]{context_suffix}"
            tk.Label(
                info_col,
                text=title_line,
                font=("Helvetica", 12, "bold"),
                fg=COLOR_TEXT_PRIMARY,
                bg=COLOR_BG_CARD_ALT,
                anchor="w",
            ).pack(fill=tk.X)

            tk.Label(
                info_col,
                text=f"Artist: {song['artist']}   |   Mood: {song['mood']}",
                font=("Helvetica", 10),
                fg=COLOR_TEXT_MUTED,
                bg=COLOR_BG_CARD_ALT,
                anchor="w",
            ).pack(fill=tk.X)

            btn_frame = tk.Frame(card, bg=COLOR_BG_CARD_ALT)
            btn_frame.pack(side=tk.RIGHT, padx=10, pady=6)

            yt_url = song["youtube_url"]
            sp_url = song["spotify_url"]

            ttk.Button(
                btn_frame,
                text="YouTube ↗",
                style="YouTube.TButton",
                command=lambda u=yt_url: MoodRecommender.open_external_search_link(u),
            ).pack(side=tk.LEFT, padx=(0, 6))

            ttk.Button(
                btn_frame,
                text="Spotify ↗",
                style="Spotify.TButton",
                command=lambda u=sp_url: MoodRecommender.open_external_search_link(u),
            ).pack(side=tk.LEFT)

    # ========================================================================
    # SECTION 7: IMAGE RENDERING HELPERS FOR LIVE FEED & CAPTURED SNAPSHOT
    # ========================================================================

    def _display_bgr_frame_on_canvas(self, bgr_frame: np.ndarray) -> None:
        src_h, src_w = bgr_frame.shape[:2]
        scale = min(
            VIDEO_DISPLAY_WIDTH / float(src_w),
            VIDEO_DISPLAY_HEIGHT / float(src_h),
        )
        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))

        resized_bgr = cv2.resize(
            bgr_frame, (new_w, new_h), interpolation=cv2.INTER_AREA
        )
        rgb_frame = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)

        if new_w != VIDEO_DISPLAY_WIDTH or new_h != VIDEO_DISPLAY_HEIGHT:
            canvas_rgb = np.zeros(
                (VIDEO_DISPLAY_HEIGHT, VIDEO_DISPLAY_WIDTH, 3), dtype=np.uint8
            )
            y_off = (VIDEO_DISPLAY_HEIGHT - new_h) // 2
            x_off = (VIDEO_DISPLAY_WIDTH - new_w) // 2
            canvas_rgb[y_off : y_off + new_h, x_off : x_off + new_w] = rgb_frame
            rgb_frame = canvas_rgb

        pil_image = Image.fromarray(rgb_frame)
        self.current_photo_image = ImageTk.PhotoImage(image=pil_image)
        self.video_display_label.configure(image=self.current_photo_image)

    def _render_captured_thumbnail(self, bgr_frame: np.ndarray) -> None:
        """
        Render the frozen captured image into the Captured Image thumbnail widget.
        """
        src_h, src_w = bgr_frame.shape[:2]
        scale = min(
            SNAPSHOT_THUMB_WIDTH / float(src_w),
            SNAPSHOT_THUMB_HEIGHT / float(src_h),
        )
        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))

        resized_bgr = cv2.resize(
            bgr_frame, (new_w, new_h), interpolation=cv2.INTER_AREA
        )
        rgb_frame = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)

        canvas_rgb = np.zeros(
            (SNAPSHOT_THUMB_HEIGHT, SNAPSHOT_THUMB_WIDTH, 3), dtype=np.uint8
        )
        y_off = (SNAPSHOT_THUMB_HEIGHT - new_h) // 2
        x_off = (SNAPSHOT_THUMB_WIDTH - new_w) // 2
        canvas_rgb[y_off : y_off + new_h, x_off : x_off + new_w] = rgb_frame

        pil_img = Image.fromarray(canvas_rgb)
        self.captured_photo_image = ImageTk.PhotoImage(image=pil_img)
        self.captured_image_label.configure(image=self.captured_photo_image)

    def _render_captured_placeholder(self, message_text: str) -> None:
        """
        Render a placeholder box in the Captured Snapshot thumbnail area before capture.
        """
        placeholder_img = Image.new(
            "RGB",
            (SNAPSHOT_THUMB_WIDTH, SNAPSHOT_THUMB_HEIGHT),
            color=(14, 16, 24),
        )
        draw = ImageDraw.Draw(placeholder_img)
        draw.rectangle(
            [4, 4, SNAPSHOT_THUMB_WIDTH - 5, SNAPSHOT_THUMB_HEIGHT - 5],
            outline=(45, 52, 75),
            width=1,
        )
        draw.text(
            (SNAPSHOT_THUMB_WIDTH // 2, SNAPSHOT_THUMB_HEIGHT // 2),
            message_text,
            fill=(140, 150, 175),
            anchor="mm",
        )
        self.captured_photo_image = ImageTk.PhotoImage(image=placeholder_img)
        self.captured_image_label.configure(image=self.captured_photo_image)

    def _render_placeholder_screen(self, message_text: str) -> None:
        placeholder_img = Image.new(
            "RGB", (VIDEO_DISPLAY_WIDTH, VIDEO_DISPLAY_HEIGHT), color=(14, 16, 24)
        )
        draw = ImageDraw.Draw(placeholder_img)
        draw.rectangle(
            [20, 20, VIDEO_DISPLAY_WIDTH - 20, VIDEO_DISPLAY_HEIGHT - 20],
            outline=(45, 52, 75),
            width=2,
        )
        draw.text(
            (VIDEO_DISPLAY_WIDTH // 2, VIDEO_DISPLAY_HEIGHT // 2),
            message_text,
            fill=(165, 175, 205),
            anchor="mm",
        )
        self.current_photo_image = ImageTk.PhotoImage(image=placeholder_img)
        self.video_display_label.configure(image=self.current_photo_image)


# ============================================================================
# SECTION 8: CLI ENTRY POINT
# ============================================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description="MoodSync - Snapshot Facial Expression & CSV Music Recommender"
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index")
    parser.add_argument(
        "--auto-test",
        action="store_true",
        help="Run automated verification of snapshot workflow, CSV categories, and UI",
    )
    args = parser.parse_args()

    root = tk.Tk()
    app = MoodSyncDesktopApp(
        root=root,
        camera_index=args.camera,
        suppress_dialogs=args.auto_test,
    )

    if args.auto_test:
        def _test_snapshot_workflow() -> None:
            app.category_mode_var.set("Feel Alone / Lonely")
            app._on_mode_or_filter_changed()
            print(
                "[Auto-Test] Manual category 'Feel Alone / Lonely' loaded:",
                [s["title"] for s in app.recommender.current_recommendation["songs"]],
            )
            app.category_mode_var.set("Motivational")
            app._on_mode_or_filter_changed()
            print(
                "[Auto-Test] Manual category 'Motivational' loaded:",
                [s["title"] for s in app.recommender.current_recommendation["songs"]],
            )
            app.on_close_window()

        root.after(200, _test_snapshot_workflow)

    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
