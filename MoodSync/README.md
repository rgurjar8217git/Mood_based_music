# MoodSync — Real-Time Facial Expression & Multilingual Music Recommender

**MoodSync** is a real-time desktop Python application built for Apple Silicon Macs (`arm64`). It features a modern dark-mode **Tkinter** desktop interface that uses your MacBook's built-in webcam to detect your face via **OpenCV**, estimates your facial expression using **DeepFace** (running natively on the lightweight **ONNX Runtime** backend—no CNN training or large dataset downloads required), and recommends **English, Hindi, and Telugu** songs with one-click **YouTube** search buttons.

> **Scientific Note:** MoodSync estimates visible *facial expressions* (surface muscle movements in a camera frame), not a person's objectively verified internal emotional state.

---

## Project Architecture & Purpose of Every File

```text
MoodSync/
├── app.py                # Complete dark-mode Tkinter desktop GUI, webcam loop, and background threading
├── face_detector.py      # Real-time face detection using OpenCV YuNet (with CLAHE Haar Cascade fallback)
├── emotion_detector.py   # Pretrained facial expression recognition (7 classes) via DeepFace + ONNX Runtime
├── recommender.py        # Multilingual (English, Hindi, Telugu) song recommender & YouTube link generator
├── requirements.txt      # Apple Silicon (arm64) compatible Python package dependencies
├── README.md             # Project documentation, setup guide, and usage instructions
├── .gitignore            # Rules telling Git to ignore virtual environments, caches, and temp files
├── assets/               # Contains haarcascade_frontalface_default.xml and cached ONNX weights
└── venv/                 # Isolated Python virtual environment for MoodSync
```

---

## Installation Commands (From Scratch)

Open your terminal and navigate to the project directory:

```bash
cd /Users/rushi/.gemini/antigravity/scratch/MoodSync
```

### 1. Create and Activate the Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
pip uninstall -y opencv-contrib-python-headless && pip install --force-reinstall opencv-contrib-python
```

---

## How to Run the Complete Desktop Application

With your virtual environment active (`source venv/bin/activate`), run:

```bash
python app.py
```

### Desktop Interface Features
1. **Header Bar:** Displays the MoodSync title, subtitle, and scientific disclaimer.
2. **Live Webcam Feed:** Displays mirrored 720p video with a green bounding box around detected faces (or an amber `"No Face Detected"` alert when no face is in view).
3. **Start Camera / Stop Camera Buttons:** Start or stop the MacBook webcam at any time; stopping the camera or closing the window immediately releases the hardware and turns off the green camera indicator light.
4. **Predicted Facial Expression & Confidence Bar:** Displays the stabilized facial expression (`Happy`, `Sad`, `Angry`, `Fear`, `Surprise`, `Disgust`, `Neutral`) and its smoothed confidence percentage (`0–100%`).
5. **Recommended Songs Panel:** Displays 6 curated songs per expression with **Song Title**, **Artist**, **Language** (`English`, `Hindi`, `Telugu`), a **Language Filter** (`All / English / Hindi / Telugu`), a **Shuffle Songs** button, and a **`▶ YouTube`** button on each song card to open the search directly in your browser.
