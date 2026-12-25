# Real-Time Indian Sign Language (ISL) Recognition System

An end-to-end, locally runnable AI/ML web application that recognizes **Indian Sign Language (ISL) alphabets (A–Z)** and **dynamic emergency communication words** in real time from a webcam, complete with **confidence thresholding**, **multi-frame stability smoothing**, a **verified Gesture Library**, **local Recognition History**, **System Diagnostics**, and **multilingual text & speech output** (English, Hindi, Kannada, and Malayalam).

---

## Key Features

- **Automated Dataset Acquisition (`scripts/download_datasets.py`)**
  - Downloads and extracts publicly accessible ISL datasets without requiring credentials.
  - Preserves original attribution, DOIs, and licenses in `data/ATTRIBUTIONS.md`.
- **Two-Hand MediaPipe Tracking (`backend/hand_tracker.py`)**
  - Extracts up to **2 hands simultaneously** (crucial for two-handed ISL gestures).
  - Normalizes coordinates into a **128-dimensional scale- and translation-invariant feature vector** (`2 hands × 21 landmarks × 3 coords + 2 presence flags`).
- **Real Trained Deep Learning Models**
  - **Static A–Z Alphabet Model (`scripts/train_static_model.py`)**: Regularized TensorFlow/Keras MLP with BatchNorm, Dropout, horizontal-mirror + jitter augmentation (training split only), and `StandardScaler`.
  - **Dynamic Emergency Words Model (`scripts/train_dynamic_model.py`)**: Conv1D + Bidirectional GRU sequence classifier trained on **30-frame temporal landmark + velocity sequences** (`256` features/frame).
- **Live Camera Recognition**
  - Continuous real-time prediction with **hand-skeleton canvas overlay**.
  - **Multi-frame probability smoothing** + configurable confidence threshold.
  - Displays `UNKNOWN / SIGN NOT RECOGNISED` when confidence is low to prevent false positives.
  - Sentence builder for spelling words letter by letter.
- **Multilingual Text & Speech Output**
  - Browser Web Speech API output for **English, Hindi, Kannada, and Malayalam** with one-click repeat and auto-speak toggle.
- **Complete Multi-Page Web Interface**
  - **Home**, **Live Recognition**, **Gesture Library**, **Recognition History**, **Diagnostics**, and **About Project**.

---

## Dataset Sources & Attributions

| Dataset | License | Purpose | Status |
|---|---|---|---|
| [RealSign ISL Alphabet Dataset](https://github.com/RealSign62/RealSign-Indian-Sign-Language-Dataset) | CC0-1.0 (Public Domain) | A–Z static alphabet model & Gesture Library reference images (4 diverse signers) | Used (Primary) |
| [Emergency ISL Hand Gesture Video Dataset](https://data.mendeley.com/datasets/2vfdm42337/1) (`10.17632/2vfdm42337.1`) | CC BY 4.0 | Dynamic emergency words: `accident`, `call`, `doctor`, `help`, `hot`, `lose`, `pain`, `thief` | Used (Cropped Videos) |
| [Ayesha Hannure ISL Alphabet Dataset](https://github.com/ayesha-hannure/Indian-Sign-Language-dataset) | Apache-2.0 | Optional A–Z supplement (`--include-ayesha`) | Optional |
| [Sign Dictionary ISL Words Video](https://huggingface.co/datasets/suneetpaul/sign-dictionary-isl-words-video) | CC BY-SA 4.0 | ~7.1 GB shards with only ~1 video per gloss (3,077 glosses) | Skipped (insufficient samples/class for supervised training) |

---

## Project Structure

```
min/
├── backend/
│   ├── config.py             # Paths, constants, default thresholds
│   ├── metadata.py           # Verified gesture descriptions & EN/HI/KN/ML translations
│   ├── hand_tracker.py       # 2-hand MediaPipe landmark extraction & normalization
│   ├── predictor.py          # Trained model loader & multi-frame stability smoother
│   └── main.py               # FastAPI server (APIs + serves built React SPA)
├── scripts/
│   ├── download_datasets.py  # Automated dataset downloader & extractor
│   ├── prepare_data.py       # Deduplication, integrity checks, landmark extraction, splits
│   ├── train_static_model.py # Trains & evaluates A–Z static classifier
│   ├── train_dynamic_model.py# Trains & evaluates emergency dynamic sequence model
│   └── test_api.py           # End-to-end API & real-image inference test
├── frontend/                 # React 18 + Vite + Tailwind CSS SPA
├── data/                     # Raw datasets, processed .npz landmarks, library images
├── models/                   # Saved trained models, scalers, labels & metrics JSON
├── requirements.txt
└── README.md
```

---

## Installation & Quick Start (Windows PowerShell)

> The trained models, prepared datasets, and built frontend are saved locally so you do **not** need to re-download or retrain every time you launch the website.

### 1. Launch the Complete Application (Single Command)

From the project root (`c:\Users\USER\Desktop\min`):

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Then open your browser at:

**http://localhost:8000**

---

### 2. Full Setup From Scratch (If Rebuilding on Another Machine)

```powershell
# 1. Create virtual environment & install Python dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Download public ISL datasets automatically
.\.venv\Scripts\python.exe scripts\download_datasets.py

# 3. Prepare data, remove duplicates/corrupted files & extract MediaPipe landmarks
.\.venv\Scripts\python.exe scripts\prepare_data.py

# 4. Train static (A-Z) and dynamic (emergency words) recognition models
.\.venv\Scripts\python.exe scripts\train_static_model.py
.\.venv\Scripts\python.exe scripts\train_dynamic_model.py

# 5. Build frontend production bundle
cd frontend
npm.cmd install
npm.cmd run build
cd ..

# 6. Start the server
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### 3. Optional: Frontend Development Mode (Hot Reload)

Run backend in terminal 1:
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
Run Vite dev server in terminal 2:
```powershell
cd frontend
npm.cmd run dev
```
Open **http://localhost:5173** (API requests to `/api` are automatically proxied to port `8000`).

### 4. Run Automated Verification

With the server running on port 8000:
```powershell
.\.venv\Scripts\python.exe scripts\test_api.py
```

---

## Troubleshooting

- **Camera permission denied**: Click the camera/lock icon in your browser address bar on `http://localhost:8000`, set Camera to **Allow**, and refresh the page.
- **No hand detected**: Ensure good front lighting and keep your entire hand(s) within the camera frame.
- **Wrong/unstable predictions**: Adjust the **Confidence Threshold** and **Multi-Frame Smoothing Window** inside the **Controls** drawer on the Live Recognition page.
- **Regional language audio silent**: Browser Text-to-Speech uses voices installed in your OS/browser (Windows Settings → Time & Language → Speech / Language packs for Hindi, Kannada, Malayalam).
- **PowerShell script policy**: Use `npm.cmd` instead of `npm` if PowerShell blocks `.ps1` scripts.

---

## Known Limitations

- Common everyday words without sufficient labelled public video samples in the downloaded datasets (e.g., `HELLO`, `SORRY`, `THANK YOU`, `PLEASE`, `WATER`, `FOOD`) are not claimed as live-recognized classes.
- Severe backlighting, fast motion blur, or partial occlusion reduces MediaPipe hand tracking quality.
- Recognition accuracy may vary slightly across regional ISL dialects and camera angles.
