# AI Vision Assistant (Phase 1)

A real-time computer vision assistant that detects objects with YOLOv8, lets you lock a target, fetches concise AI descriptions, and interacts via Text-to-Speech (TTS) and Voice Q&A. Built with OpenCV, Ultralytics YOLO, PyTorch, SpeechRecognition, and pyttsx3. API integration is via OpenRouter.

---

## Features
- Real-time detection with YOLOv8 (GPU-accelerated when available)
- Lock a target and cycle information panels
- AI-generated descriptions per object (cached)
- Text-to-Speech for descriptions on demand
- Voice Q&A: press M to ask about the locked object and get a 1–2 sentence reply
- Robust fallbacks and error handling

---

## Project Structure
```
minor ist phase updated/
├─ phase1_fullscreen.py          # Main full-screen CV app (YOLO + UI + TTS + Voice Q&A)
├─ welcome_screen.py             # Optional Tkinter launcher + chat surface
├─ run_phase1.ps1                # PowerShell launcher (activates venv and runs)
├─ run_phase1.bat                # Windows batch launcher
├─ phase1_requirements.txt       # Python dependencies
├─ phase1_knowledge_base.json    # Object info knowledge base
├─ yolov8n.pt                    # YOLOv8 model weights (n variant)
├─ openrouter_key.txt            # (Optional) keep your key here; code uses inline var by default
├─ dataset/                      # Sample data (if present)
├─ analysis_results/             # Analytics outputs
├─ create_analytics_db.py        # Helper for analytics DB
├─ analyze_datasets.py           # Dataset analytics
├─ detection_analytics.db        # SQLite DB (if created)
└─ venv/                         # Virtual environment (do not commit)
```

---

## Prerequisites
- Windows 10/11
- Python 3.10+ (recommended)
- Optional: NVIDIA GPU + CUDA for acceleration
- Microphone for voice input (Windows audio configured)

---

## Installation
1. Open a terminal in the project folder.
2. Create and activate a virtual environment:
   - PowerShell
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
   - CMD
     ```bat
     python -m venv venv
     .\venv\Scripts\activate.bat
     ```
3. Install dependencies:
   ```bash
   pip install -r phase1_requirements.txt
   ```
4. Install audio deps if needed (for microphone):
   - PyAudio wheels (recommended for Windows):
     ```bash
     pip install pipwin
     pipwin install pyaudio
     ```

---

## API Setup (OpenRouter)
The app uses OpenRouter for AI descriptions and voice answers.
- API key is currently set inline in code for quick start.
- Update it in both files as needed:
  - `phase1_fullscreen.py` → `self.api_key = "sk-or-..."`
  - `welcome_screen.py` → `self.api_key = "sk-or-..."`
- Headers used:
  - `Authorization: Bearer <key>`
  - `HTTP-Referer: https://github.com/yourusername/ai-vision-assistant`
  - `X-Title: AI Vision Assistant`
- Tip: Never commit real keys. Prefer environment variables or a local file (e.g., `openrouter_key.txt`) and load from it.

---

## Running
- PowerShell (recommended):
  ```powershell
  .\run_phase1.ps1
  ```
- Batch:
  ```bat
  run_phase1.bat
  ```
- Direct:
  ```bash
  python phase1_fullscreen.py
  ```

---

## Controls (phase1_fullscreen)
- L – Lock & Cycle Target
- I – Cycle Info (if a target is locked)
- T – Speak description (TTS)
- M – Ask about object (Voice Q&A)
- X – Clear target
- Q – Quit

Visual overlays display detections, the locked target, and an info panel. When listening (M), a “LISTENING…” indicator appears.

---

## How It Works
- Detection: Ultralytics YOLOv8 runs on webcam frames (GPU when available; CPU fallback).
- Locking: Press L to lock the current best target; cycling is automatic or via I.
- AI Descriptions: The app fetches a concise description from OpenRouter and caches it by `class_name + language`.
- TTS: Press T to hear the description. The TTS engine is reset before each speak for stability.
- Voice Q&A: Press M, speak a question about the locked object, the app sends it with context to the AI, and speaks a 1–2 sentence answer. The TTS engine is reset before listening and before speaking for reliability.

---

## Configuration Notes
- Model weights: defaults to `yolov8n.pt` (ships alongside). You can drop in `yolov8s.pt` or `yolov8l.pt`.
- Device selection: Prefers CUDA if available; otherwise falls back to CPU.
- Language: UI defaults to English in this phase.
- Knowledge base: `phase1_knowledge_base.json` augments on-screen info and prompts.

---

## Troubleshooting
- OpenRouter 429 / timeouts:
  - Try again; free tiers can be rate-limited. Ensure headers and key are correct.
  - Consider increasing timeout slightly or adding retry logic.
- TTS “run loop already started” or choppy speech:
  - The app now resets the TTS engine before every T and M press to ensure a clean state.
- Microphone not detected:
  - Install PyAudio via `pipwin install pyaudio` and check Windows microphone permissions.
- GPU not used:
  - Ensure NVIDIA drivers + CUDA toolkit; otherwise CPU mode will be used.

---

## Key Files
- `phase1_fullscreen.py` – full application loop, detection, drawing, locking, TTS, voice Q&A, OpenRouter calls, caching.
- `welcome_screen.py` – Tkinter launcher with a simple chat surface (optional entry point).
- `phase1_knowledge_base.json` – supplemental info for classes.
- `phase1_requirements.txt` – dependencies for this phase.

---

## Development Notes
- Python formatting/testing tools listed in requirements (black, flake8, pytest) are optional for this phase.
- Avoid committing `venv/` or real API keys.

---

## License
Add your preferred license (e.g., MIT) here.

---

## Acknowledgements
- Ultralytics YOLOv8
- OpenRouter
- OpenCV, PyTorch, numpy
- SpeechRecognition, pyttsx3
