@echo off
echo Starting Phase 1 AI Object Recognition System...
cd /d "%~dp0"
call venv\Scripts\activate
python phase1_fullscreen.py
pause
