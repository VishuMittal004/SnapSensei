# Phase 1 AI Object Recognition System Launcher
Write-Host "🚀 Starting Phase 1 AI Object Recognition System..." -ForegroundColor Green

# Change to script directory
Set-Location $PSScriptRoot

# Activate virtual environment
& ".\venv\Scripts\Activate.ps1"

# Run the application
python phase1_fullscreen.py

# Keep window open
Write-Host "Press any key to exit..." -ForegroundColor Yellow
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
