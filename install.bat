@echo off
REM OK Runtime - Windows Installation Script
REM 
REM Usage: Double-click install.bat or run from command prompt

echo.
echo ============================================================
echo          OK Runtime - Installation Script
echo     Lightweight LLM Inference for Old Laptops
echo ============================================================
echo.

REM Check Python
echo Checking Python installation...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo X Python not found. Please install Python 3.9+ first.
    echo   Download from: https://www.python.org/downloads/
    pause
    exit /b 1
)
echo [OK] Found Python

REM Create virtual environment
echo.
echo Creating virtual environment...
python -m venv venv
call venv\Scripts\activate.bat

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip

REM Install core dependencies
echo.
echo Installing core dependencies...
pip install -r requirements.txt

REM Ask about full dependencies
echo.
set /p INSTALL_FULL="Install full dependencies? (psutil, sentencepiece, rich, flask) [y/N]: "
if /i "%INSTALL_FULL%"=="y" (
    echo Installing full dependencies...
    pip install psutil sentencepiece rich flask matplotlib
)

REM Install OK Runtime in development mode
echo.
echo Installing OK Runtime in development mode...
pip install -e .

REM Verify installation
echo.
echo Verifying installation...
python -c "from ok import OKRuntime, OKConfig; print('[OK] OK Runtime imported successfully')"

REM Show next steps
echo.
echo ============================================================
echo              Installation Complete!
echo ============================================================
echo.
echo Next steps:
echo   1. Activate virtual environment:
echo      venv\Scripts\activate.bat
echo.
echo   2. Download a GGUF model:
echo      pip install huggingface-hub
echo      huggingface-cli download TheBloke/qwen-7B-GGUF qwen-7b.Q4_K_M.gguf
echo.
echo   3. Run inference:
echo      ok run path\to\model.gguf -p "Hello, AI!"
echo.
echo   4. Start API server:
echo      ok serve path\to\model.gguf --port 8000
echo.
echo   5. Run experiments:
echo      ok experiment path\to\model.gguf
echo.
echo Documentation:
echo   README.md          - Full documentation
echo   docs\QUICKSTART.md - Quick start guide
echo   docs\ARCHITECTURE.md - Technical details
echo.
echo Enjoy running large models on your old laptop!
echo.
pause
