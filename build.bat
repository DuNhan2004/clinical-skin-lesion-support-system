@echo off
setlocal
cd /d "%~dp0"

echo Building Clinical Lesion Analysis System...
python -m PyInstaller --clean --noconfirm LesionAnalysisApp.spec
if errorlevel 1 (
    echo Build failed.
    exit /b 1
)

echo Build complete: dist\LesionAnalysisApp
endlocal
