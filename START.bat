@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto check
for %%V in (3.11 3.12) do (
  py -%%V -c "import struct; assert struct.calcsize('P')==8" >nul 2>&1 && (
    py -%%V -m venv .venv || goto failed
    goto check
  )
)
python -c "import sys,struct; assert (3,11) <= sys.version_info[:2] <= (3,12) and struct.calcsize('P')==8" || goto missing
python -m venv .venv || goto failed
:check
echo Checking MedScan Vision packages...
"%PY%" -c "import tensorflow as tf, keras, rapidocr_onnxruntime, fastapi, uvicorn, multipart, sklearn, PIL; assert tf.__version__=='2.18.0' and keras.__version__=='3.8.0'" >nul 2>&1 && goto run
echo First-time setup downloads TensorFlow and OCR packages. Please let it finish.
"%PY%" -m pip install --timeout 120 --retries 5 -r requirements.txt || goto failed
"%PY%" -c "import tensorflow,keras,rapidocr_onnxruntime" || goto failed
:run
echo Starting local dashboard...
"%PY%" app.py || goto failed
exit /b 0
:missing
echo Install 64-bit Python 3.11 or 3.12 and enable the Python launcher.
:failed
echo See README.md for setup help. Try a short path like C:\Projects\MedScanVision.
pause
exit /b 1
