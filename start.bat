@echo off
REM AgriSmart AI launcher for Windows.
REM First run: creates .venv, installs packages, rebuilds any missing models. Then starts the app.
setlocal EnableExtensions
cd /d "%~dp0"
title AgriSmart AI

REM --- Running straight from inside the zip? Windows puts those files in a temp folder.
echo "%~dp0" | findstr /i /l /c:"\AppData\Local\Temp\" >nul
if not errorlevel 1 (
  echo.
  echo You are running this from inside the zip file.
  echo Right-click the zip, choose "Extract All...", open the extracted folder,
  echo and double-click start.bat there.
  goto :fail
)
if not exist "requirements.txt" (
  echo Project files are missing. Extract the WHOLE zip and run start.bat from inside the extracted folder.
  goto :fail
)

REM --- Very long folder paths break the TensorFlow install on Windows.
set "HERE=%~dp0"
if "%HERE:~70,1%"=="" goto :path_ok
echo WARNING: this folder path is long:
echo   "%HERE%"
echo If installation fails, move the folder to C:\AgriSmart_AI and run start.bat again.
echo.
:path_ok

REM --- Find Python 3.12 (TensorFlow needs exactly 3.12).
set "PY="
py -3.12 --version >nul 2>&1 && set "PY=py -3.12"
if not defined PY (
  python --version 2>nul | findstr /b /c:"Python 3.12" >nul && set "PY=python"
)
if not defined PY (
  echo Python 3.12 was not found. TensorFlow needs exactly Python 3.12.
  echo.
  echo 1. Download it: https://www.python.org/downloads/release/python-31210/
  echo    ^(choose "Windows installer 64-bit"^)
  echo 2. In the installer, TICK "Add python.exe to PATH", then click Install Now.
  echo 3. Close this window and double-click start.bat again.
  goto :fail
)

REM --- First-time setup (or a previous setup that didn't finish).
if not exist ".venv\.agrismart_installed" (
  echo First-time setup: installing packages. This downloads about 1 GB and can take 5-15 minutes.
  echo Do not close this window.
  if exist ".venv" rmdir /s /q ".venv"
  %PY% -m venv .venv
  if errorlevel 1 (
    echo Could not create the Python environment ^(.venv^).
    goto :fail
  )
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 (
    if exist ".venv" rmdir /s /q ".venv"
    echo.
    echo Package installation failed. Check that:
    echo   - you are connected to the internet
    echo   - you have about 3 GB of free disk space
    echo   - the folder path is short ^(move the folder to C:\AgriSmart_AI if it is deep inside other folders^)
    echo Then run start.bat again.
    goto :fail
  )
  echo done> ".venv\.agrismart_installed"
)

if not exist ".env" if exist ".env.example" copy ".env.example" ".env" >nul

if not exist "models\crop_model.joblib" (
  ".venv\Scripts\python.exe" scripts\train_crop.py
  if errorlevel 1 ( echo Could not train the crop model. & goto :fail )
)
if not exist "models\disease_model.keras" (
  if not exist "data\raw\plantvillage" ".venv\Scripts\python.exe" scripts\download_data.py
  ".venv\Scripts\python.exe" scripts\train_disease.py --backbone EfficientNetB0
  if errorlevel 1 ( echo Could not train the disease model. & goto :fail )
) else if not exist "models\leaf_reference.npy" (
  ".venv\Scripts\python.exe" scripts\build_leaf_reference.py
)

REM --- Pick a free port (8501 may be taken by an already-open copy of the app).
set "PORT="
for /f %%p in ('.venv\Scripts\python.exe scripts\find_port.py 2^>nul') do set "PORT=%%p"
if not defined PORT set "PORT=8501"
if not "%PORT%"=="8501" echo Port 8501 is busy ^(is the app already open?^), using port %PORT% instead.

echo.
echo Starting AgriSmart AI at http://localhost:%PORT%
echo Your browser should open by itself. Keep this window open while you use the app.
echo Close this window to stop the app.
echo.
".venv\Scripts\python.exe" -m streamlit run app\streamlit_app.py --server.port %PORT%
echo.
echo The app has stopped.
pause
exit /b 0

:fail
echo.
pause
exit /b 1
