@echo off
rem ================================================================
rem  APP EXPORT - trains the three panel judges (learned rule book,
rem    1D CNN, pose transformer) on EVERY competition and saves them as
rem    JSON for the phone app (app\). About 5 minutes on the GPU.
rem  Output: ..\plj_shared\results\app\  (rules.json, transformer.json,
rem    cnn.json, fixtures.json for the JavaScript parity test)
rem ================================================================
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"
if not defined PLJ_DATA set "PLJ_DATA=%USERPROFILE%\plj_data"
if exist "%PLJ_DATA%\venv\Scripts\activate.bat" goto run
echo The Python environment is missing. Run 1_setup_and_download.bat first.
pause
exit /b 1

:run
echo Training the app's judges: about 5 minutes on the GPU.
echo Progress: ..\plj_shared\logs\8_app_export.log
echo.
call "%PLJ_DATA%\venv\Scripts\activate.bat"
python -m plj.app_export %*
echo.
if errorlevel 1 (
    echo STOPPED WITH AN ERROR - see the message above and ..\plj_shared\logs\.
) else (
    echo Finished. The judges are in ..\plj_shared\results\app\
)
pause
