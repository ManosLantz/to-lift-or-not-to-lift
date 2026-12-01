@echo off
rem ================================================================
rem  APP EXPORT - trains the three panel judges (learned rule book,
rem    1D CNN, pose transformer) on EVERY competition and saves them as
rem    JSON for the phone app (app\). About 20 minutes on the GPU:
rem    1. a quick test of the code (1-2 minutes)
rem    2. check: meet vs phone settings, trained without the test
rem       competition (balanced accuracy there, and how many side-view
rem       phone squats each judge calls a no-lift) -> check.md
rem    3. the phone judges (camera-angle augmentation, squat arms
rem       dropped) on every competition
rem  Output: ..\plj_shared\results\app\  (rules.json, transformer.json,
rem    cnn.json, fixtures.json for the JavaScript parity test, check.md)
rem  8_app_export.bat --meet: the plain panel judges instead.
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
echo Training the app's judges for phones: about 20 minutes on the GPU.
echo Progress: ..\plj_shared\logs\8_app_export.log
echo.
call "%PLJ_DATA%\venv\Scripts\activate.bat"
echo 1/2 quick test of the code ...
python -m plj.app_export --smoke --check --phone-x app\test\phone_squats.json --out ..\plj_shared\results\app_smoke %*
if errorlevel 1 goto failed
echo.
echo 2/2 check and the phone judges ...
python -m plj.app_export --check --phone-x app\test\phone_squats.json %*
if errorlevel 1 goto failed
echo.
echo Finished. The judges are in ..\plj_shared\results\app\ (the check: check.md there)
pause
exit /b 0

:failed
echo.
echo STOPPED WITH AN ERROR - see the message above and ..\plj_shared\logs\.
pause
exit /b 1
