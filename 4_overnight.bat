@echo off
rem ================================================================
rem  OVERNIGHT RUN - everything after step 1 in one go:
rem    download the new competition sessions (configs\streams.yaml),
rem    process them (decisions, clips, pose on the GPU), measure every
rem    attempt again with the improved lift finder, extract the CNN
rem    image features of the lifter, then train and evaluate all judges
rem    (rules, boosting, CNN, skeleton transformer, CNN-transformer hybrid).
rem  Takes about 7-8 hours. Keep the laptop plugged in with the lid OPEN.
rem  Safe to re-run: finished work is kept and skipped.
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
echo Overnight run: about 7-8 hours. Keep the laptop plugged in and the lid open.
echo Windows is kept awake while this window is open (the screen may turn off).
echo Progress: ..\plj_shared\overnight.json and ..\plj_shared\logs\
echo.
call "%PLJ_DATA%\venv\Scripts\activate.bat"
python -m plj.overnight %*
echo.
echo Overnight run finished. Results: ..\plj_shared\results\summary.md
pause
exit /b 0
