@echo off
rem ================================================================
rem  STEP 3 - train every judge (rule books, gradient boosting, 1D CNN,
rem  transformers, referee panels) and evaluate them on the held-out
rem  competition. About 1.5 hours on the GPU: keep the laptop plugged in
rem  with the lid OPEN and close other programs that use the GPU.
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
call "%PLJ_DATA%\venv\Scripts\activate.bat"
echo Training and evaluating every judge: about 1.5 hours. Windows is kept awake while this window is open.
echo.
python -m plj.train_eval %*
echo.
if errorlevel 1 (
    echo STOPPED WITH AN ERROR - see the message above and ..\plj_shared\logs\3_train_eval.log
) else (
    echo Step 3 is done. Results are in ..\plj_shared\results
)
pause
exit /b 0
