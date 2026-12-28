@echo off
title SumoBot SIL - Train PPO vs Dummy
echo ====================================================
echo   SUMOBOT SIL - TRAIN PPO vs DUMMY AGENT
echo   (Bo qua RealDummy, dau thang voi Dummy di chuyen)
echo ====================================================
echo   [TU DONG LUU - AN TOAN KHI MAT DIEN / CRASH]:
echo     - Moi 10 episodes : luu model_temp.pt + optimizer
echo                         + curriculum_state.json
echo     - Khi pha ky luc  : luu model_best.pt
echo     - Moi 500 episodes: luu ban sao model_ep500.pt...
echo.
echo   [CACH TAT KHONG MAT DU LIEU]:
echo     - Nhan Ctrl + C trong cua so nay (hoac dong [X]
echo       cua so Pygame neu dang bat UI).
echo     - Doi dong "[INFO] Da luu model tai: ..." roi moi dong.
echo     - KHONG bam nut [X] tat thang cua so den (cmd)!
echo ====================================================
echo.
echo   [1] Train voi Dummy 50%% -^> tu len Dummy 100%% (Headless) [Mac dinh]
echo   [2] Train co dinh CHI voi Dummy 80-100%% (Headless, --lock-stage)
echo   [3] Train voi Dummy 80-100%% -^> tu len FSM (Headless)
echo   [4] Train co dinh voi Dummy 80-100%% (Co UI Pygame - cham hon)
echo   [5] Train lai tu dau voi Dummy 50%% (--fresh, bo checkpoint cu)
echo.
set "choice=1"
set /p choice="Chon che do (1-5, Enter = 1): "

:: Chuyen den dung thu muc chua file .bat
cd /d "%~dp0"

:: Kich hoat moi truong ao venv
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
    echo [OK] Da kich hoat moi truong venv.
) else (
    echo [WARNING] Khong tim thay venv, se dung Python mac dinh.
)

:: Thiet lap PYTHONPATH va tat thong bao thua cua MLflow
set PYTHONPATH=%CD%;%CD%\src\common
set MLFLOW_DISABLE_AGENT_HINT=1

set "PY=python"
if exist "venv\Scripts\python.exe" set "PY=venv\Scripts\python.exe"

echo.
if "%choice%"=="1" (
    echo [INFO] Train PPO vs Dummy 50%% ^(Stage 1 -^> tu len Stage 2/3, Headless^)...
    "%PY%" -u src\agents\PPO\trainer.py --stage 1
) else if "%choice%"=="2" (
    echo [INFO] Train PPO co dinh voi Dummy 80-100%% ^(Stage 2, --lock-stage, Headless^)...
    "%PY%" -u src\agents\PPO\trainer.py --stage 2 --lock-stage
) else if "%choice%"=="3" (
    echo [INFO] Train PPO vs Dummy 80-100%% ^(Stage 2 -^> tu len Stage 3 FSM, Headless^)...
    "%PY%" -u src\agents\PPO\trainer.py --stage 2
) else if "%choice%"=="4" (
    echo [INFO] Train PPO co dinh voi Dummy 80-100%% ^(Stage 2, --lock-stage, Co UI^)...
    "%PY%" -u src\agents\PPO\trainer.py --stage 2 --lock-stage --render
) else if "%choice%"=="5" (
    echo [INFO] Train MOI HOAN TOAN PPO vs Dummy 50%% ^(Stage 1, --fresh, Headless^)...
    "%PY%" -u src\agents\PPO\trainer.py --stage 1 --fresh
) else (
    echo [ERROR] Lua chon khong hop le: %choice%
)

echo.
pause
