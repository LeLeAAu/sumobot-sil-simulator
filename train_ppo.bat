@echo off
title SumoBot SIL - Train PPO
echo ====================================================
echo   SUMOBOT SIL - HUAN LUYEN AI (CURRICULUM PPO)
echo   Stage 0: RealDummy  -^>  Stage 1: Dummy 50%%
echo   Stage 2: Dummy 100%% -^>  Stage 3: Mixed FSM + Dummy
echo ====================================================
echo   [TU DONG LUU - AN TOAN KHI MAT DIEN / CRASH]:
echo     - Moi 10 episodes : luu model_temp.pt + optimizer
echo                         + curriculum_state.json
echo     - Khi pha ky luc  : luu model_best.pt
echo     - Moi 500 episodes: luu ban sao model_ep500.pt...
echo.
echo   [CACH TAT KHONG MAT DU LIEU]:
echo     - Nhan Ctrl + C trong cua so nay (hoac dong [X]
echo       cua so Pygame neu dang chay che do [2]).
echo     - Doi dong "[INFO] Da luu model tai: ..." roi moi dong.
echo     - KHONG bam nut [X] tat thang cua so den (cmd)!
echo ====================================================
echo.
echo   [1] Tiep tuc train (Headless - NHANH NHAT) [Mac dinh]
echo   [2] Tiep tuc train (Co giao dien UI Pygame - cham hon)
echo   [3] Train lai tu dau (Headless, --fresh)
echo   [4] Train Self-Play (AI vs AI)
echo   [5] Fine-tune Stage 3 voi Pool dong co UTC (7 loai motor/driver)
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
    echo [INFO] Tiep tuc train Curriculum PPO ^(Headless^)...
    echo [TIP] Nhan Ctrl+C bat cu luc nao de dung va tu dong luu checkpoint.
    "%PY%" -u src\agents\PPO\trainer.py
) else if "%choice%"=="2" (
    echo [INFO] Tiep tuc train Curriculum PPO ^(Co UI^)...
    echo [TIP] Dong cua so Pygame hoac nhan Ctrl+C de dung va luu checkpoint.
    "%PY%" -u src\agents\PPO\trainer.py --render
) else if "%choice%"=="3" (
    echo [INFO] Train MOI HOAN TOAN Curriculum PPO ^(Headless, --fresh^)...
    echo [TIP] Nhan Ctrl+C bat cu luc nao de dung va tu dong luu checkpoint.
    "%PY%" -u src\agents\PPO\trainer.py --fresh
) else if "%choice%"=="4" (
    echo [INFO] Train PPO Self-Play ^(AI vs AI^)...
    echo [TIP] Nhan Ctrl+C bat cu luc nao de dung va tu dong luu checkpoint.
    "%PY%" -u src\agents\PPO\trainer_self_play.py
) else if "%choice%"=="5" (
    echo [INFO] Fine-tune Stage 3 voi Pool 7 dong co/driver UTC ^(Headless^)...
    echo [TIP] Nhan Ctrl+C bat cu luc nao de dung va tu dong luu checkpoint.
    "%PY%" -u src\agents\PPO\trainer.py --stage 3 --init-from models/checkpoints/PPO/model_best.pt --utc-pool --lr 3e-5 --max-std 0.15 --entropy-coef 0.0005
) else (
    echo [ERROR] Lua chon khong hop le: %choice%
)

echo.
pause
