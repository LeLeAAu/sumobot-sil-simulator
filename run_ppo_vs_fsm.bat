@echo off
echo ====================================================
echo   SUMOBOT SIL: PPO (MOI NHAT) vs FSM (CHI XEM UI)
echo   Che do Inference-only (KHONG luu du lieu train)
echo ====================================================

:: Chuyen den dung thu muc chua file .bat
cd /d "%~dp0"

:: Kich hoat moi truong ao venv
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
    echo [OK] Da kich hoat moi truong venv.
) else (
    echo [WARNING] Khong tim thay moi truong venv, se dung Python mac dinh.
)

:: Thiet lap PYTHONPATH
set PYTHONPATH=%CD%;%CD%\src\common
set MLFLOW_DISABLE_AGENT_HINT=1

:: Chay giao dien Pygame: R1 = PPO moi nhat (auto), R2 = FSM cua ban
:: Dung --equal-hw de ca 2 chay chung khung xe CAD thuc te (xoa --equal-hw neu muon test ROBOT_2_STATS)
echo [INFO] Dang khoi chay tran dau PPO vs FSM...
if exist "venv\Scripts\python.exe" (
    venv\Scripts\python.exe src\common\cross_play.py --p1-type ai --p1-arch ppo --p1-model auto --p2-type fsm --p2-arch fsm --equal-hw --no-mlflow
) else (
    python src\common\cross_play.py --p1-type ai --p1-arch ppo --p1-model auto --p2-type fsm --p2-arch fsm --equal-hw --no-mlflow
)

pause
