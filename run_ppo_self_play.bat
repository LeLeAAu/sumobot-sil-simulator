@echo off
echo ===========================================
echo   HUAN LUYEN ROBOT SUMO PPO SELF-PLAY (AI vs AI)
echo ===========================================

:: Chuyen den dung thu muc chua file .bat
cd /d "%~dp0"

:: Kich hoat moi truong ao venv
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
    echo [OK] Da kich hoat moi truong venv.
) else (
    echo [WARNING] Khong tim thay moi truong venv, se dung Python mac dinh.
)

:: Thiet lap PYTHONPATH de python tim thay cac module trong src/common va root
set PYTHONPATH=%CD%;%CD%\src\common

:: Chay script trainer self-play
echo [INFO] Dang khoi chay trainer_self_play.py...
if exist "venv\Scripts\python.exe" (
    venv\Scripts\python.exe src\agents\PPO\trainer_self_play.py
) else (
    python src\agents\PPO\trainer_self_play.py
)

:: Tam dung de xem loi khi chuong trinh tat
pause
