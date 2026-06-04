@echo off
echo ===========================================
echo   KHOI DONG GIA LAP SUMO ROBOT CROSS-PLAY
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

:: Thiet lap PYTHONPATH de python tim thay cac module
set PYTHONPATH=%CD%;%CD%\src\common

:: Chay script
echo [INFO] Dang khoi chay cross_play.py...
if exist "venv\Scripts\python.exe" (
    venv\Scripts\python.exe src\common\cross_play.py
) else (
    python src\common\cross_play.py
)

:: Tam dung de xem loi (neu co) khi chuong trinh tat
pause
