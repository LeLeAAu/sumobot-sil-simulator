@echo off
echo ===========================================
echo   KHOI DONG GIAO DIEN THEO DOI MLFLOW UI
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

:: Chay MLflow UI
echo [INFO] Dang khoi chay MLflow UI...
echo [INFO] Truy cap URL: http://localhost:5000 khi may chu khoi dong xong.
if exist "venv\Scripts\mlflow.exe" (
    venv\Scripts\mlflow.exe ui
) else (
    mlflow ui
)

:: Tam dung de xem loi khi chuong trinh tat
pause
