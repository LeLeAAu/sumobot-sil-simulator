@echo off
title SumoBot SIL - Dau voi Pool Dong Co UTC
echo ============================================================
echo   SUMOBOT SIL: TEST VOI POOL DONG CO / DRIVER DOI THU UTC
echo   (Random moi van: 5840-Worm, 32GP+BTS, 32GP+L298N,
echo    JGY370-24V, JGB37-24V, 36GP-Planetary, Speeder-330)
echo ============================================================
echo.
echo   [1] FSM (xe ban)    vs  Dummy (Pool dong co UTC)
echo   [2] PPO (model_best) vs Dummy (Pool dong co UTC)
echo   [3] PPO (model_best) vs FSM   (Pool dong co UTC)
echo   [4] FSM (xe ban)    vs  FSM   (Pool dong co UTC)
echo.
set /p choice=Chon che do [1-4, mac dinh 1]: 
if "%choice%"=="" set choice=1

cd /d "%~dp0"
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
)

set PYTHONPATH=%CD%;%CD%\src\common
set MLFLOW_DISABLE_AGENT_HINT=1

set PY_EXE=python
if exist "venv\Scripts\python.exe" set PY_EXE=venv\Scripts\python.exe

if "%choice%"=="1" (
    %PY_EXE% src\common\cross_play.py --p1-type fsm --p1-arch fsm --p2-type dummy --p2-arch dummy --p2-profile utc_pool --no-mlflow
) else if "%choice%"=="2" (
    %PY_EXE% src\common\cross_play.py --p1-type ai --p1-arch ppo --p1-model auto --p2-type dummy --p2-arch dummy --p2-profile utc_pool --no-mlflow
) else if "%choice%"=="3" (
    %PY_EXE% src\common\cross_play.py --p1-type ai --p1-arch ppo --p1-model auto --p2-type fsm --p2-arch fsm --p2-profile utc_pool --no-mlflow
) else if "%choice%"=="4" (
    %PY_EXE% src\common\cross_play.py --p1-type fsm --p1-arch fsm --p2-type fsm --p2-arch fsm --p2-profile utc_pool --no-mlflow
) else (
    echo [ERROR] Lua chon khong hop le!
)

pause
