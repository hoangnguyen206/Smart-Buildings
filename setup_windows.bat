@echo off
REM ==========================================================================
REM  Cai dat moi truong cho Smart Buildings tren Windows (dung Anaconda/conda)
REM  Cach dung: mo "Anaconda Prompt", cd toi thu muc repo, chay: setup_windows.bat
REM  (hoac double-click neu conda da co trong PATH)
REM ==========================================================================
setlocal
cd /d "%~dp0"

where conda >nul 2>nul
if errorlevel 1 (
    echo [LOI] Khong tim thay conda. Hay mo "Anaconda Prompt" roi chay lai file nay.
    pause
    exit /b 1
)

echo [1/3] Tao hoac cap nhat moi truong conda "smart-buildings" (Python 3.12)...
call conda env list | findstr /b /c:"smart-buildings " >nul
if errorlevel 1 (
    call conda env create -f environment.yml
) else (
    call conda env update -n smart-buildings -f environment.yml
)
if errorlevel 1 goto :error

call conda activate smart-buildings
if errorlevel 1 goto :error

echo [2/3] Kiem tra phien ban thu vien (mong doi: numpy 2.0.2, numba 0.60.0)...
python -c "import numpy, numba, gymnasium; print('numpy', numpy.__version__, '| numba', numba.__version__, '| gymnasium', gymnasium.__version__)"
if errorlevel 1 goto :error

echo [3/3] Chay thu 1 ngay mo phong (pid_water, building_train_1, atlanta_2)...
python -m smart_buildings.evaluate --policies pid_water --buildings building_train_1 --weathers atlanta_2 --steps 288
if errorlevel 1 goto :error

echo.
echo XONG. Lan sau chi can: conda activate smart-buildings
pause
exit /b 0

:error
echo.
echo [LOI] Cai dat that bai. Xem thong bao loi o tren, hoac doc SETUP_TEAM.md.
pause
exit /b 1
