@echo off
REM ============================================================
REM  run_all.bat — Sync CSVs from FTP, then generate PDF reports
REM  Double-click this file after a game (or schedule it)
REM ============================================================

cd /d "%~dp0"

echo ============================================
echo  Step 1: Syncing CSVs from FTP server...
echo ============================================
python sync_ftp.py
if errorlevel 1 (
    echo ERROR during sync. Check your FTP credentials in sync_ftp.py
    pause
    exit /b 1
)

echo.
echo ============================================
echo  Step 2: Generating pitcher PDF reports...
echo ============================================
python generate_reports.py
if errorlevel 1 (
    echo ERROR during report generation.
    pause
    exit /b 1
)

echo.
echo ============================================
echo  All done! Reports saved to: reports\
echo ============================================
echo.

REM Open the reports folder automatically
start "" "reports"

pause
