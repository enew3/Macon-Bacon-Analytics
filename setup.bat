@echo off
REM ============================================================
REM  setup.bat — install Python dependencies
REM  Run this ONCE before using the pipeline
REM ============================================================

echo Installing required Python packages...
pip install pandas numpy matplotlib reportlab

echo.
echo If your FTP server uses SFTP (port 22), also run:
echo   pip install paramiko
echo.
echo Setup complete!
pause
