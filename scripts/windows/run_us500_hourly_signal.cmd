@echo off
setlocal enabledelayedexpansion

cd /d C:\Users\zuoho\code\abu_free
if not exist logs mkdir logs

for /f %%i in ('powershell -NoProfile -Command "(Get-Date).ToString(\"yyyyMMdd_HHmmss\")"') do set TS=%%i
set LOG=logs\us500_hourly_signal_!TS!.log

echo [%date% %time%] starting us500 hourly signal pipeline > "!LOG!"
.venv\Scripts\python.exe scripts\run_us500_hourly_signal.py --post >> "!LOG!" 2>&1
set EXIT_CODE=!ERRORLEVEL!
echo [%date% %time%] finished us500 hourly signal pipeline exit_code=!EXIT_CODE! >> "!LOG!"

exit /b !EXIT_CODE!
