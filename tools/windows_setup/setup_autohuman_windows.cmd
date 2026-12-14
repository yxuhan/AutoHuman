@echo off
setlocal
set "ahPowerShell=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if exist "%SystemRoot%\Sysnative\WindowsPowerShell\v1.0\powershell.exe" set "ahPowerShell=%SystemRoot%\Sysnative\WindowsPowerShell\v1.0\powershell.exe"
"%ahPowerShell%" -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup_autohuman_windows.ps1" %*
set "ahSetupExitCode=%errorlevel%"
if not "%~1"=="" goto :done
echo.
echo Press any key to close this window . . .
pause >nul
:done
exit /b %ahSetupExitCode%
