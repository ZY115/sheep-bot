@echo off
call "%~dp0benchmark.cmd"
set "rc=%errorlevel%"
pause
exit /b %rc%
