@echo off
setlocal
"%~dp0runtime\python.exe" -IB -u -m run --cleanup
exit /b %errorlevel%
