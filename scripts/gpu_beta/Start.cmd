@echo off
setlocal
"%~dp0runtime\python.exe" -IB -u -m run
exit /b %errorlevel%
