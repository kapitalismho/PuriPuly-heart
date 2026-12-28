@echo off
setlocal
cd /d "%~dp0"
set "USERPROFILE=%~dp0profile"
set "LOCALAPPDATA=%USERPROFILE%\Local"
set "APPDATA=%USERPROFILE%\Roaming"
set "PURIPULY_HEART_DATA=%~dp0bin\app\puripuly_heart\data"
set "PURIPULY_TINY_ONLY=1"
set "PURIPULY_HEART_SECRETS_PASSPHRASE="
set "CFG=%LOCALAPPDATA%\puripuly-heart\settings.json"
if not exist "%CFG%" goto failed
if not exist "bin\PuriPulyHeartTinyASRWorker.exe" goto failed
start "" "bin\PuriPulyHeart.exe" --config "%CFG%"
for /l %%i in (1,1,20) do (
  timeout /t 1 /nobreak >nul 2>&1
  "bin\puripuly.exe" --config "%CFG%" app status >nul 2>&1 && goto ready
)
:failed
echo Check the TinyASR profile and binaries.
pause
exit /b 1
:ready
"bin\puripuly.exe" --config "%CFG%" translation set on >nul || goto failed
