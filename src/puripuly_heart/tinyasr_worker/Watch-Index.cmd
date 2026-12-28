@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -Command "Get-Content -LiteralPath 'profile\Local\puripuly-heart\puripuly_heart.log' -Tail 100 -Wait -Encoding UTF8 | Where-Object { $_ -match '\[Index\]|\[TinyASR\]|\[Recognition\] decoded|\[LlmLatency\] request_end' }"
