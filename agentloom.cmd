@echo off
rem Run AgentLoom from a checkout on Windows when Python 3.10+ is on PATH.
rem From the repository root:  agentloom.cmd --help
setlocal
set "PYTHONPATH=%~dp0;%PYTHONPATH%"
python -m agentloom %*
exit /b %ERRORLEVEL%
