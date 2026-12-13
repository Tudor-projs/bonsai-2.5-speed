@echo off
rem Double-click start: a small menu asks for the mode (normal / handover / custom). Options can also be given here, e.g.
rem   start_bonsai.cmd normal      start_bonsai.cmd nvidia      start_bonsai.cmd custom --recap-at 20000 -- -c 98304
py -3 "%~dp0bonsai.py" %*
if errorlevel 1 pause
