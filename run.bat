@echo off
:: Starts Latch and opens it in the browser. Anything after run.bat is passed on, such as --port 8090
cd /d "%~dp0"
if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat
:: Settings of this computer only, such as LATCH_KEYS_FILE. The state folder is not in git.
if exist state\local.cmd call state\local.cmd
python app.py %*
if errorlevel 1 pause
