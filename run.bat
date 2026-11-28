@echo off
:: Change to the script's directory
cd /d "%~dp0"

:: Optional: activate virtual environment if it exists
if exist venv\Scripts\activate.bat (
    call venv\Scripts\activate.bat
)

:: Run the Flask app (forwarding any CLI arguments)
python app.py %*
