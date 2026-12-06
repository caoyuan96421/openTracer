@echo off
rem openTracer launcher. On first start it creates a Python environment in .venv and
rem installs the requirements; then it opens the GUI.  Any arguments are passed to the
rem command-line interface instead (see README.md), e.g.
rem   openTracer.bat --stack PMMA:100,Si:700000 --kv 50 -n 1000000 --z 45 -o out.lpsf
setlocal
cd /d "%~dp0"
if not exist ".venv\.installed" (
    echo Setting up the Python environment ^(first start only^)...
    if not exist ".venv\Scripts\python.exe" (
        where py >nul 2>nul && (py -3 -m venv .venv) || (python -m venv .venv)
    )
    if not exist ".venv\Scripts\python.exe" (
        echo Could not create the environment. Install Python 3.10 or newer from python.org.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || (pause & exit /b 1)
    echo ok> ".venv\.installed"
)
if "%~1"=="" (
    start "" ".venv\Scripts\pythonw.exe" -m opentracer
) else (
    ".venv\Scripts\python.exe" -m opentracer %*
)
