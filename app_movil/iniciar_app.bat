@echo off
cd /d "%~dp0"
echo Iniciando Inspector RETIE en http://localhost:8000
echo (deje esta ventana abierta mientras usa la app)
start "" http://localhost:8000
python -m http.server 8000 2>nul || py -m http.server 8000
pause
