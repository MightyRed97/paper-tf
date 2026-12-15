@echo off
rem A replayed collection of the paper's reported stream in the console (http://127.0.0.1:8000/).
rem The first start builds it in data\ (about two minutes). Ctrl+C stops the server.
pushd "%~dp0.."
"%~dp0python\python.exe" -s -m collector demo --open %*
popd
pause
