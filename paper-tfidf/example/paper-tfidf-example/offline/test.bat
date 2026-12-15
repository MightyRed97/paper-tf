@echo off
rem The test suite of the example (about four minutes).
pushd "%~dp0.."
"%~dp0python\python.exe" -s -m unittest discover tests -v
popd
pause
