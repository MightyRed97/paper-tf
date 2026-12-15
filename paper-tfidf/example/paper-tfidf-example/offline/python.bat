@echo off
rem The Python of the kit, run in the example folder, for example:
rem   offline\python.bat -m collector stats
rem   offline\python.bat -m experiments.run_seed 104
pushd "%~dp0.."
"%~dp0python\python.exe" -s %*
set code=%errorlevel%
popd
exit /b %code%
