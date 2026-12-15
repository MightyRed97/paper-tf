@echo off
rem The sample website of examples\site on http://127.0.0.1:8765/, for trying the connectors.
pushd "%~dp0.."
"%~dp0python\python.exe" -s -m collector demo-site %*
popd
pause
