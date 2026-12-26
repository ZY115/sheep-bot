@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist "benchmark\win-x64\bench.exe" (
  echo Cannot find bench.exe. Check the full checkout or see benchmark\README.md.
  popd
  exit /b 2
)
"benchmark\win-x64\bench.exe" %*
set "rc=%errorlevel%"
popd
exit /b %rc%
