@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist "benchmark\win-x64\bench.exe" (
  echo Cannot find bench.exe. Check the full checkout or see benchmark\README.md.
  popd
  exit /b 2
)
rem Explicit --jobs comes last and overrides the local default.
set "defaults="
if exist "local\benchmark-jobs.txt" (
  for /f %%J in ('findstr /r /x "[1-9] [12][0-9] 3[0-2]" local\benchmark-jobs.txt') do set "defaults=--jobs %%J"
)
"benchmark\win-x64\bench.exe" %defaults% %*
set "rc=%errorlevel%"
popd
exit /b %rc%
