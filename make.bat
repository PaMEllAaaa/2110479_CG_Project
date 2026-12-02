@echo off
setlocal
pushd "%~dp0"
set "RESULT="

if /I "%~1"=="help" set "RESULT=0"
if /I "%~1"=="build" goto build
if /I "%~1"=="test" goto test
if /I "%~1"=="preview" goto preview
if /I "%~1"=="bench-flow" goto bench_flow
if /I "%~1"=="bench-visible" goto bench_visible
if /I "%~1"=="bench-preview" goto bench_preview
if /I "%~1"=="bench-cpu" goto bench_cpu
if /I "%~1"=="help" goto usage
if "%~1"=="" goto usage
goto usage

:build
cmake -S . -B build
if errorlevel 1 goto exit
cmake --build build --config Release
goto exit

:test
python -m unittest discover -s tests -v
goto exit

:preview
build\Release\cg_particle_preview.exe %2 %3
goto exit

:bench_flow
build\Release\cg_particle_preview.exe --benchmark %2 %3 %4 "%~5" %6 %7
goto exit

:bench_visible
build\Release\cg_particle_preview.exe --benchmark-visible %2 %3 %4 "%~5" %6 %7
goto exit

:bench_preview
build\Release\cg_particle_preview.exe --benchmark-preview %2 %3 "%~4" %5
goto exit

:bench_cpu
build\Release\cg_cpu_flip_benchmark.exe %2 %3 %4 "%~5" %6 %7
goto exit

:usage
echo Usage:
echo   make.bat build
echo   make.bat test
echo   make.bat preview [particle-count] [grid-resolution]
echo   make.bat bench-flow ^<particles^> ^<steps^> ^<target-cfl^> ^<csv^> [grid] [jacobi-iterations]
echo   make.bat bench-visible ^<particles^> ^<steps^> ^<target-cfl^> ^<csv^> [grid] [jacobi-iterations]
echo   make.bat bench-preview ^<particles^> ^<frames^> ^<csv^> [grid]
echo   make.bat bench-cpu ^<particles^> ^<steps^> ^<target-cfl^> ^<csv^> [grid] [jacobi-iterations]
echo Grid resolution can be 24, 32, or 40.
if not defined RESULT set "RESULT=2"
goto exit

:exit
if not defined RESULT set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%
