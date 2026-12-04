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
if /I "%~1"=="bench-pair-cpu" goto bench_pair_cpu
if /I "%~1"=="bench-pair-gpu" goto bench_pair_gpu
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
build\Release\cg_particle_preview.exe %2 %3 %4
goto exit

:bench_flow
build\Release\cg_particle_preview.exe --benchmark %2 %3 %4 "%~5" %6 %7 %8 %9
goto exit

:bench_visible
build\Release\cg_particle_preview.exe --benchmark-visible %2 %3 %4 "%~5" %6 %7 %8 %9
goto exit

:bench_preview
build\Release\cg_particle_preview.exe --benchmark-preview %2 %3 "%~4" %5 %6 %7
goto exit

:bench_cpu
build\Release\cg_cpu_flip_benchmark.exe %2 %3 %4 "%~5" %6 %7 %8
goto exit

:bench_pair_cpu
if "%~5"=="" goto usage
if "%~6"=="" goto usage
build\Release\cg_cpu_flip_benchmark.exe %2 %3 %4 "%~5-standard.csv" %6 %7 standard
if errorlevel 1 goto exit
build\Release\cg_cpu_flip_benchmark.exe %2 %3 %4 "%~5-stflip.csv" %6 %7 st-flip
goto exit

:bench_pair_gpu
if "%~5"=="" goto usage
set "GRID=%~6"
set "JACOBI=%~7"
set "REPEATS=%~8"
if "%GRID%"=="" set "GRID=24"
if "%JACOBI%"=="" set "JACOBI=40"
if "%REPEATS%"=="" set "REPEATS=3"
python tools\run_gpu_pair.py --particles %2 --steps %3 --target-cfl %4 --tag "%~5" --experiment "%~5" --grid %GRID% --jacobi %JACOBI% --repeats %REPEATS%
goto exit

:usage
echo Usage:
echo   make.bat build
echo   make.bat test
echo   make.bat preview [particle-count] [grid-resolution] [surface^|particles]
echo   make.bat bench-flow ^<particles^> ^<steps^> ^<target-cfl^> ^<csv^> [grid] [jacobi-iterations] [method] [surface^|particles]
echo   make.bat bench-visible ^<particles^> ^<steps^> ^<target-cfl^> ^<csv^> [grid] [jacobi-iterations] [method] [surface^|particles]
echo   make.bat bench-preview ^<particles^> ^<frames^> ^<csv^> [grid] [method] [surface^|particles]
echo   make.bat bench-cpu ^<particles^> ^<steps^> ^<target-cfl^> ^<csv^> [grid] [jacobi-iterations] [standard^|st-flip]
echo   make.bat bench-pair-cpu ^<particles^> ^<steps^> ^<target-cfl^> ^<csv-base^> [grid] [jacobi-iterations]
echo   make.bat bench-pair-gpu ^<particles^> ^<steps^> ^<target-cfl^> ^<tag^> [grid] [jacobi-iterations] [repeats]
echo     (writes results\^<date^>_^<tag^>\raw\ and manifest.json)
echo Grid resolution can be 24, 32, or 40.
if not defined RESULT set "RESULT=2"
goto exit

:exit
if not defined RESULT set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%
