@echo off
rem Build the native Tier-2 helper (ej2k_t2.dll) with MSVC into the package folder.
if not defined VCVARS set "VCVARS=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
call "%VCVARS%" >nul
cd /d %~dp0\..\native
cl /nologo /O2 /LD /EHsc /W3 ej2k_t2.cpp /Fe:..\src\exact_gpu_jpeg2000\ej2k_t2.dll /link /NOLOGO
if errorlevel 1 exit /b 1
del ej2k_t2.obj ..\src\exact_gpu_jpeg2000\ej2k_t2.exp ..\src\exact_gpu_jpeg2000\ej2k_t2.lib 2>nul
exit /b 0
