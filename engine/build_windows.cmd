@echo off
rem Build the engine on Windows (run from anywhere; builds inside this folder).
rem AMD (RX 9070, gfx1201): two builds - build_srv: MSVC -> ggml-base, llama, llama-server, tools; build_hip: ROCm 7.2 clang -> ggml, ggml-cpu, ggml-hip;
rem   bin = build_srv\bin + the three clang DLLs.   NVIDIA (sm_120, CUDA 13): build_cuda -> bin_nv
rem Needs: Visual Studio 2022 (C++), CMake + Ninja, ROCm 7.2 for Windows (HIP SDK) at the default path.
rem Usage: build_windows.cmd [srv|hip|bin|nv]   (no argument = srv + hip + bin)
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d "%~dp0"
set COMMON=-G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_BMI2=ON -DGGML_SSE42=ON -DGGML_CUDA_FA=ON "-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16" -DGGML_HIP_GRAPHS=ON -DGGML_HIP_MMQ_MFMA=ON -DGGML_HIP_NO_VMM=ON -DLLAMA_SUBPROCESS=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DCMAKE_MAKE_PROGRAM=C:/msys64/mingw64/bin/ninja.exe
if "%1"=="hip" goto hip
if "%1"=="bin" goto bin
if "%1"=="nv" goto nv
cmake -S . -B build_srv %COMMON% -DGGML_HIP=OFF -DLLAMA_BUILD_SERVER=ON -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl || goto fail
cmake --build build_srv --target llama-server llama-bench llama-perplexity llama-batched-bench -j 10 || goto fail
if "%1"=="srv" goto ok
:hip
cmake -S . -B build_hip %COMMON% -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201 -DGPU_TARGETS=gfx1201 -DGGML_FMA=ON -DGGML_F16C=ON -DLLAMA_BUILD_SERVER=OFF "-DCMAKE_C_COMPILER=C:/Program Files/AMD/ROCm/7.2/bin/clang.exe" "-DCMAKE_CXX_COMPILER=C:/Program Files/AMD/ROCm/7.2/bin/clang++.exe" "-DCMAKE_PREFIX_PATH=C:/Program Files/AMD/ROCm/7.2" || goto fail
cmake --build build_hip --target ggml-hip ggml ggml-cpu -j 10 || goto fail
if "%1"=="hip" goto ok
:bin
if not exist bin mkdir bin
robocopy build_srv\bin bin /E /NFL /NDL /NJH /NJS /NP >nul
for %%f in (ggml.dll ggml-cpu.dll ggml-hip.dll) do copy /y build_hip\bin\%%f bin\%%f >nul || goto fail
goto ok
:nv
cmake -S . -B build_cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_BMI2=ON -DGGML_SSE42=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 "-DCMAKE_CUDA_COMPILER=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3/bin/nvcc.exe" -DGGML_CUDA_FA=ON -DLLAMA_SUBPROCESS=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_SERVER=ON -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl -DCMAKE_MAKE_PROGRAM=C:/msys64/mingw64/bin/ninja.exe || goto fail
cmake --build build_cuda --target llama-server llama-bench -j 8 -- -k 0 || goto fail
robocopy build_cuda\bin bin_nv /E /NFL /NDL /NJH /NJS /NP >nul
goto ok
:ok
echo BUILD_EXIT 0
exit /b 0
:fail
echo BUILD_EXIT 1
exit /b 1
