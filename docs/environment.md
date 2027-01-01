# Environment — recorded state and bootstrap

Recorded 2026-12-31 on the development machine. Re-run the probes at the start of a new milestone
and update this file when anything changes.

## 1. Machine state (as found)

| Item | State |
|---|---|
| OS | Windows 10 x86-64, version 10.0.19045.7943 (22H2) |
| GPU | NVIDIA GeForce GTX 1060 6 GB, compute capability **6.1** (`sm_61`), 10 SMs, 6.0 GiB (6442319872 bytes), 1733.5 MHz |
| NVIDIA driver | 582.66 — CUDA driver API **13.0** (`cuDriverGetVersion` → 13000), 717 `cu*` exports |
| Driver DLLs | `C:/Windows/System32/nvcuda.dll`, `nvml.dll`; driver-store copies of `nvvm64.dll`, `nvptxJitCompiler64.dll` (private to the driver — **not** the public libNVVM API) |
| CUDA Toolkit | **Not installed.** No `nvcc`, `ptxas`, `cuda.h`, `cuda.lib`, `cudart64_*.dll`, `cublas*.dll`, `cufft*.dll`, `cudnn*.dll`, `nvrtc*.dll`, `nvvm*.dll` (public) |
| Python | 3.14.6; `torch 2.12.1` is CPU-only (no CUDA DLLs in `torch/lib`) |
| Rust | rustc 1.95.0, cargo 1.95.0 (reference only — nothing here is built in Rust) |
| Other | git 2.56.1, node v24.16.0, WSL2 with a `kali-linux` distro (stopped) |
| LLVM / Clang | **Installed 2026-12-31**: LLVM 23.1.7 (`clang.exe`, `lld-link.exe`, `LLVM-C.dll`) extracted from `clang+llvm-23.1.7-x86_64-pc-windows-msvc.tar.zst` into `%USERPROFILE%\scoop\apps\llvm\current`; user PATH entry `%USERPROFILE%\scoop\apps\llvm\current\bin` |
| Visual Studio | VS **18 BuildTools** with MSVC **14.51.36231** x64 (`cl.exe`, `libcmt.lib`, `msvcrt.lib`, `vcruntime.lib` under `VC/Tools/MSVC/14.51.36231/`; Blood's doctor reports `MSVC Tools 14.51.36231 (x64)`). An earlier depth-limited search missed the `VC/Tools` tree |
| Windows SDK | 10.0.26100.0 present: headers and libs for `um`, `ucrt`, `shared` (has `ucrt.lib`, `libucrt.lib`) |
| PowerShell | Windows PowerShell 5.1.19041; `pwsh` 7 **not installed** |
| Blood | **Installed 2026-12-31**: v0.0.28 via the release `install.ps1` (archive SHA-256 `096ab950…`) in `%LOCALAPPDATA%\Programs\Blood`; std-store `share\blood\std-store-0.0.28-096ab95093b9`; `blood.exe` on the user PATH |
| `winget` | present; `LLVM.LLVM` 23.1.7 found |

## 2. GPU probe (2026-12-31)

A `ctypes` probe against `nvcuda.dll` — this is the behaviour M0's first Blood test must reproduce:

```text
cuInit(0)                      -> 0
cuDriverGetVersion             -> 0, 13000
cuDeviceGetCount               -> 0, 1
cuDeviceGetName(0)             -> "NVIDIA GeForce GTX 1060 6GB"
cuDeviceTotalMem_v2(0)         -> 6442319872 bytes = 6.0 GiB
cuDeviceGetAttribute(0, 75)    -> 6        COMPUTE_CAPABILITY_MAJOR
cuDeviceGetAttribute(0, 76)    -> 1        COMPUTE_CAPABILITY_MINOR
cuDeviceGetAttribute(0, 16)    -> 10       MULTIPROCESSOR_COUNT
cuDeviceGetAttribute(0, 13)    -> 1733500  CLOCK_RATE (kHz)
```

Probe script (kept out of the repo; ~20 lines):

```python
import ctypes
cu = ctypes.WinDLL('nvcuda.dll')
print(cu.cuInit(0))
v = ctypes.c_int(); cu.cuDriverGetVersion(ctypes.byref(v)); print(v.value)
n = ctypes.c_int(); cu.cuDeviceGetCount(ctypes.byref(n)); print(n.value)
dev = ctypes.c_int(); cu.cuDeviceGet(ctypes.byref(dev), 0)
name = ctypes.create_string_buffer(128); cu.cuDeviceGetName(name, 128, dev); print(name.value)
mem = ctypes.c_size_t(); cu.cuDeviceTotalMem_v2(ctypes.byref(mem), dev); print(mem.value)
```

### Launch probe (same day, same DLL)

Beyond queries, the probe loaded PTX, launched `sum(x, y, out, count)` on the GPU and verified the
result on the CPU: **both** the original rust-cuda `add.ptx` (PTX 3.2, `sm_20`) and a hand-written
PTX 6.1 `sm_61` kernel produce exact results. It also confirmed `cuCtxCreate_v4(&ctx, NULL, 0, dev)`
is the 4-argument form, `cuCtxCreate_v2` still works, and `cuMemAllocAsync`/`cuMemFreeAsync` work
on the default stream. Full log: [reference/probes/2026-12-31-ptx-jit-launch.md](reference/probes/2026-12-31-ptx-jit-launch.md).

Also verified through the Blood wrappers later the same day: `cuMemAdvise_v2` succeeds on managed
memory while `cuMemPrefetchAsync_v2` returns `CUDA_ERROR_INVALID_DEVICE` (101) on this WDDM /
Pascal machine — a ctypes probe with a correct `CUmemLocation` returns the same code, so it is
driver/OS behaviour, not a binding bug. `add.cubin` / `add.fatbin` (rust-cuda) return `209`
(`NO_BINARY_FOR_GPU`).

M2 probes (same day): `cuArray3DCreate_v2` / `cuArray3DGetDescriptor_v2` / `cuArrayDestroy` and
`cuMemcpy2D_v2` device ↔ array work; `cuMemcpyHtoA_v2` / `cuMemcpyAtoH_v2` return
`CUDA_ERROR_INVALID_VALUE` (1) even for valid arrays on this driver (ctypes and Blood agree).
`cuCtxSetCurrent(NULL)` followed by `cuCtxGetCurrent` returns a non-NULL context (not `None`).
A graph with one kernel node (`sum`) instantiated, launched and produced exact results;
`cuGraphDebugDotPrint` wrote a dot file. 5 live tests in `cuda/m2_tests.blood` cover it.

M2 part 2 probes (same day): NVRTC 12.9 compiles `tex1D<float>` / `tex1Dfetch<float>` /
`surf2Dwrite<unsigned int>` / `surf2Dread<unsigned int>` to `tex.1d.v4.f32.f32`,
`tex.1d.v4.f32.s32`, `sust.b.2d.b32` and `suld.b.2d.b32` — needs `--include-path=` pointing at
the `cuda_runtime.h` headers from the `nvidia-cuda-runtime-cu12` wheel
(`%USERPROFILE%\cuda-libs\cudart-12.9\include`, 99 headers, DLL `cudart64_12.dll`).
On the GTX 1060: **`tex.1d.v4.f32.f32` (float coordinate, `tex1D`) returned `0.0` for every
coordinate** (`0.5`, `42.5`, `63.5`, normalised, with/without linear filter and normalisation
flags) while **`tex.1d.v4.f32.s32` (`tex1Dfetch`) returns the texels**, and the surface path
works: `cuSurfObjectCreate` over a 4×4 `UNSIGNED_INT32` array, kernel writes `0xCAFEBABE` with
`sust` at (0,0) and reads it back with `suld`; a 2D array→host copy shows the value in the array.
**PTX `.reg .f32 %f<N>` is 0-based**: `%f<8>` does not include `%f8` and `cuModuleLoadData`
answers 218 (`CUDA_ERROR_INVALID_PTX`); `%f<9>` loads. 2 more live tests (7 total in
`cuda/m2_tests.blood`).

M2 part 3 probes (same day): `cuStreamSetAttribute` / `cuStreamGetAttribute` with
`CU_STREAM_ATTRIBUTE_SYNCHRONIZATION_POLICY` (3) accept 1..4 (`CU_SYNC_POLICY_*`) and round-trip
word 0 of the 64-byte `CUstreamAttrValue`; value 0 → 1 (`INVALID_VALUE`) and the old value
stays. `cuStreamWriteValue32_v2` / `cuStreamWaitValue32_v2` work on device memory (GEQ and EQ);
**`cuStreamWriteValue64_v2` / `cuStreamWaitValue64_v2` → 801 (`CUDA_ERROR_NOT_SUPPORTED`)** while
`CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS` (105) reads 1. `cuMemGetAllocationGranularity`
= 2 MiB; `cuMemCreate` pinned+`CU_MEM_HANDLE_TYPE_WIN32` (2) → **1 (`INVALID_VALUE`)**,
pinned+`CU_MEM_HANDLE_TYPE_WIN32_KMT` (4) → 0, `cuMemExportToShareableHandle(.., 4)` → 32-bit
D3DKMT handle, `cuMemImportFromShareableHandle` → 0, `cuMemAddressReserve` (e.g. `0x204000000`) →
`cuMemMap` → `cuMemSetAccess` → `cuMemMemsetD32`/copy OK, clean up all 0.
`cuImportExternalMemory` with `CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT` (3) and that
handle → 0; **`cuExternalMemoryGetMappedBuffer` is not stable across processes**: a fresh ctypes
process answers 1, after a previous VMM map/unmap in the same process (or in the Blood test
binary) it answers 0 with a device pointer (`0x204000000`), which `cuMemFree_v2` frees. The
generic mapping route is `cuMemImportFromShareableHandle` + `cuMemMap`. `cuMemMap` directly on a
`CUexternalMemory` handle → 1. Device attributes: `VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` (102) = 1,
`MEMORY_POOLS_SUPPORTED` (115) = 1, `CAN_USE_STREAM_MEM_OPS` (104) = 1,
`HANDLE_TYPE_WIN32` (121) = 1, `HANDLE_TYPE_POSIX_FD` (120) / `HANDLE_TYPE_WIN32_KMT` (122) = 0,
`CONCURRENT_MANAGED_ACCESS` (89) = 0. 3 more live tests (10 total in `cuda/m2_tests.blood`).

M2 part 4 probes (same day): `cuStreamBatchMemOp_v2` — 48-byte (`6 × u64`) entries; write32 `0xabc`
(op 2: word 0 = 2, word 1 = addr, word 2 = value) + wait32 (op 1, flags GEQ 0) + barrier (op 6 with
flags GPU 1 in the **high 32 bits of word 0**) in one batch → 0, readback `0xabc`; count 0 → 0;
op `5` (write64) → **801 NOT_SUPPORTED**; op `4` (wait64) → **801**; op `9` → **1
INVALID_VALUE**. `cuImportExternalSemaphore`: `sizeof(CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC)` 96,
`CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS` 144; a `CreateSemaphoreW` NT handle with `OPAQUE_WIN32`
(2) → **999 (`CUDA_ERROR_UNKNOWN`)**, `OPAQUE_WIN32_KMT` (3) → **1**, zero desc → 1. No D3D12
device is created in this harness, so `signal`/`wait` on a valid semaphore is untested here.
`cuStreamAddCallback` from Blood: the `@c_fn("blood_cuda_stream_cb")` export runs and writes the
`CUresult` (0) into the `u32` at `user_data`; `blood check` refuses `needs { std.Unsafe }` on an
`@export` ("exported functions may only need `extern service` host services") — `provide {
std.Unsafe }` inside the body works; the test runner refuses the build until
`blood_cuda_stream_cb` is listed in `cuda/package.blood` `ffi.symbols`. 3 more live tests (13
total in `cuda/m2_tests.blood`).

NVRTC 12.9 probe (same day, `nvrtc64_120_0.dll` from the cu12 wheel): loading only the NVRTC DLL
from its folder makes `nvrtcCompileProgram` return **7** (`NVRTC_ERROR_BUILTIN_OPERATION_FAILURE`);
preloading `nvrtc-builtins64_129.dll` (same folder, full path) or `add_dll_directory` fixes it.
With the preload, `--gpu-architecture=compute_61` compiles to PTX and `--gpu-architecture=sm_61`
compiles to cubin (2216 bytes for `vadd`); the program log carries a non-fatal warning that
architectures before `compute/sm_75` are deprecated. 4 live tests in `cuda.nvrtc` cover it.

M4 probes (2026-12-31, `cudart64_12.dll` from the `nvidia-cuda-runtime-cu12` 12.9.79 wheel,
583,680 bytes, extracted to `%USERPROFILE%\cuda-libs\cudart-12.9\` with 99 headers; 446
`cuda*` exports): `cudaRuntimeGetVersion` = **12090** (12.9), `cudaDriverGetVersion` = **13000**
(13.0), `cudaGetDeviceCount` = 1, `cudaGetDevice` = 0, attributes 75/76 (compute capability
major/minor) = 6 / 1, attribute 16 (SM count) = 10, `cudaMemGetInfo` = 5,449,449,472 free of
6,442,319,872 bytes. `cudaGetErrorString`: 0 → `"no error"`, 1 → `"invalid argument"`, 21 →
`"invalid copy direction for memcpy"`. `cudaMalloc` 256 B → 0; `cudaMemcpy` H2D/D2H round-trip;
`cudaMemset` 4 bytes `0x5a` → `[90, 90, 90, 90, 5, 6, 7, 8]`; bad `cudaMemcpyKind` 99 → **21**
(`cudaErrorInvalidMemcpyDirection`), `cudaPeekAtLastError` 21 (twice), `cudaGetLastError` 21 then
peek 0. `cudaStreamCreate` / `cudaMemcpyAsync` / `cudaStreamSynchronize` / `cudaStreamDestroy` → 0;
`cudaEventCreate` (handle 0 — valid), `cudaEventRecord(e, NULL)`, `cudaEventSynchronize`,
`cudaEventElapsedTime` → 0.0548 ms, destroy → 0. 4 live tests in `cuda.runtime/runtime_tests.blood`.

M5 probe (2026-12-31, `cublas64_12.dll` from the `nvidia-cublas-cu12` 12.9.2.10 wheel,
527.5 MiB, extracted to `%USERPROFILE%\cuda-libs\cublas-12.9\` with `cublasLt64_12.dll`
(668,673,536 B) and `nvblas64_12.dll`): `cublas64_12.dll` = 102,518,272 B, 747 exports;
`cublasCreate_v2` → 0, `cublasGetVersion_v2` → **120902** (12.9.2), `cublasGetStatusString(0)` =
`"success"`, `(7)` = `"an unsupported value or parameter was passed to the function"`,
`cublasGetStream_v2` → 0 (NULL = default stream). `cublasSgemm_v2` 4×4 f32 (A = J + I, alpha 1,
beta 0, C zeroed) → 7.0 on the diagonal, 6.0 elsewhere, as computed; `cublasSdot_v2` → 10.0,
`cublasSnrm2_v2` → 5.4772, `cublasIsamax_v2` → 4 (1-based); `cublasDestroy_v2` → 0. Exports:
`cublasSgemmStridedBatched` / `cublasDgemmStridedBatched` carry **no** `_v2` suffix (the `_v2`
names are absent); every other symbol used above is `_v2`. 6 live tests in
`cuda.blas/blas_tests.blood`.

M6 probe (2026-12-31, `cufft64_11.dll` from the `nvidia-cufft-cu12` 11.4.1.4 wheel, 190.8 MiB,
extracted to `%USERPROFILE%\cuda-libs\cufft-12.9\` with `cufftw64_11.dll`):
`cufft64_11.dll` = 287,136,768 B, 59 exports; `cufftGetVersion` → **11401** (11.4.1);
`cufftPlan1d(&plan, 16, CUFFT_C2C, 1)` → 0, `cufftDestroy` → 0; type 99 →
**3** (`CUFFT_INVALID_TYPE`), `nx = 0` → **8** (`CUFFT_INVALID_SIZE`), `cufftExecC2C` with a
NULL plan → **1** (`CUFFT_INVALID_PLAN`). 5 live tests in `cuda.fft/fft_tests.blood`.

M8 probe (2026-12-31, `nvvm64_40_0.dll` from the `nvidia-cuda-nvcc-cu12` 12.9.86 wheel,
33.1 MiB, extracted to `%USERPROFILE%\cuda-libs\nvvm-12.9\` — also `libdevice.10.bc`,
`nvvm.h`, and `ptxas.exe` 12.9 into `cuda-libs\ptxas-12.9\`): `nvvmVersion` → **2.0**,
`nvvmIRVersion` → **2.0, 3.2** (IR, dbg IR). A module without `!nvvmir.version` answers **3**
(`NVVM_ERROR_IR_VERSION_MISMATCH`, log `IR version 1.0 incompatible with current version 2.0`);
with `!0 = !{i32 2, i32 0, i32 3, i32 2}` and `!nvvm.annotations` (`kernel` = 1) the IR
`dscale(float*, float*, i32)` compiles with `-opt=3 -arch=compute_61` to PTX `.version 8.8` /
`.target sm_61` / `.visible .entry dscale` (build `CL-36037853`, NVVM 7.0.1); without the
annotation the output is `.visible .func`. `-arch=compute_99` → **7**
(`NVVM_ERROR_INVALID_OPTION`, log `unsupported option`). `nvvmVerifyProgram` with
`-opt=0 -arch=compute_61` → 0. 4 live tests in `cuda.nvvm/nvvm_tests.blood`.

## 3. Toolchain bootstrap (M0) — done 2026-12-31

**Done.** LLVM 23.1.7 was extracted from the official `clang+llvm-23.1.7-x86_64-pc-windows-msvc.tar.zst`
into `%USERPROFILE%\scoop\apps\llvm\current` (Blood's doctor probes that Scoop path, so no
admin rights were needed) and `%USERPROFILE%\scoop\apps\llvm\current\bin` was added to the user
PATH. Blood v0.0.28 was installed with the release `install.ps1` (SHA-256 verified). `blood new hello`
→ `blood test` → `blood build hello.main` → run works with the VS 18 BuildTools MSVC 14.51.36231
libs and Windows SDK 10.0.26100 already present, so the C++ workload install in §3.3 was **not**
needed here. The installer's doctor found `Windows SDK 10.0.26100.0 (x64)` and
`MSVC Tools 14.51.36231 (x64)`; `clang.exe`/`lld-link.exe` came from the Scoop LLVM path. `blood test`
in this repo: 10 tests green.

Order matters: LLVM first (Blood finds `clang.exe` and `lld-link.exe` on PATH), then Blood.

### 3.1 LLVM (Clang 16+ and `lld-link`)

```powershell
winget install --id LLVM.LLVM --exact        # offers 23.1.7 at the time of writing
# open a NEW terminal, then:
clang --version
lld-link --version
```

Blood uses `clang.exe` (not the in-process LLVM-C DLL) on Windows. If `clang` is not on PATH but
exists elsewhere, set `$env:BLOOD_CC = "C:\path\to\clang.exe"`.

### 3.2 Blood v0.0.28 (windows-x86_64 release exists: `blood-0.0.28-windows-x86_64.zip`, 2026-12-30)

```powershell
# installer (verifies SHA-256, no admin, installs to %LOCALAPPDATA%\Programs\Blood, adds bin to user PATH)
Invoke-WebRequest https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.ps1 -OutFile install.ps1
powershell -ExecutionPolicy Bypass -File .\install.ps1 -Version latest
# new terminal:
blood --version
```

The installer script runs on Windows PowerShell 5.1 as well as PowerShell 7 (pwsh 7 is only needed
by the packaging scripts). Release page:
<https://github.com/anomalyco/blood/releases/tag/v0.0.28>.

### 3.3 VS Build Tools C++ workload (required, admin) and verify

Blood's Windows guide requires **Visual Studio Build Tools with the C++ desktop workload** and a
Windows SDK. This machine has the BuildTools shell and SDK 10.0.26100 but no `cl.exe`/`link.exe`
under `VC/`, so install the workload first (needs admin/UAC):

```powershell
winget install --id Microsoft.VisualStudio.2022.BuildTools --exact `
  --override "--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --passive --norestart"
```

Then verify. Windows PowerShell 5.1 has no `&&` — run the lines separately:

```powershell
blood new hello; cd hello
blood test
blood build hello.main -o hello.exe
.\hello.exe
```

Record which combination (LLVM + C++ workload + SDK) ends up working here. Also check whether the
prebuilt `blood.exe` needs AVX2 (`BLOOD_CPU=x86-64` builds for generic x86-64 if the CPU lacks it).

### 3.4 Environment variables Blood understands

| Variable | Use |
|---|---|
| `BLOOD_CC` | path to `clang.exe` if not on PATH |
| `BLOOD_CPU=x86-64` | build without AVX2 (GTX-era CPUs may lack it; only if needed) |
| `BLOOD_STD_STORE` | path of a sealed `std-store` (the installer sets it up; do not set by hand unless bootstrapping) |
| `BLOOD_DB` / `--db` | Blood store directory |
| `BLOOD_OFFLINE=1` | block package fetching |
| `BLOOD_JOBS` | build parallelism (RAM-aware by default) |

### 3.5 Cache and install locations

- Blood cache: `%LOCALAPPDATA%\blood\cache`
- Blood install: `%LOCALAPPDATA%\Programs\Blood` (installer default)

## 4. CUDA libraries for later milestones

**Baseline: CUDA 12.9 libraries on the CUDA 13.0 driver** ([ADR 0007](decisions/0007-pascal-library-baseline.md)).
CUDA 13.0 removed offline compilation and library support for Pascal; the cu12 wheels still
support `sm_61` and the R580 driver runs them. Facts below checked 2026-12-31 against PyPI JSON
and NVIDIA release notes (SCOUT); confirm file names when the wheels are downloaded.

| Needed at | DLL(s) | Package | Wheel (win_amd64, size) | Notes |
|---|---|---|---|---|
| M4 | `cudart64_12.dll` | `cuda.runtime` | `nvidia-cuda-runtime-cu12` 12.9.79 (≈3 MB) | path `nvidia/cuda_runtime/bin/` |
| M5 | `cublas64_12.dll`, `cublasLt64_12.dll` | `cuda.blas` | `nvidia-cublas-cu12` 12.9.2.10 (≈365 MB) | path `nvidia/cublas/bin/` |
| M6 (optional) | `cufft64_11.dll` | `cuda.fft` | `nvidia-cufft-cu12` 11.4.1.4 (≈158 MB) | ABI suffix is `_11` |
| M3 | `nvrtc64_120_0.dll`, `nvrtc-builtins64_129.dll` | `cuda.nvrtc` | `nvidia-cuda-nvrtc-cu12` 12.9.86 win_amd64 (72.9 MiB) — **extracted 2026-12-31 to `%USERPROFILE%\cuda-libs\nvrtc-12.9\`**; `include/nvrtc.h` → `reference/cuda-12/include/nvrtc.h` | CUDA 13 NVRTC cannot target `sm_61`; the builtins DLL must be preloaded (`NvrtcLib.open_path(dll, builtins)`) or `nvrtcCompileProgram` returns 7 |
| M8 | `nvvm64_40_0.dll`, `libdevice.10.bc` | `cuda.nvvm` | `nvidia-cuda-nvcc-cu12` 12.9.86 (≈34 MB) | also `ptxas.exe` (no `nvcc.exe` in the wheel) |
| M1, M3 | `ptxas.exe` 12.9 | build the `sm_61` cubin fixture | same wheel | `--gpu-name sm_61` |
| M7 | `cudnn64_9.dll` + `cudnn_ops64_9.dll`, `cudnn_cnn64_9.dll`, `cudnn_adv64_9.dll`, `cudnn_engines_precompiled64_9.dll`, `cudnn_engines_runtime_compiled64_9.dll`, `cudnn_engines_tensor_ir64_9.dll`, `cudnn_heuristic64_9.dll`, `cudnn_graph64_9.dll`, `cudnn_ext64_9.dll` | `cuda.cudnn` | `nvidia-cudnn-cu12` 9.29.0.40 (≈666 MB) | **Pascal gap**: cuDNN 9.29 supports CC 7.5+ only; early cuDNN 9.0 supported CC 5.0–9.0 (CUDA 11.8 line) |
| M9 | `nvoptix_7_host.dll` | `cuda.optix` | OptiX SDK download | OptiX 7.1/8.1: Maxwell+ (`sm_50`+); OptiX 9.1: Turing+ |

Not used / not planned:

- **`nvidia-*-cu13` PyPI names are deprecated 0.0.1 placeholders** ("use nvidia-…"). The real
  CUDA 13 wheels are unversioned: `nvidia-cuda-runtime` 13.5.76 → `cudart64_13.dll` (+
  `cuda.lib`), `nvidia-cublas` 13.11.0.59, `nvidia-cufft` 12.5.0.65 → `cufft64_12.dll`,
  `nvidia-cuda-nvrtc` 13.5.79 → `nvrtc64_130_0.dll`, `nvidia-cuda-nvcc` 13.5.79.post1 →
  `nvcc.exe`, `ptxas.exe` (no libNVVM). CUDA 13 libraries drop Pascal, so they are not used on
  the GTX 1060.
- **nvPTXCompiler has no Windows DLL** (static `lib\x64\nvptxcompiler_static.lib` only, Toolkit
  13.0.2) → `cuda.nvptx` deferred (ADR 0007). `ptxas` 12.9 covers PTX → cubin.
- **CUDA 13 Toolkit** via winget `Nvidia.CUDA`: manifest 13.0 → `cuda_13.0.2_windows.exe`
  ≈ 2.30 GiB; latest manifest 13.5 ≈ 2.65 GiB. Ships `include/cuda.h`, `cudaTypedefs.h`,
  `bin/x64/…`, `nvvm/bin/x64/nvvm64_40_0.dll`, `nvvm/libdevice/libdevice.10.bc`. Useful as a
  source of the headers and of libNVVM, not for Pascal libraries.

**Headers:** `cuda.h`, `cudaTypedefs.h`, `cudaProfiler.h` from CUDA 13.x are the source of truth
for driver constants, enum values and struct layouts (`cuda_cudart` wheel or Toolkit:
`include/cuda.h`). Keep a copy under `reference/cuda-13/` (not compiled, not shipped) so every
constant in the source can be traced to a header line. Library headers (cublas, cudnn, nvrtc, …)
come inside the cu12 wheels under `include/`.

## 5. Things to keep out of the repo

- The `reference/` headers, if large, may stay untracked; `docs/reference/*.md|txt` are tracked.
- Python probes and scratch scripts live in the temp dir, not here.
- No `.dll` files are committed. Tests that need a DLL locate it through the standard search order
  (`System32`) or an env var (`CUDA_DLL_DIR`) — documented in [testing.md](testing.md).

## Post-v0.1.0 safety verification

Windows 10 x64, Blood 0.0.28, GTX 1060 6 GB, driver 582.66 and the CUDA 12.9
libraries on this host. With `BLOOD_NO_VERDICT_CACHE=1`, `blood test --show-output`
reported 64 executed and passed with no SKIP diagnostics. This includes 17 portable
tests and 47 driver or DLL cases, including error paths. All six examples completed
successfully. The sum example checked 1,024 elements and the graph sum test passed
using the versioned node entry points. No additional host or GPU model was tested here.
