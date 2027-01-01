# Blood CUDA

A from-scratch rewrite of the [rust-cuda](https://github.com/Rust-GPU/rust-cuda) ecosystem in
[Blood](https://blood-lang.org): the CUDA Driver API, the CUDA Runtime API, cuBLAS, cuDNN,
PTX/NVRTC/NVVM tooling and OptiX host bindings — with **no C sources, no bindgen and no CUDA
Toolkit required to build**.

> **Status: M0 ✅ M1 core ✅ M2 ✅ M3 ✅ M4 ✅ M5 ✅ M6 ✅ M8 ✅ M10 ✅ (2026-12-31).** Seven
> packages + six examples, ≈10,600 lines of Blood, **61 live tests green on the GTX 1060**, six
> runnable examples, `blood check` clean, `blood lint` 0 findings:
> - `cuda/` — driver loader, generated `@indirect` symbol table (131 symbols / 155 ops), error/`CuResult` mapping, device,
>   context + primary context (+ legacy `cuCtxCreate_v2`), module, function launch (`KernelParams`
>   pinned arena with a `void**` table), stream (+ sync-policy attribute, write/wait value32,
>   `add_callback` via a real `@c_fn`, `BatchOps` / `cuStreamBatchMemOp_v2`),
>   event, memory (device/async/locked/unified, 1D/2D copies, typed copy helpers), JIT linker,
>   **CUDA Graphs, CUDA arrays, texture/surface objects (host- and kernel-side: `tex.1d` / `sust` /
>   `suld` fixtures), VMM (`cuMemCreate` / shareable handles / `cuMemMap`), external memory and
>   external semaphores**;
> - `cuda.runtime/` — CUDA Runtime API over `cudart64_12.dll`: `RuntimeLib` (26 exports), checked
>   errors (`RuntimeError`), device queries, `RuntimeBuffer` (malloc/memcpy/memset, sync + async),
>   streams, events — a runtime buffer drives a driver `sum` kernel (`runtime_tests.blood`);
> - `cuda.blas/` — cuBLAS 12.9 over `cublas64_12.dll`: `BlasLib`, `BlasContext` (handle, stream,
>   pointer mode), pure `BlasDatatype` trait, generic `gemm<T>`, `gemm_strided_batched<T>`,
>   `dot<T>`, `axpy<T>`, `nrm2<T>`, `iamax<T>` (1-based), `scal<T>` — 64×64 f32 gemm vs a CPU
>   reference on the GTX 1060;
> - `cuda.fft/` — cuFFT 11.4.1 over `cufft64_11.dll`: `FftLib`, `FftPlan` (`plan_1d`, `exec`
>   C2C/Z2Z/R2C/C2R, `set_stream`, `destroy`) — 1-D FFTs match a naive DFT (`fft_tests.blood`);
> - `cuda.nvvm/` — libNVVM 12.9 over `nvvm64_40_0.dll`: `NvvmLib`, `Program` (add_module, verify,
>   compile, ptx, log), `compile_to_ptx` — hand-written NVVM IR 2.0 `dscale` compiles to PTX for
>   `compute_61` and launches on the GTX 1060 (`nvvm_tests.blood`);
> - `cuda.ptx/` — pure-Blood PTX lexer + keyword tables (port of rust-cuda's `ptx` crate);
> - `cuda.nvrtc/` — NVRTC 12.9 wrapper: compile CUDA C to PTX/cubin at run time and launch it
>   through `cuda` (`vadd` kernel end-to-end on the GTX 1060).
>
> Next: M7 `cuda.cudnn` (cuDNN 9.x — 666 MiB wheel; Pascal gap recorded: CC 7.5+) → M9
> `cuda.optix`. Parity evidence: [docs/parity.md](docs/parity.md); examples:
> [examples/README.md](examples/README.md). See
> [docs/milestones.md](docs/milestones.md) (as-built notes for M1, M3, M2, M4, M5, M6, M8 and M10)
> and [docs/api-surface.md](docs/api-surface.md).

## What this is (and is not)

CUDA already has a driver: NVIDIA's kernel-mode driver and its user-mode front end `nvcuda.dll`,
which exports the CUDA Driver API (`cuInit`, `cuMemAlloc_v2`, `cuLaunchKernel`, ...). "CUDA drivers
in Blood" here means **a new Blood-language wrapper for that user-mode driver API** — the layer
rust-cuda implements in Rust as `cust` / `cust_raw` — plus the rest of the rust-cuda ecosystem on
top of it.

It is **not** a kernel-mode or WDDM graphics driver, and it does not talk to the GPU's PCIe BARs.

## Target

| | |
|---|---|
| OS | Windows 10 x86-64 (10.0.19045) primary. Linux via `dlopen("libcuda.so.1")` is a later, `@target`-gated addition |
| GPU (dev machine) | NVIDIA GeForce GTX 1060 6 GB, compute capability 6.1 (`sm_61`), 10 SMs |
| Driver | 582.66, CUDA driver API 13.0 (`cuDriverGetVersion` → `13000`) |
| Driver DLL | `C:/Windows/System32/nvcuda.dll` — 717 `cu*` exports ([list](docs/reference/nvcuda-exports.txt)) |
| CUDA libraries (M3+) | **CUDA 12.9 line** (`cudart64_12.dll`, `cublas64_12.dll`, `cufft64_11.dll`, `nvrtc64_120_0.dll`, `nvvm64_40_0.dll`, `cudnn64_9.dll`) from `nvidia-*-cu12` wheels — CUDA 13 libraries dropped Pascal ([ADR 0007](docs/decisions/0007-pascal-library-baseline.md)) |
| Compiler | Blood v0.0.28 (Windows x86-64, experimental target), Clang + `lld-link` (LLVM 23.x) |
| Verified probes | `cuInit` + device query, and **PTX JIT + kernel launch + result check** (original `add.ptx` and a `sm_61` kernel) — [probe log](docs/reference/probes/2026-12-31-ptx-jit-launch.md) |

Full environment record and the bootstrap steps: [docs/environment.md](docs/environment.md).

## How it binds to CUDA

Nothing CUDA is linked at build time. The driver is opened at run time:

```
LoadLibraryExA("nvcuda.dll", 0, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)
GetProcAddress(hmod, "cuMemAlloc_v2")
        │
        ▼  (u64 function address)
@indirect priv fn …(fp: u64, …) -> CUresult      // package-private ops in `cuda.sys.CuCall`
```

This is the same pattern `pkg/jni` uses for `JNIEnv` vtables: `@indirect` ops live in a
package-private `extern service`, so callers can only reach them through the package's checked
wrappers. It means:

- no `cuda.lib` import library, no `cuda.h` at build time, no C shim;
- the build works with only the display driver installed;
- a symbol that a driver does not export fails with a named error instead of a load-time crash.

## Workspace

| Package | Role | Upstream reference |
|---|---|---|
| `cuda` | CUDA Driver API: sys layer, error, driver handle, device, context, module, function, stream, event, memory, link, graph, texture/surface, external memory | `cust` + `cust_raw` (driver) |
| `cuda.runtime` | CUDA Runtime API bindings (`cudart64_12.dll`) | `cust_raw` runtime feature |
| `cuda.blas` | cuBLAS wrapper (`cublas64_12.dll`): handle/stream, `BlasDatatype` trait, generic `gemm`/`gemm_strided_batched`/`dot`/`axpy`/`nrm2`/`iamax`/`scal` (f32/f64); `cublasLt` not wrapped yet | `blastoff` + `cust_raw` cublas/cublasLt/Xt |
| `cuda.cudnn` | cuDNN bindings and safe wrapper (`cudnn64_9.dll`) — current cuDNN 9.x needs CC 7.5+; Pascal gap documented; **not started (M7)** | `cudnn` + `cudnn-sys` |
| `cuda.ptx` | PTX lexer / keyword tables — pure Blood, no DLL (parser not ported) | `ptx` |
| `cuda.nvrtc` | NVRTC wrapper (`nvrtc64_120_0.dll`) — runtime compilation of CUDA C (replaces device-side Rust kernels) | *(new, no upstream)* |
| `cuda.nvvm` | libNVVM wrapper (`nvvm64_40_0.dll`): `NvvmLib`/`Program`, `compile_to_ptx`, `nvvmVersion` 2.0 — NVVM IR 2.0 → PTX (`sm_61`) launched through `cuda` | `nvvm` |
| `cuda.optix` | OptiX 7.x/8.x host-side bindings (`nvoptix_7_host.dll`) — **not started (M9)** | `optix-sys` + `optix` |
| `cuda.fft` | cuFFT wrapper (`cufft64_11.dll`): `FftLib`/`FftPlan`, 1-D `plan_1d`, `exec` (C2C/Z2Z/R2C/C2R), `set_stream` — 1-D FFTs match a naive DFT | *(new)* |
| ~~`cuda.nvptx`~~ | **deferred** — nvPTXCompiler is a static lib on Windows (no DLL); `ptxas` 12.9 covers PTX → cubin | `ptx_compiler` |
| `examples/*` | six runnable programs: `add_kernel`, `nvrtc_add`, `gemm`, `fft`, `nvvm_scale`, `ptx_lex` (`blood run <name>.main`) | — |

The M1 milestone is a **single `cuda` package**; the other members are added when their milestone
starts. Not portable to Blood (device-side Rust code generation): `rustc_codegen_nvvm`, `cuda_std`,
`cuda_std_macros`, `gpu_rand`, `optix_device`, `optix_device_macros`, `cuda_builder`.
See [docs/porting-map.md](docs/porting-map.md) for the crate-by-crate mapping and
[docs/parity.md](docs/parity.md) for the item-by-item parity matrix with test evidence.

## Examples

```sh
blood run add_kernel.main     # driver + PTX: out[i] = x[i] + y[i] on the GTX 1060
blood run nvrtc_add.main      # NVRTC 12.9 compiles CUDA C at run time, cuda launches it
blood run gemm.main           # cuBLAS 64x64 f32 gemm vs a CPU reference
blood run fft.main            # cuFFT C2C n=16 vs a naive DFT
blood run nvvm_scale.main     # libNVVM NVVM IR 2.0 -> PTX (sm_61) -> launch
blood run ptx_lex.main        # cuda.ptx lexer (no DLL, no GPU)
```

Each prints one `-- OK` line with the measured numbers, or `skipped (...)` when the DLL/driver is
missing. See [examples/README.md](examples/README.md).

## Documentation

| Doc | What it covers |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Layers, packages, the `cuda.sys` boundary, ownership model, error model, kernel launch, bets & open questions |
| [docs/porting-map.md](docs/porting-map.md) | Every rust-cuda crate → Blood package, status, and what replaces what |
| [docs/parity.md](docs/parity.md) | Parity matrix: every rust-cuda crate / `cust` item → Blood item + the test or example that proves it; the gaps ledger |
| [examples/](examples/README.md) | Six runnable programs (`blood run add_kernel.main`, `nvrtc_add`, `gemm`, `fft`, `nvvm_scale`, `ptx_lex`) |
| [docs/api-surface.md](docs/api-surface.md) | Public API per package (as built) |
| [docs/abi.md](docs/abi.md) | nvcuda.dll ABI: loader, symbol resolution, versioned names, `CUresult`, struct layouts, verified PTX JIT |
| [docs/environment.md](docs/environment.md) | Recorded machine state, GPU probes, toolchain bootstrap on Windows, CUDA 12.9 library plan |
| [docs/milestones.md](docs/milestones.md) | M0–M10 (MVP = M0+M1+M3), deliverables and exit criteria |
| [docs/testing.md](docs/testing.md) | Test tiers, live-GPU tests, fixtures, GPU hygiene |
| [docs/conventions.md](docs/conventions.md) | Blood coding rules for this repository (FFI boundary, linear handles, naming) |
| [docs/glossary.md](docs/glossary.md) | CUDA terminology |
| [docs/decisions/](docs/decisions/) | Decision records 0001–0008 (driver handle & codegen, Pascal library baseline, KernelParams, …) |
| [docs/reference/](docs/reference/) | Generated data + probe logs: driver exports, cust symbol set, `CUresult` codes, `probes/` |

## Quickstart (toolchain; used on the dev machine — see docs/environment.md)

```powershell
# 1. LLVM: clang + lld-link (Blood's Windows linker needs both)
winget install --id LLVM.LLVM --exact

# 2. VS Build Tools C++ workload (required by Blood's Windows guide; needs admin/UAC)
winget install --id Microsoft.VisualStudio.2022.BuildTools --exact `
  --override "--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --passive --norestart"

# 3. Blood v0.0.28 (installs to %LOCALAPPDATA%\Programs\Blood\bin and adds it to PATH)
powershell -ExecutionPolicy Bypass -File install.ps1 -Version latest
# install.ps1 = https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.ps1

# 4. Verify (PowerShell 5.1: run the lines one at a time, no &&)
blood --version
blood new hello; cd hello
blood test
blood build hello.main -o hello.exe
.\hello.exe
```

Details, fallbacks and the CUDA library plan for later milestones: [docs/environment.md](docs/environment.md).

## References

- rust-cuda snapshot used for this port: `rust-cuda-main.zip`
  (`cust 0.3.2`, `cust_raw 0.11.3`, `cudnn`, `optix`, `nvvm`, `ptx`, `ptx_compiler`, `blastoff`, ...)
- Blood compiler snapshot: `blood-dev.zip` (v0.0.28, includes
  `docs/guide/ffi.md`, `pkg/jni`, `pkg/blas/cblas` as FFI references)
- CUDA Driver API: <https://docs.nvidia.com/cuda/cuda-driver-api/>
- CUDA Runtime API: <https://docs.nvidia.com/cuda/cuda-runtime-api/>
- NVRTC: <https://docs.nvidia.com/cuda/nvrtc/>
- libNVVM: <https://docs.nvidia.com/cuda/libnvvm-api/>

## License

Blood CUDA is a new work; it is not a copy of rust-cuda. Constants, type layouts and API shapes are
taken from the public CUDA headers and documentation and from rust-cuda, which is licensed
MIT OR Apache-2.0. Test fixtures derived from rust-cuda (`crates/cust/resources/add.*`) keep that
dual license.
