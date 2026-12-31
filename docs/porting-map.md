# Porting map — rust-cuda → Blood CUDA

Every crate in the rust-cuda snapshot (`rust-cuda-main.zip`, 20 crate directories; upstream's
current `Cargo.toml` has 16 active crates — the four OptiX crates are commented out there) mapped
to a Blood package, a module inside one, a replacement, or "not portable". Sizes are from the
snapshot (2026-12-31).

## Summary

| rust-cuda crate | What it is | Files / `.rs` / KiB | Blood target | Status |
|---|---|---|---|---|
| `cust_raw` | Low-level bindgen bindings to CUDA Driver API + runtime, cuBLAS/Lt/Xt, nvPTXCompiler, NVVM | 19 / 11 / 36 | `cuda.sys`, `cuda.runtime.sys`, `cuda.blas.sys`, `cuda.nvvm.sys` (`nvptx` deferred) | **direct port** (runtime loading, generated ops) |
| `cust` | High-level safe wrapper: device, context, module, function, stream, event, memory, link, graph, texture, surface, external | 40 / 34 / 469 | `cuda` | **direct port** (linear handles) |
| `cust_core` | `DeviceCopy` trait shared by host and device code | 2 / 1 / 7 | `cuda.device_copy` | adapted (marker trait, no derive) |
| `cust_derive` | `#[derive(DeviceCopy)]` proc macro | 3 / 1 / 4 | — | replaced (`@derive(Copy)` + `DeviceCopy` impls for primitives) |
| `blastoff` | High-level cuBLAS wrapper (context, level 1, level 3, error, raw) | 9 / 8 / 69 | `cuda.blas` | **direct port** |
| `cudnn` | High-level cuDNN wrapper | 75 / 74 / 325 | `cuda.cudnn` | **direct port**, staged (see below) |
| `cudnn-sys` | Bindgen bindings to cuDNN | 5 / 3 / 10 | `cuda.cudnn.sys` | **direct port** |
| `ptx` | PTX lexer, parser, types ("PTX parser and analyzer") | 8 / 7 / 47 | `cuda.ptx` | **direct port** (pure Blood) |
| `ptx_compiler` | High-level wrapper over nvPTXCompiler (PTX → cubin) | 2 / 1 / 4 | `cuda.nvptx` | **deferred** — no nvPTXCompiler DLL on Windows (static lib only); `ptxas` 12.9 covers cubin |
| `nvvm` | High-level binding to libNVVM (compile LLVM IR) | 2 / 1 / 44 | `cuda.nvvm` | **direct port** |
| `optix-sys` | Bindgen bindings to OptiX 7+ (header SDK) | 8 / 5 / 10 | `cuda.optix.sys` | **port** (OptiX 7.x/8.x API; Pascal software path possible, RT features untested) |
| `optix` | High-level OptiX host wrapper | 91 / 42 / 1141 | `cuda.optix` | **port** (same caveat) |
| `cuda_builder` | `build.rs` helper: drives `rustc_codegen_nvvm` to build kernel crates | 2 / 1 / 30 | — | replaced by NVRTC + the `nvcc` helper (M3) |
| `rustc_codegen_nvvm` (+ `_macros`) | rustc codegen backend emitting NVVM IR | 44 / 35 / 726 | — | **not portable** |
| `cuda_std` (+ `_macros`) | Device-side std for Rust kernels (`intrinsics`, `atomic`, `warp`, ...) | 22 / 18 / 329 | — | **not portable** |
| `gpu_rand` | Device-side RNGs (xoroshiro family, Philox) on `cuda_std` | 22 / 20 / 81 | — | **not portable** |
| `optix_device` (+ `_macros`) | Device-side OptiX programs on `cuda_std` | 11 / 10 / 47 | — | **not portable** |

Not in rust-cuda but planned here: `cuda.nvrtc` (NVRTC) and `cuda.fft` (cuFFT, optional).

## `cuda` — from `cust` + `cust_raw` (driver)

| cust source | Blood module | Notes |
|---|---|---|
| `lib.rs` (`init`, `quick_init`, `CudaApiVersion`) | `cuda.blood` | `init()`, `driver_version() -> ApiVersion` |
| `error.rs` (`CudaError`, `CudaResult`) | `cuda.error` | `Error.Cuda { code }` + typed `CuResult`; see [ADR 0005](decisions/0005-error-model.md) |
| `device.rs` (`Device`, `DeviceAttribute`, `Devices`) | `cuda.device` | `Device.get`, `.count`, `.name`, `.total_memory`, `.uuid`, `.attribute` |
| `context/mod.rs` (`Context`, `ContextFlags`, `CacheConfig`, `ResourceLimit`, `SharedMemoryConfig`, `CurrentContext`, primary-context API) | `cuda.context` | `Context`, `PrimaryCtx`; linear |
| `context/legacy.rs`, `legacy.rs` (`cuCtxCreate_v2`-era API, `ContextStack`) | `cuda.context.legacy` | M2; kept behind its own module, not re-exported |
| `module.rs` (`Module`, `ModuleJitOption`, `OptLevel`, `JitFallback`) | `cuda.module` | `from_ptx`/`from_cubin`/`from_fatbin`, `from_ptx_with`, `function`, `global`, `unload` (`from_file` is dropped — `caps: []`; examples read the file) |
| `function.rs` (`Function`, `GridSize`, `BlockSize`, `FunctionAttribute`) | `cuda.function` | launch + occupancy + cache config; `KernelParams` |
| `stream.rs` (`Stream`, `StreamFlags`) | `cuda.stream` | priority, `synchronize`, `wait_event`, `add_callback` (M2) |
| `event.rs` (`Event`, `EventFlags`, `EventStatus`) | `cuda.event` | `record`, `query`, `synchronize`, `elapsed` |
| `memory/mod.rs` (`memcpy_htod`, `memcpy_dtoh`, `memcpy_2d_*`, `mem_get_info`) | `cuda.memory` | free functions + `mem_get_info` |
| `memory/device/device_buffer.rs` (`DeviceBuffer<T>`) | `cuda.memory.device` | linear, `zeroed`/`uninitialized`/`from_slice`, async variants, `free`/`free_async` |
| `memory/device/device_box.rs` (`DeviceBox<T>`) | `cuda.memory.device` | linear, `new`, `copy_from`/`copy_to` |
| `memory/device/device_slice.rs` (`DeviceSlice`, `DeviceSliceIndex`) | `cuda.memory.device` | offset/len checked copying; no unsized-slice references in Blood |
| `memory/device/device_variable.rs` (`DeviceVariable`) | `cuda.memory.device` | `Module.global` companion |
| `memory/malloc.rs` (`cuda_malloc*`, `cuda_free*`) | `cuda.memory.malloc` | raw allocator functions (device, async, unified, pitched, locked) |
| `memory/pointer.rs` (`DevicePointer<T>`, `UnifiedPointer<T>`) | `cuda.memory.pointer` | `DevicePtr` / `UnifiedPtr` newtypes over `u64` |
| `memory/unified.rs` (`UnifiedBuffer`, `UnifiedBox`, `MemoryAdvise`) | `cuda.memory.unified` | linear; `advise`, `prefetch_async` |
| `memory/locked/*` (`LockedBuffer`, `LockedBox`) | `cuda.memory.locked` | linear pinned host memory |
| `memory/array.rs` (`ArrayObject`, `ArrayDescriptor`, `ArrayFormat`) | `cuda.memory.array` | M2 (needs `CUDA_ARRAY3D_DESCRIPTOR`) |
| `link.rs` (`Linker`) | `cuda.link` | runtime JIT linking: `create`, `add_ptx`, `add_cubin`, `add_fatbin`, `complete`, `close` |
| `graph.rs` (`Graph`, `GraphNode`, `KernelInvocation`, `GraphNodeType`) | `cuda.graph` | M2 |
| `texture.rs`, `surface.rs` (`Texture`, `Surface`, descriptors) | `cuda.texture`, `cuda.surface` | M2, behind `CUDA_RESOURCE_DESC` layouts |
| `external.rs` (`ExternalMemory`) | `cuda.external` | M2 |
| `util.rs` (`DeviceCopyExt`, `SliceExt`) | `cuda.util` | thin helpers over `DeviceCopy` |
| `nvtx.rs`, `compile.rs`, `graph_dotfile.rs` | — | empty in snapshot (0–1 bytes); skipped |
| `graph_dotfile` | `cuda.graph` | `cuGraphDebugDotPrint` wrapper when graphs land |

`cust_raw::driver_sys` is bindgen output (not in the zip — generated at build time from `cuda.h`).
The 114 `cu*` symbols `cust/src` references are listed in
[reference/cust-driver-symbols.md](reference/cust-driver-symbols.md) with the source files that use
them; all 114 are exported by `nvcuda.dll` 582.66.

## `cuda.runtime` — from `cust_raw::runtime_sys`

`cust_raw`'s `runtime` feature exposes bindgen bindings to the CUDA Runtime API. rust-cuda only
ships the raw bindings; Blood CUDA plans the same: raw `cuda.runtime.sys` (`@indirect` ops over
`cudart64_12.dll`) plus a thin checked layer for the pieces kernels need (device management,
streams, events, `cudaMalloc`/`cudaMemcpy`, error strings). Required DLL: `cudart64_12.dll`
(`nvidia-cuda-runtime-cu12` 12.9.79 — the cu12 line, because CUDA 13 libraries drop Pascal;
[ADR 0007](decisions/0007-pascal-library-baseline.md)).

## `cuda.blas` — from `blastoff` + cublas features of `cust_raw`

- `blastoff/src/context.rs` → `cuda.blas.context` (`BlasContext`: `cublasCreate`/`SetStream`/`Destroy`)
- `blastoff/src/level1.rs` → `cuda.blas.level1` (axpy, copy, dot, nrm2, scal, swap, iamax, iamin, rot, ...)
- `blastoff/src/level3.rs` → `cuda.blas.level3` (`gemm`, strided batched gemm)
- `blastoff/src/error.rs` → `cuda.blas.error` (`BlasError { code: u32 }` + `@repr(u32) BlasStatus`, same
  shape as `cuda.error` per [ADR 0005](decisions/0005-error-model.md))
- `blastoff/src/raw/*` → `cuda.blas.sys` (raw `cublas*` symbols)
- `cublasLt`, `cublasXt` (cust_raw features) → `cuda.blas.sys` additions; high-level wrapper only if
  there is demand
- Datatypes: `BlasDatatype`, `GemmDatatype`, `Complex` (f32, f64, complex) → **pure** Blood traits
  that only report a discriminant (`fn tag() -> BlasDataType`), with dispatch by `match` inside the
  generic `needs`-bearing wrapper (traits and `impl`s cannot carry `needs`);
  `num_complex` types → `cuda.blas.complex` (`Complex32`, `Complex64` `@repr(C)` structs)
- Required DLLs: `cublas64_12.dll`, `cublasLt64_12.dll` (`nvidia-cublas-cu12` 12.9.2.10)
- Indexing stays **1-based** (cuBLAS semantics), as in blastoff.

## `cuda.cudnn` — from `cudnn` + `cudnn-sys`

The largest safe wrapper (75 files). Port order inside the package:

1. `sys` (raw `cudnn*` symbols; `cudnnHandle_t`, `cudnnStatus_t`, `cudnnDataType_t`)
2. `context`, `error`, `data_type`, `tensor` (descriptor + ops), `op` (op-tensor descriptor/ops)
3. `activation`, `pooling`, `softmax`, `reduction`, `dropout`
4. `convolution` (descriptor, config, mode, algo)
5. `rnn` (descriptor, data/layout/direction/input/clip/bias/algo enums)
6. `attention` (descriptor, seq data, weights kind), `math_type`, `nan_propagation`, `determinism`, `w_grad_mode`
7. `backend` (engine, engine config, heuristics, execution plan, graph, matmul, pointwise, reduction, conv cfg, tensor)
8. `backend/operation` (operation graph)

Required DLLs: `cudnn64_9.dll` plus the engine DLLs (`cudnn_ops64_9.dll`, `cudnn_cnn64_9.dll`,
`cudnn_adv64_9.dll`, `cudnn_engines_precompiled64_9.dll`, `cudnn_engines_runtime_compiled64_9.dll`,
`cudnn_engines_tensor_ir64_9.dll`, `cudnn_heuristic64_9.dll`, `cudnn_graph64_9.dll`,
`cudnn_ext64_9.dll`) — `nvidia-cudnn-cu12` 9.29.0.40 wheel.
**Pascal gap:** cuDNN 9.29 supports CC 7.5+ only, so numerical tests cannot run on the GTX 1060
with current cuDNN; early cuDNN 9.0 supported CC 5.0–9.0 (CUDA 11.8 line). See
[environment.md](environment.md#4-cuda-libraries-for-later-milestones).

## Pure-Blood packages

- **`cuda.ptx`** ← `ptx`: `lexer` (21 KiB Rust → `cuda.ptx.lexer`), `types` → `cuda.ptx.types`,
  `parser` → `cuda.ptx.parser`. No FFI (`caps: []`, no `ffi`). Tests: the rust-cuda lexer tests
  (14 KiB of cases) become `cuda.ptx.lexer_tests.blood`.
- **`cuda.nvrtc`** *(new)*: `LoadLibraryExA("nvrtc64_120_0.dll", …)` + `nvrtc-builtins64_*` from
  `nvidia-cuda-nvrtc-cu12` 12.9.86 (CUDA 13 NVRTC cannot target `sm_61`), `nvrtcCreateProgram`,
  `nvrtcCompileProgram`, `nvrtcGetPTX`/`nvrtcGetCUBIN`/`nvrtcGetProgramLog`, `nvrtcGetPTXSize`,
  `nvrtcDestroyProgram`. This is how Blood programs author kernels (ADR 0003). Includes a small
  `ProgramSource` builder and a `compile_to_ptx(lib, source, options) -> Compiled` API.
- **`cuda.nvvm`** ← `nvvm` (44 KiB single file): libNVVM functions (`nvvmCreateProgram`,
  `nvvmAddModuleToProgram`, `nvvmCompileProgram`, `nvvmGetCompiledResult`, `nvvmVersion`,
  `nvvmIRVersion`, `nvvmGetProgramLog`) + option enums. DLL: `nvvm64_40_0.dll`, in the
  `nvidia-cuda-nvcc-cu12` 12.9.86 wheel (`nvidia/cuda_nvcc/nvvm/bin/`) or Toolkit
  `nvvm\bin\x64\`; `libdevice.10.bc` sits beside it.
- **`cuda.nvptx`** ← `ptx_compiler`: **deferred.** nvPTXCompiler ships as a static library only on
  Windows (`lib\x64\nvptxcompiler_static.lib`, Toolkit 13.0.2) — there is no DLL to runtime-load,
  and linking it would need the Toolkit at build time. `ptxas` 12.9 from the nvcc wheel covers
  PTX → cubin offline ([ADR 0007](decisions/0007-pascal-library-baseline.md)).

## `cuda.optix` — from `optix-sys` + `optix`

Host-side OptiX 7.x/8.x bindings (device context, module, program groups, pipeline, shader binding
table, launch, denoiser) loaded from `nvoptix_7_host.dll`. Hardware status: **OptiX 7.1/8.1 docs
list Maxwell+ (`sm_50`+) as supported**, so a software path on the GTX 1060 is plausible; OptiX
9.1's current docs say Turing+ and RT-core acceleration needs an RTX-class GPU. M9 delivers
compile + symbol-load tests; any runtime path that happens to work on the GTX 1060 is recorded,
the rest is marked untested. `optix_device` (device-side programs) is not portable; OptiX programs
would be written in CUDA C via NVRTC.

## Not portable — and what replaces it

| rust-cuda | Why it cannot be ported | Replacement in Blood CUDA |
|---|---|---|
| `rustc_codegen_nvvm` (+`_macros`) | A rustc codegen backend; needs rustc internals | No equivalent. Kernels are PTX ([`cuda.ptx`]), NVRTC-compiled CUDA C (`cuda.nvrtc`), NVVM IR (`cuda.nvvm`), or prebuilt cubin/fatbin loaded with `cuda` |
| `cuda_std` (+`_macros`) | Device-side library compiled *by* `rustc_codegen_nvvm`; `intrinsics.rs` is 145 KiB of NVVM intrinsics | Not needed: device code is CUDA C (NVRTC) or PTX |
| `gpu_rand` | Device-side RNG kernels on `cuda_std` | Not needed; host-side RNG can feed kernels as data |
| `optix_device` (+`_macros`) | Device-side OptiX programs on `cuda_std` | Written in CUDA C via NVRTC |
| `cuda_builder` | Drives `rustc_codegen_nvvm` from `build.rs` | `cuda.nvrtc` for runtime compile; an optional `nvcc`/`ptxas` invocation helper for offline builds (M3) |

## What stays the same

- Public names where rust-cuda has them: `Device`, `Context`, `Module`, `Function`, `Stream`,
  `Event`, `DeviceBuffer`, `DeviceBox`, `DeviceSlice`, `LockedBuffer`, `UnifiedBuffer`, `Linker`,
  `Graph`, `BlasContext`, `DeviceCopy` — so a reader of the rust-cuda guide can find their way.
- `CUresult`/`CUdevice_attribute`/`CU_*` flag values, struct layouts, and 1-based cuBLAS indexing.
- The test intent of rust-cuda's `resources/add.ptx` (vector add kernel `sum`) — reused as the
  first live GPU fixture (see [testing.md](testing.md)).

## What changes on purpose

- Errors are `fails { cuda.Error }` instead of `Result<T, CudaError>`; no `Drop`, no panics from
  `.unwrap()`, no `#[non_exhaustive]`.
- No `unsafe` blocks: raw pointers and `std.Unsafe` exist only inside `.sys` modules and
  `from_raw` constructors.
- No proc macros and no blanket impls: `DeviceCopy` is an **empty marker trait** implemented
  by hand for primitives and per `@derive(Copy)` user struct; traits carry no `needs` (pure
  discriminants only).
- No lifetimes: `Function` borrows its `Module` by documented convention, not by type.
