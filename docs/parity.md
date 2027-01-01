# Parity matrix — rust-cuda → Blood CUDA

What of the rust-cuda ecosystem is ported, replaced, deferred or not portable — and **which test
proves it**. Every "ported" row names a live test that ran on this machine (GTX 1060 6 GB,
`sm_61`, driver 582.66 / CUDA API 13.0, CUDA 12.9 libraries), or an example in `examples/` when
the evidence is a runnable program. The as-built notes in [milestones.md](milestones.md) carry the
probe numbers behind the non-obvious calls.

Vocabulary: **ported** = implemented + live-tested; **ported, untested** = implemented, no live
path on this hardware (reason given); **replaced** = different mechanism, same goal;
**deferred** = milestone not started (no code); **not portable** = Rust-specific (device-side
codegen / proc-macros).

Test names are abbreviated: `cuda/M2: …` means a test in `cuda/m2_tests.blood` (the full 64-test
list is `grep -rn '^test "' */`). Examples: `ex:gemm` = `blood run gemm.main` in `examples/gemm/`.

## 1. rust-cuda crates (20 directories in the snapshot)

| rust-cuda crate | Blood target | Status | Evidence |
|---|---|---|---|
| `cust` | `cuda/` | **ported** | 26 tests in `cuda/sys_tests`, `sum_tests`, `m2_tests`, `safety_tests` |
| `cust_raw` | `cuda.sys`, `cuda.runtime.sys`, `cuda.blas.sys`, `cuda.nvvm.sys` | **ported** (runtime loading) | `cuda/M0: driver opens…`, `M4: runtime version…`, `M5: cublas64_12 loads…`, `M8: nvvm64_40_0.dll loads…` |
| `cust_core` | `cuda.memory.DeviceCopy` (marker trait) | **replaced** | `M1: sum kernel end-to-end…` (`DeviceBuffer<T: DeviceCopy>`) |
| `cust_derive` | — (`@derive(Copy)` + manual `DeviceCopy` impls) | **replaced** | `cuda/memory.blood` impls for the 11 primitives |
| `blastoff` | `cuda.blas/` | **ported** | 6 tests in `blas_tests.blood`, `ex:gemm` |
| `ptx` | `cuda.ptx/` (lexer + keyword tables; **parser not ported**) | **partial** | 15 tests in `cuda.ptx/*_tests.blood`, `ex:ptx_lex` |
| `nvvm` | `cuda.nvvm/` | **ported** | 4 tests in `nvvm_tests.blood`, `ex:nvvm_scale` |
| `ptx_compiler` | `cuda.nvptx` | **deferred** — no nvPTXCompiler DLL on Windows ([ADR 0007](decisions/0007-pascal-library-baseline.md)); `ptxas` 12.9 sits in `cuda-libs\ptxas-12.9\ptxas.exe` | — |
| `cudnn` | `cuda.cudnn` | **deferred** (M7) — cuDNN 9.29 needs CC 7.5+; wheel 666 MiB | — |
| `cudnn-sys` | `cuda.cudnn.sys` | **deferred** (M7) | — |
| `optix-sys`, `optix` | `cuda.optix` | **deferred** (M9) — no `nvoptix_7_host.dll` in the pip wheels | — |
| `rustc_codegen_nvvm` (+ `_macros`) | — | **not portable** (rustc backend) | replaced by NVRTC (`M3: NVRTC 12.9 compiles CUDA C…`) and libNVVM (`M8: NVVM IR dscale…`) |
| `cuda_std` (+ `_macros`) | — | **not portable** (device-side Rust) | kernels are PTX / CUDA C / NVVM IR ([ADR 0003](decisions/0003-kernel-authoring.md)) |
| `gpu_rand` | — | **not portable** (on `cuda_std`) | — |
| `optix_device` (+ `_macros`) | — | **not portable** (device-side OptiX) | — |
| `cuda_builder` | — | **replaced** — NVRTC / `nvcc`-free build; `blood build` + runtime DLL loading | `M3: NVRTC …`, `cuda/sys_tests` (no link-time CUDA) |

Additions with no rust-cuda counterpart: `cuda.nvrtc/` (NVRTC 12.9 — 4 tests), `cuda.fft/`
(cuFFT 11.4.1 — 5 tests), `examples/` (6 runnable programs).

## 2. `cust` items → `cuda`

| rust-cuda item | Blood item | Status | Test |
|---|---|---|---|
| `Driver::new` / `init` | `cuda.sys.Driver.open` / `cuda.init` | ported | `M0: driver opens, cuInit, version 13000…`; `M0: opening a missing DLL fails cleanly…` |
| `CudaDevice` (name, total mem, uuid, attributes, count) | `cuda.device.Device.{get,count,name,total_memory,uuid,attribute}` | ported | `M0: driver opens…` (name, version); `M1: sum kernel…` |
| `CudaContext` (create/destroy/sync, cache config, limits) | `cuda.context.Context.{create,create_with_flags,close,synchronize,set_cache_config,set_limit,…}` | ported (compile + used by every test) | every live test builds a context; `M2: Context.create_legacy…` |
| `CudaContext::create_legacy` (`cuCtxCreate_v2`) | `Context.create_legacy` | ported | `M2: Context.create_legacy (cuCtxCreate_v2) makes the new context current` |
| `PrimaryContext` | `cuda.context.PrimaryCtx.{retain,release,reset,set_flags,context}` | ported | every live test (`PrimaryCtx.retain` / `release`) |
| `push`/`pop` current context | `Context.push` / `Context.pop` | ported (compiled, not exercised live) | — (no dedicated test) |
| `Module::from_ptx` / `from_cubin` / `from_fatbin` | `cuda.module.Module.{from_ptx,from_cubin,from_fatbin}` | ported | `M1: sum kernel…` (ptx); `M1: loading a garbage cubin fails…`; `M3: NVRTC compile_to_cubin…` (cubin) |
| `Module::from_ptx` with JIT options | `Module.from_ptx_with` (`ModuleJitOption`) | ported | `M1: Module.from_ptx_with (OptLevel 0)…` |
| `CudaFunction` (launch, params, attributes, cache/shared config, occupancy) | `cuda.function.Function.{launch,attribute,set_cache_config,set_shared_memory_config,max_active_blocks,suggested_launch_config,available_dynamic_smem}` + `KernelParams`, `Grid`, `Block` | ported | `M1: sum kernel…`, `M1: Module.from_ptx_with…` (attributes); occupancy helpers compiled, no live assert |
| `CudaStream` (create/flags/priority/query/sync) | `cuda.stream.Stream.{create,create_with_priority,flags,priority,query,synchronize,wait_event}` | ported | `M1: non-blocking stream launch, query, wait_event and flags` |
| stream attributes (`cuStreamSetAttribute` sync policy) | `Stream.set_sync_policy` / `Stream.sync_policy` | ported | `M2: stream sync-policy attribute round-trips; write_value32 / wait_value32…` |
| stream memory ops (`cuStreamWriteValue32`/`WaitValue32`, 64-bit) | `Stream.{write_value32,wait_value32,write_value64,wait_value64}` | ported; 64-bit answers 801 on this driver | same test (asserts 801) |
| `cuStreamBatchMemOp_v2` | `BatchOps` + `Stream.batch_mem_op` | ported (32-bit ops; 64-bit entries 801) | `M2: cuStreamBatchMemOp_v2 writes, waits and barriers in one batch` |
| `cuStreamAddCallback` | `Stream.add_callback` (real `@c_fn` export) | ported | `M2: cuStreamAddCallback runs the Blood callback…` |
| `CudaEvent` (create flags, record, query, sync, elapsed) | `cuda.event.Event.{create,record,query,synchronize,elapsed_f32,close}` | ported | `M1: sum kernel end-to-end…` (record/elapsed); `M1: non-blocking stream…` |
| `DeviceBox`/`DeviceBuffer`-style allocation | `cuda.memory.DeviceBuffer<T>` (uninitialized, zeroed, alloc_async, from_bytes, fill8/16/32, free, free_async) + `malloc_pitched`/`free_pitched` | ported | `M1: sum kernel…`; `M1: async allocation, fills, mem_get_info, locked and managed memory` |
| `memcpy` / `memcpy_async` / `memset` | `memcpy_htod`, `memcpy_dtoh`, `memcpy_dtod`, `memcpy_dtod_async`, `memcpy_2d`, typed `copy_htod_*`/`copy_dtoh_*` | ported | `M1: sum kernel…`, `M1: cuMemcpy2D_v2 device-to-device…`, `M1: async allocation…` |
| locked (pinned) memory | `cuda.memory.LockedBuffer` | ported | `M1: async allocation…`; `M2: cuStreamAddCallback…` |
| unified (managed) memory, `mem_advise`, `mem_prefetch_async` | `UnifiedBuffer`, `mem_advise`, `mem_prefetch_async` | ported; prefetch answers 101 on WDDM (probe) | `M1: async allocation, fills, mem_get_info, locked and managed memory` |
| `mem_get_info` | `cuda.memory.mem_get_info` | ported | same test |
| `Linker` (cuLinkCreate/AddData/Complete/Destroy) | `cuda.link.Linker` | ported | `M1: cuLinkCreate_v2 / cuLinkAddData_v2 / cuLinkComplete JIT-links PTX…` |
| `CudaGraph` (create, add kernel node, instantiate, launch, nodes, node type, params, debug dot) | `cuda.graph.{Graph,GraphNode,GraphExec,KernelInvocation,GraphNodeType}` | ported | `M2: CUDA graph with a kernel node instantiates, launches and computes sum`; `M2: cuGraphDebugDotPrint wrote a dot file` |
| `CudaArray` (create, descriptor, destroy) | `cuda.array.DeviceArray` (`create_2d`, `descriptor`, `destroy`) | ported; `cuMemcpyHtoA_v2`/`AtoH_v2` answer 1 on this driver | `M2: 2D CUDA array create, HtoA/AtoH round-trip and descriptor readback` |
| `CudaTexture` / `CudaSurface` (resource desc, create, destroy) | `cuda.texture.TextureObject`, `cuda.surface.SurfaceObject`, word-encoded `CUDA_RESOURCE_DESC` / `CUDA_TEXTURE_DESC` | ported | `M2: texture object over a linear buffer and surface object over a 2D array…`; kernel-side: `M2: a kernel fetches a texture object…`, `M2: a kernel writes and reads a surface object…` |
| external memory (`cuImportExternalMemory`, `cuExternalMemoryGetMappedBuffer`, `cuDestroyExternalMemory`) | `cuda.external.ExternalMemory` | ported (KMT import / destroy); `GetMappedBuffer` behaviour is process-dependent | `M2: cuImportExternalMemory imports the exported KMT handle and maps a buffer` |
| external semaphores | `cuda.external.Semaphore` (`import_win32`, `import_win32_kmt`, `signal_async`, `wait_async`, `destroy`) | **ported, untested** — no valid handle source here (CreateSemaphoreW NT handle → 999, KMT → 1) | `M2: external semaphore import — a Win32 semaphore handle answers 999, a KMT handle 1` (failure paths only) |
| — (new in CUDA 10+) VMM: `cuMemCreate`/`cuMemMap`/shareable handles | `cuda.vmm` (`MemoryAllocation`, `granularity`, `export_shareable_handle`, `import_shareable_handle`, `address_reserve`, `map`, `unmap`, `set_device_access`) | ported | `M2: VMM allocation exports a Win32 KMT handle, re-imports, maps and reads back` |
| `cust::error::CudaError` / `CUresult` | `cuda.error.Error` + `cuda.error.check` / `Error.code` | ported | `T0: check() maps 0 to success and non-zero to Error.Cuda`; `M1: loading a garbage cubin…` |
| `cust::sys` (raw `CUresult`, enums) | `cuda.sys` (132 symbols / 156 `@indirect` ops, constants, `@repr(C)` structs) | ported | driver-backed `cuda` tests use this table |

Not ported from `cust` (present in Rust, absent here): `CudaDevice::total_memory`-style queries
beyond the attribute path are covered; **`cuGraphGetEdges`**, **`cuLaunchKernelEx` (launch
attributes)**, **`cuStreamBeginCapture`/`EndCapture`** (stream capture), **`cuMemPool*`**, and
`Module::get_global` beyond `Module.global` are not wrapped — see §8.

## 3. `blastoff` → `cuda.blas`

| blastoff item | Blood item | Test |
|---|---|---|
| `BlasContext` (handle, stream, pointer mode) | `cuda.blas.BlasContext.{create,destroy,set_stream,stream_raw,set_pointer_mode,version}` | `M5: cublas64_12 loads…`; `M5: BlasContext.set_stream binds a driver Stream…` |
| `BlasError` | `cuda.blas.BlasError` (`LibUnavailable`, `MissingSymbol`, `NullHandle`, `Status { code }`) | `M5: cublas64_12 loads…` (status strings) |
| `gemm` (f32/f64) | `cuda.blas.gemm<T: BlasDatatype>` | `M5: gemm 64x64 f32 matches a CPU reference…`; `M5: gemm 16x16 f64 matches a CPU reference (transposed A path)`; `ex:gemm` |
| `gemm_strided_batched` | `gemm_strided_batched<T>` | `M5: gemm_strided_batched f32 — 3 batches of 8x8` |
| `dot`, `nrm2`, `axpy`, `iamax`, `scal` | `dot<T>`, `nrm2<T>`, `axpy<T>`, `iamax<T>`, `scal<T>` | `M5: level 1 f32 — dot, nrm2, axpy, iamax (1-based), scal` |
| `BlasDatatype` / `GemmDatatype` traits | `cuda.blas.BlasDatatype` (`dtype`, `elem_bytes`, `to_f64`, `from_f64`; f32/f64) | same tests (generic dispatch) |
| complex types (`Complex32`/`Complex64`), `copy`/`swap`/`rot`/`asum`/`iamin`, `gemm_ex` (mixed precision), `cublasLt` | — | **not wrapped** (§8) |

## 4. `ptx` → `cuda.ptx`

| ptx item | Blood item | Test |
|---|---|---|
| `lexer` (all token kinds, literals, comments, spans, errors) | `cuda.ptx.lexer.tokenize([u8]) -> Vec<Token>` | 11 tests `ptx lexer: …` (punctuation, idents, directives, instructions, literals, comments, `.0/.1/.2`, spans, errors, `sum_sm61.ptx`) |
| keyword tables (directives, instructions, options, reserved types) | `cuda.ptx.types_gen` enums + `parse` functions | 4 tests `ptx tables: every … keyword parses` |
| `parser` (AST) / `analyzer` | — | **not ported** (§8) |

## 5. `nvvm` → `cuda.nvvm`

| nvvm item | Blood item | Test |
|---|---|---|
| `Nvvm::new`, `version`, `ir_version` | `cuda.nvvm.NvvmLib.{open,open_path,close,version,ir_version}` | `M8: nvvm64_40_0.dll loads; nvvmVersion is 2.0 and nvvmIRVersion is 2.0 / dbg 3.2` |
| `Program::new`, `add_module`, `compile`, `compiled_result`, `program_log`, `destroy` | `Program.{add_module,verify,compile,ptx,log,destroy}`, `NvvmLib.compile_to_ptx` | `M8: NVVM IR dscale compiles to PTX for compute_61 and cuda launches it…`; `M8: bad option answers NVVM_ERROR_INVALID_OPTION (7)…`; `M8: IR without !nvvmir.version fails with CompileFailed…` |
| option enums (`O<0..3>`, `ARCH`, `FTZ`, …) | options as `std.ffi.CStr` (`c"-opt=3"`, `c"-arch=compute_61"`, …) — **replaced** by raw option strings | same tests |
| `libdevice.10.bc` path handling | libdevice ships beside the DLL (`cuda-libs\nvvm-12.9\libdevice\`); no wrapper — add it as a module yourself | — (not wrapped) |

## 6. Resolved exports

The [114 cust source names](reference/cust-driver-symbols.md) include names that macros redirect to versioned exports. One driver export may have several typed Blood operations. Comparing totals alone says nothing about which behaviors overlap or how thoroughly they were tested.

| sys layer | Exports resolved | Notes |
|---|---|---|
| `cuda.sys` | 132 (`cu*`) | 156 `@indirect` ops; the rest of `nvcuda.dll`'s 717 exports are unwrapped |
| `cuda.runtime.sys` | 26 (`cuda*`) | of `cudart64_12.dll`'s 446 `cuda*` exports |
| `cuda.blas.sys` | 21 (`cublas*`) | of `cublas64_12.dll`'s 747 exports; `cublasLt64_12.dll` not loaded |
| `cuda.fft.sys` | 8 (`cufft*`) | of `cufft64_11.dll`'s 59 exports (no cuFFT in rust-cuda) |
| `cuda.nvvm.sys` | 11 (`nvvm*`) | libNVVM full program API |
| `cuda.nvrtc.sys` | 11 (`nvrtc*`) | NVRTC 12.9 (no rust-cuda counterpart) |

## 7. Examples (`examples/`, run with `blood run <name>.main`)

| example | Shows | Output on this machine |
|---|---|---|
| `add_kernel` | driver + PTX `sum` via `KernelParams` | `add_kernel: 1024 elements, out[i] == x[i] + y[i] -- OK` |
| `nvrtc_add` | NVRTC 12.9 compiles CUDA C, `cuda` launches it | `nvrtc_add: NVRTC 12.9 compiled vadd -> PTX, 256 elements -- OK` |
| `gemm` | cuBLAS 64×64 f32 gemm vs CPU reference | `gemm: 64x64 f32 cuBLAS gemm vs CPU reference, max abs diff = 0.0 -- OK` |
| `fft` | cuFFT C2C n=16 vs naive DFT | `fft: C2C n=16 f32 vs naive DFT, max abs diff = 9.596490713192907e-7 -- OK` |
| `nvvm_scale` | libNVVM NVVM IR 2.0 → PTX → launch | `nvvm_scale: NVVM 2.0 compiled dscale -> PTX (sm_61), 8 elements -- OK` |
| `ptx_lex` | `cuda.ptx` lexer on a PTX module | `ptx_lex: 46 tokens, 9 directives, 4 instructions, first kind TokenKind.Directive -- OK` |

`conv` (cuDNN) from the M10 plan is not written: `cuda.cudnn` is M7 and does not exist yet.

## 8. Gaps and untested items (nothing hidden)

| Gap | State |
|---|---|
| `cuda.cudnn` (M7) | not started — cuDNN 9.29 wheel is 666 MiB and needs CC 7.5+ (GTX 1060 is 6.1), so only loader / descriptor tests could run here |
| `cuda.optix` (M9) | not started — `nvoptix_7_host.dll` ships with the driver/ Toolkit, not the pip wheels |
| `cuda.nvptx` | deferred (no DLL); `ptxas.exe` 12.9 is extracted (`cuda-libs\ptxas-12.9\`) but not wrapped or tested — the `add_sm61.cubin` M1 follow-up (build with `ptxas --gpu-name sm_61`) is still open |
| `cuda.ptx` parser/analyzer | not ported (lexer + keyword tables only) |
| `cuMemcpyHtoA_v2` / `cuMemcpyAtoH_v2` | return `CUDA_ERROR_INVALID_VALUE` (1) on this driver; 2-D copies are used instead (`M2: 2D CUDA array…` asserts the 1) |
| 64-bit stream memory ops | `CUDA_ERROR_NOT_SUPPORTED` (801) on this driver (asserted in two tests) |
| external semaphores (live) | no valid handle source in this harness; `signal_async`/`wait_async` compile-checked only |
| `cuExternalMemoryGetMappedBuffer` | process-dependent answer (fresh ctypes process → 1; Blood test binary → device pointer); `cuMemMap` is the working generic route |
| `cuMemPrefetchAsync_v2` | 101 (`CUDA_ERROR_INVALID_CONTEXT`-class) on WDDM (probe) |
| stream capture (`cuStreamBeginCapture_v2`), `cuLaunchKernelEx` attributes, `cuGraphGetEdges_v2`, `cuMemPool*`, `cuMemGetHandleForAddressRange`, `cuMemRetainAllocationHandle`, `cuMemAdvise` on VMM ranges | not wrapped |
| `cublasLt64_12.dll` (Lt API, `gemmEx`, mixed precision), BLAS complex types, `copy`/`swap`/`rot`/`asum`/`iamin` | not wrapped |
| cuFFT: `cufftPlanMany`, `cufftXt*`, batched `>1` plans, `cufftSetAutoAllocation` / `cufftSetWorkArea` | not wrapped (1-D `plan_1d` only) |
| libNVVM: `libdevice` linking helper, lazy modules (`nvvmLazyAddModuleToProgram`), compile-option enum type | not wrapped |
| `cuda.runtime`: `cudaMallocHost`/`cudaHostAlloc`, `cudaLaunchKernel`, `cudaGetDeviceProperties`, `cudaMemcpy2D` | not wrapped (streams/events/memory path only) |
| `Context.push`/`pop`, occupancy helpers, `Function.available_dynamic_smem` | compiled, no live assert |
| NVVM/PTX → cubin from run time | PTX is JITed by the driver (`Module.from_ptx`) or via NVRTC `compile_to_cubin`; `ptxas` not wrapped |
