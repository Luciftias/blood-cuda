# Milestones

Each milestone ends green: `blood check`, `blood lint`, `blood test` (Tier 0 + the live-GPU tests
that apply), docs updated in the same change. A milestone is not done until its **exit criteria**
are demonstrated on the GTX 1060. (PowerShell 5.1 has no `&&`: run the three commands separately.)

**MVP = M0 + M1 + M3** — a Blood program that loads PTX/NVRTC-compiled CUDA C, launches a kernel on
the GTX 1060 and reads the result back. M2 and M4–M10 follow. M1 is built as a single `cuda`
package; other workspace members appear when their milestone starts.

| # | Milestone | Status |
|---|---|---|
| M0 | Toolchain + scaffold + launch spike + live driver smoke test | ☑ done 2026-12-31 |
| M1 | `cuda` core driver API (cust core) | ☑ core done 2026-12-31 (see as-built notes) |
| M3 | `cuda.ptx` + `cuda.nvrtc` + kernel fixtures *(part of the MVP)* | ☑ done 2026-12-31 — **MVP complete** |
| M2 | `cuda` remaining driver surface (legacy ctx, graph, texture, surface, array, external) | ✅ part 1–4 done 2026-12-31 — graphs, arrays, texture/surface (host + kernel side), legacy ctx, stream attributes + write/wait value32, VMM + external memory, `Stream.add_callback` (real `@c_fn`), `Stream.batch_mem_op`, external semaphores (import only: 999/1); open: 64-bit batch entries (driver 801), `cuMemGetHandleForAddressRange`, live external-semaphore round-trip |
| M4 | `cuda.runtime` (cudart 12.9) | ✅ 2026-12-31 — `RuntimeLib` (26 exports), checked errors, device queries, `RuntimeBuffer` (malloc/memcpy/memset/async), streams, events; runtime buffer drives a driver `sum` kernel |
| M5 | `cuda.blas` (blastoff, cuBLAS 12.9) | ✅ 2026-12-31 — `BlasLib`/`BlasContext` (21 exports), `BlasDatatype` trait; `gemm` 64×64 f32 + 16×16 f64 vs CPU reference, strided batched, `dot`/`nrm2`/`axpy`/`iamax`/`scal`, `set_stream` ↔ driver `Stream`; `cublasLt` not wrapped |
| M6 | `cuda.fft` *(optional)* | ✅ 2026-12-31 — `FftLib`/`FftPlan` (8 exports), `plan_1d`, `exec` (C2C/Z2Z/R2C/C2R), `set_stream`; C2C f32 + Z2Z f64 vs a naive DFT, R2C/C2R, stream test |
| M7 | `cuda.cudnn` (7a–7g) — constrained by the Pascal/cuDNN gap | ☐ |
| M8 | `cuda.nvvm` *(nvPTXCompiler wrapper deferred — no Windows DLL)* | ✅ 2026-12-31 — `NvvmLib`/`Program` (11 exports), `nvvmVersion` 2.0, `nvvmIRVersion` 2.0/3.2, hand-written NVVM IR 2.0 `dscale` → PTX for `compute_61` → launched on the GTX 1060; invalid option 7, missing `!nvvmir.version` → `CompileFailed` |
| M9 | `cuda.optix` (host bindings; OptiX 7.x/8.x API) | ☐ |
| M10 | Docs, examples, parity matrix | ✅ 2026-12-31 — 6 examples under `examples/` (`blood run <name>.main`, all OK on the GTX 1060), `docs/parity.md` (crate + item matrix with test evidence, gaps ledger), `docs/testing.md` + fixtures README brought in line with the code |
| M11 | Project website (`site/`) | ◐ 2027-01-01 — [redesign and captioned introduction published](https://luciftias.github.io/blood-cuda/). Manual WCAG review remains open. |

---

## M0 — Toolchain, scaffold, launch spike, first live call

**Goal:** prove the chain — Blood compiler → FFI to `kernel32` → `LoadLibraryExA("nvcuda.dll")` →
`GetProcAddress` → `@indirect` call → real `CUresult` — and settle the two Blood questions that
could change the API shape, before wrapper code is written.

Work:

1. Toolchain ([environment.md §3](environment.md#3-toolchain-bootstrap-m0--done-2026-12-31)):
   LLVM (winget) → VS BuildTools **C++ workload** (winget, admin) → Blood v0.0.28 installer →
   `hello` check. Record what works.
2. **Spike S1–S4** ([ADR 0008](decisions/0008-kernel-params.md)) in one throw-away test package:
   - S1: `@indirect` op with `mut out: u64` / `mut out: i32` — does the out value come back?
   - S2: can Blood take the address of a local / slice element (any std API)?
   - S3: `cuMemAllocHost_v2` arena + `MutPtr.write` + `cuLaunchKernel(base + ptrs_off)` launches
     `sum` correctly?
   - S4: if S3 fails, does the `extra` / `CU_LAUNCH_PARAM_BUFFER_POINTER` form in the same arena
     work?
   Write the answers into ADR 0008 (decide S3 vs simpler design vs C-shim exception).
3. Scaffold the package: `workspace.blood` with `members: ["cuda"]`, `cuda/package.blood` with
   `name: "cuda"`, `caps: []`,
   `ffi: Ffi { symbols: ["@indirect", "LoadLibraryExA", "GetModuleHandleA", "GetProcAddress", "FreeLibrary"] }`.
4. `cuda/sys.blood` (`namespace cuda.sys`): `WinKernel` extern service (kernel32), `CuCall` extern
   service with a handful of typed `@indirect` ops, `linear struct Driver { hmod, syms }`,
   `Driver.open`, `Driver.close`, `Driver.resolve`.
5. `cuda/sys_tests.blood`: a live test that opens the driver, resolves and calls `cuInit`,
   `cuDriverGetVersion`, `cuDeviceGetCount`, `cuDeviceGet`, `cuDeviceGetName`, `cuDeviceTotalMem_v2`,
   `cuDeviceGetAttribute` (75, 76, 16, 13) and checks the values recorded in
   [environment.md §2](environment.md#2-gpu-probe-2026-12-31).
6. Record in `docs/decisions/` any syntax discovery that changes the `@indirect` conventions.

**Exit criteria**

- `blood test` green; `blood check` and `blood lint` clean.
- Live test output on this machine: version `13000`, count `1`, name `NVIDIA GeForce GTX 1060 6GB`,
  total memory `6442319872`, CC `6.1`, 10 SMs.
- `Driver.open` on a bogus DLL name returns `Error.DriverUnavailable` instead of crashing.
- ADR 0008 updated with the S1–S4 answers; the KernelParams design in `docs/api-surface.md`
  matches the answer.

## M1 — `cuda` core driver API (cust core)

**Goal:** everything a program needs to run a kernel, minus the long tail. One package `cuda`.
Every driver call takes `d: Driver` first ([ADR 0006](decisions/0006-driver-handle-and-codegen.md)).

| Module | Contents | Symbols (see [reference](reference/cust-driver-symbols.md)) |
|---|---|---|
| `cuda.error` | `Error` (not `Copy`), `CuResult` (`@repr(u32)`), mapping, `cuGetErrorName`/`cuGetErrorString` | `cuGetErrorString`, `cuGetErrorName` |
| `cuda` | `Driver.open/close/resolve`, `init(d)`, `driver_version(d)`, `ApiVersion` | `cuInit`, `cuDriverGetVersion` |
| `cuda.device` | `Device`, `DeviceAttribute` | `cuDeviceGet*`, `cuDeviceTotalMem_v2` |
| `cuda.context` | `Context` (create/flags/limits/cache/smem/sync/push/pop/set_current), `PrimaryCtx` | `cuCtxCreate_v4`, `cuCtxDestroy_v2`, `cuCtx*`, `cuDevicePrimaryCtx*_v2` |
| `cuda.module` | `Module` (`from_ptx`, `from_cubin`, `from_fatbin`, `from_ptx_with`), `ModuleJitOption` | `cuModuleLoad*`, `cuModuleGetFunction`, `cuModuleGetGlobal_v2`, `cuModuleUnload` |
| `cuda.function` | `Function`, `Grid`, `Block`, `KernelParams`, launch, attributes, occupancy | `cuLaunchKernel`, `cuFuncGetAttribute`, `cuFuncSet*Config`, `cuOccupancy*` |
| `cuda.stream` | `Stream`, `StreamFlags`, `StreamRef` | `cuStreamCreateWithPriority`, `cuStreamDestroy_v2`, `cuStreamSynchronize`, `cuStreamWaitEvent`, `cuStreamGetFlags/Priority`, `cuStreamQuery` (added for `Stream.query`); `cuStreamAddCallback` (M2) |
| `cuda.event` | `Event`, `EventFlags`, `EventStatus` | `cuEventCreate`, `cuEventRecord`, `cuEventQuery`, `cuEventSynchronize`, `cuEventElapsedTime`, `cuEventDestroy_v2` |
| `cuda.memory` | `DeviceBuffer<T>`, `DeviceBox<T>`, `DevicePtr`, malloc/free (+async), locked, unified + advise/prefetch, memcpy 1D/2D (+async), memset 8/16/32, `mem_get_info` | `cuMemAlloc_v2`, `cuMemFree_v2`, `cuMemAllocAsync`, `cuMemFreeAsync`, `cuMemAllocManaged`, `cuMemAllocHost_v2`, `cuMemFreeHost`, `cuMemAllocPitch_v2`, `cuMemGetInfo_v2`, `cuMemcpy*`, `cuMemsetD*`, `cuMemAdvise_v2`, `cuMemPrefetchAsync_v2` (+ `CUmemLocation` struct) |
| `cuda.link` | `Linker` (create/add/complete/close) | `cuLinkCreate_v2`, `cuLinkAddData_v2`, `cuLinkComplete`, `cuLinkDestroy` |
| `cuda.device_copy` | `DeviceCopy` marker trait + impls for primitives | — |

Generator: `tools/gen_cuda_bindings` (Blood) reads `reference/cuda-13/cuda.h`, emits
`cuda/sys_gen.blood` (ops, `Symbols`, constants, structs); output checked in, `--check` must give an
empty diff. M1 may start from a hand-transcribed M1 symbol set and switch to generated output
before the milestone closes.

Fixtures (`cuda/fixtures/`, SHA-256 + origin in `cuda/fixtures/README.md`):
- `add.ptx` — original rust-cuda `sum(x, y, out, count)`, **verified JIT+launch on this driver**;
- `sum_sm61.ptx` — same kernel, `.version 6.1` / `.target sm_61`, **verified**;
- `add_sm61.cubin` — built from the same kernel with `ptxas` 12.9 (`--gpu-name sm_61`), the cubin
  success fixture;
- `add.cubin` (rust-cuda) stays as a **negative** fixture: it returns `209` `NO_BINARY_FOR_GPU`.

**Exit criteria**

- Live: allocate two 1024-element `f32` buffers + output, copy from host, launch `sum` with
  `Grid.xyz((1024+255)/256, 1, 1)`, `Block.x(256)`, copy back, `out[i] == x[i] + y[i]` exactly —
  once with `add.ptx` and once with `sum_sm61.ptx`, plus once each from `add_sm61.cubin` and a
  `Linker`-built module.
- Live: `cuMemcpy2D_v2` round-trip with a `CUDA_MEMCPY2D` struct; `cuMemGetInfo_v2` sane;
  `cuMemAllocAsync`/`cuMemFreeAsync` on the default stream; event `elapsed_f32` ≥ 0;
  `cuMemAdvise_v2` / `cuMemPrefetchAsync_v2` return a documented code on this GPU (works or a
  recorded `CUresult`); `Module.from_cubin(add.cubin)` → `Error.Cuda { code: 209 }`.
- Live: primary context retain/release cycle, `Context.create`/`close` (4-arg v4),
  `set_current`/`push`/`pop`.
- Tier 0: `std.mem.size_of<CUDA_MEMCPY2D>() == 128`, `std.mem.offset_of<CUDA_MEMCPY2D>("dstPitch") == 104`,
  `std.mem.size_of<CUmemLocation>() == 8`; `CuResult` mapping table; `Error` not `Copy`.
- A `linear` leak (not freeing a buffer) fails to compile — documented manual check + diagnostic
  code in `docs/reference/compile-fail.md`.

### M1 as-built notes (2026-12-31)

- **Files**: `cuda/sys.blood` (loader, `Driver`, error text), `cuda/sys_gen.blood` (generated
  `CuCall` ops, `Symbols`, `cu*` raw helpers, constants, `CUmemLocation`/`CUDA_MEMCPY2D`),
  `cuda/error.blood` (`Error`, `CuResult`, `check`), `cuda/cuda.blood` (`init`, `driver_version`),
  `cuda/device.blood`, `cuda/context.blood`, `cuda/module.blood`, `cuda/function.blood`,
  `cuda/stream.blood`, `cuda/event.blood`, `cuda/memory.blood`, `cuda/link.blood`.
- **`@indirect` ops are sealed to their declaring namespace.** `CuCall`'s ops can only be called
  from `cuda.sys`, so `sys_gen.blood` also emits one `pub fn cuXxx(d, …)` raw helper per op in the
  same namespace; other modules call `cuda.sys.cuDeviceGetCount(d, mut count)` etc.
- **`Symbols` is not `Copy`** (672 bytes, lint `large_copy_struct`): `Driver` owns it, wrappers read
  a single field by borrow.
- **`Driver.open_named(name: std.ffi.CStr)`** added (test of `DriverUnavailable`); `Driver.open()`
  is `open_named(c"nvcuda.dll")?`.
- **`std.ffi.CStr` for names**: `Module.function`, `Module.global`, `Linker.add_*` take
  `std.ffi.CStr` (`c"sum"` literal) because `str` cannot cross the C ABI.
- **`KernelParams`** is the ADR 0008 pinned-host arena: `cuMemAllocHost_v2(4096)` base address,
  `push_u64/u32/i32/f32/f64/u16/u8/device_ptr` write through `std.ffi.MutPtr` (needs
  `std.Unsafe`), a Blood-side `Vec<u64>` of slot addresses becomes `kernelParams`. Linear
  (`close(d, move p)` → `cuMemFreeHost`).
- **`std.mem.offset_of` is not in the installed 0.0.28 `std.mem`**; struct layout is proven by the
  live calls (the `Memcpy2D` test round-trips through `cuMemcpy2D_v2`) instead of offset asserts.
- **`DeviceBuffer<T>`** is byte-oriented (`copy_from_bytes`, `copy_to_bytes`, typed
  `len`/`zeroed`/`uninitialized`); typed host-slice copies are free functions (`copy_htod_f32`,
  `copy_dtoh_f32`, `copy_htod_f64`, `copy_htod_u64`, `copy_htod_i32`, async f32 variants) because
  Blood cannot view `[T]` as `[u8]`. Use `zeroed<T>` + `copy_htod_*` instead of `from_slice`.
- **`Linker.complete(d, l)` borrows the linker** (cubin bytes are copied out while the state is
  alive); keep the linker under `defer Linker.close(d, move l)?` — `cuLinkDestroy` runs there.
- **`cuMemPrefetchAsync_v2` returns `CUDA_ERROR_INVALID_DEVICE` (101) on this WDDM/Pascal machine**
  (ctypes probe agrees with a correct `CUmemLocation`), while `cuMemAdvise_v2` succeeds; the test
  accepts either outcome and asserts 101 when it fails.
- **`defer` consumes linear values at the defer statement**: register `defer x.free(d, move x)?`
  right after creation and keep using `x` in the rest of the scope; any other fallible call before
  the defer would leak on `?`.
- **Test count**: 10 tests (`sys_tests.blood` 3, `sum_tests.blood` 7), all Tier 1 live on the
  GTX 1060: M0 smoke, missing-DLL error, error mapping, sum e2e, `from_ptx_with` + attributes,
  stream/event, 2D copy, JIT link, async/locked/managed memory, garbage-cubin error path.
- **Not done in M1**: `cuda.device_copy` as its own module (the `DeviceCopy` marker lives in
  `cuda.memory`), `DeviceBox`, `DeviceSlice`, `Stream.add_callback`, the Blood generator
  (`tools/gen_cuda_bindings`, `sys_gen.blood` is a one-off Python transcription), fixture files
  are not yet read from disk by tests (the PTX is embedded in `sum_tests.blood`).

## M3 — kernel authoring: `cuda.ptx`, `cuda.nvrtc` (MVP completes here)

- `cuda.ptx`: port of `ptx` (lexer 21 KiB, types 11 KiB, parser) with the rust-cuda lexer test cases.
  Pure Blood, no `ffi`.
- `cuda.nvrtc`: `NvrtcLib` over **`nvrtc64_120_0.dll`** (+ `nvrtc-builtins64_*`) from
  `nvidia-cuda-nvrtc-cu12` 12.9.86 — the CUDA 13 NVRTC cannot target `sm_61`. Functions:
  `nvrtcCreateProgram`, `nvrtcCompileProgram`, `nvrtcGetPTX`, `nvrtcGetCUBIN`, `nvrtcGetPTXSize`,
  `nvrtcGetProgramLog`, `nvrtcDestroyProgram`; options (`--gpu-architecture=sm_61`, `--use_fast_math`).
- Optional: an example that runs `ptxas` 12.9 (from `nvidia-cuda-nvcc-cu12`) as a process to build
  `add_sm61.cubin`.
- **Exit:** CUDA C `sum` compiled with NVRTC at run time (arch `sm_61`) → PTX → module → launch →
  `x[i] + y[i]` exact; compile-error log text returned as `NvrtcError.Compile { log }`; PTX lexer
  tests match rust-cuda's cases. **MVP done when this passes.**

### M3 as-built notes (2026-12-31)

- **Workspace**: members are now `["cuda", "cuda.ptx", "cuda.nvrtc"]` (two new packages).
- **`cuda.ptx`** (pure Blood, `caps: []`, no deps): `types_gen.blood` — `TokenKind`, `TokenValue`,
  `DirectiveKind` (30), `InstructionKind` (120), `InstructionOption` (93), `ReservedType` (26) with
  `parse(name)` table functions, generated from rust-cuda's `crates/ptx/src/types.rs`;
  `lexer.blood` — `tokenize(src: [u8]) -> Vec<Token> fails { LexError }` (port of the Rust lexer);
  `tables_tests.blood` (4 generated keyword-table tests) + `lexer_tests.blood` (11 tests).
  *rust-cuda's `parser.rs` is unfinished and commented out in `lib.rs` — only the lexer + tables
  are ported; a parser stays future work.*
- **Lexer deviations** (deliberate, in `lexer.blood` header): `\r` is whitespace; `/* */` comments
  skip to the closing `*/` (the Rust loop was off); `0d` reads 16 hex digits (Rust read 8); keywords
  match lowercase only (PTX is case-sensitive); the Rust `_1d/_2d/_3d` option variants are
  `Dim1d/Dim2d/Dim3d`; `TokenValue` keeps float/double payloads as bits (`FloatBits`/`DoubleBits`)
  so it stays `Copy + Eq`, and `Ident` carries no text (the token span is the text).
- **`cuda.nvrtc`**: `sys.blood` — `WinKernel`, sealed `NvrtcCall` (11 `@indirect` ops),
  `NvrtcSymbols`, linear `NvrtcLib` (`open`, `open_path(dll, builtins)`, `close`,
  `error_string`); `nvrtc.blood` — `version`, `compile_to_ptx -> str`, `compile_to_cubin -> Vec<u8>`,
  `NvrtcError { LibUnavailable, MissingSymbol, NullProgram, InvalidArgument, CompileFailed { log },
  Status { code } }`; `nvrtc_tests.blood` — 4 live tests (PTX + launch of `vadd`, cubin + load,
  syntax error → `CompileFailed { log }`, missing DLL → `LibUnavailable`).
- **DLL**: `nvidia-cuda-nvrtc-cu12` 12.9.86 win_amd64 wheel → extracted to
  `%USERPROFILE%\cuda-libs\nvrtc-12.9\` (`nvrtc64_120_0.dll`, `nvrtc-builtins64_129.dll`);
  `include/nvrtc.h` → `reference/cuda-12/include/nvrtc.h`. `open_path` takes **two** paths: the DLL
  and the builtins DLL.
- **Builtins must be preloaded by full path.** Loading only `nvrtc64_120_0.dll` from a folder makes
  `nvrtcCompileProgram` fail with `NVRTC_ERROR_BUILTIN_OPERATION_FAILURE` (7) — NVRTC loads
  `nvrtc-builtins64_129.dll` by plain name at compile time; preloading it (same folder, `0x1100`
  flags) fixes it. Confirmed with a ctypes probe both ways.
- **Arch options**: `--gpu-architecture=compute_61` → PTX `.target sm_61` (JIT by the driver);
  `--gpu-architecture=sm_61` → cubin. NVRTC 12.9 logs a non-fatal warning ("Architectures prior to
  <compute/sm>_75 are deprecated ...") in the program log.
- **Counts**: 29 tests green in the workspace (cuda 10, cuda.ptx 15, cuda.nvrtc 4), `blood check`
  clean, `blood lint` 0 findings. `test_deps: [Dep { name: "cuda", allow_ffi: true }]` lets the
  `cuda.nvrtc` tests provide `cuda.sys.WinKernel`/`cuda.sys.CuCall` alongside the NVRTC services.

## M2 — remaining `cuda` surface

- `cuda.context.legacy` (`cuCtxCreate_v2` 3-arg era, `ContextStack`), `cuda.graph`
  (`Graph`, `KernelInvocation`, `cuGraphDebugDotPrint`), `cuda.memory.array` (3D arrays),
  `cuda.texture`, `cuda.surface`, `cuda.external`, `Stream.add_callback` (root-declared callback).
- Structs: `CUDA_MEMCPY3D`, `CUDA_ARRAY3D_DESCRIPTOR`, `CUDA_RESOURCE_DESC`, `CUDA_TEXTURE_DESC`,
  `CUDA_RESOURCE_VIEW_DESC`, `CUDA_EXTERNAL_MEMORY_*`, `CUDA_KERNEL_NODE_PARAMS`, `CUlaunchConfig`.
- **Exit:** graph with one kernel node executes; `cuGraphDebugDotPrint` writes a dot file; a texture
  object and a surface object are created, read/written from a kernel, destroyed; external memory
  either works or every call returns a documented `CUresult` (expected: not supported under WDDM)
  — recorded in the module docs.

### M2 as-built notes — part 1 (2026-12-31)

Done: legacy `Context.create_legacy` (`cuCtxCreate_v2`, 3-arg), `cuda.graph` (`Graph`,
`GraphNode`, `GraphExec`, `KernelInvocation`, `KernelNodeParams`: create, add_kernel_node,
num_nodes, nodes, node_type, kernel_node_params, debug_dot, instantiate, launch, close),
`cuda.array` (`DeviceArray`: create_2d, descriptor, destroy, copy_from_host/copy_to_host),
`cuda.texture` (`TextureObject` over a linear buffer: create_linear, resource_desc, destroy;
descriptor word builders), `cuda.surface` (`SurfaceObject` over an array: create_array,
resource_desc, destroy). `sys_gen.blood` grew to 106 symbols / 130 ops; new `@repr(C)` structs
`CUDA_KERNEL_NODE_PARAMS` (72 bytes) and `CUDA_ARRAY3D_DESCRIPTOR` (40 bytes) plus the
`CU_AD_FORMAT_*`, `CU_RESOURCE_TYPE_*`, `CU_TR_*`, `CU_GRAPH_NODE_TYPE_*` constants.
Tests: 5 new (`cuda/m2_tests.blood`) → cuda 15, workspace 34.

- **`KernelParams` arena now starts with a 512-byte `void**` pointer table** (64 slots), then the
  argument values from offset 512: `KernelParams.ptrs_addr(p)` is the table address, so
  `cuGraphAddKernelNode` can receive `kernelParams` inside `CUDA_KERNEL_NODE_PARAMS` (Blood has no
  address-of operator). `Function.launch` still passes the `Vec<u64>` slice.
- **Graph test**: kernel node → instantiate → launch → `sum` result exact on the GTX 1060;
  `num_nodes == 1`, node type `Kernel`, `kernel_node_params` readback matches func/grid/block;
  `cuGraphDebugDotPrint` wrote a 142-byte `digraph` file (read back with `std.sys.Fs` — `cuda`
  `test_caps` now include `.Fs`, the test provides `std.sys.SystemFs`).
- **`cuArray3DGetDescriptor_v2` takes `(descriptor*, array)`** (descriptor first), and
  `cuArray3DCreate_v2` takes a `CUDA_ARRAY3D_DESCRIPTOR` by const pointer (40 bytes) — round-trip
  verified (`width/height/depth/format/num_channels/flags`).
- **Finding: `cuMemcpyHtoA_v2` / `cuMemcpyAtoH_v2` return `CUDA_ERROR_INVALID_VALUE` (1)** on this
  driver build (582.66, WDDM) even for valid arrays (ctypes probe agrees); `cuMemcpy2D_v2`
  device ↔ array works. The array test stages through a device buffer with two 2D copies and
  asserts that HtoA answers 1 (documented on `DeviceArray.copy_from_host`).
- **Finding: `cuCtxSetCurrent(NULL)` then `cuCtxGetCurrent` returns a non-NULL context** on this
  driver; the legacy-ctx test asserts that `create_legacy` made the new context current instead
  of asserting `None` after `clear_current`.
- **Union-carrying descriptors as word arrays**: `CUDA_RESOURCE_DESC` (18 u64 words) and
  `CUDA_TEXTURE_DESC` (13) are built from the `cuda.h` 13.0.96 layouts in `cuda.texture`
  (`linear_resource_desc`, `array_resource_desc`, `default_texture_desc`,
  `decode_resource_desc`); the texture/surface resource-desc round-trip tests prove the offsets
  used (linear: devPtr word 1, format|channels word 2, size word 3; array: handle word 1; flags
  word 17).
- **M2 part 2 — kernel-side texture/surface access** (`cuda/m2_tests.blood`, 2 more tests → cuda 17,
  workspace 36): `cuda/fixtures/tex_fetch_sm61.ptx` (`tex_fetch(tex_handle, out, idx)` →
  `tex.1d.v4.f32.s32`, i.e. CUDA's `tex1Dfetch<float>(t, idx)` and `idx + 1`) and
  `cuda/fixtures/surf_rw_sm61.ptx` (`surf_rw(surf_handle, out, val)` → `sust.b.2d.b32.trap` +
  `suld.b.2d.b32.trap`). Both were generated first with NVRTC 12.9 from the equivalent CUDA C
  (`--gpu-architecture=compute_61 --include-path=<cudart-12.9>/include`, needs `cuda_runtime.h`)
  and then trimmed by hand to the same instructions. Texture test: linear f32 buffer `0..63`,
  `TextureObject.create_linear`, kernel fetches index 41 → `41.0` and `42.0`.
  Surface test: 4×4 `UNSIGNED_INT32` array, `SurfaceObject.create_array`, kernel `sust`s
  `0xCAFEBABE` at (0,0), reads it back through `suld` **and** through a 2D array → device copy.
- **Findings from part 2** (all ctypes-probed, then asserted): the float-coordinate texture
  instruction `tex.1d.v4.f32.f32` returned `0.0` for every coordinate tested (`0.5`, `42.5`,
  `63.5`, normalised `42.5/64`, all filter/flag combinations tried) on driver 582.66 / GTX 1060,
  while the integer form `tex.1d.v4.f32.s32` (`tex1Dfetch`) returns the right texels — the
  fixture uses the integer form. PTX `.reg .f32 %f<N>` is **0-based** (`%f0..%f<N-1>`):
  `.reg .f32 %f<8>` with `%f1..%f8` is rejected by `cuModuleLoadData` with 218
  (`CUDA_ERROR_INVALID_PTX`), `%f<9>` loads. `cuda/fixtures/README.md` carries both fixture
  hashes.
- **M2 part 3 — stream attributes, stream memory ops, VMM and external memory**
  (`cuda/stream.blood`, new `cuda/vmm.blood`, new `cuda/external.blood`; 3 more tests
  → cuda 20, workspace 39). `sys_gen.blood` grew to 125 symbols / 149 ops with a new
  `CUmemAllocationProp` `@repr(C)` struct (32 bytes) and the `CU_MEM_*`, `CU_EXTERNAL_MEMORY_*`,
  `CU_SYNC_POLICY_*`, `CU_STREAM_ATTRIBUTE_*`, `CU_STREAM_WAIT_VALUE_*` constants.
  - **Streams**: `Stream.set_sync_policy` / `Stream.sync_policy` (`cuStreamSetAttribute` /
    `cuStreamGetAttribute` with `CU_STREAM_ATTRIBUTE_SYNCHRONIZATION_POLICY = 3`, `CUstreamAttrValue`
    as 8 `u64` words); SPIN (2) and YIELD (3) round-trip, 0 answers `INVALID_VALUE` (1) and leaves
    the old value. `Stream.write_value32` / `wait_value32` (`cuStreamWriteValue32_v2` /
    `cuStreamWaitValue32_v2`) order device memory: write `0x1234abcd`, EQ-wait and GEQ-wait behind
    it, readback exact. **`write_value64` / `wait_value64` answer `CUDA_ERROR_NOT_SUPPORTED`
    (801)** on this driver even though `CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS` reads 1
    (asserted in the test).
  - **VMM (`cuda.vmm`)**: granularity = 2 MiB; `cuMemCreate` with `CU_MEM_HANDLE_TYPE_WIN32` (NT
    handle) answers `INVALID_VALUE` (1), with `CU_MEM_HANDLE_TYPE_WIN32_KMT` it succeeds;
    `cuMemExportToShareableHandle(.., WIN32_KMT)` returns a 32-bit D3DKMT handle;
    `cuMemImportFromShareableHandle` on that handle → `cuMemAddressReserve` → `cuMemMap` →
    `cuMemSetAccess(READWRITE)` → host→device copy → device→host readback byte-exact, then
    unmap / free / release (test asserts every step).
  - **External memory (`cuda.external`)**: `ExternalMemory.import_win32_kmt` accepts the exported
    KMT handle (`CUDA_EXTERNAL_MEMORY_HANDLE_DESC` as 13 `u64` words) and `destroy` releases it.
    **Finding: `cuExternalMemoryGetMappedBuffer` on such a VMM-exported handle is not stable
    across processes** — a fresh ctypes process answers `INVALID_VALUE` (1) while the Blood test
    binary gets a usable device pointer (`0x204000000`, `cuMemFree_v2` frees it); the test accepts
    either outcome and proves the pointer writable when it arrives (cuda.h: the generic route for
    VMM-exported handles is `cuMemImportFromShareableHandle` + `cuMemMap`).
- **M2 part 4 — host callbacks, batched stream memory ops, external semaphores**
  (`cuda/stream.blood`, `cuda/external.blood`; 3 more tests → cuda 23, workspace 42).
  `sys_gen.blood` → 131 symbols / 155 ops (`cuStreamAddCallback`, `cuStreamBatchMemOp_v2`,
  `cuImportExternalSemaphore`, `cuDestroyExternalSemaphore`,
  `cuSignalExternalSemaphoresAsync`, `cuWaitExternalSemaphoresAsync`, plus `CU_STREAM_MEM_OP_*`,
  `CU_STREAM_MEMORY_BARRIER_TYPE_*`, `CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_*`).
  - **`Stream.add_callback`** (`cuStreamAddCallback`): a real Blood `@c_fn("blood_cuda_stream_cb")`
    export (`cuda.stream.stream_callback`) whose address comes from
    `std.ffi.CFn.raw(StreamCb.stream_cb())` (`pub shareable extern service StreamCb` with
    `@c_symbol("blood_cuda_stream_cb")`); `cuda/package.blood` `ffi.symbols` now admits
    `blood_cuda_stream_cb` (and the test-only `CreateSemaphoreW` / `CloseHandle`). The callback
    cannot `need` `std.Unsafe` (an `@export` may only need `extern service`s — `blood check`
    refuses it), so it `provide { std.Unsafe }`s inside its own body and writes the `CUresult`
    into the `u32` at `user_data`. Live test: `0xff`-filled `LockedBuffer` → callback → `0`
    (`CUDA_SUCCESS`) after `Stream.synchronize`; a second callback queued behind a
    `write_value32` sees the write landed (`7`) and overwrites the status word; `user_data = 0`
    is accepted.
  - **`Stream.batch_mem_op`** (`cuStreamBatchMemOp_v2`): `BatchOps` builder over concatenated
    6-word (48-byte `pad[6]`) `CUstreamBatchMemOpParams` entries — `new`, `write32`, `wait32`,
    `barrier_gpu` (operation `6 | flags << 32` per the union, verified by ctypes: flags in the
    high 32 bits of word 0), `count`. Live test: write `0xabcd` + EQ-wait + GPU barrier in one
    batch → readback exact; raw 64-bit entry (op 5) → **801 NOT_SUPPORTED**; unknown op 9 → **1**.
  - **`cuda.external.Semaphore`** (`cuImportExternalSemaphore` / `cuDestroyExternalSemaphore` /
    `signal_async` / `wait_async`; `CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC` 12 `u64` words,
    `_SIGNAL_PARAMS` / `_WAIT_PARAMS` 18 words = 144 bytes, `sizeof` confirmed by ctypes).
    **Finding: there is no in-process way to obtain a valid external-semaphore handle here** —
    a `CreateSemaphoreW` NT handle (OPAQUE_WIN32 = 2) answers `CUDA_ERROR_UNKNOWN` (999), the KMT
    kind (3) answers `INVALID_VALUE` (1), a zero desc answers 1 (asserted); a D3D12 fence would
    need a D3D12 device, which this harness does not create. `signal_async` / `wait_async` build
    the single-element handle/params arrays and are compile-checked only (notified as an open
    risk, not hidden).
- **Still open in M2**: `cuStreamBatchMemOp` 64-bit entries (driver 801), `cuMemGetHandleForAddressRange`,
  `cuMemRetainAllocationHandle`, `cuMemAdvise` on VMM ranges, a live external-semaphore round-trip
  (needs a D3D12 fence or a CUDA-exported semaphore handle).

## M4 — `cuda.runtime`

- `RuntimeLib` over `cudart64_12.dll` (`nvidia-cuda-runtime-cu12` 12.9.79): device
  (`cudaGetDeviceCount`, `cudaGetDeviceProperties` as needed), error (`cudaGetErrorString`), memory
  (`cudaMalloc`, `cudaFree`, `cudaMemcpy`, `cudaMemcpyAsync`, `cudaMemset`), streams/events,
  `cudaDeviceSynchronize`, `cudaPeekAtLastError`.
- Thin checked layer with `RuntimeError { code: u32 }` and `fails` signatures.
- **Exit:** `cudaMalloc`/`cudaMemcpy`/`cudaFree` round-trip live; a runtime-allocated buffer is used
  by a driver-layer kernel launch (interop via the plain `u64` device pointer).

### M4 as-built notes (2026-12-31)

Done: new package `cuda.runtime/` (`package.blood`, `sys.blood`, `runtime.blood`,
`runtime_tests.blood`) — `RuntimeLib` (linear, 26 `@indirect` exports resolved eagerly through
`LoadLibraryExA` + `GetProcAddress`, `open()` / `open_path(dll)` / `close`), `RuntimeError`
(`LibUnavailable | MissingSymbol | Status { code }`), `Version`, `MemInfo`, `RuntimeBuffer`
(linear: `alloc`, `free`, `copy_from_bytes`, `copy_to_bytes`, `copy_from_device`, `fill`,
`copy_from_bytes_async`, `copy_to_bytes_async`, `fill_async`, `raw`, `bytes`), `RuntimeStream`
(`create`, `destroy`, `synchronize`, `raw`), `RuntimeEvent` (`create`, `destroy`, `record`,
`record_on`, `synchronize`, `elapsed_ms`), plus `RuntimeLib` queries (`version`,
`driver_version`, `error_string`, `error_name`, `device_count`, `set_device`,
`current_device`, `device_attribute`, `device_synchronize`, `peek_last_error`, `last_error`,
`mem_info`, `memcpy_raw`). Workspace gained the `cuda.runtime` member; tests: 4
(`cuda.runtime.M4: …`) → runtime 4, workspace 46.

- **DLL**: `cudart64_12.dll` (583,680 bytes) extracted from the `nvidia-cuda-runtime-cu12`
  12.9.79 wheel into `%USERPROFILE%\cuda-libs\cudart-12.9\` with its 99 headers
  (`cuda_runtime.h`, `cuda_runtime_api.h`, `driver_types.h`, `vector_types.h` copied into
  `reference/cuda-12/include/` for the ABI transcription). The DLL exports 446 `cuda*` symbols;
  the package resolves 26 of them. `cuda_runtime_api.h` notes that the CUDA 12.9 runtime speaks
  CUDA 12.9 (`cudaRuntimeGetVersion` = 12090) while the driver reports 13.0 (13000).
- **Live**: version `12.9` / driver `13.0`; 1 device, CC 6.1 (attributes 75/76 = 6/1), 10 SMs,
  `cudaMemGetInfo` ≈ 5.4 GB free of 6.4 GB; `error_string(0)` = `"no error"`, `(1)` =
  `"invalid argument"`, `error_name(1)` = `"cudaErrorInvalidValue"`.
  `cudaMalloc` → `cudaMemcpy` H2D → D2H round-trip byte-exact; `cudaMemset` at offset 8 (4 bytes
  of `0x5a`); D2D copy of 8 bytes to offset 32; a bad direction (`kind = 99`) answers 21
  (`cudaErrorInvalidMemcpyDirection`) and `peek_last_error` reports 21 twice, `last_error` 21
  then clears to 0; out-of-range copy wrappers fail before the driver with `Status { code: 1 }`.
  Streams/events: `cudaStreamCreate` → async H2D → `cudaEventRecord` on the stream →
  `cudaEventSynchronize` → `cudaEventElapsedTime` ≥ 0 (≈ 0.05 ms in the ctypes probe) → readback
  exact; async memset + default-stream event record/sync.
- **Interop (M4 exit)**: a 128-element f32 `sum` kernel (the `cuda/fixtures/sum_sm61.ptx` text)
  is launched through the `cuda` driver layer with `KernelParams.push_u64(RuntimeBuffer.raw(b))`
  for the three runtime-allocated buffers; host f32 values are packed through `.to_bits()` and
  unpacked with `std.f32.from_bits`; every element equals `x[i] + y[i]` exactly.
- **Blood notes**: `x.to_bits()` (f32 → u32) and `std.f32.from_bits(u32)` exist in std; a shift
  amount must be `u32` (`u32 >> u64` is refused); function "methods" only resolve when the
  receiver is the *first* parameter, so `RuntimeBuffer.copy_to_bytes(l, b, …)` must be called
  qualified (the `RuntimeLib` is first, as everywhere in this repo).

## M5 — `cuda.blas` (from `blastoff`)

- `BlasLib` over `cublas64_12.dll` (+ `cublasLt64_12.dll`), from `nvidia-cublas-cu12` 12.9.2.10.
- `BlasContext`, `BlasError`/`BlasStatus`, pure `BlasDatatype`/`GemmDatatype` traits (tag only,
  dispatch by `match`), `Complex32`/`Complex64`, level 1, level 3 gemm + strided batched.
- **Exit:** `gemm` on 64×64 f32 matrices matches a CPU reference within epsilon; `dot`, `nrm2`,
  `axpy`, `iamax` (1-based) verified; `BlasContext.set_stream` interacts with driver `Stream`.

### M5 as-built notes (2026-12-31)

Done: new package `cuda.blas/` (`package.blood`, `sys.blood`, `dtype.blood`, `blas.blood`,
`blas_tests.blood`): `BlasLib` (linear loader, 21 `@indirect` exports), `BlasContext`
(`cublasHandle_t`: `create`, `destroy`, `version`, `set_stream`, `stream_raw`,
`set_pointer_mode`), `BlasLib.status_string`, the pure `BlasDatatype` trait (`dtype()`,
`elem_bytes()`, `to_f64`, `from_f64`; impls for `f32`/`f64`) and the generic routines
`gemm<T>`, `gemm_strided_batched<T>`, `dot<T>`, `axpy<T>`, `nrm2<T>`, `iamax<T>` (1-based),
`scal<T>`. `package.blood` gained `deps: [Dep { name: "cuda", allow_ffi: true }]` (the wrappers
take `cuda.memory.DevicePtr` and `cuda.stream.StreamRef`); `workspace.blood` gained
`cuda.blas`. Tests: 6 → blas 6, workspace 52.

- **DLL**: `cublas64_12.dll` (102,518,272 B) + `cublasLt64_12.dll` (668,673,536 B) +
  `nvblas64_12.dll` extracted from `nvidia-cublas-cu12` 12.9.2.10 (527.5 MiB wheel) into
  `%USERPROFILE%\cuda-libs\cublas-12.9\` with 6 headers (`cublas.h`, `cublas_v2.h`,
  `cublas_api.h`, `cublasLt.h`, …; the four main ones copied to `reference/cuda-12/include/`).
  `cublas64_12.dll` has 747 exports and needs `cublasLt64_12.dll` beside it
  (`LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR`). `cublasLt64_12.dll` is not wrapped in M5.
- **Export names**: the `_v2` suffixes are real for `cublasCreate_v2`, `cublasDestroy_v2`,
  `cublasGetVersion_v2`, `cublasSetStream_v2`, `cublasGetStream_v2`,
  `cublasSetPointerMode_v2`, `cublasSgemm_v2`, `cublasDgemm_v2`, `cublasSdot_v2`,
  `cublasDdot_v2`, `cublasSaxpy_v2`, `cublasDaxpy_v2`, `cublasSnrm2_v2`, `cublasDnrm2_v2`,
  `cublasIsamax_v2`, `cublasIdamax_v2`, `cublasSscal_v2`, `cublasDscal_v2` — but the
  strided-batched pair is `cublasSgemmStridedBatched` / `cublasDgemmStridedBatched` **without**
  `_v2` (an earlier `_v2` guess was corrected from `pe_exports` + `cublas_api.h`).
  `cublasGetStatusString(cublasStatus_t)` exists and returns `"success"` for 0,
  `"an unsupported value or parameter was passed to the function"` for 7 (not an enum name).
- **Version**: `cublasGetVersion_v2` answers **120902** (12·10000 + 9·100 + 2) — the test checks
  `v / 10000 == 12`.
- **Live (GTX 1060)**: `gemm<f32>` 64×64 column-major with alpha=1, beta=0 matches the f64 CPU
  reference (integer inputs `a[i,j] = (5i+3j) mod 7`, `b[i,j] = (2i+11j) mod 5`) within 1e-4,
  then alpha=0.5, beta=2 re-uses the stored `C = A·B` (expected `2.5·A·B`) within 1e-3;
  `gemm<f64>` 16×16 with `CUBLAS_OP_T` on A matches within 1e-9; `gemm_strided_batched<f32>`
  3 batches of 8×8 (strides = 64 elements) match within 1e-4. Level 1 on n = 8: `dot` = −20.0,
  `nrm2` = √204, `axpy` (alpha 2) exact, `iamax` = 8 (1-based), `scal` (0.5) exact, `dot<f64>`
  within 1e-9. `set_stream`: `cublasGetStream_v2` starts at 0, equals the driver `Stream.raw`
  after `set_stream(Stream.ref(s))`, a 4×4 gemm on the stream synchronises through
  `Stream.synchronize` and gives (J+I)² = 7 on the diagonal, 6 elsewhere; back to `None` → 0.
- **Blood notes**: a trait with static methods (`fn dtype() -> i32`) called inside a generic fn
  as `T.dtype()` works, and `impl` bodies can be one-liners; a `fails` fn returning a value is
  written `-> T needs { … } fails { … } {` (the return type comes first); `Vec::filled` is a
  syntax error (no `::`), use `Vec.filled`.

## M6 — `cuda.fft` *(optional; not in rust-cuda)*

- `FftLib` over `cufft64_11.dll` (`nvidia-cufft-cu12` 11.4.1.4); `FftPlan.create(kind, size)`,
  `exec` (C2C/Z2Z on f32/f64), `set_stream`, `destroy`.
- **Exit:** 1D complex FFT matches a naive DFT; only if the user wants cuFFT.

### M6 as-built notes (2026-12-31)

Done: new package `cuda.fft/` (`package.blood`, `sys.blood`, `fft.blood`, `fft_tests.blood`):
`FftLib` (linear loader, 8 `@indirect` exports: `cufftPlan1d`, `cufftDestroy`, `cufftSetStream`,
`cufftGetVersion`, `cufftExecC2C`, `cufftExecZ2Z`, `cufftExecR2C`, `cufftExecC2R`), `FftPlan`
(linear: `kind` / `size` / `batch` accessors, `exec` dispatching on the plan's `cufftType`,
`set_stream`, `destroy`), `FftLib.plan_1d(size, kind, batch)`, `FftLib.version`, `FftError`
(`LibUnavailable | MissingSymbol | NullHandle | Status { code }`) and the `cufftResult` /
`cufftType` / `CUFFT_FORWARD` / `CUFFT_INVERSE` constants. `package.blood` has
`deps: [Dep { name: "cuda", allow_ffi: true }]`; `workspace.blood` gained `cuda.fft`. Tests: 5 →
fft 5, workspace 57.

- **DLL**: `cufft64_11.dll` (287,136,768 B, 59 exports) + `cufftw64_11.dll` (163,328 B) from
  `nvidia-cufft-cu12` 11.4.1.4 (190.8 MiB wheel) into
  `%USERPROFILE%\cuda-libs\cufft-12.9\` with 4 headers (`cufft.h`, `cufftXt.h` copied
  to `reference/cuda-12/include/`). `cufftGetVersion` → **11401** (11.4.1).
- **Constants** verified from `cufft.h`: `CUFFT_C2C` = 0x29, `CUFFT_R2C` = 0x2a, `CUFFT_C2R` =
  0x2c, `CUFFT_Z2Z` = 0x69, `CUFFT_D2Z` = 0x6a, `CUFFT_Z2D` = 0x6c; `CUFFT_FORWARD` = −1,
  `CUFFT_INVERSE` = 1; results 0..0x10 (`CUFFT_INVALID_PLAN` = 1, `CUFFT_INVALID_TYPE` = 3,
  `CUFFT_INVALID_SIZE` = 8, `CUFFT_NOT_SUPPORTED` = 0x10). Probe: `cufftPlan1d` with type 99 → 3,
  nx 0 → 8, `cufftExecC2C` with a NULL plan → 1 (ctypes, 2026-12-31).
- **Live (GTX 1060)**: C2C f32 n = 16 forward matches the naive f64 DFT within 1e-3 and the
  inverse returns `n·x` within 5e-2; Z2Z f64 n = 8 matches within 1e-9 and round-trips within
  1e-8; R2C f32 n = 8 gives the 5 packed bins (`n/2+1`) within 1e-3 and C2R returns `n·x` within
  1e-2; on a driver `Stream` (`set_stream(Stream.ref(s))`, Z2Z n = 8) the result is visible after
  `Stream.synchronize`. Plans are created with `batch = 1`; complex data is interleaved
  `(re, im)` pairs in `f32`/`f64` device buffers (`2n` elements).
- **Blood notes**: `let mut` is refused (`old_syntax`) — plain `let` locals are mutable until
  borrowed; a struct of exactly 64 bytes of copyable fields triggers the lint advice
  `unmarked_copy` → `@derive(Copy)` on `FftSymbols`; `std.f64.sin` / `std.f64.cos` exist
  (`std/math/trig.blood`); `Vec::filled` is not valid syntax (use `Vec.filled`).

## M7 — `cuda.cudnn` (from `cudnn` + `cudnn-sys`)

**Pascal gap:** cuDNN 9.29 (current `nvidia-cudnn-cu12` wheel, 9.29.0.40) supports CC 7.5+ only;
early cuDNN 9.0 supported CC 5.0–9.0 (CUDA 11.8 line). On the GTX 1060 expect
`CUDNN_STATUS_ARCH_MISMATCH`-class failures. The package is written against the 9.x API and its
descriptor/heuristic tests run wherever cuDNN loads; numerical tests need a Turing+ GPU or an
early cuDNN 9.0 build — recorded as an open risk, not hidden.

Sub-milestones (each ends green where the hardware allows):

- **7a** `sys`, `error`, `context` (handle create/destroy, stream, workspace), `data_type`, `tensor`.
- **7b** `activation`, `pooling`, `softmax`, `reduction`, `dropout`.
- **7c** `convolution` (descriptor, config, mode, algo).
- **7d** `rnn` (all enums + descriptor).
- **7e** `attention`, `math_type`, `nan_propagation`, `determinism`, `w_grad_mode`, `op`.
- **7f** `backend` (engine, engine config, heuristics, execution plan, graph, matmul, pointwise, reduction, conv cfg, tensor).
- **7g** `backend.operation` (operation graph).
- **Exit:** cuDNN handle + version query works where cuDNN loads; a convolution forward pass on
  random data matches a naive CPU convolution within tolerance **on hardware cuDNN 9 supports**;
  on the GTX 1060 the same call is asserted to fail with a documented error code.

## M8 — `cuda.nvvm` (nvPTXCompiler wrapper deferred)

- `NvvmLib` over `nvvm64_40_0.dll` (in `nvidia-cuda-nvcc-cu12` 12.9.86 under the wheel's `nvvm`
  folder, or Toolkit 13 `nvvm/bin/x64/`): `nvvmVersion`, `nvvmIRVersion`, program
  create/add-module/compile/result/log, option enums (`O<0..3>`, `ARCH`, `GPU_ARCH`, `FTZ`, ...),
  `libdevice.10.bc` path handling.
- `cuda.nvptx` is **deferred**: nvPTXCompiler is a static `.lib` on Windows (no DLL); it would need
  a link-time Toolkit exception ([ADR 0007](decisions/0007-pascal-library-baseline.md)). PTX → cubin
  is covered by `ptxas` 12.9.
- **Exit:** compile a tiny NVVM IR module to PTX and launch the result through `cuda`; version
  queries return CUDA 12.9 numbers.

### M8 as-built notes (2026-12-31)

Done: new package `cuda.nvvm/` (`package.blood`, `sys.blood`, `nvvm.blood`, `nvvm_tests.blood`):
`NvvmLib` (linear loader, 11 `@indirect` exports: `nvvmVersion`, `nvvmIRVersion`,
`nvvmCreateProgram`, `nvvmDestroyProgram`, `nvvmAddModuleToProgram`, `nvvmCompileProgram`,
`nvvmVerifyProgram`, `nvvmGetCompiledResultSize`, `nvvmGetCompiledResult`,
`nvvmGetProgramLogSize`, `nvvmGetProgramLog`), `Version` / `IrVersion`, `Program` (linear:
`add_module`, `verify`, `compile`, `ptx`, `log`, `destroy`), `NvvmLib.program`,
`NvvmLib.compile_to_ptx(ir, name, options)`, `NvvmError` (`LibUnavailable | MissingSymbol |
NullProgram | InvalidArgument | CompileFailed { log } | Status { code }`) and the `NVVM_*`
result constants. `workspace.blood` gained `cuda.nvvm`. Tests: 4 → nvvm 4, workspace 61.

- **DLL**: `nvidia-cuda-nvcc-cu12` 12.9.86 wheel (34,669,845 B ≈ 33 MiB) extracted to
  `%USERPROFILE%\cuda-libs\nvvm-12.9\` (`nvvm64_40_0.dll` 53,903,360 B,
  `libdevice/libdevice.10.bc` 486,144 B, `include/nvvm.h` → also copied to
  `reference/cuda-12/include/`). The wheel also carries **`ptxas.exe` (26,767,872 B)** — now in
  `%USERPROFILE%\cuda-libs\ptxas-12.9\ptxas.exe`, which closes the M1 follow-up
  item "`add_sm61.cubin` needs `ptxas` 12.9" (not wired into a test yet). No `nvcc.exe` in the
  wheel.
- **Versions**: `nvvmVersion` → **2.0**; `nvvmIRVersion` → **2.0 / 3.2** (IR and debug-info IR).
- **NVVM IR for libNVVM 12.9** (probed with ctypes, then asserted):
  - the module must carry `!nvvmir.version = !{!0}` / `!0 = !{i32 2, i32 0, i32 3, i32 2}` —
    without it `nvvmCompileProgram` answers **3** (`NVVM_ERROR_IR_VERSION_MISMATCH`) and the log
    reads `IR version 1.0 incompatible with current version 2.0`;
  - a kernel that `cuda` can launch needs `!nvvm.annotations = !{!1}` /
    `!1 = !{void (float*, float*, i32)* @dscale, !"kernel", i32 1}` — without it libNVVM emits
    `.visible .func` instead of `.visible .entry`;
  - typed pointers (`float*`, `getelementptr float, float* %x, i32 %tid`) and
    `declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()`;
  - options `-opt=3`, `-arch=compute_61` compile to PTX `.version 8.8` / `.target sm_61`
    (build id `CL-36037853`, NVVM 7.0.1); `-arch=compute_99` answers **7**
    (`NVVM_ERROR_INVALID_OPTION`) with the log line `libnvvm : error: -arch=compute_99 is an
    unsupported option`.
- **Live (GTX 1060)**: `dscale` (`out[i] = 2·x[i]`, 8 threads, one block) compiled by libNVVM
  from the hand-written IR, loaded with `cuda.module.Module.from_ptx`, launched with
  `KernelParams` (`x`, `out`, `n`) — every element equals `2·x[i]` exactly. The verify path
  (`nvvmVerifyProgram` with `-opt=0 -arch=compute_61`) returns 0.
- **Blood notes**: a `linear` `Program` held across `catch`/`?` paths needs
  `defer Program.destroy(l, move p)` right after creation (a raw-`u64` destroy inside `catch`
  does not count as consuming the linear value); `defer f(move x)` also satisfies the "consume on
  every path" check for early `?` returns.

## M9 — `cuda.optix` (OptiX 7.x/8.x host API)

- `OptixLib` + `cuda.optix` over `nvoptix_7_host.dll` (OptiX 7.x/8.x host API): device context,
  module, program groups, pipeline, SBT, launch, enums/structs. Loaded by symbol name only.
- Pascal status: OptiX 7.1/8.1 docs allow Maxwell+ (`sm_50`+), so a software path on the GTX 1060 is
  plausible; OptiX 9.1 says Turing+. RT-core features are out of scope either way.
- **Exit:** package compiles and `blood lint` passes; a test that opens `nvoptix_7_host.dll`
  (skipped when absent) reports `DriverUnavailable` cleanly; any runtime test that runs on the
  GTX 1060 is recorded as such, the rest is marked untested. No fabricated "passing" tests.

## M10 — docs, examples, parity matrix

- `examples/` per package: `add_kernel` (driver + PTX), `nvrtc_add` (CUDA C at run time), `gemm`
  (blas), `conv` (cudnn), `ptx_lex` (ptx).
- `docs/parity.md`: every rust-cuda crate / cust item → ported / replaced / skipped, with the test
  name that proves it. (`cuda.nvptx` = deferred; `rustc_codegen_nvvm`/`cuda_std`/`gpu_rand`/
  `optix_device`/`cuda_builder` = not portable.)
- README status table updated; every `docs/*.md` reviewed for drift.

### M10 as-built notes (2026-12-31)

Done: `examples/` (6 packages, workspace members via `examples/*`), `docs/parity.md`,
`examples/README.md`, and a drift pass over `docs/testing.md` + `cuda/fixtures/README.md`.

- **Examples** — each a package (`package.blood` with `entry: "<name>.main"`, `deps`, `ffi`
  symbols) plus `main.blood`; all check, lint and run on the GTX 1060 (`blood run <name>.main`):

  | example | output |
  |---|---|
  | `add_kernel` (`cuda`) | `add_kernel: 1024 elements, out[i] == x[i] + y[i] -- OK` |
  | `nvrtc_add` (`cuda`, `cuda.nvrtc`) | `nvrtc_add: NVRTC 12.9 compiled vadd -> PTX, 256 elements -- OK` |
  | `gemm` (`cuda`, `cuda.blas`) | `gemm: 64x64 f32 cuBLAS gemm vs CPU reference, max \|diff\| = 0.0 -- OK` |
  | `fft` (`cuda`, `cuda.fft`) | `fft: C2C n=16 f32 vs naive DFT, max \|diff\| = 9.596490713192907e-7 -- OK` |
  | `nvvm_scale` (`cuda`, `cuda.nvvm`) | `nvvm_scale: NVVM 2.0 compiled dscale -> PTX (sm_61), 8 elements -- OK` |
  | `ptx_lex` (`cuda.ptx`, no DLL, no GPU) | `ptx_lex: 46 tokens, 9 directives, 4 instructions, first kind TokenKind.Directive -- OK` |

  Each `main` prints `skipped (...)` when its DLL/driver is missing (no trap). `conv` (cuDNN) from
  the plan is not written — `cuda.cudnn` is M7.
- **`docs/parity.md`** — rust-cuda's 20 crate directories → Blood targets with status
  (ported / replaced / deferred / not portable) and the test names; a `cust` → `cuda` item table
  (40+ rows: context, primary/legacy, module, function, streams + attributes + mem ops +
  callback, events, memory, link, graph, arrays, texture/surface, external memory/semaphores,
  VMM, errors); `blastoff` → `cuda.blas`, `ptx` → `cuda.ptx`, `nvvm` → `cuda.nvvm`; sys-layer
  export counts (131 / 26 / 21 / 8 / 11 / 11); the 6 examples; and a **gaps ledger** (cuDNN,
  OptiX, nvptx/ptxas, `cuda.ptx` parser, HtoA/AtoH, 64-bit stream mem ops, external-semaphore live
  path, `cudaMemPrefetchAsync` 101, cublasLt, cuFFT `planMany`, libdevice helper, runtime
  `cudaMallocHost`/`cudaLaunchKernel`, …).
- **Drift fixed in `docs/testing.md`**: it still listed fixture files that were never committed
  (`add.cubin`, `add_sm61.cubin`, `vec_add.cu`, `struct_arg.ptx`) — the Fixtures section now lists
  the four PTX files that exist and says the tests embed them as string constants (no filesystem
  reads); "Locating DLLs" now describes the actual mechanism (plain-name `open()` then the
  fallback via `BLOOD_CUDA_LIBS` / `%USERPROFILE%\cuda-libs\<lib>-12.9\` using `open_path`); tolerances
  updated to the ones the tests assert; the compile-fail section replaced with the diagnostics
  actually observed (`linear_not_consumed`, `extern_signature`, `large_copy_struct`,
  `unmarked_copy`); `add_sm61.cubin` noted as buildable now (`ptxas.exe` 12.9 extracted) but still
  unbuilt.
- **`cuda/fixtures/README.md`**: "Both were verified" → "The first two … verified" (4 fixtures
  now); the `add_sm61.cubin` note points at `cuda-libs\ptxas-12.9\ptxas.exe`.
- **README**: "Planned workspace" → "Workspace" (all packages + `examples/*`, M7/M9 marked not
  started), new "Examples" section, `docs/parity.md` and `examples/` rows in the Documentation
  table, quickstart heading no longer says "not yet exercised".
- **Blood notes**: an example `main` that `fails { std.sys.IoError }` cannot `?` a library's own
  error type, so each example keeps a `priv fn run()` in the library's error domain (returning a
  mismatch count / max diff, `-1.0` on refusal) and `main` catches it with
  `catch { e => { …write…; return } }`; failing destructors (`BlasContext.destroy`,
  `FftPlan.destroy`) are wrapped in a `needs`-carrying `close_*` helper that swallows the status
  so `defer close_ctx(l, move c)` satisfies the linear check. A `fn` returning a value with
  `needs`/`fails` is written `-> T needs { … } fails { … } {` (return type first).

## M11 — Project website & expert UI/UX redesign (post-v0.1.0)

**Context (2027-01-01):** the repository is public at <https://github.com/Luciftias/blood-cuda>
with the `v0.1.0` tag. The v0.1.0 website is a zero-build static showcase in `site/`
(`index.html` ~1.1k lines, `styles.css` ~3.0k, `app.js` ~1.5k, `assets/`), served by GitHub Pages
from the `gh-pages` branch. Operator feedback: despite the custom "Silicon Die & Oscilloscope"
theme, the page reads as generic AI-generated ("AI-slop") — dark + neon crimson/CUDA-green/cyan
glows, badge shields, dense card grids. The operator asked for a real expert-designer pass.

**Goal:** a distinctive, credible design for a low-level GPU-compute / programming-language
project — not a generic AI SaaS landing page — while keeping the site zero-build, static,
GitHub-Pages-compatible and factually exact.

- [x] Audit the v0.1.0 hierarchy, typography, color and interaction
- [x] Choose and document the visual design
- [x] Redesign `site/index.html`, `site/styles.css` and `site/app.js` in place
- [x] Preserve project figures, repository links and section anchors
- [x] Preserve interactive behavior (package filters, copy buttons, labs, mobile nav)
- [x] Verify responsive layout, visible focus, keyboard use and `prefers-reduced-motion`
- [ ] Complete a manual WCAG 2.2 AA review
- [x] Browser verification (desktop + mobile screenshots, console errors, link check)
- [x] Publish the site from `main` to GitHub Pages through the `gh-pages` branch

### M11 site notes (2027-01-01)

The old header and hero repeated links, build details and test counts before the first lab.
The new cover pairs a short introduction with two actions, **Explore labs** and **Watch intro**.
The poster's red processor sits on graphite above a single row of release figures. The manual
uses dark text on warm white, system sans-serif headings and monospaced labels and code.
The footer retains the release toolchain and hardware details.

The static page uses the files in `site/assets/New/`. CSS frames the chip in the original PNG.
The player loads the 44-second MP4 on demand. Its six transcript buttons seek to the corresponding
passages. The English SRT is downloadable and its 16 cues also ship in WebVTT for browser captions.
The video includes visible subtitles, so the extra track starts off. Open `site/index.html` directly
for local playback or serve `site/` over HTTP to use the separate captions track.

Chrome checks covered 320–1920 px viewports, all eight sections, all six example links, the labs,
keyboard dismissal and focus return, video seeking and the SRT download. The 28 existing link
destinations were retained. Repository paths were checked against the working tree. Automated
accessibility checks found no violations on the desktop page, mobile menu or video dialog.

[Pages deployment 53191413999](https://github.com/Luciftias/blood-cuda/actions/runs/53191413999)
published `site/` from `b8428d6` at the root of `gh-pages` in `604f87d`, retaining `.nojekyll`.
The live HTML, CSS, JavaScript, logo, cover and caption files matched the local files byte for
byte. The video endpoint served a partial request with HTTP 206. Chrome played the live video,
loaded all 16 captions and sought to all six transcript passages.

### Post-v0.1.0 safety and reproducibility

- [x] Track buffer, stream, module and graph borrows. Reject out-of-range copies and
  require explicit unsafe access for raw callback storage and 2D copy descriptors.
- [x] Validate direct and graph kernel argument counts and widths, with optional declared
  kinds. Correct versioned graph exports and add `cuFuncGetParamInfo`.
- [x] Check in the generator, its reviewed inputs, reference inventory and compiler
  regression tests. See [testing](testing.md) and [ABI](abi.md).
- [x] Add Windows CI for type checking, lint, binding verification, compile-fail cases
  and 17 portable tests. Local hardware results are recorded in [environment](environment.md).

**Post-v0.1.0 engineering backlog (not yet scheduled)**

- `BLOOD_CUDA_LIBS` env-var DLL root is already implemented in the test/example loaders and
  documented in `docs/testing.md` (`<root>\<lib>-12.9\…`, default `%USERPROFILE%\cuda-libs`).
- M7 `cuda.cudnn` 7a (`sys`, `error`, `context`, `data_type`, `tensor`) — loader/descriptor tests
  only on Pascal; numerical tests need CC 7.5+.
- M9 `cuda.optix` — needs `nvoptix_7_host.dll` (driver/Toolkit, not a pip wheel).
- `add_sm61.cubin` build with the extracted `ptxas.exe` 12.9 (`cuda-libs\ptxas-12.9\`).
