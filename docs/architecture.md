# Architecture

This document describes how Blood CUDA is put together: the layers, the packages, the FFI boundary
and the ownership and error models. API sketches here are design intent — see
[api-surface.md](api-surface.md) for the planned signatures and [milestones.md](milestones.md) for
the order in which they get built.

## 1. Goals

1. **From scratch in Blood.** Every line is Blood (plus data in Blood manifests). No C sources, no
   bindgen, no generated Rust, no `build.rs`.
2. **No CUDA Toolkit at build time.** The driver is opened with `LoadLibraryExW` and resolved with
   `GetProcAddress`. Building only needs the Blood compiler and a linker.
3. **Compile-time ownership.** Every CUDA resource that needs releasing is a Blood `linear` type
   with an explicit consuming `close`/`free` function. Forgetting a release is a compile error,
   not a leak or a double free.
4. **One checked boundary.** Raw `@indirect` calls are `priv` and live only in `*.sys` modules; the
   public API validates handles, lengths and pointers before calling them and returns
   `fails { cuda.Error }`.
5. **Parity with rust-cuda where it is portable**, and an explicit, documented replacement where it
   is not (device-side Rust kernels — see [ADR 0003](decisions/0003-kernel-authoring.md)).

### Non-goals

- A kernel-mode driver, a WDDM display driver, or direct GPU MMIO. NVIDIA's driver owns the
  hardware; this project is a client of its user-mode API.
- Replicating `rustc_codegen_nvvm` / `cuda_std` (device-side Rust). Blood has no GPU codegen
  backend; kernels are PTX fixtures, NVRTC-compiled CUDA C, or NVVM IR — see ADR 0003.
- Rendering. `pkg/gpu` in Blood has a render-oriented `Gpu` service; CUDA is compute-only and
  Blood CUDA does not implement that service (ADR 0004).

## 2. Layers

```
  user programs / examples / tests
        │   fails { cuda.Error }          linear handles, no std.Unsafe
        ▼
  public packages          cuda · cuda.runtime · cuda.blas · cuda.cudnn · cuda.ptx
        │                  cuda.nvrtc · cuda.nvvm · cuda.nvptx · cuda.optix
        │   checked wrappers: null checks, size/overflow checks, enum mapping
        ▼
  raw FFI boundary         cuda.sys (and *.sys modules in the other packages)
        │   @indirect ops in a package-private `extern service` · @repr(C) structs · constants
        │   loader: LoadLibraryExW("nvcuda.dll") + GetProcAddress
        ▼
  nvcuda.dll  →  NVIDIA kernel driver  →  GTX 1060 (sm_61)
```

The left side never sees a raw pointer; the right side never sees a checked type. The `.sys`
modules are the only place that holds `u64` addresses and calls `@indirect` ops.

### Why a `.sys` boundary and not linked `extern service`s

A direct `extern service` (`fn cuInit(flags: u32) -> i32 = "cuInit"`) would need `nvcuda.lib` at
link time. The CUDA Toolkit is not installed on the development machine, and a program linked
against a specific import library fails to start on a machine with an older driver. Runtime symbol
loading avoids both problems and, as a bonus, lets a test assert *which* symbols exist. Details and
rejected alternatives: [ADR 0001](decisions/0001-runtime-symbol-loading.md).

## 3. Workspace packages

A Blood workspace (`workspace.blood`) with one directory per package, each owning its own
`package.blood` with an exact `ffi: Ffi { symbols: [...] }` allowlist.

| Package dir | Name | `ffi` symbols | Depends on |
|---|---|---|---|
| `cuda/` | `cuda` | `"@indirect"`, `"LoadLibraryExA"`, `"GetModuleHandleA"`, `"GetProcAddress"`, `"FreeLibrary"` | — |
| `cuda.runtime/` | `cuda.runtime` | `"@indirect"`, `"LoadLibraryExA"`, `"GetProcAddress"`, `"FreeLibrary"` | — (tests: `cuda`) |
| `cuda.blas/` | `cuda.blas` | `"@indirect"`, `"LoadLibraryExA"`, `"GetProcAddress"`, `"FreeLibrary"` | `cuda` |
| `cuda.cudnn/` | `cuda.cudnn` | `"@indirect"`, loader symbols | `cuda` |
| `cuda.ptx/` | `cuda.ptx` | none — pure Blood, no DLL | — |
| `cuda.nvrtc/` | `cuda.nvrtc` | `"@indirect"`, loader symbols | `cuda` |
| `cuda.nvvm/` | `cuda.nvvm` | `"@indirect"`, `"LoadLibraryExA"`, `"GetProcAddress"`, `"FreeLibrary"` | — (tests: `cuda`) |
| `cuda.optix/` | `cuda.optix` | `"@indirect"`, loader symbols | `cuda` |
| `cuda.fft/` | `cuda.fft` *(optional)* | `"@indirect"`, `"LoadLibraryExA"`, `"GetProcAddress"`, `"FreeLibrary"` | `cuda` |
| ~~`cuda.nvptx/`~~ | deferred | — | nvPTXCompiler has no Windows DLL ([ADR 0007](decisions/0007-pascal-library-baseline.md)) |
| `examples/*` | `add_kernel`, `nvrtc_add`, `gemm`, `fft`, `nvvm_scale`, `ptx_lex` (each with `entry`, deps, `ffi` loader symbols) | — | see [parity.md](parity.md) §7 |

Notes:

- Every library package declares `caps: []` — no file system, no network, no process access. Only
  examples and tests add `test_caps`/`caps` for `.Fs` (reading fixtures) and `.Stdio`.
- **M1 is built as the single package `cuda`.** The other members in the table are the M4+ target
  (ADR 0004); each is added when its milestone starts.
- **Library packages target the CUDA 12.9 line** (`cudart64_12.dll`, `cublas64_12.dll`,
  `cufft64_11.dll`, `nvrtc64_120_0.dll`, `nvvm64_40_0.dll`, `cudnn64_9.dll`): CUDA 13 libraries
  dropped Pascal (`sm_61`), while the installed `nvcuda.dll` (13.0) still runs Pascal
  ([ADR 0007](decisions/0007-pascal-library-baseline.md)). The driver wrapper has no library
  dependency at all.
- Each package has its own `.sys` module and its own loader call for its own DLL; a package that
  needs a symbol from a different DLL still resolves it itself. The loader/`CuCall` pattern is
  copied per package (Blood packages cannot share `priv` ops). Each package exposes its own
  `linear struct <Pkg>Lib` (or `Driver` for `cuda`) holding the DLL handle and its generated
  symbol table, and passes it as the first argument of its calls
  ([ADR 0006](decisions/0006-driver-handle-and-codegen.md)).

## 4. The `cuda.sys` boundary

### 4.1 Loader

```
Driver.open() -> Driver fails { Error }
    ├── LoadLibraryExA("nvcuda.dll", 0, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS (0x1000))
    ├── resolve every symbol of the generated `Symbols` table with GetProcAddress
    └── linear `Driver` { hmod, syms } — close(move d) calls FreeLibrary
```

- `LoadLibraryExA` takes an ANSI `str`; `LoadLibraryExW` takes UTF-16 and needs a staged wide buffer
  (Blood's own `WinWidePath { units: [u16; 1024] }` in `compiler/emit/libllvm/os.blood`). The
  A-function is enough for `"nvcuda.dll"` and ASCII test paths; a non-ASCII path would stage a
  `@repr(C)` wide buffer and call `LoadLibraryExW`.
- `LOAD_LIBRARY_SEARCH_DEFAULT_DIRS` covers the application directory, user-added directories and
  `System32` — never the process CWD. This mirrors Blood's own `LibllvmOs` loader.
- `Driver.open` failing is a normal `fails { Error }` outcome (`Error.DriverUnavailable`), not a
  trap: tests and tools run on machines without a GPU.
- `Driver` is **linear** and is passed (borrowed) as the first parameter of every driver call. It
  is never `Copy`: a copied handle would double-`FreeLibrary`.

### 4.2 Symbol table

- `Symbols` is a generated `@derive(Copy)` struct with one `u64` field per symbol in the package
  symbol set (114 for the cust core). `Driver.open` resolves every field eagerly; a zero field is
  `Error.MissingSymbol { name }` and no `Driver` is returned. No lazy cache, no mutable table, no
  `std.hot` box, no global ([ADR 0006](decisions/0006-driver-handle-and-codegen.md)).
- `Driver.resolve(d, name) -> Option<u64>` is an ad-hoc `GetProcAddress` for symbols outside the
  table (no caching; experiments and tests).
- Symbol names are the **exact export names** of the DLL, including version suffixes
  (`cuMemAlloc_v2`, `cuCtxCreate_v4`, `cuStreamDestroy_v2`, ...). cuda.h's unversioned names are
  macros; the port resolves what the driver actually exports. The 114 symbols `cust` uses are all
  present on driver 582.66 ([reference/cust-driver-symbols.md](reference/cust-driver-symbols.md)).
  `cuGetProcAddress` / `cuGetProcAddress_v2` (base-name lookup, `cudaVersion = 1000*major +
  10*minor`) exist as a version-aware fallback ([abi.md §3](abi.md#3-symbol-resolution)).

### 4.3 `@indirect` dispatch

Blood calls a foreign function pointer through an `@indirect` `extern service` op whose first
parameter is the address. **One typed op per driver symbol**, generated from `cuda.h` 13.x by
`tools/gen_cuda_bindings` into `cuda/sys_gen.blood` (checked in; a re-run must produce an empty
diff):

```blood
pub shareable extern service CuCall {
    @indirect priv fn cuInit(fp: u64, flags: u32) -> i32;
    @indirect priv fn cuMemAlloc_v2(fp: u64, mut dptr: u64, bytes: u64) -> i32;
    @indirect priv fn cuCtxCreate_v4(fp: u64, mut ctx: u64, params: u64, flags: u32, dev: i32) -> i32;
    // ... one per symbol in the package's symbol set
}
```

- Ops are `priv`; the wrapper reads its address from the driver handle (`d.syms.cuMemAlloc_v2`)
  and calls the op with it. A hand-written shape-named table (`i32_u64`, `i32_mut_u64`, ...) was
  rejected in review: versioned exports change their *signatures*, not only their names
  (`cuCtxCreate_v4` has 4 args; `cuMemPrefetchAsync_v2` takes a `CUmemLocation` by value and a
  `flags` arg).
- Out-parameters are `mut x: T` parameters on the op (non-null `T*` to a stack copy, written back
  on success) — no `std.Unsafe`, no hand-built addresses. *(Verify on `@indirect` in the M0
  spike; fallback: `u64` out-addresses under `std.Unsafe`.)*
- Wiring: every public wrapper carries `needs { cuda.sys.CuCall }` (plus `std.Unsafe` where text is
  read), and the consumer root provides
  `provide { std.Unsafe, cuda.sys.CuCall, cuda.sys.WinKernel } { ... }` — the `pkg/jni` contract.
  Wrappers cannot provide for their callers (provides are root-only).
- `shareable` because the driver API is thread-safe after `cuInit` (the per-thread current context
  is the driver's concern; see §8).

### 4.4 Structs and constants

- `@repr(C)` structs only where the C ABI needs them: `CUDA_MEMCPY2D` (M1), `CUmemLocation`
  (`{ u32 type, i32 id }`, 8 bytes — argument of `cuMemAdvise_v2` / `cuMemPrefetchAsync_v2`),
  `CUctxCreateParams` (the nullable pointer argument of `cuCtxCreate_v4`; `NULL` is accepted —
  probe-verified), then `CUDA_MEMCPY3D`, `CUDA_ARRAY3D_DESCRIPTOR`, `CUDA_RESOURCE_DESC`,
  `CUDA_TEXTURE_DESC`, `CUDA_RESOURCE_VIEW_DESC`, `CUDA_EXTERNAL_MEMORY_HANDLE_DESC`,
  `CUDA_KERNEL_NODE_PARAMS`, `CUlaunchConfig` (M2+). Field order and size come from `cuda.h` 13.x;
  every struct gets a test that asserts `std.mem.size_of<CUDA_MEMCPY2D>() == 128` and
  `std.mem.offset_of<CUDA_MEMCPY2D>("dstPitch") == 104`, and a live call that exercises it.
- Constants (`CU_*` flags, `CUresult` codes, `CUdevice_attribute` values, `CUDA_MEMCPY2D`
  `CUmemorytype` values, ...) come from the generator reading `cuda.h` 13.x, with the `CU_`/`CUDA_`
  names and a `///` note naming the header. Nothing is guessed; a value that cannot be sourced is
  not added.

## 5. Ownership model

Blood has `linear` types: a linear value must be consumed exactly once (`linear_not_consumed`), and
there is no `Drop`. CUDA resources map onto this directly.

| Type | Kind | Created by | Consumed by |
|---|---|---|---|
| `Driver` | `linear` — DLL handle + generated `Symbols` table | `Driver.open` | `Driver.close(move d)` |
| `Device` | `@derive(Copy, Eq)` handle (`i32` ordinal) | `Device.get(d, ordinal)` | — |
| `ApiVersion` | `@derive(Copy)` | `driver_version(d)` | — |
| `Context` | `@repr(transparent)` `linear` | `Context.create(d, device)`, `PrimaryCtx.retain(d, dev)` | `Context.close(d, move c)` |
| `PrimaryCtx` | `linear` token over a retained primary context | `PrimaryCtx.retain(d, dev)` | `PrimaryCtx.release(d, move p)` |
| `Module` | `linear` | `Module.from_ptx / from_cubin / from_fatbin` | `Module.unload(d, move m)` |
| `Function` | `@derive(Copy)` handle, valid while its `Module` lives | `Module.function(d, m, name)` | — |
| `Stream` | `linear` | `Stream.create(d, flags)` | `Stream.close(d, move s)` |
| `Event` | `linear` | `Event.create(d, flags)` | `Event.close(d, move e)` |
| `DeviceBuffer<T>` | `linear` | `DeviceBuffer.zeroed / uninitialized / from_slice(d, …)` | `DeviceBuffer.free(d, move b)` |
| `DeviceBox<T>` | `linear` | `DeviceBox.new(d, v)` | `DeviceBox.free(d, move b)` |
| `KernelParams` | `linear` — owns a pinned-host arena ([ADR 0008](decisions/0008-kernel-params.md)) | `KernelParams.new(d)` | `KernelParams.close(d, move p)` |
| `LockedBuffer<T>` / `LockedBox<T>` | `linear` (pinned host memory) | `.new`/`.uninitialized` | `.free(d, move …)` |
| `UnifiedBuffer<T>` / `UnifiedBox<T>` | `linear` (managed memory) | `.new`/`.from_slice` | `.free(d, move …)` |
| `Linker` | `linear` | `Linker.create(d, opts)` | `Linker.close(d, move l)` |
| `Graph` | `linear` | `Graph.create(d)` | `Graph.close(d, move g)` |
| `TextureObject` / `SurfaceObject` / `Array` | `linear` | `.create(d, …)` | `.destroy(d, move …)` |

Rules:

- **The driver handle comes first.** Every function that reaches the driver takes `d: Driver`
  (borrowed — a call does not consume the handle). The "created by" column above omits `d` where
  it is obvious. A `Driver` is closed once with `close(move d)`; no wrapper may be called with a
  closed one.
- **Linear handles own exactly one driver resource.** `close`/`free`/`release` is the destructor;
  it takes `d` and `move x` and returns `() fails { Error }` (cust's `DropResult` equivalent).
- **Copy handles are views.** `Device`, `Function`, `StreamRef`, `ContextRef`, `DevicePtr` are
  `@derive(Copy)` tokens that own nothing. `Function` is only meaningful while its `Module` is
  alive; the type system cannot tie them together (no lifetimes), so the module docs say so and
  examples keep the `Module` in scope. The driver returns `CUDA_ERROR_INVALID_HANDLE` if it
  notices.
- **Early exits use `defer`/`errdefer`.** `defer buf.free(d, move buf)` runs on every structured
  exit; the compiler checks the linear value is consumed on all paths. A fallible defer is
  `defer buf.free(d, move buf)?` to propagate, or the error is handled with `catch { … }`; examples
  show the pattern they use.
- **Buffers are sized, typed, and checked.** `DeviceBuffer<T>` stores `(ptr, len: u64)` where `len`
  is an element count; every copy checks `offset + n <= len` and `n * std.mem.size_of<T>()`
  overflow before the call. `T` is restricted by the `DeviceCopy` marker trait to
  `@repr(C)`/`@derive(Copy)` POD types.

## 6. Error model

```blood
@derive(Eq)                     // NOT Copy: the str fields own their bytes
pub enum Error {
    DriverUnavailable
    MissingSymbol { name: str }
    InvalidArgument          // wrapper-level: bad length, invalid handle, overflow
    NullHandle { what: str } // a null internal pointer where CUDA requires non-null
    Cuda { code: u32 }       // non-zero CUresult, preserved as the raw code
}
```

- The driver returns `CUresult` (`i32`, `0` = `CUDA_SUCCESS`). `sys` returns the raw `i32`;
  the layer-1 wrapper treats `0` as success and anything else as `Error.Cuda { code }`.
- `Error.Cuda` keeps the numeric code so codes this enum does not know about are still reported
  exactly. `Show` is implemented by hand and calls `cuGetErrorName` and `cuGetErrorString` for the
  driver's own text (falling back to `"CUDA error <code>"`).
- A typed `CuResult` enum with named variants (`InvalidValue = 1`, `OutOfMemory = 2`, ...,
  `UnknownError = 999`, mirroring `cust::error::CudaError`) is provided in `cuda.error` for
  matching; the full table is [reference/curesult-codes.md](reference/curesult-codes.md).
- Boundary errors (`DriverUnavailable`, `MissingSymbol`, `InvalidArgument`, `NullHandle`) never
  reach CUDA. CUDA cannot validate a `CUdeviceptr` value, so the wrappers cannot either: a forged
  or stale device pointer is the caller's responsibility (documented on every `from_raw`-style
  constructor, which requires `std.Unsafe`).
- Because every CUDA call can also report errors from earlier asynchronous work, wrappers do not
  try to attribute errors to the call that caused them; the driver's code is passed through.

See [ADR 0005](decisions/0005-error-model.md).

## 7. Kernel launch and `KernelParams`

`cuLaunchKernel(CUfunction f, gx, gy, gz, bx, by, bz, sharedMemBytes, CUstream hStream, void**
kernelParams, void** extra)` takes an array of pointers, each pointing at one argument value, in the
order and size of the kernel's `.param` declarations.

**The problem:** Blood v0.0.28 has no address-of operator for a local or a slice element, so
"build a `Vec<u64>` of addresses of the argument values" cannot be written in safe Blood. The
design is therefore a **pinned-host arena with a known address**
([ADR 0008](decisions/0008-kernel-params.md), provisional until the M0 spike):

```blood
// Design sketch (ADR 0008)
linear struct KernelParams { priv base: u64, priv ptrs: Vec<u64> /* offsets */ }

pub fn KernelParams.new(d: Driver) -> KernelParams fails { Error }        // cuMemAllocHost_v2 arena
pub fn KernelParams.push<T: DeviceCopy>(d: Driver, mut p: KernelParams, move value: T) -> () fails { Error }
pub fn KernelParams.push_device_ptr(mut p: KernelParams, ptr: DevicePtr) -> () fails { Error }
pub fn KernelParams.close(d: Driver, move p: KernelParams) -> () fails { Error }   // cuMemFreeHost

pub fn Function.launch(
    d: Driver, f: Function, grid: Grid, block: Block, shared_mem: u32,
    stream: Option<StreamRef>, params: KernelParams,
) -> () fails { Error }
```

- `cuMemAllocHost_v2` returns the arena address as a `u64`; `push` copies each argument's bytes
  into the next slot through `std.ffi.MutPtr.from_raw(base).write` under `std.Unsafe` **inside
  `cuda.sys`**. The first region of the arena is the `void**` array: entry i = `base + offset_i`;
  `cuLaunchKernel` receives `kernelParams = base + ptrs_off`.
- The M0 spike decides between this and simpler designs (ADR 0008 §"The M0 spike"): if
  `@indirect` ops accept `mut out: T` and Blood can hand out an address at all, `KernelParams`
  can become a plain `Vec<u8>` + `Vec<u64>` and stop being linear.
- Blood has no varargs; `push<T>` covers primitives and `@repr(C)` `Copy` structs (copying
  `std.mem.size_of<T>()` bytes). Device pointers get their own pushers (`push_device_ptr`) so a
  `DevicePtr` cannot be passed as a plain integer by accident.
- `Grid`/`Block` are small `@derive(Copy)` structs mirroring cust's `GridSize`/`BlockSize`
  (`x`, `xy`, `xyz` constructors).
- `extra` is `NULL` for M1; the packed-buffer path is the same arena trick (ADR 0008 S4).
- A launch only queues the kernel; a kernel fault surfaces on the next synchronizing call
  (`cuStreamSynchronize`, `cuEventSynchronize`, `cuCtxSynchronize` or a copy).

## 8. Threading and contexts

- The CUDA **current context is per thread**. `Context.set_current` / `Context.push` /
  `Context.pop` affect the calling thread only. Documentation on every function that needs a
  current context says so.
- `cuda.sys.CuCall` is `shareable`, so Blood `Tasks` workers may call wrappers. A worker that
  launches kernels must first make a context current on its own thread
  (`Context.set_current`) — examples show this.
- Events are used for cross-stream ordering (`Stream.wait_event`, `Stream.record_event`), not for
  host synchronization between threads.
- `Stream.add_callback` needs a C function pointer + user data; Blood closures are not C function
  pointers. It is not exposed in M1; the `@export`/`@c_fn` path (a callback declared at the root
  package) is the M2+ route and needs `allow_callbacks` in the caller's manifest.

## 9. Capabilities and the trust boundary

- Library packages declare `caps: []`. Nothing in `cuda.*` reads files, spawns processes or opens
  sockets. Loading a `.cubin` from disk is the caller's job (`std.sys.Fs` in the example); the
  library functions take `[u8]` / `str`.
- FFI is the trust boundary: loading `nvcuda.dll` (or any CUDA library) runs trusted native code
  with the privileges of the process. Consumers opt in with `Dep { name: "cuda", allow_ffi: true }`
  and wire `provide { std.Unsafe, cuda.sys.CuCall, cuda.sys.WinKernel }` at their root.
- `std.Unsafe` is used in `cuda.sys` (reading driver-returned `const char*` text; writing the
  pinned `KernelParams` arena) and in `from_raw`-style constructors (`DevicePtr.from_raw(u64)`),
  nowhere else. It is **not** needed for scalar out-parameters (`mut x: T` on the ops).
- `cuInit` is process-global and may be called more than once; `init(d)` is idempotent.
  `Driver.open` may be called more than once; each `Driver` is an independent `LoadLibraryExA`
  reference and is closed with `close(move d)`.

## 10. Constraints that shaped the design

| Blood rule | Consequence here |
|---|---|
| No mutable globals | The `Driver` (DLL handle + generated `Symbols` table) is a linear value passed as the first parameter of every driver call; nothing else holds state |
| No `Drop`; `linear` must be consumed once | Handles are linear; `close`/`free` are explicit (`close(d, move x)`); `defer x.close(d, move x)` for cleanup |
| `@indirect` ops must be package-private | `cuda` itself declares `ffi` and provides `CuCall`; wrappers are the only public door and carry `needs { CuCall }` |
| `extern service` needs an `ffi.symbols` allowlist | Each package lists its exact DLL exports (`"@indirect"` plus kernel32 loader names) |
| Traits are pure (no `needs` on trait/impl methods) | `DeviceCopy` is an empty marker; BLAS datatype traits only report a tag; dispatch is a `match` inside the generic wrapper |
| No varargs, no address-of | `KernelParams` pinned-host arena + `push<T>` ([ADR 0008](decisions/0008-kernel-params.md)) |
| `fails { E }` instead of exceptions | Every fallible wrapper returns `fails { cuda.Error }`; `?` at call sites |
| Threads are structured tasks, no ambient state | Per-thread current context is documented; `CuCall` is `shareable` |

## 11. Bets and their experiments

| Bet | Cheapest test | Status |
|---|---|---|
| CUDA 13 driver JITs Pascal PTX | ctypes launch probe | **verified** 2026-12-31 ([probe](reference/probes/2026-12-31-ptx-jit-launch.md)) |
| `cuCtxCreate_v4` is 4-arg and accepts NULL params | same probe | **verified** |
| CUDA 13 libraries dropped Pascal; cu12 wheels keep it | SCOUT web check + PyPI JSON | **confirmed** → [ADR 0007](decisions/0007-pascal-library-baseline.md) |
| Blood can build a `void**` for `cuLaunchKernel` | M0 spike S2/S3/S4 ([ADR 0008](decisions/0008-kernel-params.md)) | open |
| `@indirect` ops accept `mut x: T` out-params | M0 spike S1 | open |
| Blood v0.0.28 builds and links on this Windows box | M0 install (LLVM + VS C++ workload) + `hello` | open |
| NVRTC 12.9 compiles `sm_61` on this box | M3 | open (cu12 wheels exist) |
| cuBLAS / cuFFT 12.9 run on GTX 1060 | M5 / M6 | expected yes (cu12 line supports Pascal) |
| cuDNN runs on GTX 1060 | M7 | **gap**: current cuDNN 9.x needs CC 7.5+; early 9.0 supported Pascal (CUDA 11.8) |
| OptiX runs on GTX 1060 | M9 | open: OptiX 7.1/8.1 allow Maxwell+, 9.1 says Turing+ |

## 12. Open design questions from the review

Raised by the red-team / contrarian review and **not** decided in the M1 design:

- **`service Cuda` + `Live`/`Sim` layer.** Blood's own idiom (`pkg/blas`: pure `service` + `Ref` +
  `Live`; `pkg/gpu`: `Gpu.Sim`) suggests a pure contract with an in-memory simulator for CI. It
  would hide the `d: Driver` parameter and let Tier-0 tests run without a GPU. Possible as a
  wrapper layer on top of the `cuda` package (new decision record when attempted).
- **Scope arena vs ten linear handles.** One `linear struct CudaScope` that owns context, module,
  streams, buffers and frees them in reverse order (copyable `BufferRef` tokens) may read better
  than `defer buf.free(d, move buf)` at every site. Experiment on the M1 `add` test both ways
  before ADR 0002 is treated as final.
- **Single package until a DLL boundary forces the split.** M1 is one `cuda` package; the other
  members arrive with their milestones.
- **`-Wl,/DELAYLOAD:` direct linking.** Blood has a `DELAYLOAD` link flag; with a generated import
  library a direct `extern service` could replace part of the `@indirect` table. Not worth it
  while there is no `cuda.lib`; revisit only if the generator path stalls.
