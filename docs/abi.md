# ABI notes — `nvcuda.dll` and the CUDA Driver API

Everything the wrappers must know about calling the driver from Blood on Windows x86-64. Values
marked *(verify)* are taken from the CUDA headers by memory/rust-cuda usage and must be confirmed
against `cuda.h` 13.x (and by a live call) when the matching milestone is built.

## 1. Target and calling convention

| | |
|---|---|
| Platform | Windows x86-64, MSVC ABI (`x86_64-pc-windows-msvc`), 64-bit only |
| DLL | `C:/Windows/System32/nvcuda.dll` (driver 582.66 on the dev machine) |
| Enabled API level | CUDA driver API 13.0 — `cuDriverGetVersion` returns `13000` |
| Convention | Windows x64 C calling convention (`CUDAAPI` is empty on x64); nothing to annotate |
| Exported `cu*` symbols | **717** ([reference/nvcuda-exports.txt](reference/nvcuda-exports.txt)) |

Type sizes on x64:

| C type | Blood type | Notes |
|---|---|---|
| `int`, `CUdevice`, `CUdevice_attribute`, enum args | `i32` | `CUdevice` is a signed int ordinal |
| `unsigned int`, `flags`, `sharedMemBytes` | `u32` | |
| `size_t`, `unsigned long long` | `u64` | |
| `CUdeviceptr` | `u64` | plain integer, **not** a pointer type in the driver API |
| `CUresult` | `i32` | `0` = `CUDA_SUCCESS` |
| `CUcontext`, `CUmodule`, `CUfunction`, `CUstream`, `CUevent`, `CUarray`, `CUtexObject`, `CUsurfObject`, `CUgraph`, `CUgraphNode`, `CUgraphExec`, `CUlinkState`, `CUmemPool_t` | `u64` | opaque handles (pointers) |
| `const char *` | `str` (NUL-terminated in FFI position) | `GetProcAddress` takes one; out-strings are `const char**` → `mut u64` |
| `void **` | `u64` (address of an array of `u64` pointers) | `kernelParams` / `extra` |

## 2. How the DLL is loaded

```text
LoadLibraryExA("nvcuda.dll", 0, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS /* 0x1000 */)
```

- `LoadLibraryExA` takes the ANSI file name (`str` maps to `const char*`); there is no `L"…"`
  literal in Blood and `LoadLibraryExW` takes UTF-16 (`WinWidePath { units: [u16; N] }` in Blood's
  own loader, `compiler/emit/libllvm/os.blood`). A non-ASCII explicit path would stage a
  `@repr(C)` UTF-16 buffer and call `LoadLibraryExW`.
- `LOAD_LIBRARY_SEARCH_DEFAULT_DIRS` = application directory + user-added directories + `System32`.
  It never includes the process current directory (same rule Blood's own `LibllvmOs` loader uses
  for `LLVM-C.dll`).
- For tests that pin an explicit path: `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR (0x0100) | 0x1000` with an
  absolute path without `.`/`..` segments (the flag logic in `compiler/emit/libllvm/os.blood` is
  the template).
- The loader symbols (`LoadLibraryExA`, `GetModuleHandleA`, `GetProcAddress`, `FreeLibrary`) come
  from `kernel32`, which Blood's Windows link defaults already provide (the compiler's own
  `WinLibllvmOs` service uses them without an explicit lib entry). *(verify at M0)*
- Result `0` → `Error.DriverUnavailable`. `nvcuda.dll` is not on any search path on machines
  without an NVIDIA driver; that is a normal error, not a trap.
- The same loader pattern opens the CUDA 12.9 library DLLs by their exact file names
  ([ADR 0007](decisions/0007-pascal-library-baseline.md)): `cudart64_12.dll`, `cublas64_12.dll`,
  `cublasLt64_12.dll`, `cufft64_11.dll`, `nvrtc64_120_0.dll`, `nvvm64_40_0.dll`, `cudnn64_9.dll`
  (+ engine DLLs). A pip wheel installs them under `nvidia/<pkg>/bin/…` or `nvidia/cudnn/bin/…`;
  tests point at that folder through an env var.

## 3. Symbol resolution

```text
GetProcAddress(hmod, "cuMemAlloc_v2")  →  u64 address, 0 if not exported
```

- **Use the exact export name, including the version suffix.** `cuda.h` defines the unsuffixed
  name as a macro (`#define cuMemAlloc cuMemAlloc_v2`), and the ABI of the unsuffixed symbol, where
  it still exists, is the old one. The port resolves what the driver actually exports.
- Examples on driver 582.66 (all present in [nvcuda-exports.txt](reference/nvcuda-exports.txt)):

  | API | Exports present | cust resolves |
  |---|---|---|
  | context create | `cuCtxCreate`, `cuCtxCreate_v2`, `cuCtxCreate_v3`, `cuCtxCreate_v4` | `cuCtxCreate_v4` (context API), `cuCtxCreate_v2` (legacy) |
  | memory alloc | `cuMemAlloc`, `cuMemAlloc_v2` | `cuMemAlloc_v2` |
  | memcpy H2D | `cuMemcpyHtoD`, `cuMemcpyHtoD_v2` | `cuMemcpyHtoD_v2` |
  | module global | `cuModuleGetGlobal`, `cuModuleGetGlobal_v2` | `cuModuleGetGlobal_v2` |
  | JIT link | `cuLinkCreate`, `cuLinkCreate_v2`, `cuLinkAddData`, `cuLinkAddData_v2` | `_v2` |
  | graph edges | `cuGraphGetEdges`, `cuGraphGetEdges_v2` | `_v2` |
  | stream/event destroy | `cuStreamDestroy(_v2)`, `cuEventDestroy(_v2)` | `_v2` |
  | primary ctx | `cuDevicePrimaryCtxRelease(_v2)`, `cuDevicePrimaryCtxReset(_v2)`, `cuDevicePrimaryCtxSetFlags(_v2)` | `_v2` |
  | advise/prefetch | `cuMemAdvise(_v2)`, `cuMemPrefetchAsync(_v2)` | `_v2` |
  | alloc host/pitch | `cuMemAllocHost(_v2)`, `cuMemAllocPitch(_v2)` | `_v2` |
  | ctx push/pop | `cuCtxPushCurrent(_v2)`, `cuCtxPopCurrent(_v2)` | `_v2` |
  | stream priority | `cuStreamGetPriority` only (no `_v2`) | unsuffixed |
  | module load | `cuModuleLoadData`, `cuModuleLoadDataEx` only | unsuffixed |

  The complete set of **114** `cu*` functions `cust/src` references is in
  [reference/cust-driver-symbols.md](reference/cust-driver-symbols.md). The names in that table are
  the ones cust's source uses; `cust_raw`'s bindgen renames `cuMemAlloc_v2` → `cuMemAlloc` in Rust
  and keeps the versioned name as `#[link_name]` (`cust_raw/build/callbacks.rs`, `FunctionRenames`),
  so the export a given cust function actually binds is the macro target from `cuda.h` 13.x — the
  versioned name. The port resolves the versioned export directly; the base names also work on
  driver 582.66 but are the legacy ABI.
- **`cuGetProcAddress` / `cuGetProcAddress_v2` are exported** and allow a version-aware lookup:
  `cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, cuuint64_t flags,
  CUdriverProcAddressQueryResult *symbolStatus)` (the `_v2` form takes the same 5 arguments; the
  query result is an out-parameter). The symbol argument is the **base name** (`cuMemAlloc`, not
  `cuMemAlloc_v2`), `cudaVersion = 1000*major + 10*minor` (e.g. `13000`), a version newer than the
  driver fails with `CUDA_ERROR_INVALID_VALUE`, and `symbolStatus` reports `SUCCESS` /
  `SYMBOL_NOT_FOUND` / `VERSION_NOT_SUFFICIENT`. NVIDIA's own `cuda-python` resolves every driver
  entry point this way on Windows. Blood CUDA resolves the fixed versioned names directly (M1)
  and keeps `cuGetProcAddress_v2` as the version-aware fallback — it is the way to ask for "the
  newest version of `cuMemAlloc` this driver has".
- `cuGetErrorName(CUresult, const char**)` and `cuGetErrorString(CUresult, const char**)` exist and
  back the `Error` message text. Both take a non-null `const char**` out-parameter.
- Suggested lookup policy: on `Driver.open`, resolve the core set eagerly (the M1 list); any
  `MissingSymbol` is a specific, named error. Later milestones add symbols to the same table.

## 4. `CUresult`

`CUresult` is an enum (`cudaError_enum` in bindgen) with `CUDA_SUCCESS = 0`. `cust::error::CudaError`
lists 59 codes (values 1–999) plus two cust-only codes (`100_100` `InvalidMemoryAllocation`,
`100_101` `OptixError`). The full value table is
[reference/curesult-codes.md](reference/curesult-codes.md).

Codes the wrapper logic depends on:

| Code | Value | Meaning for the wrapper |
|---|---|---|
| `CUDA_SUCCESS` | 0 | ok |
| `CUDA_ERROR_INVALID_VALUE` | 1 | bad argument passed through to the driver |
| `CUDA_ERROR_OUT_OF_MEMORY` | 2 | allocation failed |
| `CUDA_ERROR_NOT_INITIALIZED` | 3 | `cuInit` not called |
| `CUDA_ERROR_NO_DEVICE` / `INVALID_DEVICE` | 100 / 101 | no such device |
| `CUDA_ERROR_INVALID_CONTEXT` | 201 | no/foreign current context on this thread |
| `CUDA_ERROR_INVALID_IMAGE` | 200 | bad cubin/fatbin; `INVALID_PTX` = 218 for PTX |
| `CUDA_ERROR_NOT_FOUND` | 500 | kernel/global name not in module |
| `CUDA_ERROR_NOT_READY` | 600 | `Event.query` → not complete yet |
| `CUDA_ERROR_ILLEGAL_ADDRESS` | 700 | kernel faulted (often surfaces on the next call) |
| `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES` | 701 | grid/block/registers/shared memory over limit |
| `CUDA_ERROR_LAUNCH_FAILED` | 719 | launch failed |
| `CUDA_ERROR_NOT_SUPPORTED` | 801 | API not supported on this device/driver |

`Event.query` maps `CUDA_ERROR_NOT_READY` to `EventStatus.NotReady`, not to an error.

## 5. Structs

Layouts come from `cuda.h` 13.x. Each struct lands with a `@repr(C)` Blood struct, a test asserting
`std.mem.size_of<T>()` and `std.mem.offset_of<T>("field")` for all non-trivial fields, and a live
call that passes it.

### `CUDA_MEMCPY2D` (M1 — `cuMemcpy2D_v2`)

Field order (`cuda.h`; x64 size **128**): *(verify at M1)*

| offset | field | C type |
|---|---|---|
| 0 | `srcXInBytes` | `size_t` |
| 8 | `srcY` | `size_t` |
| 16 | `srcMemoryType` | `CUmemorytype` (u32 + 4 pad) |
| 24 | `srcHost` | `const void *` |
| 32 | `srcDevice` | `CUdeviceptr` |
| 40 | `srcArray` | `CUarray` |
| 48 | `srcPitch` | `size_t` |
| 56 | `dstXInBytes` | `size_t` |
| 64 | `dstY` | `size_t` |
| 72 | `dstMemoryType` | `CUmemorytype` (u32 + 4 pad) |
| 80 | `dstHost` | `void *` |
| 88 | `dstDevice` | `CUdeviceptr` |
| 96 | `dstArray` | `CUarray` |
| 104 | `dstPitch` | `size_t` |
| 112 | `WidthInBytes` | `size_t` |
| 120 | `Height` | `size_t` |

`CUmemorytype`: `CU_MEMORYTYPE_HOST`, `CU_MEMORYTYPE_DEVICE`, `CU_MEMORYTYPE_ARRAY`,
`CU_MEMORYTYPE_UNIFIED` (values from `cuda.h`; source them, do not guess).

### `CUmemLocation` (M1 — `cuMemAdvise_v2`, `cuMemPrefetchAsync_v2`)

8 bytes by value: `{ type: u32 /* CUmemLocationType: DEVICE = 1, HOST = 2 (values from cuda.h) */,
id: i32 /* device ordinal or host NUMA id */ }`. `cuMemAdvise_v2(ptr, size, advise, CUmemLocation)`;
`cuMemPrefetchAsync_v2(ptr, size, CUmemLocation, unsigned flags /* 0 */, CUstream)`.

### `CUctxCreateParams` (M0/M1 — `cuCtxCreate_v4`)

Pointer argument of `cuCtxCreate_v4` (24 bytes: `execAffinityParams` ptr, `numExecAffinityParams`
i32 + pad, `cigParams` ptr); `NULL` is accepted (probe-verified) and is what `Context.create`
passes.

### Other structs, by milestone

| Milestone | Structs |
|---|---|
| M1 | `CUDA_MEMCPY2D`, `CUmemLocation`, `CUctxCreateParams` (NULL only). `cuModuleLoadDataEx` / `cuLinkCreate_v2` take `CUjit_option` pairs as two parallel arrays (`void **options`, `void **values`): **every option value is passed by value in a pointer-sized slot** (a "value cast to `void*`" — the driver API's single exception), while pointer-valued options (log buffer pointers) pass real pointers and buffer sizes come through companion size options. The wrapper builds the two `u64` arrays accordingly — see `cust::module::Module::from_ptx_with` for the exact list |
| M2 | `CUDA_MEMCPY3D`, `CUDA_ARRAY3D_DESCRIPTOR`, `CUDA_RESOURCE_DESC`, `CUDA_TEXTURE_DESC`, `CUDA_RESOURCE_VIEW_DESC`, `CUDA_EXTERNAL_MEMORY_HANDLE_DESC`, `CUDA_EXTERNAL_MEMORY_BUFFER_DESC`, `CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC`, `CUDA_KERNEL_NODE_PARAMS`, `CUDA_HOST_NODE_PARAMS`, `CUlaunchConfig` |
| M7 | cuDNN descriptor structs (mostly opaque; tensors use `cudnnTensorDescriptor_t` handles) |
| M9 | OptiX structs (`OptixDeviceContextOptions`, `OptixPipelineCompileOptions`, `OptixShaderBindingTable`, ...) |

## 6. Kernel launch ABI (`cuLaunchKernel`)

```c
CUresult cuLaunchKernel(CUfunction f,
                        unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                        unsigned int sharedMemBytes,
                        CUstream hStream,
                        void **kernelParams,   /* or NULL when extra is used */
                        void **extra);
```

- `kernelParams`: array of `void*`, one per kernel parameter **in declaration order**. Entry `i`
  is the host **address of a slot holding** the parameter's value (the PTX `.param` type): a
  `u64` slot holds a `CUdeviceptr` / pointer argument; a `u32` slot holds an `int`; a struct
  argument is a slot holding a copy of the struct (pass a pointer to that copy). The array
  entries are addresses; the values are at `*(void**)kernelParams[i]`.
- `extra`: `NULL`, or a `NULL`-terminated array of `(CU_LAUNCH_PARAM_BUFFER_POINTER, ptr)`,
  `(CU_LAUNCH_PARAM_BUFFER_SIZE, size)` pairs, with the argument values packed contiguously.
  Blood CUDA uses `kernelParams` for M1 and exposes `extra` only if needed later.
- `hStream`: `0` is the legacy default stream (`StreamRef` = `None`).
- `sharedMemBytes`: dynamic shared memory per block, on top of statically declared shared memory.
- The `*_ptsz` variants (per-thread default stream) are exported
  (`cuLaunchKernel_ptsz`, `cuLaunchKernelEx_ptsz`, ...); not used.

Launch errors: a kernel fault (illegal address, etc.) is normally reported by the **next**
synchronizing call (`cuStreamSynchronize`, `cuEventSynchronize`, `cuCtxSynchronize`, or another
copy), not by `cuLaunchKernel` itself. `Function.launch` reports success once the launch is
queued; callers check after synchronizing.

## 7. PTX JIT on `sm_61` — verified 2026-12-31 on driver 582.66

**Verified** ([probe log](reference/probes/2026-12-31-ptx-jit-launch.md)):

- `cuModuleLoadData` accepts NUL-terminated PTX text; the driver JITs it for the current device.
- The **untouched rust-cuda `add.ptx` (PTX ISA 3.2, `.target sm_20`)** loads, launches and computes
  `x[i] + y[i]` correctly on the GTX 1060 under CUDA 13.0.
- A hand-written **PTX 6.1, `.target sm_61`** `sum` kernel does the same.
- So the plan's riskiest bet — "CUDA 13 may refuse pre-Volta PTX" — is retired for this driver.
  The M1 fixture can be the original `add.ptx` byte-for-byte (best provenance) plus the retargeted
  `sm_61` copy as the hand-written reference.
- `cuCtxCreate_v4` really is the 4-argument form `(CUcontext*, CUctxCreateParams*, unsigned flags,
  CUdevice)` and accepts `CUctxCreateParams = NULL`; `cuCtxCreate_v2(&ctx, 0, dev)` also works.

Not verified here: PTX versions above 6.1 on `sm_61`, and the same on other driver branches. If a
later driver starts refusing a fixture, the fallback is a **`sm_61` cubin built with `ptxas` 12.9**
(`nvidia-cuda-nvcc-cu12`, which ships `ptxas.exe`; `--gpu-name sm_61`), loaded with
`Module.from_cubin`. Note the rust-cuda `add.cubin` is **not** an sm_61 cubin — its ELF `e_flags`
is `0x140556` (CUDA 10 toolchain, `sm_20`-era, same as its `add.ptx`), so it would fail on the
GTX 1060 with `CUDA_ERROR_NO_BINARY_FOR_GPU` (209). Record results in
[environment.md](environment.md#2-gpu-probe-2026-12-31).

## 8. How `nvcuda-exports.txt` was produced

No CUDA tooling is installed, so the export table was read directly from the PE file with a small
Python script (DOS header → PE header → Optional header → data directory 0 = export table → name
pointer table → NUL-terminated names). Run from Python 3.14 with no third-party modules:

```python
import struct
d = open(r"C:/Windows/System32/nvcuda.dll", "rb").read()
pe  = struct.unpack_from("<I", d, 0x3c)[0]          # PE signature offset
opt = pe + 24                                       # optional header (PE32+, magic 0x20b)
exp_rva, _ = struct.unpack_from("<II", d, opt + 112)
nsec = struct.unpack_from("<H", d, pe + 6)[0]
sec = opt + struct.unpack_from("<H", d, pe + 20)[0]
def rva2off(r):
    for i in range(nsec):
        vsz, va, rsz, raw = struct.unpack_from("<IIII", d, sec + i * 40 + 8)
        if va <= r < va + max(vsz, rsz):
            return r - va + raw
e = rva2off(exp_rva)
n = struct.unpack_from("<I", d, e + 24)[0]
names = rva2off(struct.unpack_from("<I", d, e + 32)[0])
for i in range(n):
    o = rva2off(struct.unpack_from("<I", d, names + i * 4)[0])
    print(d[o:d.index(b"\0", o)].decode())
```

Filtering the output to names starting with `cu` gives 717 lines: [reference/nvcuda-exports.txt](reference/nvcuda-exports.txt).
Re-run at a new driver version and diff the file to see what changed.

## 9. Live probe (2026-12-31, Python `ctypes`)

```text
cuInit(0)                      -> 0
cuDriverGetVersion             -> 0, 13000 (CUDA 13.0)
cuDeviceGetCount               -> 0, 1
cuDeviceGetName(0)             -> "NVIDIA GeForce GTX 1060 6GB"
cuDeviceTotalMem_v2(0)         -> 6442319872 bytes (6.0 GiB)
cuDeviceGetAttribute(0, 75)    -> 6   (COMPUTE_CAPABILITY_MAJOR)
cuDeviceGetAttribute(0, 76)    -> 1   (COMPUTE_CAPABILITY_MINOR)
cuDeviceGetAttribute(0, 16)    -> 10  (MULTIPROCESSOR_COUNT)
cuDeviceGetAttribute(0, 13)    -> 1733500 kHz (CLOCK_RATE)
```

This probe is the M0 smoke test in miniature: everything it does is what the first Blood test must
do through `cuda.sys`.

## Binding verification after v0.1.0

The reviewed Windows x64 inputs in [tools/gen_cuda_bindings](../tools/gen_cuda_bindings)
produce 132 required driver exports and 156 operations. The 24 additional operations
specialize the four host copy calls for six scalar types. Run
`blood run gen_cuda_bindings.main -- --check` from the repository root.

- `cuFuncGetParamInfo` uses 64-bit `size_t` for the index and both outputs.
  The first out-of-range index reports `CUDA_ERROR_INVALID_VALUE`. The wrapper checks
  that this index equals the number of slots and each reported size matches its slot.
- The 72-byte kernel node layout corresponds to `cuGraphAddKernelNode_v2` and
  `cuGraphKernelNodeGetParams_v2`. The three-argument instantiation function is
  `cuGraphInstantiateWithFlags`. The legacy `cuGraphInstantiate` takes five arguments.

The declarations and aliases come from NVIDIA cuda.h 13.0.96. The pinned header is local
and the resolved symbols are checked against [the export inventory](reference/nvcuda-exports.txt).
