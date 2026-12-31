# ADR 0001 — Load the CUDA driver at run time, call it through `@indirect`

- **Status:** Accepted (pre-implementation), 2026-12-31. The *dispatch shape* (hand-written ops per
  signature, no driver handle) is superseded by [ADR 0006](0006-driver-handle-and-codegen.md);
  runtime symbol loading itself stands.
- **Supersedes:** none

## Context

`cust_raw` links against `cuda.lib` (built by bindgen from `cuda.h`) and calls the driver through
normal FFI imports. In Blood that would be a direct `extern service`:

```blood
extern service Driver {
    fn cuInit(flags: u32) -> i32 = "cuInit";
}
```

On this machine:

- the CUDA Toolkit is not installed — there is no `cuda.lib`, no `cuda.h` and no `nvcc`;
- `nvcuda.dll` (driver 582.66, API 13.0) is present and exports 717 `cu*` symbols;
- a program linked against an import library fails to start on a machine whose driver lacks the
  symbol, instead of failing on the one call that needs it;
- Blood's FFI allows calling a function pointer: `@indirect fn op(fp: u64, ...)`, the pattern
  `pkg/jni` uses for JNI vtable calls and Blood's own compiler uses for `LLVM-C.dll`.

## Decision

1. Open the driver with `LoadLibraryExA("nvcuda.dll", 0, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)` from a
   package-private `extern service WinKernel` (kernel32 symbols listed in `ffi.symbols`).
   (`LoadLibraryExW` takes UTF-16 and would need a staged wide buffer; `LoadLibraryExA` takes the
   ANSI name as a `str`.)
2. Resolve symbols with `GetProcAddress` by their **exact export name** (including `_v2`/`_v3`/`_v4`
   suffixes; `cuda.h`'s unversioned names are macros).
3. Call through `@indirect` ops in a `pub shareable extern service CuCall`, every op `priv`,
   first parameter `fp: u64`.
4. The public API is a checked wrapper; a missing symbol is `Error.MissingSymbol { name }`, a
   missing DLL is `Error.DriverUnavailable`.
5. The same loader pattern is copied into every package that opens a CUDA DLL (`cudart64_12.dll`,
   `cublas64_12.dll`, `cudnn64_9.dll`, `nvrtc64_120_0.dll`, ... — the cu12 line,
   [ADR 0007](0007-pascal-library-baseline.md)).

## Consequences

**Positive**

- Builds need only Blood + a linker; no CUDA Toolkit on the build machine or in CI.
- Works with the display driver alone; no import-library/version coupling.
- Symbol problems are per-call, named errors; tests can assert the symbol set (see
  [reference/nvcuda-exports.txt](../reference/nvcuda-exports.txt)).
- One mechanism for every optional CUDA library (NVRTC, cuDNN, OptiX load the same way).

**Negative / costs**

- One `@indirect` op per driver symbol must be declared. *(First draft: one op per C signature
  shape, `i32_0`, `i32_u64`, ... — replaced by generated per-symbol typed ops in
  [ADR 0006](0006-driver-handle-and-codegen.md), because versioned exports change signatures too.)*
  Mitigation for no compile-time prototype check: ops are generated from `cuda.h` 13.x, and every
  wrapper has a live test.
- Symbol resolution is a run-time lookup (negligible: once per `Driver.open`).
- Linux support needs its own loader (`dlopen`/`dlsym` from libc) under `@target(os: "linux")`.

## Alternatives considered

| Alternative | Why not |
|---|---|
| Direct `extern service` + `windows: Link { libs: ["nvcuda"] }` | Needs `nvcuda.lib` from the CUDA Toolkit (absent), and an import library pins the link to the symbols present at build time |
| Generate an import library from `nvcuda.dll` exports and link it | Still load-time binding; a driver upgrade/downgrade can break startup; extra build step with no benefit |
| A thin C shim DLL compiled with clang | Violates "no C sources"; adds a build step and another artifact to ship |
| `cuGetProcAddress` only (version-aware lookup) | Still needs a function pointer to `cuGetProcAddress` itself; we resolve the fixed versioned names directly. `cuGetProcAddress_v2` is available if a driver ever drops a suffixed name |

## References

- Blood `docs/guide/ffi.md` — `extern service`, `@indirect`, `ffi.symbols`, `std.ffi.CFn`
- Blood `pkg/jni/jni.blood` — `JniCall` `@indirect` service; `pkg/jni/package.blood` — `Ffi { symbols: ["@indirect"] }`
- Blood `compiler/emit/libllvm/os.blood` — `LoadLibraryExW`/`GetProcAddress` usage, search flags
- [docs/abi.md](../abi.md) — symbol list, versioned names, probe results
