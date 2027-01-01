# AGENTS.md — Blood CUDA

Repo guide for anyone (human or agent) making changes here. Read the docs before writing code.

## What this is

Blood-language rewrite of the rust-cuda ecosystem: a user-mode CUDA driver API wrapper (`cuda`)
plus runtime, cuBLAS, cuDNN, PTX/NVRTC/NVVM/nvPTXCompiler and OptiX host bindings. **M0 ✅ M1 core
✅ M2 ✅ M3 ✅ M4 ✅ M5 ✅ M6 ✅ M8 ✅ M10 ✅ (2026-12-31): `cuda` + `cuda.runtime` + `cuda.blas` +
`cuda.fft` + `cuda.nvvm` + `cuda.ptx` + `cuda.nvrtc` + `examples/*` (6 programs) — 7 packages,
≈10,600 lines, 61 live tests green on the GTX 1060 (cuda 23, cuda.ptx 15, cuda.nvrtc 4,
cuda.runtime 4, cuda.blas 6, cuda.fft 5, cuda.nvvm 4), `blood check` clean, `blood lint` 0
findings. Next: M7 `cuda.cudnn` (Pascal gap recorded) → M9 `cuda.optix`.** Current plan:
`docs/milestones.md`; parity evidence: `docs/parity.md`; as-built deltas: `docs/milestones.md`
§ M1/M3/M2/M4/M5/M6/M8/M10 as-built notes.

## Read first

1. `docs/architecture.md` — layers, `cuda.sys` boundary, ownership, errors, kernel params
2. `docs/conventions.md` — Blood coding rules for this repo (FFI boundary, linear handles, naming)
3. `docs/abi.md` — nvcuda.dll exports, versioned symbol names, `CUresult`, struct layouts
4. `docs/milestones.md` — M0–M10 with exit criteria; work milestone by milestone
5. `docs/decisions/0001`–`0005` — runtime symbol loading, linear handles, kernel authoring,
   package split, error model

Blood itself: `docs/guide/ffi.md`, `skills/blood/SKILL.md`, `docs/guide/packages.md`,
`docs/guide/ownership.md` from the Blood repository (`v0.0.28`). Use `blood map` / `blood show` / `blood guide <topic>` on the live toolchain once
installed — no copied inventories.

## Invariants

- **No C sources, no bindgen, no `cuda.lib`, no build scripts.** The driver is loaded with
  `LoadLibraryExA` + `GetProcAddress` and called through generated `@indirect` ops
  ([ADR 0001](docs/decisions/0001-runtime-symbol-loading.md)).
- **Raw FFI only in `*.sys` modules.** `@indirect` ops are `priv`, one typed op per driver symbol,
  generated from `cuda.h` 13.x by `tools/gen_cuda_bindings` (checked in, `--check` diff empty);
  public wrappers validate handles, lengths and casts, then map the `CUresult`
  ([ADR 0005](docs/decisions/0005-error-model.md), [ADR 0006](docs/decisions/0006-driver-handle-and-codegen.md)).
- **Every driver call takes `d: Driver` first.** `Driver` is `linear` (DLL handle + generated
  `Symbols` table); no globals, no `std.hot` boxes. Wrappers carry
  `needs { cuda.sys.CuCall }`; the root provides
  `provide { std.Unsafe, cuda.sys.CuCall, cuda.sys.WinKernel }`.
- **Owning handles are `linear struct`** with an explicit consuming `close(d, move x)` /
  `free(d, move x)` / `release(d, move x)` ([ADR 0002](docs/decisions/0002-linear-handles.md));
  callers use `defer buf.free(d, move buf)`. No `Drop`, no leaks-by-accident. `KernelParams` is
  linear **if** the M0 spike confirms the pinned-arena design ([ADR 0008](docs/decisions/0008-kernel-params.md)).
- **Scalar out-params are `mut x: T` on the op** (no `std.Unsafe`, no hand-built addresses).
  `std.Unsafe` only for driver-returned `const char*` text, the `KernelParams` arena, and
  `from_raw` constructors.
- **Traits are pure**: `DeviceCopy` is an empty marker; no `needs` in trait/`impl` methods; driver
  dispatch is a `match` inside the `needs`-bearing wrapper.
- **No invented constants or layouts.** Every `CU_*`/`CUDA_*` value and struct layout comes from
  `cuda.h` 13.x or from a live call; cite the source in the `///` comment. Values marked *(verify)*
  in docs must be confirmed before they reach code.
- **Symbol names are exact export names** (`cuMemAlloc_v2`, `cuCtxCreate_v4`, `cuStreamDestroy_v2`).
  Check `docs/reference/nvcuda-exports.txt` (driver 582.66, 717 `cu*` exports) before adding a
  symbol; `docs/reference/cust-driver-symbols.md` lists the 114 functions `cust` uses.
- **One workspace member per DLL family** ([ADR 0004](docs/decisions/0004-package-decomposition.md)).
  Library packages declare `caps: []` and an exact `ffi.symbols` allowlist.
- **Kernels are PTX / NVRTC CUDA C / NVVM IR**, never Blood device code
  ([ADR 0003](docs/decisions/0003-kernel-authoring.md)).
- **Driver stays CUDA 13.0 (`nvcuda.dll`); library packages use the CUDA 12.9 line** (cu12
  wheels: `cudart64_12.dll`, `cublas64_12.dll`, `cufft64_11.dll`, `nvrtc64_120_0.dll`,
  `nvvm64_40_0.dll`, `cudnn64_9.dll`) — CUDA 13 libraries dropped Pascal
  ([ADR 0007](docs/decisions/0007-pascal-library-baseline.md)). `cuda.nvptx` is deferred (no
  Windows DLL). cuDNN 9.29 is CC 7.5+ only (Pascal gap); OptiX 7.1/8.1 allow Maxwell+.
- **No mutable globals.** Loader/symbol state lives in the `Driver` value passed to every call.
- **Live GPU tests guard, then assert.** Open the driver; on `Error.DriverUnavailable` print
  `SKIP …` and return; after that a failure is a failure (`docs/testing.md`).
- **Docs move with code.** `docs/api-surface.md`, `docs/abi.md`, milestone boxes,
  `docs/environment.md` change in the same commit as the behaviour they describe.

## Environment (dev machine, 2026-12-31)

- Windows 10 x86-64, GTX 1060 6 GB (`sm_61`), NVIDIA driver 582.66 (CUDA API 13.0),
  `nvcuda.dll` with 717 `cu*` exports. No CUDA Toolkit.
- **Installed (2026-12-31)**: Blood v0.0.28 (`%LOCALAPPDATA%\Programs\Blood\bin\blood.exe`) and
  LLVM 23.1.7 (`clang.exe`, `lld-link.exe` in `%USERPROFILE%\scoop\apps\llvm\current\bin`,
  on the user PATH — Blood's doctor probes that Scoop path). VS 18 BuildTools MSVC 14.51.36231 +
  Windows SDK 10.0.26100 are present. `blood test` runs Tier 1 live tests on this machine.
  Put both bin dirs on PATH in a fresh shell before running `blood`.
- Upstream references: Blood compiler (`v0.0.28`) and `rust-cuda` (`main`).

## Commands (once M0 is done)

```sh
blood check                      # types, ownership
blood lint
blood test                       # T0 + live tests on this machine
blood test -k 'sum' cuda         # one test
blood build <pkg>.main -o app.exe
blood map --docs .               # what a directory holds
```

Outer loop: `docs/milestones.md` → implement one milestone → live test on the GTX 1060 → update
docs → next milestone. Do not start M(n+1) with M(n) exit criteria unmet.
