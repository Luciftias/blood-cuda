# Testing

Blood test basics: tests live in sibling `*_tests.blood` files next to the module they cover, are
written `test "name" { ... }`, and run with `blood test [path]` (or `blood test -k 'name' path` for
one test). A test file is its own batch and is skipped by builds. See Blood's
`docs/guide/testing.md` for `provide`, property tests and model checking.

## Reading a test result

The v0.1.0 total of 61 included 16 portable cases. The current suite has 17 portable
cases (15 PTX lexer tests and two `T0:` tests) and 47 Windows driver or DLL cases.
Some of the latter check error handling without launching a kernel. Blood counts a test
that returns early as passed. Check the output for `SKIP` before reporting a live run.
A missing export or a failure after opening a DLL fails the test.

## Test tiers

| Tier | Needs | Runs where | What |
|---|---|---|---|
| **T0 — pure** | nothing | everywhere, CI | error mapping, pointer range checks, PTX lexer |
| **T1 — live driver** | `nvcuda.dll` + NVIDIA GPU | dev machine (GTX 1060) | `cuInit`, device queries, context cycles, alloc/copy, module load, kernel launch, events, streams, graphs, textures |
| **T2 — live library** | a CUDA **12.9** library DLL (`cudart64_12.dll`, `cublas64_12.dll`, `cufft64_11.dll`, `nvrtc64_120_0.dll`, `nvvm64_40_0.dll`, …) | dev machine — obtained (wheels extracted under `%USERPROFILE%\cuda-libs\`) | runtime API, BLAS, cuFFT, NVRTC, NVVM |
| **T3 — hardware-specific** | hardware cuDNN 9 supports (CC 7.5+) / OptiX-capable GPU | not available here | cuDNN numerical tests, OptiX runtime. On the GTX 1060 only the documented error/loader paths run |

A milestone's exit criteria (see [milestones.md](milestones.md)) list the live tests it needs.

## Writing a live test so it fails cleanly without a GPU

Blood has a static `@skip("why")` attribute but no *runtime* skip; a test that cannot run returns
early after a diagnostic. Every live test starts with the same guard:

```blood
test "device name is reported" {
    let d = cuda.sys.Driver.open() catch { e => {
        assert e == cuda.error.Error.DriverUnavailable
        let _ = dbg("SKIP cuda: ${e}")
        return
    } }
    // ... real assertions; a failure here is a real failure
    defer Driver.close(move d)
}
```

- `Driver.open()` returns `Driver fails { Error }`; the `catch { e => … return }` guard prints
  `SKIP …` and ends the test only when the driver is unavailable. Once the driver opened, a failed
  wrapper call is a test failure, not a skip.
- `dbg(...)` prints to stderr and is allowed in tests.
- Tests that need a library DLL the machine may not have use the same pattern per DLL
  (`LibUnavailable` from that package's loader).

## Locating DLLs

- `nvcuda.dll` (and `nvml.dll`): loaded by plain name — `System32` is on the default search path.
- CUDA libraries from pip wheels are extracted into `%USERPROFILE%\cuda-libs\<lib>-12.9\`
  (`cudart-12.9`, `cublas-12.9`, `cufft-12.9`, `nvrtc-12.9`, `nvvm-12.9`, `ptxas-12.9`), or any
  custom directory pointed to by the `BLOOD_CUDA_LIBS` environment variable. Each package's
  `open()` first tries the plain name (default DLL search dirs / System32); the tests and examples
  fall back to `$BLOOD_CUDA_LIBS\<lib>-12.9\` (or `%USERPROFILE%\cuda-libs\<lib>-12.9\`) via
  `open_path` (`LoadLibraryExA` with `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
  LOAD_LIBRARY_SEARCH_DEFAULT_DIRS` = `0x1100`, so a DLL's sibling dependencies — `cublasLt64_12.dll`
  beside `cublas64_12.dll` — resolve from the same folder).
- Set `BLOOD_CUDA_LIBS` on another machine if your extracted wheels live outside
  `%USERPROFILE%\cuda-libs\`.
- Wheel layouts (2026-12-31): cu12 wheels put DLLs under `nvidia/cuda_runtime/bin/`,
  `nvidia/cublas/bin/`, `nvidia/cufft/bin/`, `nvidia/cuda_nvrtc/bin/`, `nvidia/cudnn/bin/`, and
  `nvidia/cuda_nvcc/bin/` + `nvidia/cuda_nvcc/nvvm/bin/`; the cu13-style wheels use
  `nvidia/cu13/bin/x86_64/`.
- No DLL is copied into the repository (`cuda-libs\` lives outside it, like `reference\`).

## Fixtures

`cuda/fixtures/` holds the PTX sources the tests embed as string constants (the tests do not read
files, so a test has no filesystem dependency):

| Fixture | Origin | License | Used by |
|---|---|---|---|
| `cuda/fixtures/add.ptx` | rust-cuda `crates/cust/resources/add.ptx` verbatim (`sum(x, y, out, count)`; PTX 3.2, `sm_20`). **Verified: JITs, launches and matches on driver 582.66** ([probe](reference/probes/2026-12-31-ptx-jit-launch.md)) | MIT OR Apache-2.0 (rust-cuda) | M1 launch, stream, event, memory tests, `examples/add_kernel` (uses the `sm_61` text) |
| `cuda/fixtures/sum_sm61.ptx` | the same kernel re-targeted: `.version 6.1`, `.target sm_61` | MIT OR Apache-2.0 (rust-cuda) | M1 tests (`SUM_PTX`), `examples/add_kernel` |
| `cuda/fixtures/tex_fetch_sm61.ptx` | written for this repo from NVRTC 12.9 output for `tex1Dfetch<float>(t, i)` (`tex.1d.v4.f32.s32`), `.version 8.8` / `sm_61` | this repo | `M2: a kernel fetches a texture object…` |
| `cuda/fixtures/surf_rw_sm61.ptx` | written for this repo from NVRTC 12.9 output for `surf2Dwrite` / `surf2Dread` (`sust`/`suld`), `.version 8.8` / `sm_61` | this repo | `M2: a kernel writes and reads a surface object…` |

- `cuda/fixtures/README.md` lists each file with its SHA-256 and where it came from.
- CUDA C sources are inline in the tests that compile them (NVRTC `VADD_CU` in `cuda.nvrtc`,
  NVVM IR `DSCALE_IR` in `cuda.nvvm`); there are no `.cu`/`.cubin` files on disk.
- `add_sm61.cubin` (PTX → cubin with `ptxas`) is **not built yet**: `ptxas.exe` 12.9 is extracted
  at `cuda-libs\ptxas-12.9\ptxas.exe` (from `nvidia-cuda-nvcc-cu12` 12.9.86), which closes the
  tooling gap, but no test calls it.

## GPU hygiene

- **One context at a time.** Live tests use the primary context (`PrimaryCtx.retain(d, Device.get(d, 0))`)
  or their own `Context.create(d, device)`, and release/close whatever they opened with
  `defer PrimaryCtx.release(d, move p)`.
- **Synchronise before reading results.** `Stream.synchronize(d, s)` / `Event.synchronize(d, e)` /
  `Context.synchronize(d)` before copying back or checking an error.
- **Always free.** `defer buf.free(d, move buf)` on every buffer; a leaked buffer in a short test
  process is reclaimed at exit, but tests should still exercise the `free` path.
- **The driver handle comes first.** Tests pass `d: Driver` to every wrapper; one `Driver` per
  test, closed with `defer Driver.close(move d)`.
- **Tiny workloads.** 1024-element arrays, 256-thread blocks, one launch. A hung kernel can hang the
  driver and take the desktop session with it (WDDM timeout).
- **Validate launch config first in tests** (occupancy check or known-good `sum` config) before
  trying edge-case grids.
- **Errors are sticky per context.** After a deliberate error test (e.g. loading garbage cubin), do
  not reuse that context for success-path tests — create a fresh one.
- **No cross-test state.** Each test opens and closes its own `Driver`/context; tests must pass when
  run alone (`blood test -k 'name' cuda/fixtures_tests.blood`) and as a batch.

## Data and tolerances

- Integer-valued `f32` arrays (`x[i] = (i % 17).to_f32()`) compare **exactly** in the `sum` test.
- Randomized data uses a fixed LCG written in the test (no RNG dependency); the CPU reference is
  computed in the same test.
- BLAS/FFT results compare against a CPU reference computed in f64 in the same test: 64×64 f32
  gemm within 1e-4 (alpha=1, beta=0; integer inputs) and 1e-3 with beta=2, 16×16 f64 gemm within
  1e-9, strided-batched within 1e-4, cuFFT C2C f32 within 1e-3, Z2Z f64 within 1e-9, R2C/C2R
  within 1e-2.
- Timing assertions only check invariants (`elapsed >= 0.0`, event states), not wall-clock numbers.

## Compile-time checks (`linear` leaks)

Blood refuses these at `blood check` time (both observed while building this repo — no compile-fail
harness exists, so they are recorded here rather than tested):

1. a `DeviceBuffer` / `Graph` / `KernelParams` / `ExternalMemory` / `Semaphore` / `Program` that is
   never consumed → `linear_not_consumed` ("a `linear` value must be consumed exactly once");
2. an `@export` / `@c_fn` that `needs` a service other than an `extern service`
   (`extern_signature`: "exported functions may only need `extern service` host services") —
   `cuda.stream.stream_callback` does `provide { std.Unsafe }` inside its body instead.

`blood lint` also rejects `@derive(Copy)` structs over 64 bytes (`large_copy_struct`) and asks for
`@derive(Copy)` on structs of ≤64 copyable bytes (`unmarked_copy`) — `KernelNodeParams` (72 B) is
move-only, `FftSymbols` (64 B) is `Copy`.

## Running

```powershell
$env:BLOOD_NO_VERDICT_CACHE = '1'
blood test --show-output         # whole workspace, inspect SKIP diagnostics
blood run gen_cuda_bindings.main -- --check
./tools/check_safety.ps1         # compile-fail examples in a temporary workspace
blood test -k 'sum' cuda         # one test by name
blood test cuda.blas             # one package
blood run add_kernel.main        # an example (see examples/README.md)
blood check
blood lint                       # finish gate (PowerShell 5.1 has no &&)
```

T0 tests must pass on a machine without an NVIDIA driver. T1/T2 tests print `SKIP ...` there.

## CI

Windows CI runs `blood check`, lint, binding reproduction, negative type checks,
`blood test -k 'T0:' cuda` and `blood test cuda.ptx`. The compile-fail harness requires
the expected diagnostic for each rejected program. T1/T2 are local runs recorded in
[milestones.md](milestones.md). `docs/environment.md` is the record of the machine they ran on.
