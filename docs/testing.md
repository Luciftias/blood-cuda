# Testing

Blood test basics: tests live in sibling `*_tests.blood` files next to the module they cover, are
written `test "name" { ... }`, and run with `blood test [path]` (or `blood test -k 'name' path` for
one test). A test file is its own batch and is skipped by builds. See Blood's
`docs/guide/testing.md` for `provide`, property tests and model checking.

## Test tiers

| Tier | Needs | Runs where | What |
|---|---|---|---|
| **T0 — pure** | nothing | everywhere, CI | error/`CUresult` mapping, `std.mem.size_of`/`std.mem.offset_of` asserts, `KernelParams` arena layout, `cuda.ptx` lexer, enum↔int tables, version formatting |
| **T1 — live driver** | `nvcuda.dll` + NVIDIA GPU | dev machine (GTX 1060) | `cuInit`, device queries, context cycles, alloc/copy, module load, kernel launch, events, streams, graphs, textures |
| **T2 — live library** | a CUDA **12.9** library DLL (`cudart64_12.dll`, `cublas64_12.dll`, `cudnn64_9.dll`, `nvrtc64_120_0.dll`, `nvvm64_40_0.dll`, ...) | dev machine once obtained | runtime API, BLAS, cuDNN, NVRTC, NVVM |
| **T3 — hardware-specific** | hardware cuDNN 9 supports (CC 7.5+) / OptiX-capable GPU | not available here | cuDNN numerical tests, OptiX runtime. On the GTX 1060 only the documented error/loader paths run |

A milestone's exit criteria (see [milestones.md](milestones.md)) list the live tests it needs.

## Writing a live test so it fails cleanly without a GPU

Blood has a static `@skip("why")` attribute but no *runtime* skip; a test that cannot run returns
early after a diagnostic. Every live test starts with the same guard:

```blood
test "device name is reported" {
    let d = cuda.sys.Driver.open() catch { e => { dbg("SKIP cuda: $e"); return } }
    // ... real assertions; a failure here is a real failure
    defer Driver.close(move d)
}
```

- `Driver.open()` returns `Driver fails { Error }`; the `catch { e => … return }` guard prints
  `SKIP …` and ends the test only when the driver is unavailable. Once the driver opened, a failed
  wrapper call is a test failure, not a skip.
- `dbg(...)` prints to stderr and is allowed in tests.
- Tests that need a library DLL the machine may not have use the same pattern per DLL
  (`Error.DriverUnavailable` from that package's loader).

## Locating DLLs

- `nvcuda.dll` (and `nvml.dll`): loaded by plain name — `System32` is on the default search path.
- CUDA libraries installed from pip wheels live inside the wheel's directory; tests load them from
  there. Two rules:
  1. `CUDA_DLL_DIR` (or `CUDNN_DLL_DIR`, `NVRTC_DLL_DIR`, `NVVM_DLL_DIR`) environment variable may
     name the folder; tests read it with `std.sys.Env` (`test_caps` includes `.Env`).
  2. The absolute path is passed to `LoadLibraryExA` with
     `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS` (`0x1100`), after
     rejecting `.`/`..` segments — the same rule Blood's `LibllvmOs` uses. (`LoadLibraryExW` + a
     staged UTF-16 buffer only if a path is non-ASCII.)
- Wheel layouts (2026-12-31): cu12 wheels put DLLs under `nvidia/cuda_runtime/bin/`,
  `nvidia/cublas/bin/`, `nvidia/cufft/bin/`, `nvidia/cuda_nvrtc/bin/`, `nvidia/cudnn/bin/`, and
  `nvidia/cuda_nvcc/bin/` + `nvidia/cuda_nvcc/nvvm/bin/`; the cu13-style wheels use
  `nvidia/cu13/bin/x86_64/`. Set the env var to the folder that actually contains the DLL.
- No DLL is copied into the repository.

## Fixtures

| Fixture | Origin | License | Used by |
|---|---|---|---|
| `cuda/fixtures/add.ptx` | rust-cuda `crates/cust/resources/add.ptx` verbatim (`sum(x, y, out, count)`; PTX 3.2, `sm_20`). **Verified: JITs, launches and matches on driver 582.66** ([probe](reference/probes/2026-12-31-ptx-jit-launch.md)) | MIT OR Apache-2.0 (rust-cuda) | M1 launch, stream, event, memory tests |
| `cuda/fixtures/sum_sm61.ptx` | same kernel re-targeted: `.version 6.1`, `.target sm_61` (verified by the same probe) | MIT OR Apache-2.0 (rust-cuda) | M1 hand-written reference fixture |
| `cuda/fixtures/add.cubin` | rust-cuda `crates/cust/resources/add.cubin`. **Verified: returns `209` (`NO_BINARY_FOR_GPU`) on the GTX 1060** — it is an older-architecture binary, not `sm_61`; kept only as a negative-test fixture (`from_cubin` → `Error.Cuda { code: 209 }`) | MIT OR Apache-2.0 | M1 cubin error-path test |
| `cuda/fixtures/add_sm61.cubin` | built from `add.cu` with `ptxas` 12.9 (`nvidia-cuda-nvcc-cu12`, `--gpu-name sm_61`) | this repo (kernel from rust-cuda) | M1 cubin-load success test (built in M1, SHA recorded) |
| `cuda/fixtures/vec_add.cu` | written for this repo (`__global__ void vadd(...)`) | this repo | M3 NVRTC tests |
| `cuda/fixtures/struct_arg.ptx` | written for this repo — kernel taking a packed `@repr(C)` struct parameter by value | this repo | `KernelParams.push<T>` for structs |

- `cuda/fixtures/README.md` lists each file with its SHA-256 and where it came from.
- Fixtures are read with `std.sys.Fs.read` (bytes) or `std.sys.Fs.read_text`; package `test_caps`
  include `.Fs`.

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
- BLAS/convolution results compare with an absolute + relative epsilon chosen from the operation
  (`1e-5` for f32 gemm on 64×64).
- Timing assertions only check invariants (`elapsed >= 0.0`, event states), not wall-clock numbers.

## Compile-time checks (`linear` leaks)

Two behaviours must fail to compile, and are checked manually (or by a scripted
`blood check` on a fixture package) until Blood has a compile-fail harness:

1. a `DeviceBuffer` that is never `free`d (`linear_not_consumed`);
2. a `Context` closed twice.

Record the diagnostic code in `docs/reference/compile-fail.md` when first observed.

## Running

```sh
blood test                       # whole workspace (T0 + T1/T2 available on this machine)
blood test -k 'sum' cuda         # one test by name
blood test cuda/fixtures_tests.blood
blood check
blood lint                       # finish gate (PowerShell 5.1 has no &&)
```

T0 tests must pass on a machine without an NVIDIA driver. T1/T2 tests print `SKIP ...` there.

## CI

No GPU in CI: only T0 runs. T1/T2 are dev-machine runs, reported per milestone in
[milestones.md](milestones.md). `docs/environment.md` is the record of the machine they ran on.
