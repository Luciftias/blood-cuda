# ADR 0007 — Pascal on the GTX 1060: CUDA 13 driver, CUDA 12.9 libraries; `cuda.nvptx` deferred

- **Status:** Accepted (pre-implementation), 2026-12-31 — from the SCOUT/REDTEAM review
- **Supersedes:** the `*_13` DLL names in `docs/environment.md §4` and the M3–M8 library plan

## Context

The dev GPU is a Pascal GTX 1060 (`sm_61`). What NVIDIA ships in 2026:

- **CUDA 13.0 removed offline compilation and library support for Maxwell/Pascal/Volta**
  (release notes: "Offline compilation and library support for these architectures have been
  removed in CUDA Toolkit 13.0"; supported architectures start at Turing `sm_75`). cuFFT 13
  release notes repeat it.
- **The R580 driver branch is the last to support Pascal** and keeps *running* everything built
  with older toolkits. Driver 582.66 is that branch. The driver's JIT still accepted and ran both
  `sm_20` (PTX 3.2) and `sm_61` (PTX 6.1) PTX in our probe.
- **CUDA 12.9 libraries still support Pascal**: `cudart64_12.dll`, `cublas64_12.dll`,
  `cublasLt64_12.dll`, `cufft64_11.dll`, `nvrtc64_120_0.dll`, `ptxas.exe` (12.9) with
  `nvvm64_40_0.dll` + `libdevice.10.bc` — all in `nvidia-*-cu12` PyPI wheels (win_amd64).
- PyPI: the `nvidia-*-cu13` names are **deprecated 0.0.1 placeholders** ("use nvidia-…"); the
  real CUDA 13 wheels are unversioned (`nvidia-cuda-runtime` 13.5.x → `cudart64_13.dll`, …).
  They are the wrong line for this GPU anyway.
- **cuDNN 9.29 supports CC 7.5+ only** (no Pascal). cuDNN 9.0 supported CC 5.0–9.0 and NVIDIA
  recommended CUDA 11.8 for Pascal-era GPUs. `nvidia-cudnn-cu12` 9.29.0.40 wheel does ship
  `cudnn64_9.dll` + `cudnn_ops64_9.dll`, `cudnn_cnn64_9.dll`, `cudnn_adv64_9.dll`,
  `cudnn_engines_*64_9.dll`, `cudnn_heuristic64_9.dll`, `cudnn_graph64_9.dll`, `cudnn_ext64_9.dll`.
- **nvPTXCompiler on Windows is a static library only** (`lib\x64\nvptxcompiler_static.lib`; no
  DLL) in CUDA 13.0.2. libNVVM does ship as a DLL (`nvvm\bin\x64\nvvm64_40_0.dll` in the Toolkit,
  and in `nvidia-cuda-nvcc-cu12`).
- **OptiX**: OptiX 7.1/8.1 docs support Maxwell+ (`sm_50`+), i.e. Pascal works on the software
  path without RT cores; OptiX 9.1's current docs say Turing+ (with CUDA 12.9 it still lists
  `compute_50`). RT-core acceleration is unavailable on the GTX 1060.

## Decision

1. **Driver stays `nvcuda.dll` 582.66 / CUDA 13.0** — it is the installed driver and it runs
   Pascal. Runtime symbol loading (ADR 0001) is unchanged.
2. **Every CUDA *library* package targets the CUDA 12.9 line** (cu12 wheels), not `_13`:

   | Package | DLL(s) | Wheel |
   |---|---|---|
   | `cuda.runtime` | `cudart64_12.dll` | `nvidia-cuda-runtime-cu12` 12.9.79 |
   | `cuda.blas` | `cublas64_12.dll`, `cublasLt64_12.dll` | `nvidia-cublas-cu12` 12.9.2.10 |
   | `cuda.fft` (optional) | `cufft64_11.dll` | `nvidia-cufft-cu12` 11.4.1.4 |
   | `cuda.nvrtc` | `nvrtc64_120_0.dll` + `nvrtc-builtins64_*` | `nvidia-cuda-nvrtc-cu12` 12.9.86 |
   | `cuda.nvvm` | `nvvm64_40_0.dll` + `libdevice.10.bc` | `nvidia-cuda-nvcc-cu12` 12.9.86 |
   | offline `ptxas` | `ptxas.exe` (12.9) | `nvidia-cuda-nvcc-cu12` 12.9.86 |
   | `cuda.cudnn` | `cudnn64_9.dll` (+ engine DLLs) | `nvidia-cudnn-cu12` 9.29 (Turing+ only, see 4) |

   The wheel ABI suffix (`_12`, `_11`, `_120_0`) is part of the file name — the loader asks for
   the exact file name per package manifest (`ffi` is not used for DLL names; each package's
   `DLL_NAME` constant is documented next to its loader).
3. **`cuda.nvptx` (nvPTXCompiler wrapper) is out of scope** unless a future ADR accepts a
   link-time Toolkit exception: Windows has no nvPTXCompiler DLL, so it cannot be runtime-loaded,
   and the "no Toolkit at build time" rule stands. `ptxas` 12.9 (wheel) + `cuda.ptx` + NVRTC
   cover PTX → cubin needs. The `ptx_compiler` crate row in
   [porting-map.md](../porting-map.md) is marked *deferred*.
4. **cuDNN on Pascal is a known gap.** The wrappers are written portably; runtime tests need
   either a Turing+ GPU (CC 7.5+) or an early cuDNN 9.0 build (CC 5.0–9.0, CUDA 11.8 line). On the
   GTX 1060 with cuDNN 9.29, calls are expected to fail with a `CUDNN_STATUS_ARCH_MISMATCH`-class
   error — the M7 exit criteria are split: *engine/heuristic/descriptor tests on any GPU where
   cuDNN loads*, *numerical tests require CC 7.5+ or cuDNN 9.0*.
5. **OptiX**: target the 7.x/8.x host API (`nvoptix_7_host.dll`), which documents Maxwell+ and may
   run on the GTX 1060 on the software path; OptiX 9.1's Turing+ statement and RT-core features are
   out of scope. Tests remain symbol-load only unless the SDK DLL is present.
6. **CUDA 13 wheels / Toolkit 13 are not used for libraries.** Toolkit 13 (`Nvidia.CUDA` winget,
   `cuda_13.0.2_windows.exe` ≈ 2.30 GiB; latest manifest 13.5 ≈ 2.65 GiB) is still the source of
   `cuda.h`/`cudaTypedefs.h` for reference and would provide `nvvm64_40_0.dll` too — but not
   required for anything in M0–M8 on this GPU.

## Consequences

**Positive**

- The library milestones can actually run on the dev GPU (CUDA 12.9 still targets sm_61).
- The `nvidia-*-cu12` wheels are small to medium (runtime 2.7 MB, cublas 365 MB, nvrtc 48 MB,
  nvcc/ptxas 34 MB, cufft 158 MB) and install without the Toolkit.
- `cuda.h` 13.x stays the ABI reference for the *driver* symbols; library headers come from the
  cu12 wheels (`include/` is inside the wheel).

**Negative / costs**

- Mixed-version stack (driver 13.0 + libraries 12.9) — supported by NVIDIA for exactly this case
  (old toolkits on the R580 driver), but every doc/test must say which line a DLL belongs to.
- cuDNN numerical tests cannot run on the GTX 1060 with current cuDNN 9.x; they need a second
  GPU or an old cuDNN 9.0 archive (possibly with CUDA 11.8 cudart).
- `cuda.fft`'s DLL is `cufft64_11.dll` (cuFFT 11.x ABI), not `_12`/`_13` — easy to get wrong.
- `cuda.nvptx` disappears from the plan: one rust-cuda crate (`ptx_compiler`) is not ported.

## Alternatives considered

| Alternative | Why not |
|---|---|
| Use CUDA 13 (`*_13`) libraries on the GTX 1060 | NVIDIA removed Pascal from CUDA 13 libraries; failures are `*_ARCH_MISMATCH`/launch errors, not fixable in the wrapper |
| Install CUDA 12.9 Toolkit | Not needed: wheels carry the DLLs, `cuda.h` 13.x comes from the Toolkit 13 headers (or from wheels) for reference; Toolkit 12.9 Windows installer is large and its driver-side symbols are identical |
| Drop Pascal support and require Turing+ | The dev machine is a GTX 1060; that would leave no GPU to test on |
| Link `nvptxcompiler_static.lib` | Needs the Toolkit at build time + C ABI headers; contradicts ADR 0001; `ptxas` 12.9 is a simpler offline path |

## References

- CUDA 13.0 release notes (removed pre-Turing offline compilation/library support), cuFFT 13 notes
- NVIDIA blog "Navigating GPU Architecture Support" (R580 last branch for Pascal; old toolkits keep running)
- PyPI JSON: `nvidia-cuda-runtime-cu12` 12.9.79, `nvidia-cublas-cu12` 12.9.2.10,
  `nvidia-cufft-cu12` 11.4.1.4, `nvidia-cuda-nvrtc-cu12` 12.9.86, `nvidia-cuda-nvcc-cu12` 12.9.86,
  `nvidia-cudnn-cu12` 9.29.0.40, `nvidia-cuda-runtime-cu13` (deprecated 0.0.1)
- cuDNN support matrices 9.0 vs latest; OptiX 7.1/8.1/9.1 guides
- [docs/environment.md §4](../environment.md#4-cuda-libraries-for-later-milestones)
