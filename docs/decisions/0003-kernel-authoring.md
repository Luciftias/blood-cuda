# ADR 0003 — Kernel authoring without a Blood device compiler

- **Status:** Accepted (pre-implementation), 2026-12-31
- **Supersedes:** none

## Context

rust-cuda lets you write kernels in Rust: a custom rustc backend (`rustc_codegen_nvvm`) emits NVVM
IR, `cuda_builder` drives it from `build.rs`, and `cuda_std` (+ `gpu_rand`, `optix_device`) is the
device-side standard library. Kernel code is `#[no_std]` Rust compiled for `nvptx64`.

Blood has no GPU backend and no equivalent of `rustc_codegen_nvvm`; a Blood compiler backend is out
of scope (it would be a separate project, much larger than this one). So device code cannot be
written in Blood.

What the driver actually consumes is simple: PTX text (JIT-compiled by `cuModuleLoadData`), cubin
or fatbin binaries, or the output of a JIT linker (`cuLink*`). Kernel parameters are a `void**`
array pointing at argument values ([abi.md §6](../abi.md#6-kernel-launch-abi-culaunchkernel)).

## Decision

Kernels come from four sources, in order of introduction:

1. **PTX fixtures** (M1) — hand-written or re-targeted from rust-cuda's `add.ptx` (`sum` kernel) to
   `.version 6.1` / `.target sm_61`; loaded with `Module.from_ptx`.
2. **NVRTC** (M3) — `cuda.nvrtc` wraps `nvrtc64_120_0.dll` + `nvrtc-builtins64_*` from
   `nvidia-cuda-nvrtc-cu12` 12.9.86 (`nvrtcCreateProgram`, `nvrtcCompileProgram`,
   `nvrtcGetPTX`/`nvrtcGetCUBIN`, `nvrtcGetProgramLog`). CUDA C source is compiled at run time.
   The **cu12** line is required: CUDA 13 NVRTC no longer targets `sm_61`
   ([ADR 0007](0007-pascal-library-baseline.md)). This is the recommended way to write kernels.
3. **NVVM IR** (M8) — `cuda.nvvm` wraps libNVVM (`nvvm64_40_0.dll`, from `nvidia-cuda-nvcc-cu12`
   or the Toolkit) for LLVM IR → PTX. `cuda.nvptx` (nvPTXCompiler wrapper) is **deferred**: there
   is no nvPTXCompiler DLL on Windows, so it cannot be runtime-loaded; `ptxas` 12.9 (wheel)
   produces cubin offline instead.
4. **Offline `nvcc`/`ptxas`** — an optional helper that runs the toolchain when it is installed;
   output is a cubin/fatbin fixture loaded with `cuda`.

The host side stays in Blood: allocation, `KernelParams.push<T>`, launch, events, streams,
sync, verification. `cuda.ptx` (port of the `ptx` crate) gives Blood code a typed view of PTX for
analysis and generation.

Not ported: `rustc_codegen_nvvm` (+ macros), `cuda_std` (+ macros), `gpu_rand`, `optix_device`
(+ macros), `cuda_builder`. See [porting-map.md](../porting-map.md#not-portable--and-what-replaces-it).

## Consequences

**Positive**

- No dependency on rustc internals or a second compiler backend.
- Kernels can be authored and compiled at run time (NVRTC) — no build step, no toolchain on the
  target machine beyond the NVRTC DLL.
- PTX is the lowest common denominator; every launcher test can use a tiny readable fixture.
- The host-side wrapper does not care where the code came from.

**Negative / costs**

- Kernels are not written in Blood. Device code is CUDA C (NVRTC), PTX, NVVM IR, or prebuilt.
- NVRTC/libNVVM DLLs are extra CUDA libraries that must be obtained (pip wheels: `nvidia-cuda-nvrtc-cu12`
  12.9.86, `nvidia-cuda-nvcc-cu12` 12.9.86) — but only for M3/M8, not for the driver core. The
  nvPTXCompiler wrapper (`cuda.nvptx`) is deferred because Windows has no such DLL.
- `cuda_std` conveniences (atomics, warp intrinsics) do not exist on the Blood side; they are CUDA
  C builtins in NVRTC source.
- Pascal `sm_61` PTX JIT support on a CUDA 13 driver was the main risk — **verified working on
  driver 582.66** (2026-12-31): the original `add.ptx` (PTX 3.2 / `sm_20`) and a hand-written
  PTX 6.1 / `sm_61` kernel both JIT, launch and return exact results
  ([probe log](../reference/probes/2026-12-31-ptx-jit-launch.md)).

## Alternatives considered

| Alternative | Why not |
|---|---|
| Write a Blood → PTX/NVVM backend | A compiler backend project of its own; far outside this ecosystem's scope |
| Embed a CUDA C compiler written in Blood | Not realistic |
| Shell out to `nvcc` only | Requires the full Toolkit at build time; NVRTC is the runtime-friendly equivalent |
| Transpile `cuda_std` to CUDA C | No device-side Blood to transpile; CUDA C is written directly |

## References

- rust-cuda guide: "Writing kernels" (rustc_codegen_nvvm, cuda_builder, cuda_std)
- NVRTC docs: <https://docs.nvidia.com/cuda/nvrtc/>
- rust-cuda `crates/cust/resources/add.cu` — the `sum` kernel reused as fixture
