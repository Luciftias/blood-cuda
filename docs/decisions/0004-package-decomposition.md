# ADR 0004 — One workspace member per rust-cuda crate family; no `pkg/gpu` backend

- **Status:** Accepted (pre-implementation), 2026-12-31
- **Supersedes:** none

## Context

The rewrite covers ten or so library surfaces (driver API, runtime API, cuBLAS, cuDNN, PTX, NVRTC,
NVVM, nvPTXCompiler, OptiX, optional cuFFT). Each loads a **different DLL** with a different
export table, and each has its own error code family (`CUresult`, `cudaError_t`,
`cublasStatus_t`, `cudnnStatus_t`, `nvrtcResult`, `nvvmResult`, ...).

Blood's package model:

- one `package.blood` per package, with its own `ffi: Ffi { symbols: [...] }` allowlist and its own
  `caps`;
- a `Workspace { members: [...] }` file groups packages;
- consumers must opt into FFI explicitly (`Dep { name: "cuda", allow_ffi: true }`);
- a package's `@indirect` ops are only callable from inside that package (they are `priv`), so a
  shared "loader" package would still need public wrappers or a copy per package.

Blood's own `pkg/gpu` package defines a render-oriented `service Gpu` (textures, pipelines, shader
formats, bind groups, draw calls) with an in-memory simulator; native backends live outside it.

## Decision

1. One workspace member per rust-cuda crate family, named after the domain:
   `cuda`, `cuda.runtime`, `cuda.blas`, `cuda.cudnn`, `cuda.ptx` (pure Blood, no DLL),
   `cuda.nvrtc`, `cuda.nvvm`, `cuda.optix`, optional `cuda.fft`. `cuda.nvptx` is deferred
   (no Windows DLL, [ADR 0007](0007-pascal-library-baseline.md)). **M1 is built in the single
   `cuda` package; the other members are added when their milestone starts.** A member can contain
   sub-modules (`cuda.memory.device`, `cuda.cudnn.backend.graph`, ...) as files under one
   `package.blood`.
2. Each package opens its own DLL with its own small `.sys` loader module (same pattern as
   `cuda.sys`, copied). The loader is ~60 lines; a shared public loader API is not worth the
   coupling and capability surface.
3. Each package converts its own error codes into its own error enum; `cuda.blas`,
   `cuda.cudnn`, ... take a `StreamRef` (`u64`) from `cuda` without depending on its internals.
4. Blood CUDA does **not** implement `pkg/gpu`'s `Gpu` service. CUDA is compute-only; the
   `pkg/gpu` contract is built around render passes, pipelines and shader formats that CUDA does
   not model. A future adapter (e.g. a compute-only `Gpu` provider backed by CUDA) would be a new
   package (`cuda.gpu_backend`) and its own decision.

## Consequences

**Positive**

- Each package has a narrow `ffi.symbols` allowlist — a missing entry is caught by the compiler,
  and a review sees exactly which native symbols a package may call.
- A package that is not used costs nothing: no DLL loaded, no FFI grant requested.
- Capabilities stay `[]` per package; consumers grant FFI per dependency.
- Package boundaries match the DLL boundaries, which matches where ABI surprises happen.

**Negative / costs**

- The loader/`CuCall` pattern is duplicated per package (a handful of files). Accepted: packages
  cannot share `priv` ops anyway.
- Cross-package handle types (`StreamRef`, `Device`, `DevicePtr`) need `cuda` as a dependency; a
  version skew inside the workspace is not possible, but the dependency graph is denser.
- `cuda.cudnn` alone is 75 upstream files; inside one package it is one large `package.blood`
  with many modules, not sub-packages. If it grows unwieldy, `cuda.cudnn` can split into
  `cuda.cudnn.backend` etc. as additional members later (a superseding ADR).

## Alternatives considered

| Alternative | Why not |
|---|---|
| One giant `cuda` package | One allowlist mixing `nvcuda.dll`, `cublas64_12.dll`, `cudnn64_9.dll`, ...; every consumer inherits every FFI symbol; huge compile unit |
| A shared `cuda.loader` package | `@indirect` ops are package-private, so the loader could only expose a public raw-call API — the opposite of what the boundary is for |
| Sub-package per cudnn module | Overhead without a DLL boundary; modules inside one package are enough |
| Implement `pkg/gpu`'s `Gpu` service | Render-centric contract; CUDA cannot serve pipelines/shaders; would distort both designs |

## References

- Blood `docs/guide/packages.md` — `Package`, `Workspace`, `deps`, `grants`, `allow_ffi`, `caps`
- Blood `pkg/gpu/README.md`, `pkg/gpu/service.blood` — the `Gpu` service contract
- [docs/architecture.md §3](../architecture.md#3-workspace-packages), [docs/porting-map.md](../porting-map.md)
