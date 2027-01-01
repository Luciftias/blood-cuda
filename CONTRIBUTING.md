# Contributing to Blood CUDA

Contributions, bug reports, hardware test reports (especially on Linux or Turing/Ampere/Ada/Blackwell GPUs), and pull requests are welcome.

Before writing code, skim [AGENTS.md](AGENTS.md), [docs/architecture.md](docs/architecture.md), and [docs/conventions.md](docs/conventions.md) so your changes match the repository's FFI and linear-ownership invariants.

---

## Where Help Is Most Useful

If you are looking for a concrete starting point, these areas are currently open (tracked in [docs/milestones.md](docs/milestones.md) and [docs/parity.md](docs/parity.md)):

| Area | GPU Required? | Notes |
|---|---|---|
| **`cuda.ptx` AST parser & analyzer** | No | Pure Blood (`caps: []`, zero FFI). The lexer and keyword tables are complete (`15` tests); the parser is not ported yet. |
| **Linux driver & library loading** | Optional | `@target`-gated `dlopen("libcuda.so.1")` / `dlsym` loader mirroring `cuda.sys.WinKernel`. |
| **`M7` — `cuda.cudnn`** | CC 7.5+ (Turing+) | Current cuDNN 9.29 dropped Pascal (`sm_61`), so numerical convolution/tensor tests need a CC 7.5+ GPU. |
| **`M9` — `cuda.optix`** | Maxwell+ / RTX | Host-side OptiX 7.x/8.x bindings over `nvoptix_7_host.dll`. |
| **Unwrapped CUDA / library sub-APIs** | NVIDIA GPU | `cublasLt` & complex BLAS (`Complex32`/`Complex64`), `cufftPlanMany`/batched plans, `cuStreamBeginCapture_v2`, `cuMemPool*`, `libdevice.10.bc` helper. |
| **Non-Pascal hardware probe reports** | NVIDIA GPU | Confirming 64-bit stream memory ops (`write_value64`/`wait_value64`), `cuMemPrefetchAsync_v2`, and `cuMemcpyHtoA_v2` on newer drivers/GPUs. |

---

## Development Setup & Verification Loop

Install LLVM (`clang` + `lld-link`), MSVC Build Tools (on Windows), and Blood `v0.0.28` as described in [docs/environment.md](docs/environment.md). No CUDA Toolkit installation is needed to build.

For optional CUDA 12.9 compute library tests (`cuda.runtime`, `cuda.blas`, `cuda.fft`, `cuda.nvrtc`, `cuda.nvvm`), extract the `nvidia-*-cu12` wheels into `%USERPROFILE%\cuda-libs\<lib>-12.9\` or set `BLOOD_CUDA_LIBS` to your wheel extraction root (see [docs/testing.md](docs/testing.md)).

Run the full check sequence from the workspace root (PowerShell 5.1 does not support `&&` — run each line separately):

```powershell
blood check                   # Must pass: ok: check
blood lint                    # Must pass: ok: 0 lint findings
blood test                    # Tier 0 runs anywhere; live GPU tests SKIP cleanly if DLLs are absent
blood run ptx_lex.main        # Pure-Blood example (no DLL, no GPU)
blood run add_kernel.main     # Live driver example (when an NVIDIA GPU is present)
```

---

## Repository Invariants

Every pull request must preserve these design rules:

1. **No C sources, no `bindgen`, no `cuda.lib`, no build scripts.** Native symbols are resolved at run time via `LoadLibraryExA` + `GetProcAddress` (or `dlopen`/`dlsym` on Linux) and invoked through `@indirect` ops ([ADR 0001](docs/decisions/0001-runtime-symbol-loading.md)).
2. **Raw FFI stays sealed inside `*.sys`.** `@indirect` ops are `priv` inside a `pub shareable extern service`. Public wrappers validate handles, lengths, and overflow before crossing FFI and map errors to `fails { Error }` with raw status codes preserved ([ADR 0005](docs/decisions/0005-error-model.md)).
3. **Zero ambient capabilities on libraries.** Every library package declares `caps: []` and an exact `ffi.symbols` allowlist — no wildcards, no filesystem/network/process reads inside `cuda.*`.
4. **Owning resources are `linear struct`.** Every handle that allocates a driver/library resource must be linear with an explicit consuming `close(d, move x)` / `free(d, move x)` / `release(d, move x)` ([ADR 0002](docs/decisions/0002-linear-handles.md)). Borrowed tokens (`Device`, `Function`, `StreamRef`, `ContextRef`, `DevicePtr`) derive `Copy`.
5. **No mutable globals.** Loader and symbol-table state lives in the linear `Driver` / `*Lib` handle passed as parameter 1 ([ADR 0006](docs/decisions/0006-driver-handle-and-codegen.md)).
6. **No invented constants or struct layouts.** Every `CU_*`/`CUDA_*` constant and `@repr(C)` layout must come from the public CUDA headers or a live probe, with its source cited in a `///` comment.
7. **Honest live-GPU testing.** Open the driver/library; on `DriverUnavailable` / `LibUnavailable`, log `SKIP …` and return. After a library opens, every assertion is strict. Never fabricate passing tests for hardware paths you could not execute — record untested paths in [docs/parity.md](docs/parity.md).
8. **Docs move with code.** Update [docs/api-surface.md](docs/api-surface.md), [docs/parity.md](docs/parity.md), and [docs/milestones.md](docs/milestones.md) in the same PR as API or milestone changes. Architectural changes add a new ADR under [docs/decisions/](docs/decisions/) rather than rewriting past ADRs.

---

## Pull Request Checklist

- [ ] `blood check` reports `ok: check`
- [ ] `blood lint` reports `ok: 0 lint findings`
- [ ] `blood test` passes (note in your PR description which GPU/driver/OS ran live tests vs skipped)
- [ ] No NVIDIA binaries, `.dll` files, proprietary SDK headers, or hardcoded local user paths are committed
- [ ] Relevant docs (`docs/api-surface.md`, `docs/parity.md`, `docs/milestones.md`) updated

---

## Licensing of Contributions

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in Blood CUDA shall be dual-licensed under the **[MIT License](LICENSE-MIT)** and the **[Apache License, Version 2.0](LICENSE-APACHE)**, without any additional terms or conditions.
