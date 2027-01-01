# Contributors

Thank you to everyone who has built, tested, and improved **Blood CUDA**.

## Creator & Maintainer

- **[@Luciftias](https://github.com/Luciftias)** — Architecture, core `cuda` Driver API bindings (`M0`–`M2`), `cuda.ptx` (`M3`), `cuda.nvrtc` (`M3`), `cuda.runtime` (`M4`), `cuda.blas` (`M5`), `cuda.fft` (`M6`), `cuda.nvvm` (`M8`), runnable examples (`M10`), ADRs (`0001`–`0008`), hardware probes on GeForce GTX 1060 (`sm_61`), and documentation.

## Community Contributors

*Contributors who land pull requests, hardware probe reports, or platform ports are listed here alphabetically by GitHub handle. See [CONTRIBUTING.md](CONTRIBUTING.md) to get started.*

<!-- Add contributors alphabetically as PRs merge:
- **[@handle](https://github.com/handle)** — Brief summary of contribution
-->

## Upstream Acknowledgments

- **[rust-cuda](https://github.com/Rust-GPU/rust-cuda)** (`MIT OR Apache-2.0`) — Upstream API reference (`cust`, `cust_raw`, `blastoff`, `ptx`, `nvvm`, `cudnn`, `optix`) and origin of the `cuda/fixtures/add.ptx` kernel fixture.
- **[Blood](https://blood-lang.org)** (`v0.0.28`) — Host systems language providing linear types, capability-checked packages, and `@indirect` FFI services.
