# Test fixtures

| File | Origin | License | SHA-256 |
|---|---|---|---|
| `add.ptx` | `rust-cuda-main.zip` → `crates/cust/resources/add.ptx` (verbatim; `sum(x, y, out, count)`, PTX 3.2 / `sm_20`, CUDA 10 era) | MIT OR Apache-2.0 (rust-cuda) | `980c841b564f0ca6a867326a88db019779ff9005f3b4baa0b92740ea03b1d5da` |
| `sum_sm61.ptx` | written for this repo: the same `sum` kernel, `.version 6.1` / `.target sm_61` | this repo (kernel from rust-cuda) | `2d4f85ee75ecd193ef0578a85db481ce4029f1b51a94d3aaa6c830d4b5aade7a` |
| `tex_fetch_sm61.ptx` | written for this repo from NVRTC 12.9 output for `tex1Dfetch<float>(t, i)` / `tex1Dfetch<float>(t, i + 1)` (`tex.1d.v4.f32.s32`), `.version 8.8` / `sm_61` | this repo | `fc3179fc4328dd6f523dec16de5005ec15dfb5e31bb95409c2cae6b222259171` |
| `surf_rw_sm61.ptx` | written for this repo from NVRTC 12.9 output for `surf2Dwrite` / `surf2Dread` (`sust.b.2d.b32.trap` / `suld.b.2d.b32.trap`), `.version 8.8` / `sm_61` | this repo | `32cae7de95652faafdb4f7b64e03b984eda6459b5dbfca7eba208af36f05df0e` |

The first two (`add.ptx`, `sum_sm61.ptx`) were verified to JIT, launch and compute
`x[i] + y[i]` exactly on the GTX 1060 under driver 582.66 with a ctypes probe (2026-12-31):
`docs/reference/probes/2026-12-31-ptx-jit-launch.md`.

`tex_fetch_sm61.ptx` and `surf_rw_sm61.ptx` are the M2 kernel-side texture/surface fixtures
(launched through `cuda.texture.TextureObject` / `cuda.surface.SurfaceObject` in
`cuda/m2_tests.blood`). They follow the NVRTC 12.9 output for the equivalent CUDA C; note that
`.reg .f32 %f<N>` is 0-based, so `%f<9>` is the minimum for `%f1..%f8` (see
`docs/environment.md`, M2 part 2 probes — the float-coordinate `tex1D` form returned `0.0` on
this driver, hence the integer `tex1Dfetch` form).

Not included: `add.cubin` (rust-cuda's cubin returns `CUDA_ERROR_NO_BINARY_FOR_GPU = 209` on
`sm_61` — only usable as a negative fixture) and `add_sm61.cubin`. `ptxas.exe` 12.9 is now
extracted at `cuda-libs\ptxas-12.9\ptxas.exe` (`nvidia-cuda-nvcc-cu12` 12.9.86), so building
`add_sm61.cubin` with `ptxas --gpu-name sm_61` is possible; no test does it yet.
