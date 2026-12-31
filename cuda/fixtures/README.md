# Test fixtures

| File | Origin | License | SHA-256 |
|---|---|---|---|
| `add.ptx` | `rust-cuda-main.zip` → `crates/cust/resources/add.ptx` (verbatim; `sum(x, y, out, count)`, PTX 3.2 / `sm_20`, CUDA 10 era) | MIT OR Apache-2.0 (rust-cuda) | `980c841b564f0ca6a867326a88db019779ff9005f3b4baa0b92740ea03b1d5da` |
| `sum_sm61.ptx` | written for this repo: the same `sum` kernel, `.version 6.1` / `.target sm_61` | this repo (kernel from rust-cuda) | `2d4f85ee75ecd193ef0578a85db481ce4029f1b51a94d3aaa6c830d4b5aade7a` |

Both were verified to JIT, launch and compute `x[i] + y[i]` exactly on the GTX 1060 under driver
582.66 with a ctypes probe (2026-12-31): `docs/reference/probes/2026-12-31-ptx-jit-launch.md`.

Not included yet: `add.cubin` (rust-cuda's cubin returns `CUDA_ERROR_NO_BINARY_FOR_GPU = 209`
on `sm_61` — usable only as a negative fixture) and `add_sm61.cubin` (needs `ptxas` 12.9 from
`nvidia-cuda-nvcc-cu12`, M1 follow-up).
