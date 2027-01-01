# Examples

Runnable Blood programs over the workspace packages. Run from the repository root:

```sh
blood run add_kernel.main     # Driver API: load the sum PTX, launch, check out[i] = x[i] + y[i]
blood run nvrtc_add.main      # NVRTC 12.9: compile CUDA C at run time, launch it
blood run gemm.main           # cuBLAS 12.9: 64x64 f32 gemm vs a CPU reference
blood run fft.main            # cuFFT 11.4.1: C2C n=16 vs a naive DFT
blood run nvvm_scale.main     # libNVVM 12.9: NVVM IR 2.0 -> PTX (sm_61) -> launch
blood run ptx_lex.main        # cuda.ptx lexer (pure Blood, no DLL, no GPU)
```

Each example is a package of its own (`examples/<name>/package.blood` + `main.blood`) and a
workspace member, so `blood check` and `blood lint` cover it. Every example prints one `-- OK`
line with the measured numbers, or `skipped (...)` when the DLL / driver is unavailable (no
panic, no trap).

| example | packages | needs on this machine |
|---|---|---|
| `add_kernel` | `cuda` | `nvcuda.dll` + GTX 1060 |
| `nvrtc_add` | `cuda`, `cuda.nvrtc` | + `nvrtc64_120_0.dll` + `nvrtc-builtins64_129.dll` (`cuda-libs\nvrtc-12.9\`) |
| `gemm` | `cuda`, `cuda.blas` | + `cublas64_12.dll` + `cublasLt64_12.dll` (`cuda-libs\cublas-12.9\`) |
| `fft` | `cuda`, `cuda.fft` | + `cufft64_11.dll` (`cuda-libs\cufft-12.9\`) |
| `nvvm_scale` | `cuda`, `cuda.nvvm` | + `nvvm64_40_0.dll` (`cuda-libs\nvvm-12.9\`) |
| `ptx_lex` | `cuda.ptx` | nothing |

Each example first tries the library by plain name (`open()` — default DLL search dirs / System32),
then checks the `BLOOD_CUDA_LIBS` environment variable and falls back to `%USERPROFILE%\cuda-libs\`
(the same lookup the tests use). The DLLs are not in this repository.

`conv` (cuDNN) from the M10 plan is not here: `cuda.cudnn` is milestone M7 and does not exist yet.
