# Glossary

CUDA terms as used in this repository (and in rust-cuda's docs). Short on purpose.

| Term | Meaning |
|---|---|
| **device** | A CUDA-capable GPU (here: GTX 1060, ordinal 0). `Device` is a small copyable handle. |
| **host** | The CPU and its memory. |
| **context** | The driver's unit of state for one device: memory allocations, modules, streams. Like a process for the GPU. Current context is **per thread**. `Context` (owned) and `PrimaryCtx` (the retained primary context) are linear. |
| **primary context** | The context the CUDA Runtime API also uses. Retain with `cuDevicePrimaryCtxRetain`, release with `cuDevicePrimaryCtxRelease_v2`. |
| **module** | A loaded piece of device code (PTX JIT-compiled, cubin, or fatbin). Exports functions and globals. `Module` is linear. |
| **function / kernel** | An entry point in a module, launched with a grid and block shape. `Function` is a copyable handle valid while its module is loaded. |
| **stream** | An in-order queue of async work (launches, copies, events). `0` / `None` is the legacy default stream. `Stream` is linear; `StreamRef` is a borrow token. |
| **event** | A marker recorded in a stream; can be waited for, queried and (if timing enabled) timed. `Event` is linear. |
| **grid / block / thread** | Launch geometry: a grid of thread blocks, each block up to 1024 threads, in 1–3 dimensions. |
| **shared memory** | Fast on-chip memory shared by the threads of a block. Static (declared in the kernel) + dynamic (`sharedMemBytes` argument of the launch). |
| **PTX** | NVIDIA's virtual ISA assembly. Text; the driver JIT-compiles it for the actual GPU (`cuModuleLoadData`). |
| **cubin** | A compiled ELF binary for a specific GPU architecture (`sm_XX`). |
| **fatbin** | A container of multiple cubins/PTX for different architectures. |
| **sm_61** | The GTX 1060's compute capability (Pascal, CC 6.1). |
| **CUDA Driver API** | The low-level API exported by `nvcuda.dll` (`cu*` functions). What `cust` / `cust_raw` wrap. |
| **CUDA Runtime API** | The higher-level C API exported by `cudart64_*.dll` (`cuda*` functions). Built on the driver API. |
| **CUresult** | `i32` return code of every Driver API call; `0` = `CUDA_SUCCESS`. |
| **CUdeviceptr** | A device address as a plain 64-bit integer (not a host pointer). |
| **UVA** | Unified virtual addressing: host and device pointers share one address space on 64-bit. |
| **managed / unified memory** | Memory usable from host and device (`cuMemAllocManaged`), with `cuMemAdvise` / `cuMemPrefetchAsync`. |
| **pinned (locked) host memory** | Page-locked host memory for fast/async DMA (`cuMemAllocHost_v2`). |
| **async copy** | `cuMemcpy*Async` into a stream, ordered relative to other work in that stream. |
| **JIT link** | `cuLink*`: link PTX/cubin/object inputs into a cubin at run time. |
| **CUDA Graph** | A recorded DAG of operations (kernel/host nodes) launched as one unit. |
| **texture / surface object** | Read-only / read-write device objects with caching/addressing (`cuTexObjectCreate`, `cuSurfObjectCreate`). |
| **cuBLAS** | CUDA Basic Linear Algebra Subroutines (`cublas*`, `cublasLt*`, `cublasXt*`). `blastoff` wraps it. 1-based indexing. |
| **cuDNN** | CUDA Deep Neural Network library (`cudnn*`): convolutions, RNNs, attention, pooling, backend engines. |
| **cuFFT** | CUDA Fast Fourier Transform library (`cufft*`). Not in rust-cuda; optional package here. |
| **NVRTC** | NVIDIA Runtime Compilation: compiles CUDA C source to PTX/cubin at run time. The Blood-side way to author kernels. |
| **NVVM / libNVVM** | NVIDIA's LLVM-based compiler library: LLVM IR (+ NVIDIA extensions) → PTX. `rustc_codegen_nvvm` emits IR for it. |
| **nvPTXCompiler** | Library that compiles PTX to cubin at run time (same job as `ptxas`). `ptx_compiler` wraps it. |
| **OptiX** | NVIDIA's ray-tracing SDK; host API in `nvoptix_7_host.dll`, device programs compiled at run time. Needs RTX-class GPUs. |
| **linear type** | Blood type that must be consumed exactly once. Used for every owning CUDA handle. |
| **`@indirect` op** | Blood `extern service` operation that calls a C function by address (`fp: u64` first parameter). |
| **`needs` / `fails`** | Blood effect (services a function uses) and error set (what it can fail with). |
