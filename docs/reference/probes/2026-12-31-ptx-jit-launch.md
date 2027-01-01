# Probe 2026-12-31 — PTX JIT, kernel launch, context arity, async alloc

Python 3.14 + `ctypes` against `nvcuda.dll` (driver 582.66, CUDA 13.0) on the GTX 1060 6 GB
(`sm_61`), no CUDA Toolkit installed. This probe settles the load-bearing bets of M0/M1 **without**
the Blood toolchain.

## Results

| # | Call | Result |
|---|---|---|
| 1 | `cuInit(0)` → `cuDeviceGet(&dev, 0)` | `0`, `0` |
| 2 | `cuDevicePrimaryCtxRetain(&ctx, dev)` → `cuCtxSetCurrent(ctx)` | `0`, `0` |
| 3 | `cuCtxCreate_v4(&ctx, NULL, 0, dev)` — **4-arg signature, `CUctxCreateParams*` nullable** | `0` (then `cuCtxDestroy_v2` → `0`) |
| 4 | `cuCtxCreate_v2(&ctx, 0, dev)` (legacy 3-arg) | `0` (then `cuCtxDestroy_v2` → `0`) |
| 5 | `cuModuleLoadData` with **original rust-cuda `add.ptx`** (`.version 3.2`, `.target sm_20`) | `0` |
| 6 | `cuModuleLoadData` with **hand-written PTX 6.1, `.target sm_61`** (`sum` kernel) | `0` |
| 7 | `cuModuleGetFunction(mod, "sum")` | `0` for both |
| 8 | `cuMemAlloc_v2` ×3 (1024 × f32), `cuMemcpyHtoD_v2` ×2 | `0`; device ptrs 0x703a00000 / 0x703a01000 / 0x703a02000 |
| 9 | `cuLaunchKernel(func, grid=4, 1, 1, block=256, 1, 1, 0, NULL, kernelParams, NULL)` → `cuCtxSynchronize()` | `0`, `0` — for **both** the 6.1/sm_61 kernel and the 3.2/sm_20 kernel |
| 10 | `cuMemcpyDtoH_v2(out)` and compare with CPU `x[i]+y[i]` | **exact match, both kernels** |
| 11 | `cuMemAllocAsync(&dptr, 4096, NULL)` → `cuMemFreeAsync(dptr, NULL)` → sync | `0`, `0`, `0` |
| 12 | `cuMemGetInfo_v2` | free 5.07 GiB / total 6.0 GiB |
| 13 | `cuMemFree_v2` ×3 → `cuModuleUnload` → `cuCtxSetCurrent(NULL)` → `cuDevicePrimaryCtxRelease_v2` | `0` |

### What this settles

- **CUDA 13.0 (driver 582.66) still JITs and runs PTX for Pascal on this machine — including the
  untouched rust-cuda `add.ptx` (PTX 3.2, `sm_20`) and a hand-written PTX 6.1 `sm_61` kernel.**
  The risk recorded in [abi.md §7](../../abi.md#7-ptx-jit-on-sm_61--verified-2026-12-31-on-driver-58266) is retired for
  this driver. The M1 fixture can be the original `add.ptx` byte-for-byte (simplest, best
  provenance) and/or the retargeted `sm_61` copy.
- `cuCtxCreate_v4` takes **four** arguments `(CUcontext*, CUctxCreateParams*, unsigned flags,
  CUdevice)`; `CUctxCreateParams = NULL` is accepted. The `Context.create(device)` sketch must pass
  a `CUctxCreateParams` argument (null) — it is not the 3-arg v2 call.
- `cuMemAllocAsync` / `cuMemFreeAsync` work with the legacy default stream (`NULL`/0).
- `cuLaunchKernel` with `void** kernelParams` (4 entries: three `CUdeviceptr` values and one `u32`
  count) works exactly as described in [abi.md §6](../../abi.md#6-kernel-launch-abi-culaunchkernel).
- `cuMemcpyDtoH_v2(dst_host, dptr, bytes)` round-trips exactly.

## Hand-written `sm_61` fixture used (PTX 6.1)

```ptx
.version 6.1
.target sm_61
.address_size 64

.visible .entry sum(
    .param .u64 sum_param_0, .param .u64 sum_param_1,
    .param .u64 sum_param_2, .param .u32 sum_param_3
)
{
    .reg .pred %p<2>; .reg .f32 %f<4>; .reg .b32 %r<6>; .reg .b64 %rd<8>;
    ld.param.u64 %rd1, [sum_param_0];   // x
    ld.param.u64 %rd2, [sum_param_1];   // y
    ld.param.u64 %rd3, [sum_param_2];   // out
    ld.param.u32 %r1,  [sum_param_3];   // count
    mov.u32 %r2, %ctaid.x; mov.u32 %r3, %ntid.x; mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;
    setp.ge.s32 %p1, %r5, %r1;
    @%p1 bra done;
    mul.wide.s32 %rd4, %r5, 4;
    add.s64 %rd5, %rd1, %rd4; add.s64 %rd6, %rd2, %rd4; add.s64 %rd7, %rd3, %rd4;
    ld.global.f32 %f1, [%rd5]; ld.global.f32 %f2, [%rd6]; add.f32 %f3, %f1, %f2;
    st.global.f32 [%rd7], %f3;
done:
    ret;
}
```

## ctypes call shapes that mattered

```python
cu.cuCtxCreate_v4.argtypes = [POINTER(c_void_p), c_void_p, c_uint, c_int]      # NULL params accepted
cu.cuModuleLoadData.argtypes = [POINTER(c_void_p), c_char_p]                  # NUL-terminated PTX text
cu.cuLaunchKernel.argtypes = [c_void_p, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint,
                              c_uint, c_void_p, c_void_p, c_void_p]           # stream=NULL, extra=NULL
args = (c_void_p * 4)(byref(dx), byref(dy), byref(dout), byref(cnt))           # kernelParams: 4 pointers
cu.cuMemcpyDtoH_v2.argtypes = [c_void_p, c_uint64, c_size_t]
```

Note for the Blood port: `kernelParams` entries are pointers to the argument **values** — `dx`,
`dy`, `dout` are `u64` locals, `cnt` is a `u32`; exactly the `KernelParams` arena layout in
[architecture.md §7](../../architecture.md#7-kernel-launch-and-kernelparams).

## Cubin / fatbin fallback check (same day)

`cuModuleLoadData` with the rust-cuda binary fixtures (raw and NUL-terminated):

| Fixture | Result |
|---|---|
| `crates/cust/resources/add.cubin` | `209` — `CUDA_ERROR_NO_BINARY_FOR_GPU` |
| `crates/cust/resources/add.fatbin` | `209` — `CUDA_ERROR_NO_BINARY_FOR_GPU` |

Neither contains `sm_61` code (they are CUDA 10-era binaries for an older architecture), so **they
are not a usable fallback** on the GTX 1060. A cubin fallback must be built with `ptxas` 12.9
(`nvidia-cuda-nvcc-cu12`, `--gpu-name sm_61`).

## Not settled by this probe

- NVRTC / cuDNN / cublas / cudart DLL availability on Windows (see [environment.md §4](../../environment.md#4-cuda-libraries-for-later-milestones)).
- `cuCtxCreate_v4` with a non-null `CUctxCreateParams` (struct layout not needed for M1).
- Multi-thread context behaviour, graphs, textures (M2).
