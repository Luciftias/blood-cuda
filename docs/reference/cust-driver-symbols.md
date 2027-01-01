# Driver symbols referenced by `cust/src`
Generated 2026-12-31 from `rust-cuda-main.zip` (`crates/cust/src/**/*.rs`, comments stripped)
and checked against `nvcuda-exports.txt` (driver 582.66).

- Distinct `cu*` driver functions referenced: **114**
- Present as an export by the same name in `nvcuda.dll` 582.66: **114 / 114**

**Names are as written in cust source, not the linked export.** bindgen renames the macro target
to the unversioned name in Rust (`cuMemAlloc_v2` → `cuMemAlloc`) and keeps the versioned name as
`#[link_name]` from the `cuda.h` macro (`#define cuMemAlloc cuMemAlloc_v2`; see
`cust_raw/build/callbacks.rs`, `FunctionRenames`). The export a cust function actually binds is the
macro target from `cuda.h` 13.x — the *versioned* name (`cuStreamGetPriority` stays unsuffixed,
`cuMemAlloc` binds `cuMemAlloc_v2`, `cuCtxCreate` binds `cuCtxCreate_v4` in `context/` and
`cuCtxCreate_v2` in the legacy module). `nvcuda.dll` 582.66 exports the base names too (legacy
ABI), so the check above passes either way; the port resolves the versioned names.

This list is the M1 symbol-set target: every function below must resolve through the runtime
loader (under its versioned export name) before the corresponding cust module can be called.

| # | symbol | referenced from `crates/cust/src/` |
|---|---|---|
| 1 | `cuArray3DCreate` | `memory/array.rs` |
| 2 | `cuArray3DGetDescriptor` | `memory/array.rs` |
| 3 | `cuArrayDestroy` | `memory/array.rs` |
| 4 | `cuCtxCreate` | `context/legacy.rs` |
| 5 | `cuCtxCreate_v2` | `legacy.rs` |
| 6 | `cuCtxCreate_v4` | `context/legacy.rs` |
| 7 | `cuCtxDestroy` | `context/legacy.rs` |
| 8 | `cuCtxDestroy_v2` | `legacy.rs` |
| 9 | `cuCtxGetApiVersion` | `context/legacy.rs`, `context/mod.rs`, `legacy.rs` |
| 10 | `cuCtxGetCacheConfig` | `context/legacy.rs`, `context/mod.rs`, `legacy.rs` |
| 11 | `cuCtxGetCurrent` | `context/legacy.rs`, `legacy.rs` |
| 12 | `cuCtxGetDevice` | `context/legacy.rs`, `context/mod.rs`, `legacy.rs` |
| 13 | `cuCtxGetFlags` | `context/legacy.rs`, `context/mod.rs`, `legacy.rs` |
| 14 | `cuCtxGetLimit` | `context/legacy.rs`, `context/mod.rs`, `legacy.rs` |
| 15 | `cuCtxGetSharedMemConfig` | `context/legacy.rs`, `context/mod.rs`, `legacy.rs` |
| 16 | `cuCtxGetStreamPriorityRange` | `context/legacy.rs`, `context/mod.rs`, `legacy.rs` |
| 17 | `cuCtxPopCurrent` | `context/legacy.rs` |
| 18 | `cuCtxPopCurrent_v2` | `legacy.rs` |
| 19 | `cuCtxPushCurrent` | `context/legacy.rs` |
| 20 | `cuCtxPushCurrent_v2` | `legacy.rs` |
| 21 | `cuCtxSetCacheConfig` | `context/legacy.rs`, `context/mod.rs`, `legacy.rs` |
| 22 | `cuCtxSetCurrent` | `context/legacy.rs`, `context/mod.rs`, `legacy.rs` |
| 23 | `cuCtxSetLimit` | `context/legacy.rs`, `context/mod.rs`, `legacy.rs` |
| 24 | `cuCtxSetSharedMemConfig` | `context/legacy.rs`, `context/mod.rs`, `legacy.rs` |
| 25 | `cuCtxSynchronize` | `context/legacy.rs`, `context/mod.rs`, `legacy.rs` |
| 26 | `cuDestroyExternalMemory` | `external.rs` |
| 27 | `cuDeviceGet` | `device.rs` |
| 28 | `cuDeviceGetAttribute` | `device.rs` |
| 29 | `cuDeviceGetCount` | `device.rs` |
| 30 | `cuDeviceGetName` | `device.rs` |
| 31 | `cuDeviceGetUuid` | `device.rs` |
| 32 | `cuDevicePrimaryCtxRelease` | `context/mod.rs` |
| 33 | `cuDevicePrimaryCtxReset` | `context/mod.rs` |
| 34 | `cuDevicePrimaryCtxRetain` | `context/mod.rs` |
| 35 | `cuDevicePrimaryCtxSetFlags` | `context/mod.rs` |
| 36 | `cuDeviceTotalMem` | `device.rs` |
| 37 | `cuDriverGetVersion` | `lib.rs` |
| 38 | `cuEventCreate` | `event.rs` |
| 39 | `cuEventDestroy` | `event.rs` |
| 40 | `cuEventElapsedTime` | `event.rs` |
| 41 | `cuEventQuery` | `event.rs` |
| 42 | `cuEventRecord` | `event.rs` |
| 43 | `cuEventSynchronize` | `event.rs` |
| 44 | `cuExternalMemoryGetMappedBuffer` | `external.rs` |
| 45 | `cuFuncGetAttribute` | `function.rs` |
| 46 | `cuFuncSetCacheConfig` | `function.rs` |
| 47 | `cuFuncSetSharedMemConfig` | `function.rs` |
| 48 | `cuGetErrorString` | `error.rs` |
| 49 | `cuGraphAddKernelNode` | `graph.rs` |
| 50 | `cuGraphCreate` | `graph.rs` |
| 51 | `cuGraphDebugDotPrint` | `graph.rs` |
| 52 | `cuGraphDestroy` | `graph.rs` |
| 53 | `cuGraphGetEdges` | `graph.rs` |
| 54 | `cuGraphGetEdges_v2` | `graph.rs` |
| 55 | `cuGraphGetNodes` | `graph.rs` |
| 56 | `cuGraphKernelNodeGetParams` | `graph.rs` |
| 57 | `cuGraphNodeGetType` | `graph.rs` |
| 58 | `cuImportExternalMemory` | `external.rs` |
| 59 | `cuInit` | `lib.rs` |
| 60 | `cuLaunchKernel` | `stream.rs` |
| 61 | `cuLinkAddData` | `link.rs` |
| 62 | `cuLinkComplete` | `link.rs` |
| 63 | `cuLinkCreate` | `link.rs` |
| 64 | `cuLinkDestroy` | `link.rs` |
| 65 | `cuMemAdvise` | `memory/unified.rs` |
| 66 | `cuMemAdvise_v2` | `memory/unified.rs` |
| 67 | `cuMemAlloc` | `memory/malloc.rs` |
| 68 | `cuMemAllocAsync` | `memory/malloc.rs` |
| 69 | `cuMemAllocHost` | `memory/malloc.rs` |
| 70 | `cuMemAllocManaged` | `memory/malloc.rs` |
| 71 | `cuMemAllocPitch` | `memory/malloc.rs` |
| 72 | `cuMemFree` | `memory/malloc.rs` |
| 73 | `cuMemFreeAsync` | `memory/malloc.rs` |
| 74 | `cuMemFreeHost` | `memory/malloc.rs` |
| 75 | `cuMemGetInfo` | `memory/mod.rs` |
| 76 | `cuMemPrefetchAsync` | `memory/unified.rs` |
| 77 | `cuMemPrefetchAsync_v2` | `memory/unified.rs` |
| 78 | `cuMemcpy2D` | `memory/array.rs`, `memory/mod.rs` |
| 79 | `cuMemcpyAtoH` | `memory/array.rs` |
| 80 | `cuMemcpyDtoD` | `memory/device/device_box.rs`, `memory/device/device_slice.rs` |
| 81 | `cuMemcpyDtoDAsync` | `memory/device/device_box.rs`, `memory/device/device_slice.rs` |
| 82 | `cuMemcpyDtoH` | `memory/device/device_box.rs`, `memory/device/device_slice.rs`, `memory/mod.rs`, `module.rs` |
| 83 | `cuMemcpyDtoHAsync` | `memory/device/device_box.rs`, `memory/device/device_slice.rs` |
| 84 | `cuMemcpyHtoA` | `memory/array.rs` |
| 85 | `cuMemcpyHtoD` | `memory/device/device_box.rs`, `memory/device/device_slice.rs`, `memory/mod.rs`, `module.rs` |
| 86 | `cuMemcpyHtoDAsync` | `memory/device/device_box.rs`, `memory/device/device_slice.rs` |
| 87 | `cuMemsetD16` | `memory/device/device_slice.rs` |
| 88 | `cuMemsetD16Async` | `memory/device/device_slice.rs` |
| 89 | `cuMemsetD32` | `memory/device/device_slice.rs` |
| 90 | `cuMemsetD32Async` | `memory/device/device_slice.rs` |
| 91 | `cuMemsetD8` | `memory/device/device_box.rs`, `memory/device/device_buffer.rs`, `memory/device/device_slice.rs` |
| 92 | `cuMemsetD8Async` | `memory/device/device_box.rs`, `memory/device/device_buffer.rs`, `memory/device/device_slice.rs` |
| 93 | `cuModuleGetFunction` | `module.rs` |
| 94 | `cuModuleGetGlobal` | `module.rs` |
| 95 | `cuModuleLoad` | `module.rs` |
| 96 | `cuModuleLoadData` | `module.rs` |
| 97 | `cuModuleLoadDataEx` | `module.rs` |
| 98 | `cuModuleUnload` | `module.rs` |
| 99 | `cuOccupancyAvailableDynamicSMemPerBlock` | `function.rs` |
| 100 | `cuOccupancyMaxActiveBlocksPerMultiprocessor` | `function.rs` |
| 101 | `cuOccupancyMaxPotentialBlockSize` | `function.rs` |
| 102 | `cuStreamAddCallback` | `stream.rs` |
| 103 | `cuStreamCreateWithPriority` | `stream.rs` |
| 104 | `cuStreamDestroy` | `stream.rs` |
| 105 | `cuStreamGetFlags` | `stream.rs` |
| 106 | `cuStreamGetPriority` | `stream.rs` |
| 107 | `cuStreamSynchronize` | `stream.rs` |
| 108 | `cuStreamWaitEvent` | `stream.rs` |
| 109 | `cuSurfObjectCreate` | `surface.rs` |
| 110 | `cuSurfObjectDestroy` | `surface.rs` |
| 111 | `cuSurfObjectGetResourceDesc` | `surface.rs` |
| 112 | `cuTexObjectCreate` | `texture.rs` |
| 113 | `cuTexObjectDestroy` | `texture.rs` |
| 114 | `cuTexObjectGetResourceDesc` | `texture.rs` |
