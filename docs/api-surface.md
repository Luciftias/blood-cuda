# API surface (design sketch — as built in `cuda/*.blood`)

> **As-built note (2026-12-31):** the implemented API is in `cuda/*.blood`; this file is the
> design sketch it was built from. Deltas that the compiler forced (all listed in
> [milestones.md § M1 as-built notes](milestones.md#m1-as-built-notes-2026-12-31)): `@indirect`
> ops are sealed to `cuda.sys`, so public wrappers call `cuda.sys.cuXxx(d, …)` raw helpers;
> `Driver.open_named`, `Driver.resolve(d, name: std.ffi.CStr) -> u64`; names are
> `std.ffi.CStr` (`c"sum"`), not `str`; `ModuleJitOption` = `MaxRegisters(u32)`,
> `ThreadsPerBlock(u32)`, `OptLevel(u32)`, `Fallback(JitFallback)`; `Linker.complete(d, l)`
> borrows the linker and returns `Vec<u8>` (cubin), destroyed by `defer Linker.close(d, move l)?`;
> `DeviceBuffer<T>` is byte-oriented with typed free copy helpers (`copy_htod_f32`, …);
> `KernelParams` pushers are per-type (`push_u64/u32/i32/f32/f64/u16/u8/device_ptr`);
> `MemLocation`/`MemoryAdvise` are in `cuda.memory`; `CUmemLocation`/`CUDA_MEMCPY2D`/`Memcpy2D`
> carry the exact field list (`cuda.sys` / `cuda.memory`); `cuMemPrefetchAsync_v2` returns 101 on
> this WDDM machine.

**These signatures have not been compiled** (the sketch). They are the intended public API of each package,
written in Blood syntax so the shape is reviewable before implementation. Names and argument order
may still change while M0/M1 are built; anything that changes is recorded in the module's `///`
docs.

Conventions used in every sketch (details in [architecture.md](architecture.md) and
[conventions.md](conventions.md)):

- **Every call into the driver takes the driver handle first: `d: Driver`.** Blood has no mutable
  globals, so the loaded DLL handle and the resolved symbol table live in a `linear struct Driver`
  the caller opens once and passes around ([ADR 0006](decisions/0006-driver-handle-and-codegen.md)).
- `fails { Error }` means `cuda.Error`.
- **Every public function that reaches the driver carries `needs { cuda.sys.CuCall }`**; functions
  that also read driver-returned text carry `needs { std.Unsafe }` as well. The `needs` clause is
  omitted from the sketches below except where it matters (`Driver.open`). Consumers wire it at
  their root: `provide { std.Unsafe, cuda.sys.CuCall, cuda.sys.WinKernel } { … }` under
  `Dep { name: "cuda", allow_ffi: true }` (the `pkg/jni` contract).
- `move x: T` consumes a linear handle; `x: T` borrows; `mut x: T` mutates. Linear handles are
  `@repr(transparent)` where they cross an op.
- Out-parameters are `mut x: T` parameters on the `@indirect` ops (no `std.Unsafe`, no manual
  addresses) — to be confirmed by the M0 spike.
- `Driver` symbols are generated per symbol from `cuda.h` 13.x into a package-private
  `Symbols` struct; wrappers read their address from `d` and call the typed op.

## `cuda` — CUDA Driver API

### `cuda.sys` — raw boundary (package-private except the two services)

```blood
/// kernel32 loader symbols (exact allowlist in package.blood)
pub extern service WinKernel {
    priv fn load_library_ex_a(name: str, reserved: u64, flags: u32) -> u64 = "LoadLibraryExA";
    priv fn get_proc_address(hmod: u64, name: str) -> u64 = "GetProcAddress";
    priv fn get_module_handle_a(name: str) -> u64 = "GetModuleHandleA";
    priv fn free_library(hmod: u64) -> i32 = "FreeLibrary";
}

/// Typed indirect calls: one priv op per driver symbol, generated from cuda.h 13.x.
pub shareable extern service CuCall {
    @indirect priv fn cuInit(fp: u64, flags: u32) -> i32;
    @indirect priv fn cuDriverGetVersion(fp: u64, mut version: i32) -> i32;
    @indirect priv fn cuDeviceGetCount(fp: u64, mut count: i32) -> i32;
    @indirect priv fn cuDeviceTotalMem_v2(fp: u64, mut bytes: u64, dev: i32) -> i32;
    // … one per symbol in the package's symbol set (114 for the cust core)
}

linear struct Driver { priv hmod: u64, priv syms: Symbols }   // Symbols: generated, @derive(Copy)
```

### `cuda.error`

```blood
@derive(Eq)
pub enum Error {
    DriverUnavailable                 // LoadLibraryExA("nvcuda.dll") returned 0
    MissingSymbol { name: str }       // GetProcAddress returned 0
    InvalidArgument                   // wrapper-level: bad length, overflow, out of range
    NullHandle { what: str }          // a null pointer where CUDA requires non-null
    Cuda { code: u32 }                // non-zero CUresult, raw code preserved
}
// Error is NOT Copy (str fields are owned buffers). Show is implemented by hand and uses
// cuGetErrorName / cuGetErrorString for the Cuda variant.

@repr(u32)
pub enum CuResult {
    InvalidValue = 1
    OutOfMemory = 2
    NotInitialized = 3
    // ... one variant per code; see docs/reference/curesult-codes.md
    UnknownError = 999
}
pub fn CuResult.code(r: CuResult) -> u32
pub fn CuResult.from_code(code: u32) -> Option<CuResult>
```

### `cuda` (init, version, driver handle)

```blood
/// Opens nvcuda.dll (LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) and resolves the package symbol set.
/// Missing DLL -> Error.DriverUnavailable; missing symbol -> Error.MissingSymbol { name }.
pub fn Driver.open() -> Driver fails { Error } needs { std.Unsafe, WinKernel }

/// FreeLibrary. Consumes the handle; no other wrapper may be called with a closed Driver.
pub fn Driver.close(move d: Driver) needs { WinKernel }

/// Ad-hoc GetProcAddress for symbols outside the generated table (no cache; returns None if missing).
pub fn Driver.resolve(d: Driver, name: str) -> Option<u64> needs { std.Unsafe, WinKernel }

/// cuInit(0). Idempotent.
pub fn init(d: Driver) -> () fails { Error }

/// cuDriverGetVersion — 13000 means CUDA 13.0
pub fn driver_version(d: Driver) -> ApiVersion fails { Error }

@derive(Copy, Eq)
pub struct ApiVersion { priv version: i32 }
pub fn ApiVersion.major(v: ApiVersion) -> i32   // version / 1000
pub fn ApiVersion.minor(v: ApiVersion) -> i32   // (version % 1000) / 10
```

### `cuda.device`

```blood
@derive(Copy, Eq)
pub struct Device { priv ordinal: i32 }

pub fn Device.count(d: Driver) -> u64 fails { Error }
pub fn Device.get(d: Driver, ordinal: u64) -> Device fails { Error }        // cuDeviceGet
pub fn Device.ordinal(dev: Device) -> i32
pub fn Device.name(d: Driver, dev: Device) -> str fails { Error }           // cuDeviceGetName (≤ 256 bytes)
pub fn Device.total_memory(d: Driver, dev: Device) -> u64 fails { Error }   // cuDeviceTotalMem_v2
pub fn Device.uuid(d: Driver, dev: Device) -> [u8; 16] fails { Error }      // cuDeviceGetUuid
pub fn Device.attribute(d: Driver, dev: Device, a: DeviceAttribute) -> i32 fails { Error }
```

`DeviceAttribute` is an enum over `CUdevice_attribute` values (the ones `cust::device::DeviceAttribute`
uses first, e.g. `COMPUTE_CAPABILITY_MAJOR = 75`, `COMPUTE_CAPABILITY_MINOR = 76`,
`MULTIPROCESSOR_COUNT = 16`, `CLOCK_RATE = 13`).

### `cuda.context`

```blood
@derive(Copy, Eq)
pub struct ContextFlags { priv bits: u32 }   // SCHED_AUTO, SCHED_SPIN, SCHED_YIELD, SCHED_BLOCKING_SYNC, MAP_HOST

@repr(transparent)
linear struct Context { priv raw: u64 }      // owns a context

/// cuCtxCreate_v4(&ctx, NULL /* CUctxCreateParams* */, flags = 0, device) — 4 args since CUDA 13
pub fn Context.create(d: Driver, device: Device) -> Context fails { Error }
pub fn Context.create_with_flags(d: Driver, device: Device, flags: ContextFlags) -> Context fails { Error }
pub fn Context.set_flags(d: Driver, mut c: Context, flags: ContextFlags) -> () fails { Error }
pub fn Context.close(d: Driver, move c: Context) -> () fails { Error }       // cuCtxDestroy_v2

// Current-context (thread-local) operations
@derive(Copy, Eq) @repr(transparent)
pub struct ContextRef { priv raw: u64 }      // non-owning borrow token

pub fn Context.current(d: Driver) -> Option<ContextRef> fails { Error }        // cuCtxGetCurrent
pub fn Context.set_current(d: Driver, c: ContextRef) -> () fails { Error }     // cuCtxSetCurrent (NULL to clear: Context.clear_current)
pub fn Context.clear_current(d: Driver) -> () fails { Error }
pub fn Context.push(d: Driver, c: ContextRef) -> () fails { Error }            // cuCtxPushCurrent_v2
pub fn Context.pop(d: Driver) -> Option<ContextRef> fails { Error }            // cuCtxPopCurrent_v2
pub fn Context.synchronize(d: Driver) -> () fails { Error }                    // cuCtxSynchronize
pub fn Context.device(d: Driver) -> Device fails { Error }                     // cuCtxGetDevice
pub fn Context.flags(d: Driver) -> ContextFlags fails { Error }
pub fn Context.api_version(d: Driver, c: ContextRef) -> ApiVersion fails { Error }
pub fn Context.cache_config(d: Driver) -> CacheConfig fails { Error }
pub fn Context.set_cache_config(d: Driver, c: CacheConfig) -> () fails { Error }
pub fn Context.shared_memory_config(d: Driver) -> SharedMemoryConfig fails { Error }
pub fn Context.set_shared_memory_config(d: Driver, c: SharedMemoryConfig) -> () fails { Error }
pub fn Context.resource_limit(d: Driver, l: ResourceLimit) -> u64 fails { Error }
pub fn Context.set_resource_limit(d: Driver, l: ResourceLimit, v: u64) -> () fails { Error }
pub fn Context.stream_priority_range(d: Driver) -> StreamPriorityRange fails { Error }
pub fn Context.ref(c: Context) -> ContextRef

// Primary context (the context the CUDA runtime also uses)
@repr(transparent)
linear struct PrimaryCtx { priv raw: u64 }
pub fn PrimaryCtx.retain(d: Driver, dev: Device) -> PrimaryCtx fails { Error }      // cuDevicePrimaryCtxRetain
pub fn PrimaryCtx.release(d: Driver, move p: PrimaryCtx) -> () fails { Error }      // cuDevicePrimaryCtxRelease_v2
pub fn PrimaryCtx.reset(d: Driver, dev: Device) -> () fails { Error }               // cuDevicePrimaryCtxReset_v2
pub fn PrimaryCtx.set_flags(d: Driver, dev: Device, flags: ContextFlags) -> () fails { Error }
pub fn PrimaryCtx.context(p: PrimaryCtx) -> ContextRef
```

### `cuda.module`

```blood
@repr(transparent)
linear struct Module { priv raw: u64 }

pub fn Module.from_ptx(d: Driver, ptx: str) -> Module fails { Error }            // cuModuleLoadData (JIT)
pub fn Module.from_cubin(d: Driver, bytes: [u8]) -> Module fails { Error }       // cuModuleLoadData
pub fn Module.from_fatbin(d: Driver, bytes: [u8]) -> Module fails { Error }
pub fn Module.from_ptx_with(d: Driver, ptx: str, opts: [ModuleJitOption]) -> Module fails { Error } // cuModuleLoadDataEx

pub fn Module.function(d: Driver, m: Module, name: std.ffi.CStr) -> Function fails { Error }   // cuModuleGetFunction
pub fn Module.global(d: Driver, m: Module, name: str) -> DeviceSlice fails { Error }  // cuModuleGetGlobal_v2
pub fn Module.unload(d: Driver, move m: Module) -> () fails { Error }                 // cuModuleUnload
```

`Module.from_file(path)` is deliberately **not** in the package (`caps: []`; file access is the
caller's job — examples read the file with `std.sys.Fs` and call `from_ptx`/`from_cubin`).

`ModuleJitOption` mirrors `cust::module::ModuleJitOption` (`MaxRegisters`, `ThreadsPerBlock`,
`WallTime`, `InfoLogBuffer`, `ErrorLogBuffer`, `OptLevel`, `JitFallback`, ...) and is encoded for
`cuModuleLoadDataEx` as CUDA expects: **the option's value is passed by value in a pointer-sized
slot** (a single exception in the driver API), with pointer options passing a real pointer and
sizes via companion options ([abi.md §5](abi.md#5-structs)).

### `cuda.function` — kernels

```blood
@derive(Copy)
pub struct Function { priv raw: u64, priv owner: view Module }

@derive(Copy, Eq)
pub struct Grid { priv x: u32, priv y: u32, priv z: u32 }
pub fn Grid.x(n: u32) -> Grid
pub fn Grid.xy(x: u32, y: u32) -> Grid
pub fn Grid.xyz(x: u32, y: u32, z: u32) -> Grid

@derive(Copy, Eq)
pub struct Block { priv x: u32, priv y: u32, priv z: u32 }
pub fn Block.x(n: u32) -> Block
pub fn Block.xy(x: u32, y: u32) -> Block
pub fn Block.xyz(x: u32, y: u32, z: u32) -> Block

/// Host arena with a known address (pinned host memory, cuMemAllocHost_v2) holding one slot per
/// kernel argument plus the void** pointer array. Linear: it owns the pinned allocation.
linear struct KernelParams { /* arena, slot addresses, kinds and device borrows */ }
pub enum ParamKind { DevicePtr, U64, U32, I32, F32, F64, U16, U8 }

pub fn KernelParams.new(d: Driver) -> KernelParams fails { Error }
pub fn KernelParams.push_u32(mut p: KernelParams, v: u32) needs { std.Unsafe } fails { Error }
pub fn KernelParams.push_device_ptr(mut p: KernelParams, ptr: DevicePtr) needs { std.Unsafe } fails { Error }
pub fn KernelParams.count(p: KernelParams) -> u64
pub fn KernelParams.validate(p: KernelParams, expected: [ParamKind]) fails { Error }
pub fn KernelParams.close(d: Driver, move p: KernelParams) -> () fails { Error }

pub fn Function.launch(
    d: Driver,
    f: Function,
    grid: Grid,
    block: Block,
    shared_mem: u32,
    stream: Option<StreamRef>,
    params: KernelParams,
) -> () fails { Error }                         // cuLaunchKernel(kernelParams = arena ptrs, extra = NULL)

pub fn Function.attribute(d: Driver, f: Function, a: FunctionAttribute) -> i32 fails { Error }
pub fn Function.set_cache_config(d: Driver, f: Function, c: CacheConfig) -> () fails { Error }
pub fn Function.set_shared_memory_config(d: Driver, f: Function, c: SharedMemoryConfig) -> () fails { Error }
pub fn Function.max_active_blocks(d: Driver, f: Function, block: Block, dyn_smem: u64) -> i32 fails { Error }
pub fn Function.suggested_launch_config(d: Driver, f: Function, dyn_smem: u64) -> SuggestedLaunch fails { Error }
pub fn Function.available_dynamic_smem(d: Driver, f: Function, block: Block, dyn_smem: u64) -> i32 fails { Error }
```

The linear arena holds up to 64 arguments. Both `Function.launch` and `Graph.add_kernel_node`
call `Function.validate_launch` for dimensions, arity and ABI widths. CUDA cannot tell a
pointer from a u64 or an f32 from a u32 here. For known kernels define a typed host
function and call `KernelParams.validate` as in [add_kernel](../examples/add_kernel/main.blood).
Device pointer slots retain the original borrow. Keep graphs, their modules, argument
arenas and referenced buffers live until execution completes.

### `cuda.stream`, `cuda.event`

```blood
@derive(Copy, Eq)
pub struct StreamFlags { priv bits: u32 }        // bit 0: NON_BLOCKING
@repr(transparent)
linear struct Stream { priv raw: u64 }
@derive(Copy)
pub struct StreamRef { priv raw: u64, priv owner: Option<view Stream> }

pub fn Stream.create(d: Driver, flags: StreamFlags) -> Stream fails { Error }            // cuStreamCreateWithPriority(flags, 0)
pub fn Stream.create_with_priority(d: Driver, flags: StreamFlags, priority: i32) -> Stream fails { Error }
pub fn Stream.flags(d: Driver, s: Stream) -> StreamFlags fails { Error }
pub fn Stream.priority(d: Driver, s: Stream) -> i32 fails { Error }
pub fn Stream.synchronize(d: Driver, s: Stream) -> () fails { Error }
pub fn Stream.query(d: Driver, s: Stream) -> bool fails { Error }                        // cuStreamQuery
pub fn Stream.wait_event(d: Driver, s: Stream, e: Event) -> () fails { Error }
pub fn Stream.set_sync_policy(d: Driver, s: Stream, policy: u32) -> () fails { Error }  // cuStreamSetAttribute(CU_STREAM_ATTRIBUTE_SYNCHRONIZATION_POLICY)
pub fn Stream.sync_policy(d: Driver, s: Stream) -> u32 fails { Error }                 // cuStreamGetAttribute; CU_SYNC_POLICY_AUTO..BLOCKING_SYNC = 1..4
pub fn Stream.write_value32(d: Driver, s: Stream, addr: u64, value: u32, flags: u32) -> () fails { Error }  // cuStreamWriteValue32_v2
pub fn Stream.wait_value32(d: Driver, s: Stream, addr: u64, value: u32, flags: u32) -> () fails { Error }   // cuStreamWaitValue32_v2 (GEQ/EQ/AND/NOR)
pub fn Stream.write_value64 / wait_value64(d, s, addr: u64, value: u64, flags: u32) -> () fails { Error }   // 64-bit: NOT_SUPPORTED (801) on driver 582.66 / WDDM
pub fn Stream.add_callback(d: Driver, s: Stream, user_data: u64) -> () needs { std.Unsafe, CuCall, StreamCb } fails { Error }  // cuStreamAddCallback -> cuda.stream.stream_callback (@c_fn)
pub struct BatchOps                                    // CUstreamBatchMemOpParams[] (6 u64 words each)
pub fn BatchOps.new() -> BatchOps / write32(mut b, addr, value, flags) / wait32(mut b, addr, value, flags) / barrier_gpu(mut b) / count(b) -> u32
pub fn Stream.batch_mem_op(d: Driver, s: Stream, b: BatchOps, flags: u32) -> () fails { Error }            // cuStreamBatchMemOp_v2
pub fn Stream.close(d: Driver, move s: Stream) -> () fails { Error }                     // cuStreamDestroy_v2
pub fn Stream.ref(s: Stream) -> StreamRef

@derive(Copy, Eq)
pub struct EventFlags { priv bits: u32 }         // DEFAULT (timing on), BLOCKING_SYNC, DISABLE_TIMING, INTERPROCESS
@repr(transparent)
linear struct Event { priv raw: u64 }

pub fn Event.create(d: Driver, flags: EventFlags) -> Event fails { Error }
pub fn Event.record(d: Driver, e: Event, stream: Option<StreamRef>) -> () fails { Error }
pub fn Event.query(d: Driver, e: Event) -> EventStatus fails { Error }      // Complete | NotReady (NOT_READY is not an error)
pub fn Event.synchronize(d: Driver, e: Event) -> () fails { Error }
pub fn Event.elapsed_f32(d: Driver, start: Event, end: Event) -> f32 fails { Error }
pub fn Event.close(d: Driver, move e: Event) -> () fails { Error }           // cuEventDestroy_v2
```

For `Stream.add_callback`, supply zero or an aligned writable host u32 reserved exclusively
until the stream finishes, including on error paths.

### `cuda.memory`

Checked byte and typed copies use the remaining byte count after each offset.
`DevicePtr.from_raw` requires the caller to establish the real extent and lifetime.
The 2D descriptor contains raw addresses, so `memcpy_2d` requires `std.Unsafe`.
`malloc_pitched` returns a linear `PitchedAlloc`. Borrow with `allocation.ptr()`
and release with `free_pitched(d, move allocation)`.

```blood
@derive(Copy)
pub struct DevicePtr { priv addr: u64, priv bytes: u64, priv owner: Option<view u64> }
pub fn DevicePtr.from_raw(addr: u64, bytes: u64) -> DevicePtr needs { std.Unsafe } fails { Error }
pub fn DevicePtr.byte_len(p: DevicePtr) -> u64
pub fn DevicePtr.raw(p: DevicePtr) -> u64
pub fn DevicePtr.offset(p: DevicePtr, bytes: u64) -> DevicePtr fails { Error }

/// Marker trait: primitives and @derive(Copy) @repr(C) user structs. Pure (no methods with needs).
pub trait DeviceCopy {}

linear struct DeviceBuffer<T> { priv ptr: u64, priv bytes: u64 }

pub fn DeviceBuffer<T>.zeroed(d: Driver, n: u64) -> DeviceBuffer<T> fails { Error }
pub fn DeviceBuffer<T>.uninitialized(d: Driver, n: u64) -> DeviceBuffer<T> fails { Error }
pub fn DeviceBuffer<T>.from_slice(d: Driver, src: [T]) -> DeviceBuffer<T> fails { Error }
pub fn DeviceBuffer<T>.len(b: DeviceBuffer<T>) -> u64
pub fn DeviceBuffer<T>.ptr(b: DeviceBuffer<T>) -> DevicePtr
pub fn DeviceBuffer<T>.copy_from(d: Driver, mut b: DeviceBuffer<T>, offset: u64, src: [T]) -> () fails { Error }
pub fn DeviceBuffer<T>.copy_to(d: Driver, b: DeviceBuffer<T>, offset: u64, mut dst: [T]) -> () fails { Error }
pub fn DeviceBuffer<T>.copy_from_async(d: Driver, mut b: DeviceBuffer<T>, offset: u64, src: [T], stream: StreamRef) -> () fails { Error }
pub fn DeviceBuffer<T>.copy_to_async(d: Driver, b: DeviceBuffer<T>, offset: u64, mut dst: [T], stream: StreamRef) -> () fails { Error }
pub fn DeviceBuffer<T>.fill8(d: Driver, mut b: DeviceBuffer<T>, byte: u8) -> () fails { Error }
pub fn DeviceBuffer<T>.fill16(d: Driver, mut b: DeviceBuffer<T>, v: u16) -> () fails { Error }
pub fn DeviceBuffer<T>.fill32(d: Driver, mut b: DeviceBuffer<T>, v: u32) -> () fails { Error }
pub fn DeviceBuffer<T>.free(d: Driver, move b: DeviceBuffer<T>) -> () fails { Error }
pub fn DeviceBuffer<T>.free_async(d: Driver, move b: DeviceBuffer<T>, stream: StreamRef) -> () fails { Error }

@repr(transparent)
linear struct DeviceBox<T: DeviceCopy> { priv ptr: DevicePtr }
pub fn DeviceBox<T>.new(d: Driver, v: T) -> DeviceBox<T> fails { Error }
pub fn DeviceBox<T>.copy_from(d: Driver, mut b: DeviceBox<T>, v: T) -> () fails { Error }
pub fn DeviceBox<T>.copy_to(d: Driver, b: DeviceBox<T>) -> T fails { Error }
pub fn DeviceBox<T>.free(d: Driver, move b: DeviceBox<T>) -> () fails { Error }

@derive(Copy, Eq)
pub struct PitchedAlloc { pub ptr: DevicePtr, pub pitch: u64 }
pub fn malloc_pitched(d: Driver, width_bytes: u64, height: u64, elem_bytes: u64) -> PitchedAlloc fails { Error }

pub fn memcpy_htod(d: Driver, dst: DevicePtr, src: [u8]) -> () fails { Error }
pub fn memcpy_dtoh(d: Driver, src: DevicePtr, mut dst: [u8]) -> () fails { Error }
pub fn memcpy_dtod(d: Driver, dst: DevicePtr, src: DevicePtr, len: u64) -> () fails { Error }
pub fn memcpy_2d(d: Driver, c: Memcpy2D) needs { std.Unsafe, CuCall } fails { Error }
pub fn mem_get_info(d: Driver) -> MemInfo fails { Error }                    // (free, total)
@derive(Copy, Eq)
pub struct MemInfo { pub free: u64, pub total: u64 }

linear struct LockedBuffer<T: DeviceCopy> { /* cuMemAllocHost_v2 */ }       // .new / .uninitialized / .from_slice / .as_slice / .free
linear struct UnifiedBuffer<T: DeviceCopy> { /* cuMemAllocManaged */ }      // .new / .from_slice / .advise / .prefetch_async / .free
pub fn MemoryAdvise.apply(d: Driver, ptr: UnifiedPtr, n: u64, adv: MemoryAdvise) -> () fails { Error }   // cuMemAdvise_v2(ptr, n, adv, CUmemLocation)
pub fn UnifiedBuffer<T>.prefetch_async(d: Driver, b: UnifiedBuffer<T>, device: Device, stream: Option<StreamRef>) -> () fails { Error } // cuMemPrefetchAsync_v2(ptr, n, CUmemLocation, flags, stream)
```

`cuMemAdvise_v2` and `cuMemPrefetchAsync_v2` take a `CUmemLocation { u32 type, i32 id }` (8 bytes,
by value) — see [abi.md §5](abi.md#5-structs).

### `cuda.link` — runtime JIT linking

```blood
@derive(Copy, Eq)
pub enum LinkInput { Ptx, Cubin, Fatbin, Object }        // CUjitInputType

@repr(transparent)
linear struct Linker { priv raw: u64 }
pub fn Linker.create(d: Driver, opts: [LinkOption]) -> Linker fails { Error }        // cuLinkCreate_v2
pub fn Linker.add(d: Driver, mut l: Linker, kind: LinkInput, name: str, data: [u8]) -> () fails { Error }  // cuLinkAddData_v2
pub fn Linker.add_ptx(d: Driver, mut l: Linker, name: str, ptx: str) -> () fails { Error }
pub fn Linker.add_cubin(d: Driver, mut l: Linker, name: str, cubin: [u8]) -> () fails { Error }
pub fn Linker.add_fatbin(d: Driver, mut l: Linker, name: str, fatbin: [u8]) -> () fails { Error }
pub fn Linker.complete(d: Driver, move l: Linker) -> LinkedModule fails { Error }    // cuLinkComplete; LinkedModule = Module + cubin bytes
pub fn Linker.close(d: Driver, move l: Linker) -> () fails { Error }                 // cuLinkDestroy
```

### `cuda.graph`, `cuda.array`, `cuda.texture`, `cuda.surface`, `cuda.vmm`, `cuda.external` (M2)

```blood
linear Graph    // create, add_kernel_node(mut Graph, KernelInvocation, KernelParams) -> GraphNode, num_nodes,
                // nodes, debug_dot(path: CStr), instantiate -> GraphExec, close      (cuGraphCreate..cuGraphDestroy)
linear GraphExec // launch(stream: Option<StreamRef>), close                     (cuGraphLaunch, cuGraphExecDestroy)
GraphNode       // node_type -> GraphNodeType, kernel_node_params -> KernelNodeParams
KernelInvocation { func, grid: Grid, block: Block, shared_mem: u32 }
KernelNodeParams // 72-byte CUDA_KERNEL_NODE_PARAMS readback (func, grid, block, shared_mem, kernel_params, ...)

linear DeviceArray  // cuArray3DCreate_v2 / cuArray3DGetDescriptor_v2 / cuArrayDestroy
                    // create_2d(width, height, format, num_channels), descriptor -> ArrayDescriptor,
                    // copy_from_host / copy_to_host (cuMemcpyHtoA_v2 / cuMemcpyAtoH_v2 — INVALID_VALUE (1) on driver 582.66)
linear TextureObject // create_linear(ptr, size_bytes, format, num_channels), resource_desc, destroy
linear SurfaceObject // create_array(DeviceArray), resource_desc, destroy
ResourceDesc { res_type, dev_ptr, format, num_channels, size_bytes, flags }
linear_resource_desc / array_resource_desc / default_texture_desc / decode_resource_desc   // CUDA_RESOURCE_DESC (18 u64 words) / CUDA_TEXTURE_DESC (13 words)

@derive(Copy, Eq) AllocationProp { kind, requested_handle_types, location_kind, location_id, win32_handle_metadata, alloc_flags, reserved0 }
AllocationProp.device(device_id: i32, requested_handle_types: u32)
granularity(d, prop) -> u64                                  // cuMemGetAllocationGranularity (MINIMUM)
linear MemoryAllocation   // create(d, size, prop), release(d, move a)      (cuMemCreate, cuMemRelease)
export_shareable_handle(d, a, handle_type) -> u64            // cuMemExportToShareableHandle
import_shareable_handle(d, os_handle, handle_type) -> MemoryAllocation     // cuMemImportFromShareableHandle
address_reserve(d, size) -> u64 / address_free(d, ptr, size) // cuMemAddressReserve / cuMemAddressFree
map(d, ptr, size, handle) / unmap(d, ptr, size)              // cuMemMap / cuMemUnmap
set_device_access(d, ptr, size, device_id: u32)              // cuMemSetAccess (PROT_READWRITE)

linear ExternalMemory   // import_win32_kmt(d, kmt_handle, size), get_mapped_buffer(d, e, offset, size) -> u64,
                        // destroy(d, move e)                          (cuImportExternalMemory / cuExternalMemoryGetMappedBuffer / cuDestroyExternalMemory)
handle_desc_win32_kmt / buffer_desc                           // CUDA_EXTERNAL_MEMORY_HANDLE_DESC (13 u64) / _BUFFER_DESC (3 u64)

linear Semaphore        // import_win32(d, nt_handle) / import_win32_kmt(d, kmt_handle) / signal_async(d, s, stream) /
                        // wait_async(d, s, stream) / destroy(d, move s)   (cuImportExternalSemaphore / cuSignalExternalSemaphoresAsync /
                        // cuWaitExternalSemaphoresAsync / cuDestroyExternalSemaphore; OPAQUE_WIN32 NT handle -> 999 on driver 582.66)
sem_handle_desc(kind, handle)                                // CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC (12 u64); SEM_PARAMS_WORDS = 18 (144 B)
```

- Every function takes `d: Driver` first, as everywhere else.
- Union-carrying and pointer-heavy CUDA structs (`CUDA_RESOURCE_DESC`, `CUDA_TEXTURE_DESC`,
  `CUDA_EXTERNAL_MEMORY_*_DESC`, `CUstreamAttrValue`) are passed as `u64` word arrays; `@repr(C)`
  structs exist in `cuda.sys` only where the driver takes them by pointer with a fixed scalar
  layout (`CUDA_KERNEL_NODE_PARAMS`, `CUDA_ARRAY3D_DESCRIPTOR`, `CUDA_MEMCPY2D`, `CUmemAllocationProp`).

## `cuda.runtime` — CUDA Runtime API (M4)

`RuntimeLib` (linear) over `cudart64_12.dll` (`cuda.runtime` namespace: `sys.blood` = loader +
sealed `RuntimeCall` ops + `RuntimeSymbols`, 26 exports resolved eagerly; `runtime.blood` = the
checked layer):

```blood
linear RuntimeLib   // open() (PATH search) / open_path(dll: CStr) / close(move l)
RuntimeLib.version(l) -> Version                  // cudaRuntimeGetVersion  (12090 -> 12, 9)
RuntimeLib.driver_version(l) -> Version           // cudaDriverGetVersion   (13000 -> 13, 0)
RuntimeLib.error_string(l, code: u32) -> str      // cudaGetErrorString
RuntimeLib.error_name(l, code: u32) -> str        // cudaGetErrorName
RuntimeLib.device_count(l) -> u32                 // cudaGetDeviceCount
RuntimeLib.set_device(l, ordinal: i32) / current_device(l) -> i32
RuntimeLib.device_attribute(l, attr: i32, device: i32) -> i32       // cudaDeviceGetAttribute
RuntimeLib.device_synchronize(l)                  // cudaDeviceSynchronize
RuntimeLib.peek_last_error(l) -> u32 / last_error(l) -> u32        // cudaPeekAtLastError / cudaGetLastError
RuntimeLib.mem_info(l) -> MemInfo { free_bytes, total_bytes }       // cudaMemGetInfo
RuntimeLib.memcpy_raw(l, dst: u64, src: u64, count: u64, kind: i32) -> i32   // unchecked cudaMemcpy

linear RuntimeBuffer   // cudaMalloc / cudaFree; raw(b) -> u64 (device pointer), bytes(b)
RuntimeBuffer.alloc(l, bytes) -> RuntimeBuffer
RuntimeBuffer.free(l, move b)
RuntimeBuffer.copy_from_bytes(l, b, offset, src: [u8])            // cudaMemcpy H2D
RuntimeBuffer.copy_to_bytes(l, b, offset, mut dst: [u8])          // cudaMemcpy D2H
RuntimeBuffer.copy_from_device(l, dst, dst_off, src, src_off, bytes)   // cudaMemcpy D2D
RuntimeBuffer.fill(l, b, offset, value: u8, count: u64)           // cudaMemset
RuntimeBuffer.copy_from_bytes_async / copy_to_bytes_async / fill_async(..., stream: RuntimeStream)

linear RuntimeStream  // create(l), destroy(l, move s), synchronize(l, s), raw(s)
linear RuntimeEvent   // create(l), destroy(l, move e), record(l, e), record_on(l, e, stream),
                      // synchronize(l, e), elapsed_ms(l, start, end) -> f32
```

`RuntimeError`: `LibUnavailable | MissingSymbol { name } | Status { code: u32 }`. Constants:
`CUDA_ERROR_*` (`cudaError_t` codes), `MEMCPY_*` (kinds), `CUDA_DEV_ATTR_*` (attributes).
`error_string` / `error_name` / `peek_last_error` / `last_error` / `memcpy_raw` do not fail
(`needs { std.Unsafe, RuntimeCall }` or just `RuntimeCall`); everything checked is
`fails { RuntimeError }`.

Interop: `RuntimeBuffer.raw(b)` is the `u64` device pointer a `cuda` driver kernel takes
(`KernelParams.push_u64`, or `cuda.memory.DevicePtr.from_raw`).

## `cuda.blas` — cuBLAS 12.9 (M5)

`cublas64_12.dll` (from the `nvidia-cublas-cu12` 12.9.2.10 wheel, 102 MB, 747 exports; it loads
`cublasLt64_12.dll` from the same folder) — `BlasLib` linear loader + `BlasContext`
(`cublasHandle_t`), 21 exports resolved eagerly (`cuda.blas` namespace: `sys.blood` = loader +
sealed `BlasCall` ops + `BlasSymbols`; `dtype.blood` = the pure trait; `blas.blood` = wrappers):

```blood
pub enum BlasError { LibUnavailable | MissingSymbol { name } | NullHandle | Status { code: u32 } }
pub const CUBLAS_STATUS_SUCCESS = 0, CUBLAS_STATUS_INVALID_VALUE = 7, CUBLAS_STATUS_NOT_SUPPORTED = 15, …
pub const CUBLAS_OP_N = 0, CUBLAS_OP_T = 1, CUBLAS_OP_C = 2
pub const CUBLAS_POINTER_MODE_HOST = 0, CUBLAS_POINTER_MODE_DEVICE = 1
pub const CUDA_R_32F = 0, CUDA_R_64F = 1, CUDA_C_32F = 4, CUDA_C_64F = 5

/// Pure trait (no needs/fails): cudaDataType_t code, element size, and scalar conversion.
pub trait BlasDatatype { fn dtype() -> i32; fn elem_bytes() -> u64; fn to_f64(v: Self) -> f64; fn from_f64(x: f64) -> Self }
impl BlasDatatype for f32 / f64

linear BlasLib      // open() / open_path(dll: CStr) / close(move l); BlasLib.status_string(l, code: u32) -> str
linear BlasContext  // create(l), destroy(l, move c), version(l, c) -> i32 (cublasGetVersion_v2 -> 120902),
                    // set_stream(l, c, stream: cuda.stream.StreamRef), stream_raw(l, c) -> u64 (cublasGetStream_v2),
                    // set_pointer_mode(l, c, mode: i32)

/// Routines — generic over T: BlasDatatype, dispatch on T.dtype() with a match.
pub fn gemm<T>(l, c, transa: i32, transb: i32, m: u64, n: u64, k: u64, alpha: T,
               a: DevicePtr, lda: u64, b: DevicePtr, ldb: u64, beta: T, c_out: DevicePtr, ldc: u64)
pub fn gemm_strided_batched<T>(l, c, transa, transb, m, n, k, alpha, a, lda, stride_a: i64,
               b, ldb, stride_b: i64, beta, c_out, ldc, stride_c: i64, batch: u64)
pub fn dot<T>(l, c, n: u64, x: DevicePtr, incx: i32, y: DevicePtr, incy: i32) -> T
pub fn axpy<T>(l, c, n: u64, alpha: T, x: DevicePtr, incx: i32, y: DevicePtr, incy: i32)
pub fn nrm2<T>(l, c, n: u64, x: DevicePtr, incx: i32) -> T
pub fn iamax<T>(l, c, n: u64, x: DevicePtr, incx: i32) -> i32            // 1-based
pub fn scal<T>(l, c, n: u64, alpha: T, x: DevicePtr, incx: i32)
```

- Column-major, cuBLAS conventions: `a` is `m×k` with `lda`, `b` `k×n` with `ldb`, `c` `m×n`
  with `ldc` (dimensions of the *stored* matrices). Scalars (`alpha`, `beta`) are passed as
  one-element host slices; the wrappers assume `CUBLAS_POINTER_MODE_HOST` (the default).
- The export names are the `_v2` ones (`cublasSgemm_v2`, `cublasSdot_v2`, `cublasSaxpy_v2`,
  `cublasSnrm2_v2`, `cublasIsamax_v2`, `cublasSscal_v2`, …) **except** the strided-batched pair,
  which is exported without a suffix (`cublasSgemmStridedBatched`, `cublasDgemmStridedBatched`);
  `cublasLt64_12.dll` is not wrapped yet.
- Device pointers are `cuda.memory.DevicePtr` (a `RuntimeBuffer.raw` `u64` converts with
  `DevicePtr.from_raw`); `set_stream` takes a `cuda.stream.StreamRef`.

## `cuda.fft` — cuFFT 11.4.1 (M6, optional)

`cufft64_11.dll` (from `nvidia-cufft-cu12` 11.4.1.4, 287 MB, 59 exports) — `FftLib` linear loader
+ `FftPlan` (`cufftHandle`) with 8 exports (`cuda.fft` namespace: `sys.blood`, `fft.blood`):

```blood
pub enum FftError { LibUnavailable | MissingSymbol { name } | NullHandle | Status { code: u32 } }
pub const CUFFT_C2C = 0x29, CUFFT_R2C = 0x2a, CUFFT_C2R = 0x2c, CUFFT_Z2Z = 0x69, CUFFT_D2Z = 0x6a, CUFFT_Z2D = 0x6c
pub const CUFFT_FORWARD = -1, CUFFT_INVERSE = 1
pub const CUFFT_SUCCESS = 0, CUFFT_INVALID_PLAN = 1, CUFFT_INVALID_TYPE = 3, CUFFT_INVALID_SIZE = 8, … (cufftResult)

linear FftLib   // open() / open_path(dll: CStr) / close(move l)
FftLib.version(l) -> i32                      // cufftGetVersion (11.4.1 -> 11401)
FftLib.plan_1d(l, size: u64, kind: i32, batch: u64) -> FftPlan     // cufftPlan1d

linear FftPlan  // kind(p) -> i32, size(p) -> u64, batch(p) -> u64
FftPlan.exec(l, p, input: DevicePtr, output: DevicePtr, direction: i32)   // dispatches on p.kind:
                // C2C -> cufftExecC2C, Z2Z -> cufftExecZ2Z, R2C -> cufftExecR2C, C2R -> cufftExecC2R
FftPlan.set_stream(l, p, stream: cuda.stream.StreamRef)   // cufftSetStream
FftPlan.destroy(l, move p)                                 // cufftDestroy
```

- Buffers are `cuda.memory.DevicePtr`; complex data is interleaved `(re, im)` pairs (`2n`
  `f32`/`f64` elements for n complex points), R2C writes `n/2 + 1` complex bins. cuFFT does not
  normalise: an inverse after a forward returns `n·x`.
- Only 1-D plans (`cufftPlan1d`, `batch` parameters supported via the argument) are wrapped;
  `cufftPlanMany`, `cufftXt*` and single-precision `f32`-real `R2C` are out of M6 scope except
  as listed above.

## `cuda.nvvm` — libNVVM 12.9 (M8)

`nvvm64_40_0.dll` (from `nvidia-cuda-nvcc-cu12` 12.9.86, 53.9 MB) — `NvvmLib` linear loader +
`Program` (`nvvmProgram`) with 11 exports (`cuda.nvvm` namespace: `sys.blood`, `nvvm.blood`):

```blood
pub enum NvvmError { LibUnavailable | MissingSymbol { name } | NullProgram | InvalidArgument |
                     CompileFailed { log } | Status { code: u32 } }
pub const NVVM_SUCCESS = 0, NVVM_ERROR_IR_VERSION_MISMATCH = 3, NVVM_ERROR_INVALID_OPTION = 7,
          NVVM_ERROR_COMPILATION = 9, … (nvvmResult)

linear NvvmLib   // open() / open_path(dll: CStr) / close(move l)
NvvmLib.version(l) -> Version { major, minor }               // nvvmVersion (12.9 -> 2.0)
NvvmLib.ir_version(l) -> IrVersion { major_ir, minor_ir, major_dbg, minor_dbg }  // 2.0 / 3.2
NvvmLib.program(l) -> Program                                // nvvmCreateProgram
NvvmLib.compile_to_ptx(l, ir: str, name: CStr, options: [CStr]) -> str   // one-shot: program + add + compile + ptx

linear Program   // add_module(l, p, ir: str, name: CStr), verify(l, p, options: [CStr]),
                 // compile(l, p, options: [CStr])   (NVVM_ERROR_COMPILATION 9 -> CompileFailed { log }),
                 // ptx(l, p) -> str, log(l, p) -> str, destroy(l, move p)
```

- Options are passed as `c"-opt=3"`, `c"-arch=compute_61"` (`compute_99` → `Status { 7 }`).
- NVVM IR 2.0 requirements (libNVVM 12.9): `!nvvmir.version = !{!0}` /
  `!0 = !{i32 2, i32 0, i32 3, i32 2}`, and for a launchable kernel
  `!nvvm.annotations = !{!1}` / `!1 = !{void (float*, float*, i32)* @f, !"kernel", i32 1}`
  (without it the output is a `.visible .func`, not `.entry`). Typed pointers (LLVM 7 dialect).
- `libdevice.10.bc` ships beside the DLL (`cuda-libs\nvvm-12.9\libdevice\`); no `libdevice`
  linking wrapper yet — a module that calls `__nv_*` functions must add it via
  `nvvmAddModuleToProgram` itself (out of M8 scope).

## Other packages (brief)

| Package | Public surface |
|---|---|
| `cuda.runtime` | own `RuntimeLib` handle over `cudart64_12.dll`; `RuntimeError { code: u32 }`; device/stream/event/memory (`cudaMalloc`/`cudaMemcpy`/`cudaFree`), `cudaGetErrorString`, `cudaPeekAtLastError` |
| `cuda.ptx` | `cuda.ptx.lexer.tokenize(str) -> Tokens`, `cuda.ptx.types` (PTX types, registers, instructions), `cuda.ptx.parser` — pure Blood, no DLL, no `ffi` |
| `cuda.nvrtc` | `NvrtcLib` handle over `nvrtc64_120_0.dll` (CUDA 12.9 NVRTC — the only one that can still target `sm_61`); `compile_to_ptx(lib, src: str, opts: [CompileOption]) -> Compiled fails { NvrtcError }`, `compile_to_cubin`, `log()` |
| `cuda.nvptx` | **deferred** — nvPTXCompiler ships as a static `.lib` only on Windows (no DLL); cannot be runtime-loaded. Needs a Toolkit link exception if ever wanted (`docs/decisions/0007`) |
| `cuda.optix` | `OptixLib` over `nvoptix_7_host.dll` (OptiX 7.x/8.x host API); `OptixDeviceContext`, pipeline, SBT, launch. Pascal status: OptiX 7.1/8.1 documents Maxwell+ (sm_50+), OptiX 9.1 officially Turing+; RT-core features unavailable on GTX 1060 |
