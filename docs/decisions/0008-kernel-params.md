# ADR 0008 — `KernelParams`: launching without an address-of operator

- **Status:** Accepted — implemented and confirmed by the M0/M1 spike, 2026-12-31
- **Supersedes:** the `Vec<u8>`-arena + `Vec<u64>`-pointers design in
  [architecture.md §7](../architecture.md#7-kernel-launch-and-kernelparams)
- **Spike results (M0/M1):** S1 ✅ `@indirect` ops accept `mut out: T` (`cuDriverGetVersion`,
  `cuDeviceTotalMem_v2`, `cuMemAlloc_v2`, … all return values through `mut` out-params);
  S2 ❌ no address-of for locals/slices found in 0.0.28 (a `memset`-returns-dst trick on a `[u8]`
  slice works but stays a hack); S3 ✅ `cuMemAllocHost_v2` arena + `MutPtr.write` + `Vec<u64>`
  pointer list launches the `sum` kernel end-to-end (`sum_tests.blood`); S4 not needed.

## Context

`cuLaunchKernel` takes `void** kernelParams`: an array whose i-th entry is a **host address** of the
i-th argument value, or `void** extra` with a `CU_LAUNCH_PARAM_BUFFER_POINTER` pair pointing at a
packed argument buffer. Either way the wrapper must produce real host addresses.

Blood v0.0.28 offers no address-of operator for a local or a slice element outside `std`'s private
intrinsics (`std/bytes.blood` uses `priv fn … = @intrinsic("rt_slice_ptr")`); `std.ffi.Ptr` has
`from_raw` (needs an address you do not have), `read`/`write`/`add`. The FFI guide's `mut x: T`
out-parameter passes a pointer to a stack copy for *a scalar argument of a call* — it does not
hand you that pointer back. So the first-draft design ("`Vec<u8>` arena; build a `Vec<u64>` of
pointer addresses") cannot be written in safe Blood as specified.

## Decision (provisional)

The **pinned-host-arena** design, which needs no address-of:

1. `KernelParams.new(d)` allocates a small pinned host buffer with `cuMemAllocHost_v2` (or
   `cuMemAllocManaged`), whose **address is returned as a `u64` by CUDA**.
2. `push<T: DeviceCopy>(d, mut p, move value: T)` copies the bytes of `value` into the next slot
   of that arena. Writing host memory through a known `u64` uses `std.ffi.MutPtr.from_raw` +
   `write` under `std.Unsafe` **inside `cuda.sys` only** (the arena lives behind a `cuda.sys`
   type; the public API of `KernelParams` never hands out `MutPtr`).
3. At the end, the arena's **first** region is the `void**` array: entry i = arena address of
   slot i (computed as `base + offset`); `cuLaunchKernel` is called with `kernelParams =
   base + ptrs_offset` (a plain `u64` argument on the op).
4. `KernelParams.close(d, move p)` frees the pinned buffer (`cuMemFreeHost`). Because it owns a
   driver allocation, `KernelParams` is `linear`.

`extra` encoding (packed buffer + `CU_LAUNCH_PARAM_BUFFER_POINTER/SIZE`) is the same trick with the
buffer address known; not needed for M1 because `kernelParams` works.

## The M0 spike (before any wrapper code)

One test package, ten minutes, answers which of these is true:

| # | Question | If yes |
|---|---|---|
| S1 | Does an `@indirect` op accept `mut out: u64` / `mut out: i32` (and `mut out: CUmemLocation`) and write back? | Out-params need no `std.Unsafe` at all (ADR 0006 §5) |
| S2 | Can Blood take the address of a local/slice element at all (any std API, `std.Enable`/intrinsics) without a C shim? | `KernelParams` can be a plain `Vec<u8>` + `Vec<u64>` (not linear), design becomes simpler |
| S3 | Does `cuMemAllocHost_v2` + `MutPtr.write` + `cuLaunchKernel(base + ptrs_off)` launch the `sum` kernel correctly? | The provisional design is confirmed; M1 builds on it |
| S4 | (if S3 fails) does `cuLaunchKernel` with `extra` = `[BUFFER_POINTER, base+data_off, BUFFER_SIZE, n, END]` in the same arena work? | Fallback path |

If S1–S4 all fail, the fallback is a **small C shim** (`fn blood_launch_packed(f, gx…, n, args,
sizes)`) compiled through `Ffi.Link.c_sources` — a documented exception to "no C sources"
requiring its own ADR.

## Consequences

**Positive**

- A design that provably can be written in Blood today (known `u64` base address, `MutPtr.write`
  inside the boundary).
- Same arena serves `push<T>` for primitives and `@repr(C)` structs, `push_device_ptr`, and the
  `void**` table; no varargs.
- Exactly one place touches `std.Unsafe` for argument marshalling.

**Negative / costs**

- One pinned allocation per launch-parameter set; tiny (hundreds of bytes) but a CUDA call extra.
  Reuse: `KernelParams.reset()` for the common loop case, or pool inside the caller.
- `KernelParams` is linear (owns pinned memory).
- `std.Unsafe` is now in `cuda.sys` for arena writes as well as string reads — the "Unsafe only in
  sys" rule still holds, but the boundary is wider than the first draft claimed.
- If S3/S4 fail, a C shim exception is needed (cost: a C file, a link step, and the first crack in
  ADR 0001's "no C sources").

## Alternatives considered

| Alternative | Why not |
|---|---|
| `Vec<u8>` arena + `Vec<u64>` pointer array (first draft) | Needs address-of; cannot be written in Blood v0.0.28 as far as the review could tell |
| `extra` with `CU_LAUNCH_PARAM_BUFFER_POINTER` only | Same problem: the pointer *value* must be known to build the option array — unless the buffer address is known (arena), which is the same trick |
| `cuLaunchKernelEx` / `CUlaunchAttribute` config | Bigger struct, same `void**` problem; also not needed for M1 |
| A C shim by default | Violates "no C sources" before we know the arena path fails |

## References

- [reference/probes/2026-12-31-ptx-jit-launch.md](../reference/probes/2026-12-31-ptx-jit-launch.md)
  — ctypes probe showing `kernelParams = [&dx, &dy, &dout, &cnt]` works against the real kernel
- Blood `std/ffi/ptr.blood` (`Ptr`/`MutPtr`, `from_raw`/`write`), `docs/guide/ffi.md`
- [docs/abi.md §6](../abi.md#6-kernel-launch-abi-culaunchkernel)
