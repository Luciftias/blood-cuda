# ADR 0006 — Driver handle threaded through the API; `@indirect` ops generated per symbol

- **Status:** Accepted (pre-implementation), 2026-12-31 — from the red-team/contrarian review
- **Supersedes:** the "one op per signature shape" + "caller holds a `Driver` that nobody passes"
  parts of [ADR 0001](0001-runtime-symbol-loading.md)

## Context

Two holes in the first draft, found in review:

1. **No state without globals.** Blood has no mutable globals, and the FFI guide forbids them. The
   docs said "loader and symbol state live in the `Driver` value the caller holds", but the API
   sketch had `init()`, `Device.count()`, `Context.create(device)` — none of them took a `Driver`.
   `std.hot` boxes do not solve it either (thread-pinned; `try_with_box*` closures cannot reach a
   service). The only things that bridge the gap are an explicit handle parameter or a `service`.
2. **Signature shapes hide ABI drift.** A hand-written table of `@indirect` ops named by shape
   (`i32_u64`, `i32_mut_u64`, ...) cannot catch that a *versioned export changes its signature*,
   not just its name: `cuCtxCreate_v4(CUcontext*, CUctxCreateParams*, unsigned, CUdevice)` takes
   four arguments (probe-verified), `cuMemAdvise_v2(..., CUmemLocation)` and
   `cuMemPrefetchAsync_v2(..., CUmemLocation, unsigned flags, CUstream)` take a struct by value
   and an extra flag. Typing `Context.create(device)` against a 3-arg shape would silently
   corrupt the stack.

## Decision

1. **`Driver` is a linear handle and the first parameter of every driver call.**

   ```blood
   linear struct Driver { priv hmod: u64, priv syms: Symbols }
   pub fn Driver.open() -> Driver fails { Error }
   pub fn init(d: Driver) -> () fails { Error }
   pub fn Device.count(d: Driver) -> u64 fails { Error }
   pub fn Context.create(d: Driver, device: Device) -> Context fails { Error }
   // … close(d, move x), free(d, move b), launch(d, …)
   ```

   `Driver.close(move d)` is the only destructor (`FreeLibrary`); a copied handle cannot
   double-free because `Driver` is not `Copy`. `Driver.resolve(d, name)` does an ad-hoc
   `GetProcAddress` without caching for symbols outside the generated table.

2. **`Symbols` is a generated `@derive(Copy)` struct** with one `u64` field per symbol in the
   package's symbol set (114 for the cust core, from
   [reference/cust-driver-symbols.md](../reference/cust-driver-symbols.md)). `Driver.open` resolves
   every field eagerly; any zero → `Error.MissingSymbol { name }` before a `Driver` is returned.
   No mutable table, no lazy cache, no global.

3. **One typed `@indirect` op per driver symbol**, not per shape, generated from `cuda.h` 13.x:

   ```blood
   @indirect priv fn cuMemAlloc_v2(fp: u64, mut dptr: u64, bytes: u64) -> i32;
   @indirect priv fn cuCtxCreate_v4(fp: u64, mut ctx: u64, params: u64, flags: u32, dev: i32) -> i32;
   @indirect priv fn cuMemPrefetchAsync_v2(fp: u64, dptr: u64, bytes: u64, loc: CUmemLocation, flags: u32, stream: u64) -> i32;
   ```

   The generated file (`cuda/sys_gen.blood`) holds the `CuCall` service ops, the `Symbols` struct,
   the `CU_*` constants and the `@repr(C)` structs, with a header naming the `cuda.h` version and
   SHA-256 it was generated from.

4. **How the generator runs.** A small Blood program under `tools/gen_cuda_bindings/` (pure Blood,
   `caps: [.Fs]`) parses `cuda.h` 13.x (function prototypes, enums, typedefs, structs it is told
   to emit) and writes `cuda/sys_gen.blood`. Output is **checked in**; a re-run must produce an
   empty diff (`blood run tools.gen_cuda_bindings -- --check`). No Python, no build.rs, no crate
   dependency. Until the generator exists (M0), the M1 symbol set is transcribed by hand **and**
   every wrapper has a live test — the generator replaces the transcription in M1.
   `cuda.h` 13.x is vendored under `reference/cuda-13/` (untracked, not compiled) as the input.

5. **Out-parameters use `mut x: T` on the op** (`mut dptr: u64`, `mut count: i32`), which the FFI
   guide defines as a non-null `T*` to a stack copy; the wrapper reads the value back. No
   `std.Unsafe`, no hand-built addresses. `std.Unsafe` remains only for (a) reading
   driver-returned `const char*` text and (b) the `KernelParams` arena writes of ADR 0008.
   *(verify the `mut` scalar form on `@indirect` ops in the M0 spike — it is documented for
   imports/`@export`; if `@indirect` rejects it, fall back to `u64` out-addresses under
   `std.Unsafe`.)*

6. **`needs` / `provide` contract = `pkg/jni`.** Every wrapper that reaches the driver carries
   `needs { cuda.sys.CuCall }` (plus `std.Unsafe` where text or arenas are read/written). The
   consumer root provides `provide { std.Unsafe, cuda.sys.CuCall, cuda.sys.WinKernel } { … }` and
   opts in with `Dep { name: "cuda", allow_ffi: true }`. Wrappers cannot `provide` internally
   (provides are only legal at a root). This is documented, not pretended away.

## As built (2026-12-31): a correction the compiler forced

`@indirect` ops are **sealed to their declaring namespace**, not just to the package: calling
`CuCall.cuMemAlloc_v2` from `cuda.device` is rejected (`sealed_field_write`). Fix used in M1:
`cuda/sys_gen.blood` emits, next to the service, one `pub fn cuXxx(d: Driver, …) -> i32 needs
{ CuCall }` raw helper per op **inside `namespace cuda.sys`**; other modules call
`cuda.sys.cuDeviceGetCount(d, mut count)`. `Symbols` lost `@derive(Copy)` (672 B lint) — `Driver`
owns it, wrappers borrow one field. `priv` functions are namespace-private, so
`Function.from_raw` is `pub` (documented as advanced). Details in
[milestones.md § M1 as-built notes](../milestones.md#m1-as-built-notes-2026-12-31).

## Consequences

**Positive**

- Compile-time prototypes match `cuda.h` exactly per symbol; versioned-signature drift becomes a
  generator diff, not a stack corruption.
- The 3-arg `cuCtxCreate_v2` vs 4-arg `cuCtxCreate_v4` distinction is now visible in the type
  (`Context.create` vs `cuda.context.legacy`).
- No globals, no lazy caches; `Driver` ownership is linear and testable.
- The generator is the one place that knows `cuda.h` layout rules; all 114+ symbols stay honest.

**Negative / costs**

- Every public call takes an extra `d: Driver` argument (the cost of no globals). Verbose but
  explicit; a future `cuda.Cuda` *service* + `Live`/`Sim` layer can hide it (see
  [architecture.md §12](../architecture.md#12-open-design-questions-from-the-review)).
- The generator is real work (a `cuda.h` parser in Blood) and must be right; the M1 hand-written
  table is a fallback month-one path.
- `Symbols` with ~114 `u64` fields is a large `@derive(Copy)` struct (≈ 1 KiB); copying it into
  every call is measurable. Mitigation: pass `d: Driver` by borrow (no copy) and read fields from
  `d`; only the generated accessor copies the one address it needs.

## Alternatives considered

| Alternative | Why not |
|---|---|
| Global `std.hot` box for the symbol table | Forbidden by the FFI guide for this use; thread-pinned; closures used by `try_with_box*` cannot `needs` a service; the docs' "no mutable globals" invariant would be a lie |
| `service Cuda` with `Live` and `Sim` providers | A bigger redesign (every wrapper becomes a service method, plus a simulator that implements CUDA memory/modules). Kept as a possible layer on top ([architecture.md §12](../architecture.md#12-open-design-questions-from-the-review)); not the M1 shape |
| One op per signature shape (first draft) | Cannot express `cuCtxCreate_v4`, `CUmemLocation` by value, or `cuMemPrefetchAsync_v2`'s extra arg; already wrong for 3 of the 114 functions |
| Hand-written per-symbol ops forever | 114 ops × 5 lines plus constants and structs by hand is where wrong constants come from; generator output is reviewable and diffable |

## References

- probe: [reference/probes/2026-12-31-ptx-jit-launch.md](../reference/probes/2026-12-31-ptx-jit-launch.md)
  (v4 arity, `cuMemAllocAsync` on stream 0)
- Blood `pkg/jni/README.md` (wrappers need `std.Unsafe` + service; roots provide)
- Blood `docs/guide/ffi.md` (`mut x: T` out-params, `@indirect`, `ffi.symbols`)
- [docs/abi.md §3](../abi.md#3-symbol-resolution), [docs/porting-map.md](../porting-map.md)
