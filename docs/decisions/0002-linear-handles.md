# ADR 0002 — Linear handles with explicit `close`/`free`, no RAII `Drop`

- **Status:** Accepted (pre-implementation), 2026-12-31 — **provisional**: a review proposed a
  single `linear struct CudaScope` (one owner, copyable `BufferRef` tokens) as an alternative; run
  the "add" test both ways in M1 before treating this as final
  ([architecture.md §12](../architecture.md#12-open-design-questions-from-the-review))
- **Supersedes:** none

## Context

Rust's `cust` releases CUDA resources in `Drop` (`impl Drop for Context`, `Module`, `Stream`,
`Event`, `DeviceBuffer`, ...), with `DropResult<T>` for a failing drop. Blood has no destructors:
there is no `Drop`, and `linear` types are checked so that each value is **consumed exactly once**
(`linear_not_consumed`). `defer` / `errdefer` unwind in reverse order on structured exits.

CUDA resources — contexts, modules, streams, events, buffers, linkers, graphs, texture objects —
must be released exactly once, and releasing them after the driver is gone or twice is an error.

## Decision

1. Every owning CUDA handle is a `linear struct` (`Context`, `PrimaryCtx`, `Module`, `Stream`,
   `Event`, `DeviceBuffer<T>`, `DeviceBox<T>`, `LockedBuffer<T>`, `UnifiedBuffer<T>`, `Linker`,
   `Graph`, `TextureObject`, `SurfaceObject`, `Array`).
2. The destructor is an ordinary function taking `move x: Self` and returning `() fails { Error }`:
   `close` for driver objects, `free` for memory, `release` for `PrimaryCtx`.
3. Non-owning views are `@derive(Copy)` tokens with no destructor: `Device`, `Function`,
   `StreamRef`, `ContextRef`, `DevicePtr`, `UnifiedPtr`.
4. `Function` (and `DevicePtr` from `Module.global`) borrows its `Module` **by convention**; Blood
   has no lifetimes. The module docs say the module must outlive them, and the driver reports
   `CUDA_ERROR_INVALID_HANDLE` if it is used after unload.
5. Callers use `defer buf.free(d, move buf)` for early exits (Blood needs the explicit `move`);
   the compiler enforces single consumption. `defer f(move x)?` propagates a failing close, a plain
   `defer` ignores the result — examples show which one they use.

## Consequences

**Positive**

- Leaks and double-frees of CUDA resources become compile-time errors (`linear_not_consumed` for a
  leak, "use after move/consume" for a double free) — strictly stronger than Rust's runtime `Drop`
  for both cases.
- No hidden destructor calls: close failures are visible (`fails { Error }`) instead of being
  swallowed in `Drop` (`DropResult`).
- Ordering is explicit at the call site (`defer` order is reverse of declaration).

**Negative / costs**

- Verbose compared with `Drop`: every handle needs `defer ctx.close(d, move ctx)` at creation,
  and the fallible close has nowhere to report its error unless written `defer …?`.
- `Option<linear T>` needs `move`/matching care (e.g. `if x is .Some(v)` borrows unless `move x`).
  Collections of linear handles require `Vec.new_linear`/`push_linear`/`drain_with`.
- A leaked handle is a compile error, which can be inconvenient in tests or examples that
  intentionally leak (e.g. to keep a handle alive past a scope): use `Option` + `take` or restructure.
- `Function` validity is a documented invariant, not a type check — the one weak point.

## Alternatives considered

| Alternative | Why not |
|---|---|
| Copyable `u64` handles + manual close functions | Nothing stops a double close or a forgotten close; loses the main safety advantage of Blood |
| A generic `Scoped<T>` with `defer` inside | Still explicit; adds an abstraction without removing the `defer` |
| Keep handles alive until process exit | Not acceptable for buffers (GPU memory) and modules |

## References

- Blood `docs/guide/ownership.md` — `linear`, `linear_not_consumed`, `defer`/`errdefer`, `Option<linear T>`
- Blood `docs/guide/ffi.md` — handles as `@repr(transparent)` structs, `NULL` traps, `Option<H>`
- [docs/architecture.md §5](../architecture.md#5-ownership-model) — the handle table
