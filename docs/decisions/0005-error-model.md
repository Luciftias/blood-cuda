# ADR 0005 — Error model: one `Error` enum per package, raw codes preserved

- **Status:** Accepted (pre-implementation), 2026-12-31
- **Supersedes:** none

## Context

`cust` has `CudaError` — a `#[non_exhaustive]` enum with one variant per `CUresult` code (59 of
them, values 1–999) plus two cust-only variants — and `CudaResult<T> = Result<T, CudaError>`.
Every CUDA call returns a `CUresult`; even calls with no normal failure mode can report an error
from earlier asynchronous work.

Blood functions declare their error set: `fn f(...) -> T fails { E }`, and call sites use `?`,
`??` or `catch`. The FFI guide also warns that `cuGetErrorString` needs a `const char**`
out-parameter, which means the error type cannot hold a borrowed driver string.

Newer drivers add `CUresult` codes that cust's 59-entry enum does not know (the enum is not
exhaustive — newer codes live in the gaps below 999 and beyond it). A closed enum mirroring only
the codes cust knows would misreport them as "unknown".

## Decision

`cuda.error` (and the equivalent enum in every package):

```blood
@derive(Eq)                    // NOT Copy: the str fields own their bytes
pub enum Error {
    DriverUnavailable          // DLL not found / LoadLibraryExA returned 0
    MissingSymbol { name: str }
    InvalidArgument            // wrapper-level check failed
    NullHandle { what: str }
    Cuda { code: u32 }         // non-zero CUresult, raw code preserved
}
```

1. `0` → success. Any other `i32` → `Error.Cuda { code }`. Codes outside the known table are still
   reported verbatim, never remapped to `UnknownError`-style guesses at the error level.
2. `cuda.error.CuResult` is a typed enum for the known codes (same names and values as
   `cust::error::CudaError`, minus the cust-only boundary codes;
   [reference/curesult-codes.md](../reference/curesult-codes.md)) with
   `Error.result_code(e) -> Option<CuResult>` for matching.
3. `Show`/message text: `cuGetErrorName` for the symbolic name, `cuGetErrorString` for the driver's
   sentence, copied into an owned `str`; if those calls fail, fall back to `"CUDA error <code>"`.
4. Documented exceptions where a non-zero `CUresult` is not an error:
   `CUDA_ERROR_NOT_READY` from `cuEventQuery` → `EventStatus.NotReady`.
5. Every other package defines its own enum with the same shape
   (`BlasError { code: u32 }` over `cublasStatus_t`, `CudnnError { code: u32 }` over
   `cudnnStatus_t`, `NvrtcError`, `NvvmError`, `NvptxError`, `OptixError`).
6. Boundary errors never reach CUDA; CUDA-side errors are passed through. Asynchronous errors are
   not attributed to the call that reports them (the driver does not say).

## Consequences

**Positive**

- New driver codes are reported exactly, without a wrapper change.
- One error type per package → `fails { cuda.Error }` is short and uniform at every call site.
- Typed matching stays available for codes the wrapper logic cares about (`NotReady`,
  `OutOfMemory`, `InvalidContext`, `NotFound`).
- No borrowed driver strings; the error value is standalone.

**Negative / costs**

- Losing `#[non_exhaustive]`-style enum exhaustiveness at the error level: callers that want to
  match must convert to `CuResult` via `result_code` and handle `None` (unknown/newer codes).
- `fails { E }` is a single error type per function, so a function that can fail both at the
  boundary and in the driver must share one enum (as above).
- `Error` is not `Copy` (Blood `str` is an owned 24-byte buffer, not a scalar), so an error value
  passed around is moved or borrowed; `CuResult` and the numeric codes are the cheap values.
- Message text from `cuGetErrorString` is an owned `str` built when `Show` runs (an allocation at
  display time, not at error time).

## Alternatives considered

| Alternative | Why not |
|---|---|
| Closed enum, one variant per CUresult, non-exhaustive | Blood has no `#[non_exhaustive]`; newer driver codes would need code changes |
| `Error.Cuda { code, name: str, message: str }` | Holding driver-returned text requires a copy at error time; most callers only match the code; message helper covers display |
| Panic/trap on unexpected codes | A GPU error is not a programming bug; `fails` is the idiomatic Blood mechanism |
| `Result<T, E>` return types | Blood's `fails { E }` composes with `?`/`catch`; return-type results are reserved for stored outcomes (`cust` has none) |

## References

- `rust-cuda-main/crates/cust/src/error.rs` — `CudaError`, `ToResult`, `Display`
- Blood `docs/guide/effects.md`, `skills/blood/SKILL.md` — `fails`, `?`, `catch`
- [docs/architecture.md §6](../architecture.md#6-error-model), [reference/curesult-codes.md](../reference/curesult-codes.md)
