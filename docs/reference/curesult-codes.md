# `CUresult` codes mirrored from `cust::error::CudaError`

Source: `rust-cuda-main/crates/cust/src/error.rs` (generated 2026-12-31). Each variant corresponds to the
`CUDA_ERROR_*` code of the same value in `cuda.h`; `CUDA_SUCCESS` (0) is not listed.
Values `100_100` and `100_101` are cust-only boundary errors, not CUDA codes.

| # | `cuda.Error` variant | value |
|---|---|---|
| 1 | `InvalidValue` | `1` |
| 2 | `OutOfMemory` | `2` |
| 3 | `NotInitialized` | `3` |
| 4 | `Deinitialized` | `4` |
| 5 | `ProfilerDisabled` | `5` |
| 6 | `ProfilerNotInitialized` | `6` |
| 7 | `ProfilerAlreadyStarted` | `7` |
| 8 | `ProfilerAlreadyStopped` | `8` |
| 9 | `NoDevice` | `100` |
| 10 | `InvalidDevice` | `101` |
| 11 | `InvalidImage` | `200` |
| 12 | `InvalidContext` | `201` |
| 13 | `ContextAlreadyCurrent` | `202` |
| 14 | `MapFailed` | `205` |
| 15 | `UnmapFailed` | `206` |
| 16 | `ArrayIsMapped` | `207` |
| 17 | `AlreadyMapped` | `208` |
| 18 | `NoBinaryForGpu` | `209` |
| 19 | `AlreadyAcquired` | `210` |
| 20 | `NotMapped` | `211` |
| 21 | `NotMappedAsArray` | `212` |
| 22 | `NotMappedAsPointer` | `213` |
| 23 | `EccUncorrectable` | `214` |
| 24 | `UnsupportedLimit` | `215` |
| 25 | `ContextAlreadyInUse` | `216` |
| 26 | `PeerAccessUnsupported` | `217` |
| 27 | `InvalidPtx` | `218` |
| 28 | `InvalidGraphicsContext` | `219` |
| 29 | `NvlinkUncorrectable` | `220` |
| 30 | `UnsupportedPtxVersion` | `222` |
| 31 | `InvalidSource` | `300` |
| 32 | `FileNotFound` | `301` |
| 33 | `SharedObjectSymbolNotFound` | `302` |
| 34 | `SharedObjectInitFailed` | `303` |
| 35 | `OperatingSystemError` | `304` |
| 36 | `InvalidHandle` | `400` |
| 37 | `NotFound` | `500` |
| 38 | `NotReady` | `600` |
| 39 | `IllegalAddress` | `700` |
| 40 | `LaunchOutOfResources` | `701` |
| 41 | `LaunchTimeout` | `702` |
| 42 | `LaunchIncompatibleTexturing` | `703` |
| 43 | `PeerAccessAlreadyEnabled` | `704` |
| 44 | `PeerAccessNotEnabled` | `705` |
| 45 | `PrimaryContextActive` | `708` |
| 46 | `ContextIsDestroyed` | `709` |
| 47 | `AssertError` | `710` |
| 48 | `TooManyPeers` | `711` |
| 49 | `HostMemoryAlreadyRegistered` | `712` |
| 50 | `HostMemoryNotRegistered` | `713` |
| 51 | `HardwareStackError` | `714` |
| 52 | `IllegalInstruction` | `715` |
| 53 | `MisalignedAddress` | `716` |
| 54 | `InvalidAddressSpace` | `717` |
| 55 | `InvalidProgramCounter` | `718` |
| 56 | `LaunchFailed` | `719` |
| 57 | `NotPermitted` | `800` |
| 58 | `NotSupported` | `801` |
| 59 | `UnknownError` | `999` |
| 60 | `InvalidMemoryAllocation` | `100100` |
| 61 | `OptixError` | `100101` |
