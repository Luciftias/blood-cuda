<p align="center">
  <img src="docs/assets/banner.jpg" alt="Blood CUDA — Zero-Toolkit GPU Compute in Blood" width="100%" />
</p>

<h1 align="center">Blood CUDA</h1>

<p align="center">
  <strong>Zero-toolkit NVIDIA CUDA host bindings and compute libraries in <a href="https://blood-lang.org">Blood</a></strong><br/>
  CUDA Driver API &middot; CUDA Runtime &middot; cuBLAS &middot; cuFFT &middot; NVRTC &middot; libNVVM &middot; Pure-Blood PTX Lexer
</p>

<p align="center">
  <a href="https://luciftias.github.io/blood-cuda/"><img src="https://img.shields.io/badge/interactive_site-luciftias.github.io%2Fblood--cuda-E11D48?style=flat-square&labelColor=0F172A" alt="Interactive Site" /></a>
  <img src="https://img.shields.io/badge/release-v0.1.0-DC143C?style=flat-square&labelColor=0F172A" alt="Release v0.1.0" />
  <img src="https://img.shields.io/badge/language-Blood_v0.0.28-DC143C?style=flat-square&labelColor=0F172A" alt="Blood v0.0.28" />
  <img src="https://img.shields.io/badge/driver_ABI-CUDA_13.0_(nvcuda.dll)-76B900?style=flat-square&labelColor=0F172A" alt="CUDA Driver API 13.0" />
  <img src="https://img.shields.io/badge/compute_libs-CUDA_12.9_(sm__61%2B)-76B900?style=flat-square&labelColor=0F172A" alt="CUDA 12.9 Libraries" />
  <img src="https://img.shields.io/badge/blood_lint-0_findings-16A34A?style=flat-square&labelColor=0F172A" alt="0 Lint Findings" />
  <img src="https://img.shields.io/badge/license-MIT_%2F_Apache--2.0-475569?style=flat-square&labelColor=0F172A" alt="Dual License MIT or Apache-2.0" />
</p>

<p align="center">
  <a href="https://luciftias.github.io/blood-cuda/"><strong>Interactive Site &#8599;</strong></a> &middot;
  <a href="#1-overview">Overview</a> &middot;
  <a href="#2-telemetry--comparison">Telemetry &amp; Charts</a> &middot;
  <a href="#3-architecture--runtime-ffi-bridge">Architecture</a> &middot;
  <a href="#4-how-it-works-intuition--math">Design &amp; Math</a> &middot;
  <a href="#5-workspace-packages">Packages</a> &middot;
  <a href="#6-code-walkthroughs">Code</a> &middot;
  <a href="#7-runnable-examples--measured-results">Examples</a> &middot;
  <a href="#8-milestones--quickstart">Quickstart</a> &middot;
  <a href="#9-documentation--known-gaps">Docs &amp; Gaps</a> &middot;
  <a href="#10-license--disclaimer">License</a>
</p>

---

## 1. Overview

<img src="docs/assets/logo.jpg" alt="Blood CUDA Emblem" width="128" align="right" />

### The Short Version (Plain English)

Talking to an NVIDIA GPU usually means installing a multi-gigabyte C++ CUDA Toolkit, running `bindgen` or linking `cuda.lib`, and manually tracking GPU allocations where forgetting one `free()` leaks VRAM and freeing twice crashes the process.

**Blood CUDA takes a different approach:**

1. **Zero Toolkit Required to Build:** Instead of linking against CUDA at compile time, Blood CUDA opens the NVIDIA display driver already on Windows (`nvcuda.dll`) at run time. Projects build with only the Blood compiler and LLVM/MSVC linker, and fail cleanly with `Error.DriverUnavailable` on machines without a GPU.
2. **Compile-Time Resource Tracking:** Every owning GPU handle (buffers, streams, contexts, graphs, plans) is a Blood **`linear` type** — like a single physical key that cannot be copied and cannot be dropped unused. If any path forgets to call `free` or `close`, **the code does not compile**.

<br clear="right" />

### Technical Summary

**Blood CUDA** is a port of the [rust-cuda](https://github.com/Rust-GPU/rust-cuda) host ecosystem to [Blood](https://blood-lang.org) (`v0.0.28`), built with zero C sources, zero `bindgen`, zero `cuda.lib`, and zero mutable globals. Every library package declares `caps: []` and loads native symbols dynamically via `LoadLibraryExA`, `GetProcAddress`, and package-private `@indirect` ops.

The current Windows x64 build provides seven library packages and six examples. The last local run on a GTX 1060 with driver 582.66 and CUDA 12.9 libraries passed **64 tests** with the verdict cache disabled. **17** are portable tests. The other **47** include driver and DLL tests, including error paths. Blood counts a test that returns after printing `SKIP` as passed. See [how to reproduce the results](docs/testing.md).

### Safety and compatibility

Use `buf.ptr()` and `Module.function` to keep the owner borrowed. A copied pointer retains its remaining extent. Byte and typed copies check that extent before calling CUDA. Use `KernelParams.push_device_ptr` for device pointers. Direct and graph launches check argument counts and widths against the driver. Supply a known signature to `KernelParams.validate` for equal-width types. The [sum example](examples/add_kernel/main.blood) also uses a typed host function.

**Breaking changes since v0.1.0** include `DevicePtr.from_raw(addr, bytes)?`, consuming `free_pitched(d, move allocation)`, and `Graph.add_kernel_node(d, mut graph, ...)`. Raw callbacks and 2D descriptors require `std.Unsafe`. Raw addresses, kernel memory accesses and asynchronous completion remain the caller's responsibility. Synchronize before dropping storage. Blood v0.0.28 is pre-alpha. Linux GPU support and other GPU models remain unverified.

> [!NOTE]
> **What this is (and is not):** Blood CUDA is a **user-mode client wrapper** over NVIDIA's driver front-end (`nvcuda.dll`) and user-mode compute DLLs (`cudart`, `cublas`, `cufft`, `nvrtc`, `nvvm`). It is **not** a WDDM kernel-mode display driver, does not access PCIe BARs directly, and does not compile Blood code into GPU machine code — device kernels are written in PTX, CUDA C (`cuda.nvrtc`), or NVVM IR 2.0 (`cuda.nvvm`) ([ADR 0003](docs/decisions/0003-kernel-authoring.md)).

---

## 2. Telemetry & Comparison

<p align="center">
  <img src="docs/assets/telemetry-charts.svg" alt="Figure 1 — Blood CUDA Telemetry, Symbol Coverage, and IEEE-754 Verification" width="100%" />
</p>

**What Figure 1 Shows:**
- **Panel A** shows the v0.1.0 source distribution and test totals, including portable tests.
- **Panel B** compares the 131 driver exports resolved in v0.1.0 with the 114 names referenced by `cust`. These counts measure API names only. They cannot establish behavioral parity, safety or test coverage.
- **Panel C (Bottom-Right):** Numerical tests compare GPU results against 64-bit CPU references. Elementwise kernels and exact-integer $64 \times 64$ `f32` matrix multiplication match with `0.0` difference; the 16-point `f32` FFT matches within $9.596 \times 10^{-7}$ (right at the $16 \cdot 2^{-24} \approx 9.537 \times 10^{-7}$ binary32 rounding scale).

### How Blood CUDA Compares

| Dimension | CUDA C / C++ | Rust (`rust-cuda` / `cust`) | **Blood CUDA (`v0.1.0`)** |
|---|---|---|---|
| **Build-Time CUDA SDK** | Required (`nvcc`, headers, `cuda.lib`) | Required (`bindgen`, `libcuda` stubs) | **None** (`LoadLibraryExA` + `@indirect`) |
| **Resource Lifetime Safety** | Manual `cu*Destroy` / C++ RAII | RAII `Drop` (`mem::forget` leaks allowed) | **Compile-time `linear` types** (must consume once) |
| **Global Mutable State** | Process-wide implicit runtime state | Global FFI / lazy statics | **None** (explicit linear `Driver` / `*Lib` handle) |
| **Library Capabilities** | Unrestricted host process | Unrestricted host process | **Enforced `caps: []`** + exact `ffi.symbols` allowlist |
| **Kernel Authoring** | `nvcc` / NVRTC | `rustc_codegen_nvvm` / PTX | **PTX ISA &middot; NVRTC CUDA C &middot; libNVVM IR 2.0** |
| **Error Propagation** | Integer `CUresult` codes | `Result<T, CudaError>` (hidden in `Drop`) | **`fails { Error }`** (close errors explicit, raw codes kept) |
| **Pascal (`sm_61`) on CUDA 13** | Toolkit 13 drops `sm_61` libraries | Tied to linked Toolkit version | **Hybrid:** CUDA 13.0 driver + CUDA 12.9 wheels |

---

## 3. Architecture & Runtime FFI Bridge

<p align="center">
  <img src="docs/assets/architecture-bridge.jpg" alt="Blood Host to Runtime FFI to CUDA GPU Bridge" width="100%" />
</p>

### How Runtime Loading Works (Simple View)

Static linking to `cuda.lib` hard-wires an executable to a specific CUDA import table at build time. Blood CUDA instead resolves every function pointer at startup ([ADR 0001](docs/decisions/0001-runtime-symbol-loading.md)):

1. **Host code (`BLOOD HOST`)** works exclusively with typed handles (`DeviceBuffer<T>`, `Stream`, `Graph`) and never touches raw C pointers.
2. **The sealed FFI layer (`RUNTIME FFI`)** opens `nvcuda.dll` with `LoadLibraryExA(..., LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)`, resolves 132 driver exports (`cuMemAlloc_v2`, `cuCtxCreate_v4`, etc.) via `GetProcAddress`, and packs them into a linear `Driver` handle. If any symbol is absent, the DLL is immediately unloaded and `Error.MissingSymbol` is returned.
3. **Checked wrappers** verify handle non-nullness, slice bounds, and integer overflow before invoking the package-private `@indirect` call into **`CUDA GPU`** hardware.

### Package & Capability Layers

```mermaid
flowchart TB
    subgraph APP["Layer 3 — Application Root · Examples · Tests"]
        U["blood run add_kernel.main · nvrtc_add · gemm · fft · nvvm_scale · ptx_lex<br/>Root wires: provide { std.Unsafe, *.WinKernel, *Call }"]
    end

    subgraph PUB["Layer 2 — Checked Public Packages  (linear handles · fails { Error } · caps: [])"]
        direction LR
        C["cuda<br/>Driver API (4,781 LOC)"]
        RT["cuda.runtime<br/>Runtime API (697 LOC)"]
        BL["cuda.blas<br/>cuBLAS 12.9 (785 LOC)"]
        FF["cuda.fft<br/>cuFFT 11.4 (473 LOC)"]
        NR["cuda.nvrtc<br/>NVRTC 12.9 (417 LOC)"]
        NV["cuda.nvvm<br/>libNVVM 2.0 (433 LOC)"]
        PX["cuda.ptx<br/>Pure Blood Lexer (1,566 LOC)"]
    end

    subgraph SYS["Layer 1 — Sealed *.sys FFI Boundary  (priv @indirect ops · 209 resolved exports)"]
        S1["LoadLibraryExA(0x1000) + GetProcAddress<br/>Per-symbol typed @indirect extern services · @repr(C) ABI structs"]
    end

    subgraph DLL["Layer 0 — NVIDIA User-Mode DLLs & Hardware"]
        direction LR
        D1["nvcuda.dll (CUDA 13.0)<br/>717 exports · Driver 582.66"]
        D2["CUDA 12.9 Compute Wheels<br/>cudart · cublas · cufft · nvrtc · nvvm"]
        GPU["GeForce GTX 1060 6 GB<br/>Pascal sm_61 · 10 SMs"]
    end

    U --> C & RT & BL & FF & NR & NV & PX
    C & RT & BL & FF & NR & NV --> S1
    S1 --> D1 & D2
    D1 & D2 --> GPU
```

### Runtime Call Sequence

```mermaid
sequenceDiagram
    autonumber
    participant App as Blood Program
    participant Wrap as Checked Wrapper (cuda.*)
    participant Sys as Sealed Boundary (cuda.sys)
    participant Win as kernel32.dll
    participant Drv as nvcuda.dll (GPU Driver)

    App->>Sys: Driver.open()
    Sys->>Win: LoadLibraryExA("nvcuda.dll", 0, 0x1000)
    Win-->>Sys: hmod (or 0 -> fail DriverUnavailable)
    Sys->>Win: GetProcAddress(hmod, "cuMemAlloc_v2") x 132
    Win-->>Sys: Populated Symbols table (132 u64 addresses)
    Sys-->>App: linear Driver { hmod, syms }

    App->>Wrap: DeviceBuffer.zeroed<f32>(d, 1024)
    Wrap->>Wrap: Check n * sizeof(f32) overflow & bounds
    Wrap->>Sys: cuMemAlloc_v2(d, mut dptr, 4096)
    Sys->>Drv: @indirect call via d.syms.cuMemAlloc_v2
    Drv-->>Sys: CUresult = 0 (CUDA_SUCCESS), dptr
    Sys-->>Wrap: linear DeviceBuffer<f32>
    Wrap-->>App: DeviceBuffer<f32> (must be consumed once)

    App->>Wrap: defer DeviceBuffer.free(d, move buf)?
    Wrap->>Drv: cuMemFree_v2(dptr)
    App->>Sys: defer Driver.close(move d)
    Sys->>Win: FreeLibrary(hmod)
```

---

## 4. How It Works (Intuition & Math)

Each mechanism below starts with a plain-English explanation, followed by the exact rules and equations implemented in the code.

---

### 4.1 Linear Ownership & Capability Rules ([ADR 0002](docs/decisions/0002-linear-handles.md))

> **Simple Intuition (The Vault-Key Rule):**
> Ordinary variables can be copied freely or ignored until scope exit. GPU resources cannot: copying an owning handle risks freeing the same GPU memory twice (crash), while ignoring it leaks VRAM. Blood marks owning GPU handles `linear` so the compiler treats each one like a single physical key that must be handed back to `free` / `close` / `release` **exactly once** on every path.

#### Typing & Resource Rule

Every wrapper expression $e$ is checked under an unrestricted view context $\Gamma$, a linear handle context $\Delta$, a service set $\Sigma$, and a failure type $E$:

$$
\Gamma;\, \Delta \vdash e : \tau \;\mathbf{needs}\; \Sigma \;\mathbf{fails}\; E
$$

- **Copyable Views ($\Gamma$):** Non-owning handles (`Device`, `Function`, `StreamRef`, `ContextRef`, `DevicePtr`) derive `Copy` and own nothing.
- **Owning Linear Handles ($\Delta$):** Resources (`Driver`, `Context`, `PrimaryCtx`, `Module`, `Stream`, `Event`, `DeviceBuffer<T>`, `LockedBuffer`, `UnifiedBuffer`, `KernelParams`, `Linker`, `Graph`, `GraphExec`, `DeviceArray`, `TextureObject`, `SurfaceObject`, `MemoryAllocation`, `BlasContext`, `FftPlan`, `Program`) cannot be silently discarded (`linear_not_consumed` compile error) or moved twice (`use of moved linear value`):

$$
\frac{\Gamma;\, \Delta_1 \vdash e_1 : \tau_1 \;\mathbf{needs}\; \Sigma \;\mathbf{fails}\; E \qquad \Gamma;\, \Delta_2,\, x : \tau_1 \vdash e_2 : \tau_2 \;\mathbf{needs}\; \Sigma \;\mathbf{fails}\; E}{\Gamma;\, \Delta_1 \uplus \Delta_2 \vdash \mathbf{let}\; x = e_1;\; e_2 : \tau_2 \;\mathbf{needs}\; \Sigma \;\mathbf{fails}\; E}
$$

- **Library Isolation ($\Sigma$):** Every library declares $\operatorname{caps}(\text{pkg}) = \varnothing$ (no filesystem, network, or subprocess access); callers opt into FFI explicitly with `allow_ffi: true` and wire `provide { ... }` at the root.

```mermaid
stateDiagram-v2
    direction LR
    state "Unallocated" as S0
    state "Live Linear Handle (x in Delta)" as S1
    state "Borrowed View (DevicePtr / StreamRef in Gamma)" as S2
    state "Consumed & Freed (Delta \\ {x})" as S3

    [*] --> S0
    S0 --> S1 : alloc / create / open -> returns linear T
    S1 --> S2 : borrow (d, buf.ptr(), Stream.ref(s))
    S2 --> S1 : kernel launch / async copy completes
    S1 --> S3 : move x into free(d, move x) / close(d, move x)
    S3 --> [*]

    note right of S1
      Compile-Time Guarantees:
      1. Exiting scope in S1 -> COMPILE ERROR (linear_not_consumed)
      2. Moving again from S3 -> COMPILE ERROR (use-after-move)
    end note
```

---

### 4.2 Pinned-Host `KernelParams` Arena & Virtual Memory ([ADR 0008](docs/decisions/0008-kernel-params.md))

<p align="center">
  <img src="docs/assets/arena-memory-schematic.svg" alt="Figure 2 — KernelParams Pinned-Host Arena and WDDM VMM Page Mapping Pipeline" width="100%" />
</p>

> **Simple Intuition (Launching Kernels Without `&x`):**
> `cuLaunchKernel` expects an array of host RAM pointers (`void** kernelParams`), one pointing to each argument value. Blood `v0.0.28` has no `&x` address-of operator for stack locals. To avoid writing a C shim, we ask CUDA (`cuMemAllocHost_v2`) for a 4,096-byte page-locked host block whose base address $B$ comes back as a plain `u64`. Bytes `0..512` store up to 64 argument pointers; bytes `512..4096` store the aligned argument values — every pointer is just integer addition $B + \text{offset}_k$.

#### Arena Alignment & Bounds ([`cuda/function.blood`](cuda/function.blood#L70-L120))

Given pinned base address $B \neq 0$, total capacity $C = 4096\text{ B}$, pointer-table prefix $P = 512\text{ B}$ ($K_{\max} = P / 8 = 64$ arguments), and initial cursor $u_0 = P = 512$, pushing the $k$-th parameter $v_k : T_k$ of size $s_k = \operatorname{sizeof}(T_k)$ and alignment $a_k = \operatorname{alignof}(T_k) \in \{1, 2, 4, 8\}$ computes:

$$
\text{offset}_k = \left\lfloor \frac{u_k + a_k - 1}{a_k} \right\rfloor \cdot a_k, \qquad u_{k+1} = \text{offset}_k + s_k
$$

guarded before writing by:

$$
0 \le k < 64 \;\land\; \text{offset}_k \le C \;\land\; s_k \le C - \text{offset}_k
$$

Each push writes the value and records its address in the pinned pointer directory:

$$
\operatorname{mem}_{T_k}[B + \text{offset}_k] \leftarrow v_k, \qquad \operatorname{mem}_{\texttt{u64}}[B + 8k] \leftarrow B + \text{offset}_k
$$

Because the pointer table itself lives in pinned memory at $B$, `KernelParams.ptrs_addr(p) = B` works identically for immediate launches (`cuLaunchKernel`) and **CUDA Graph kernel nodes** (`cuGraphAddKernelNode`).

#### Virtual Memory Management Granularity ([`cuda/vmm.blood`](cuda/vmm.blood))

CUDA's VMM API separates physical memory (`cuMemCreate`) from virtual address reservations (`cuMemAddressReserve`) and page mapping (`cuMemMap`). On Pascal/WDDM (`sm_61`), physical allocations with D3DKMT shareable handles (`CU_MEM_HANDLE_TYPE_WIN32_KMT`) must be multiples of the device minimum granularity $G = 2\text{ MiB} = 2^{21}\text{ B}$:

$$
S_{\text{alloc}} = \left\lceil \frac{S_{\text{req}}}{G} \right\rceil \cdot G = \left\lfloor \frac{S_{\text{req}} + 2^{21} - 1}{2^{21}} \right\rfloor \cdot 2^{21}
$$

---

### 4.3 Three-Path Kernel Compilation & SIMT Execution ([ADR 0003](docs/decisions/0003-kernel-authoring.md))

<p align="center">
  <img src="docs/assets/kernel-pipeline.jpg" alt="Three-Path GPU Kernel Compilation and SIMT Execution Pipeline" width="100%" />
</p>

> **Simple Intuition (One Kernel, Many Parallel Threads):**
> Rather than looping over 1,024 elements one by one on a CPU, we launch a grid of **Thread Blocks** split into 32-thread **SIMT Warps** where every thread runs the same short kernel on its own index. Because Blood has no GPU backend, Blood CUDA supports **three kernel inputs** — raw PTX, runtime-compiled CUDA C (`cuda.nvrtc`), and NVVM IR 2.0 (`cuda.nvvm`) — all compiled into `sm_61` PTX and JIT-loaded by the driver.

#### SIMT Indexing & Checked Buffer Bounds

For $N$ elements distributed across blocks of $D_x$ threads ($1 \le D_x \le 1024$), the covering grid size $G_x$, warps per block $W_{\text{block}}$, and global index $i$ are:

$$
G_x = \left\lceil \frac{N}{D_x} \right\rceil = \left\lfloor \frac{N + D_x - 1}{D_x} \right\rfloor, \qquad W_{\text{block}} = \left\lceil \frac{D_x}{32} \right\rceil, \qquad i = b_x \cdot D_x + t_x
$$

with out-of-bounds threads masked by $i \ge N$. On the host side, every transfer of $n$ elements at offset $\delta$ on a `DeviceBuffer<T>` of length $L$ checks subtraction-ordered bounds before crossing FFI to prevent 64-bit unsigned wrap-around:

$$
\delta \le L \;\land\; n \le L - \delta \;\land\; n \le \left\lfloor \frac{2^{64} - 1}{\operatorname{sizeof}(T)} \right\rfloor
$$

---

### 4.4 Linear Algebra, FFTs & Numerical Verification

> **Simple Intuition (How Numerical Tests Verify Accuracy):**
> 32-bit floats (`f32`) keep ~7 significant decimal digits, so parallel GPU reductions can differ slightly from sequential CPU sums. Every numerical test computes a 64-bit (`f64`, ~16-digit) reference on the CPU and verifies that GPU output stays within standard IEEE-754 rounding tolerances.

#### Column-Major GEMM & Level-1 Vector Ops ([`cuda.blas`](cuda.blas/))

Generic routines over $\mathbb{F} \in \{\texttt{f32}, \texttt{f64}\}$ (dispatched via the pure `BlasDatatype` trait) evaluate matrix products and strided-batched contractions:

$$
C \leftarrow \alpha \, \operatorname{op}(A)\operatorname{op}(B) + \beta \, C, \qquad C^{(b)} \leftarrow \alpha \, \operatorname{op}\!\left(A + b \cdot s_A\right)\operatorname{op}\!\left(B + b \cdot s_B\right) + \beta \, C^{(b)}
$$

with column-major leading dimension $\text{ld}_M \ge \text{rows}(M)$ mapping entry $(r, c)$ to byte address:

$$
\operatorname{addr}_M(r, c) = \text{base}_M + \operatorname{sizeof}(\mathbb{F}) \cdot \left(r + c \cdot \text{ld}_M\right)
$$

Level-1 routines (`dot`, `nrm2`, `axpy`, `scal`, and 1-based cuBLAS `iamax`) compute:

$$
\operatorname{dot}(x, y) = \sum_{j=0}^{n-1} x_j y_j, \qquad \|x\|_2 = \sqrt{\sum_{j=0}^{n-1} x_j^2}, \qquad \operatorname{iamax}(x) = 1 + \arg\max_{0 \le j < n} \lvert x_j \rvert
$$

With IEEE-754 unit roundoff $u_{32} = 2^{-24} \approx 5.9605 \times 10^{-8}$ and $u_{64} = 2^{-53} \approx 1.1102 \times 10^{-16}$, standard inner-product backward error over dimension $k$ satisfies $\gamma_k = \frac{k u}{1 - k u}$:

$$
\lVert \hat{C} - C \rVert_{\max} \le \gamma_k \lVert \lvert A \rvert \, \lvert B \rvert \rVert_{\max}
$$

On exact small-integer $64 \times 64$ inputs (`examples/gemm`, where every entry is $\le 1536 < 2^{24}$ and exact in `f32`), measured error is **$\lVert \hat{C} - C \rVert_{\max} = 0.0$**; transposed $16 \times 16$ `f64` GEMM matches within $\le 10^{-9}$.

#### Discrete Fourier Transform & Measured Accuracy ([`cuda.fft`](cuda.fft/))

For $N$ interleaved $(\operatorname{Re}, \operatorname{Im})$ samples, `FftPlan.exec` computes forward (`CUFFT_FORWARD = -1`) and unnormalized inverse (`CUFFT_INVERSE = +1`) DFTs:

$$
X_m = \sum_{k=0}^{N-1} x_k \, e^{-2\pi i \frac{k m}{N}}, \qquad \tilde{x}_k = \sum_{m=0}^{N-1} X_m \, e^{+2\pi i \frac{k m}{N}} = N \cdot x_k \qquad (m, k \in \{0, \dots, N-1\})
$$

Real-to-complex transforms (`CUFFT_R2C`) exploit Hermitian symmetry $X_{N - m} = \overline{X_m}$, storing $\lfloor N/2 \rfloor + 1$ complex bins.

In [`examples/fft/main.blood`](examples/fft/main.blood) ($N = 16$, `CUFFT_C2C` in `f32` vs host `f64` DFT), $N \cdot u_{32} = 16 \cdot 2^{-24} \approx 9.5367 \times 10^{-7}$. Live execution on GTX 1060 measures:

$$
\lVert \hat{X}_{\text{cuFFT}} - X_{\text{DFT}} \rVert_\infty = 9.596490713192907 \times 10^{-7} \approx 1.0063 \cdot (N \, u_{32})
$$

consistent with expected IEEE-754 single-precision rounding for a 16-point transform; `Z2Z` (`f64`, $N = 8$) matches within $\le 10^{-9}$.

---

## 5. Workspace Packages

One workspace member per DLL family, each declaring `caps: []` and an exact `ffi.symbols` allowlist ([ADR 0004](docs/decisions/0004-package-decomposition.md)).

| Package | Status | Runtime DLL | Exports | LOC at v0.1.0 | Tests | Upstream Mapping | Implemented Scope |
|---|---|---|---:|---:|---:|---|---|
| **`cuda`** | Implemented | `nvcuda.dll` (13.0) | **132** *(156 ops)* | 4,781 | **26** | `cust` + `cust_raw` | Devices, primary & legacy contexts, modules (PTX/cubin/fatbin + JIT options), `KernelParams` launch, streams (+ sync policy, value32, `BatchOps`, real `@c_fn` `add_callback`), events, device/async/locked/unified/pitched memory, 1D/2D copies, JIT linker, **CUDA Graphs** (+ DOT export), 2D/3D arrays, **texture & surface objects** (host + kernel `tex.1d`/`sust`/`suld`), **VMM** (`cuMemCreate`/KMT shareable handles/`cuMemMap`), external memory & semaphores |
| **`cuda.ptx`** | Implemented | *None (pure Blood)* | **0** | 1,566 | **15** | `ptx` | Complete PTX lexer + generated keyword tables (30 directives, 120 instructions, 93 options, 26 reserved types); zero FFI *(AST parser not yet ported)* |
| **`cuda.blas`** | Implemented | `cublas64_12.dll` (12.9) | **21** | 785 | **6** | `blastoff` + `cust_raw` | `BlasLib`/`BlasContext`, pure `BlasDatatype` trait (`f32`/`f64`), generic `gemm<T>`, `gemm_strided_batched<T>`, `dot<T>`, `axpy<T>`, `nrm2<T>`, `iamax<T>` (1-based), `scal<T>`, `StreamRef` interop |
| **`cuda.runtime`** | Implemented | `cudart64_12.dll` (12.9) | **26** | 697 | **4** | `cust_raw` (runtime) | `RuntimeLib`, `RuntimeError`, device/memory queries, `RuntimeBuffer` (sync + async malloc/memcpy/memset), `RuntimeStream`, `RuntimeEvent`, zero-copy driver interop via `raw()` |
| **`cuda.fft`** | Implemented | `cufft64_11.dll` (11.4.1) | **8** | 473 | **5** | *(new in Blood CUDA)* | `FftLib`/`FftPlan`, 1-D `plan_1d`, `exec` (`C2C`, `Z2Z`, `R2C`, `C2R`), `StreamRef` interop — verified against host `f64` DFT |
| **`cuda.nvvm`** | Implemented | `nvvm64_40_0.dll` (12.9) | **11** | 433 | **4** | `nvvm` | `NvvmLib`/`Program` (`add_module`, `verify`, `compile`, `ptx`, `log`), one-shot `compile_to_ptx` — compiles NVVM IR 2.0 → `sm_61` PTX and launches via `cuda` |
| **`cuda.nvrtc`** | Implemented | `nvrtc64_120_0.dll` (12.9) | **11** | 417 | **4** | *(replaces device Rust)* | Runtime CUDA C → PTX & cubin compilation (with builtins preloading), compile-error logs (`NvrtcError.CompileFailed { log }`) |
| **`examples/*`** | Implemented | Uses workspace libs | — | 635 | *(6 apps)* | — | Six runnable end-to-end programs (`add_kernel`, `nvrtc_add`, `gemm`, `fft`, `nvvm_scale`, `ptx_lex`) |
| **`cuda.cudnn`** | Planned (M7) | `cudnn64_9.dll` | — | — | — | `cudnn` + `cudnn-sys` | Constrained on Pascal: cuDNN 9.29 requires Compute Capability 7.5+ |
| **`cuda.optix`** | Planned (M9) | `nvoptix_7_host.dll` | — | — | — | `optix` + `optix-sys` | Host-side OptiX 7.x / 8.x bindings |
| ~~`cuda.nvptx`~~ | Deferred | *(static `.lib` only)* | — | — | — | `ptx_compiler` | No Windows DLL; offline PTX → cubin covered by `ptxas` 12.9 ([ADR 0007](docs/decisions/0007-pascal-library-baseline.md)) |

> **Non-portable crates:** `rustc_codegen_nvvm`, `cuda_std`, `cuda_std_macros`, `gpu_rand`, `optix_device`, `optix_device_macros`, and `cuda_builder` rely on `rustc` backend internals / proc-macros and are replaced by `cuda.nvrtc`, `cuda.nvvm`, and `cuda.ptx`. Full mapping: [docs/porting-map.md](docs/porting-map.md) and [docs/parity.md](docs/parity.md).

---

## 6. Code Walkthroughs

### Runtime CUDA C Compilation (NVRTC) + Linear Driver Launch

Excerpt from [`examples/nvrtc_add/main.blood`](examples/nvrtc_add/main.blood) — each `linear` handle (`d`, `pctx`, `m`, `bx`, `by`, `bo`, `params`) is paired immediately with `defer ... (move x)` so early `?` returns unwind in reverse order:

```blood
// 1. Compile CUDA C -> PTX for sm_61 at run time (no nvcc, no build-time Toolkit)
let opts: Vec<std.ffi.CStr> = [c"--gpu-architecture=compute_61"]
let ptx = cuda.nvrtc.NvrtcLib.compile_to_ptx(nvrtc, VADD_CU, c"vadd.cu", opts.view_of())?

// 2. Open nvcuda.dll, retain primary context, load JIT'd PTX module
let d = cuda.sys.Driver.open()?
defer cuda.sys.Driver.close(move d)
cuda.init(d)?

let dev  = cuda.device.Device.get(d, 0u64)?
let pctx = cuda.context.PrimaryCtx.retain(d, dev)?
let pref = cuda.context.PrimaryCtx.context(pctx)
defer cuda.context.PrimaryCtx.release(d, move pctx)?
cuda.context.Context.set_current(d, pref)?

let m = cuda.module.Module.from_ptx(d, ptx)?
defer cuda.module.Module.unload(d, move m)?
let f = cuda.module.Module.function(d, m, c"vadd")?

// 3. Allocate linear VRAM buffers & populate the pinned KernelParams arena
let bx = cuda.memory.DeviceBuffer.zeroed<f32>(d, n)?
defer cuda.memory.DeviceBuffer.free(d, move bx)?
let by = cuda.memory.DeviceBuffer.zeroed<f32>(d, n)?
defer cuda.memory.DeviceBuffer.free(d, move by)?
let bo = cuda.memory.DeviceBuffer.zeroed<f32>(d, n)?
defer cuda.memory.DeviceBuffer.free(d, move bo)?
cuda.memory.copy_htod_f32(d, bx.ptr(), xs.view_of())?
cuda.memory.copy_htod_f32(d, by.ptr(), ys.view_of())?

let params = cuda.function.KernelParams.new(d)?
defer cuda.function.KernelParams.close(d, move params)?
cuda.function.KernelParams.push_device_ptr(mut params, bx.ptr())?
cuda.function.KernelParams.push_device_ptr(mut params, by.ptr())?
cuda.function.KernelParams.push_device_ptr(mut params, bo.ptr())?
cuda.function.KernelParams.push_u32(mut params, n.to_u32())?

// 4. Launch 2 blocks x 128 threads & synchronize
cuda.function.Function.launch(
    d, f,
    cuda.function.Grid.x(2u32), cuda.function.Block.x(128u32),
    0u32, .None, params,
)?
cuda.context.Context.synchronize(d)?
```

<details>
<summary><strong>More snippets:</strong> cuBLAS GEMM &middot; cuFFT 1-D C2C &middot; libNVVM IR 2.0 &middot; Pure-Blood PTX Lexer</summary>

#### cuBLAS 12.9 Generic `gemm<f32>` ([`examples/gemm/main.blood`](examples/gemm/main.blood))

```blood
cuda.blas.gemm<f32>(
    blas, ctx,
    cuda.blas.CUBLAS_OP_N, cuda.blas.CUBLAS_OP_N,
    n, n, n,
    1.0f32, da.ptr(), n, db.ptr(), n,
    0.0f32, dc.ptr(), n,
)?
cuda.context.Context.synchronize(d)?
```

#### cuFFT 11.4.1 1-D Complex FFT ([`examples/fft/main.blood`](examples/fft/main.blood))

```blood
let plan = cuda.fft.FftLib.plan_1d(fft, n, cuda.fft.CUFFT_C2C, 1u64)?
defer close_plan(fft, move plan)
cuda.fft.FftPlan.exec(fft, plan, din.ptr(), dout.ptr(), cuda.fft.CUFFT_FORWARD)?
cuda.context.Context.synchronize(d)?
```

#### libNVVM 12.9 NVVM IR 2.0 → PTX ([`examples/nvvm_scale/main.blood`](examples/nvvm_scale/main.blood))

```blood
let opts: Vec<std.ffi.CStr> = [c"-opt=3", c"-arch=compute_61"]
let ptx = cuda.nvvm.NvvmLib.compile_to_ptx(nvvm, DSCALE_IR, c"dscale.ll", opts.view_of())?
```

#### Pure-Blood PTX Lexer — No DLL, No GPU ([`examples/ptx_lex/main.blood`](examples/ptx_lex/main.blood))

```blood
let bytes: Vec<u8> = std.bytes.of_str(SAMPLE)
let toks = cuda.ptx.tokenize(bytes.view_of())?
```

</details>

---

## 7. Runnable Examples & Measured Results

All six examples live under [`examples/`](examples/README.md) as workspace packages covered by `blood check` and `blood lint`. Each prints one `-- OK` line with measured results, or `skipped (...)` cleanly when a DLL or GPU is unavailable:

```powershell
blood run add_kernel.main     # CUDA Driver API + PTX sum kernel (1024 f32 elements)
blood run nvrtc_add.main      # NVRTC 12.9 CUDA C -> PTX -> Driver launch (256 f32 elements)
blood run gemm.main           # cuBLAS 12.9 64x64 f32 GEMM vs f64 CPU reference
blood run fft.main            # cuFFT 11.4.1 C2C N=16 f32 vs naive f64 host DFT
blood run nvvm_scale.main     # libNVVM 12.9 NVVM IR 2.0 -> PTX (sm_61) -> launch
blood run ptx_lex.main        # cuda.ptx pure-Blood tokenizer (no DLL, no GPU)
```

| Program | Packages | Verified Output on GeForce GTX 1060 (`sm_61`, Driver 582.66) |
|---|---|---|
| [`add_kernel`](examples/add_kernel/main.blood) | `cuda` | `add_kernel: 1024 elements, out[i] == x[i] + y[i] -- OK` |
| [`nvrtc_add`](examples/nvrtc_add/main.blood) | `cuda`, `cuda.nvrtc` | `nvrtc_add: NVRTC 12.9 compiled vadd -> PTX, 256 elements -- OK` |
| [`gemm`](examples/gemm/main.blood) | `cuda`, `cuda.blas` | `gemm: 64x64 f32 cuBLAS gemm vs CPU reference, max \|diff\| = 0.0 -- OK` |
| [`fft`](examples/fft/main.blood) | `cuda`, `cuda.fft` | `fft: C2C n=16 f32 vs naive DFT, max \|diff\| = 9.596490713192907e-7 -- OK` |
| [`nvvm_scale`](examples/nvvm_scale/main.blood) | `cuda`, `cuda.nvvm` | `nvvm_scale: NVVM 2.0 compiled dscale -> PTX (sm_61), 8 elements -- OK` |
| [`ptx_lex`](examples/ptx_lex/main.blood) | `cuda.ptx` | `ptx_lex: 46 tokens, 9 directives, 4 instructions, first kind TokenKind.Directive -- OK` |

---

## 8. Milestones & Quickstart

### Milestones (`M0` – `M10`)

Nine of eleven milestones (including the `M0` + `M1` + `M3` MVP) are complete and live-tested. Full exit criteria and as-built notes: [docs/milestones.md](docs/milestones.md).

| # | Milestone | Status | Deliverables |
|---|---|---|---|
| **M0** | Toolchain, Scaffold & Spike | **Complete** | Blood `v0.0.28` + LLVM 23 linker bootstrap, `KernelParams` spike, live `nvcuda.dll` smoke test |
| **M1** | `cuda` Core Driver API | **Complete** | Core modules (`device`, `context`, `module`, `function`, `stream`, `event`, `memory`, `link`, `error`), `KernelParams` arena |
| **M3** | `cuda.ptx` + `cuda.nvrtc` *(MVP)* | **Complete** | Pure-Blood PTX lexer/tables (15 tests) + NVRTC 12.9 CUDA C → PTX/cubin live launch |
| **M2** | `cuda` Extended Driver Surface | **Complete** | Legacy ctx, CUDA Graphs + DOT export, 2D arrays, host + kernel texture/surface (`tex.1d`/`sust`/`suld`), stream attributes & value32, `BatchOps`, real `@c_fn` `Stream.add_callback`, VMM shareable KMT handles, external memory & semaphores |
| **M4** | `cuda.runtime` | **Complete** | 26 `cudart64_12.dll` exports, `RuntimeBuffer`, streams, events, driver-layer kernel interop |
| **M5** | `cuda.blas` | **Complete** | 21 `cublas64_12.dll` exports, pure `BlasDatatype` trait, generic `gemm` / strided batched / Level 1, stream interop |
| **M6** | `cuda.fft` | **Complete** | 8 `cufft64_11.dll` exports, 1-D `C2C` / `Z2Z` / `R2C` / `C2R` verified vs host DFT |
| **M8** | `cuda.nvvm` | **Complete** | 11 `nvvm64_40_0.dll` exports, NVVM IR 2.0 → PTX (`compute_61`) → live launch |
| **M10** | Examples, Parity Matrix & Docs | **Complete** | 6 runnable examples, item-by-item [`docs/parity.md`](docs/parity.md) with test evidence, docs drift pass |
| **M7** | `cuda.cudnn` | **Next** | cuDNN 9.x bindings & safe wrapper *(CC 7.5+ Pascal gap recorded)* |
| **M9** | `cuda.optix` | **Planned** | Host-side OptiX 7.x / 8.x bindings (`nvoptix_7_host.dll`) |

### Repository Layout

```text
.
├── workspace.blood          # Root workspace manifest (7 library packages + examples/*)
├── LICENSE-MIT              # MIT License
├── LICENSE-APACHE           # Apache License, Version 2.0
├── cuda/                    # Core CUDA Driver API (nvcuda.dll, 132 exports, PTX fixtures)
├── cuda.runtime/            # CUDA Runtime API (cudart64_12.dll, 26 exports)
├── cuda.blas/               # cuBLAS 12.9 wrapper (cublas64_12.dll, 21 exports)
├── cuda.fft/                # cuFFT 11.4.1 wrapper (cufft64_11.dll, 8 exports)
├── cuda.nvrtc/              # NVRTC 12.9 runtime CUDA C compiler (nvrtc64_120_0.dll, 11 exports)
├── cuda.nvvm/               # libNVVM 12.9 IR compiler (nvvm64_40_0.dll, 11 exports)
├── cuda.ptx/                # Pure-Blood PTX lexer & keyword tables (zero FFI)
├── examples/                # Six standalone runnable Blood packages
├── site/                    # Interactive web showcase deployed to GitHub Pages
└── docs/                    # Architecture, ABI, ADRs (0001–0008), parity matrix, diagrams
```

### Toolchain & Runtime DLL Setup (Windows x86-64)

- **Tested Baseline:** Windows 10 x86-64 (`10.0.19045`), GeForce GTX 1060 6 GB (`sm_61`, 10 SMs), Driver `582.66` (CUDA Driver API `13.0`, [717 `cu*` exports](docs/reference/nvcuda-exports.txt)), Blood `v0.0.28`, LLVM `23.1.7` (`clang` + `lld-link`), MSVC BuildTools.
- **Runtime DLL Discovery:** Core `cuda` loads `nvcuda.dll` from `System32`. Optional compute tests and examples (`cuda.runtime`, `cuda.blas`, `cuda.fft`, `cuda.nvrtc`, `cuda.nvvm`) first try `open()` (default DLL dirs), then check `$env:BLOOD_CUDA_LIBS\<lib>-12.9\`, falling back to `%USERPROFILE%\cuda-libs\<lib>-12.9\` (`nvidia-*-cu12` wheels; see [docs/environment.md](docs/environment.md)).

```powershell
# 1. Install LLVM (clang + lld-link required by Blood on Windows)
winget install --id LLVM.LLVM --exact

# 2. Install Visual Studio C++ Build Tools (requires elevation)
winget install --id Microsoft.VisualStudio.2022.BuildTools --exact `
  --override "--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --passive --norestart"

# 3. Install Blood v0.0.28 (%LOCALAPPDATA%\Programs\Blood\bin)
# Script: https://raw.githubusercontent.com/anomalyco/blood/HEAD/tools/install/install.ps1
powershell -ExecutionPolicy Bypass -File install.ps1 -Version latest
```

### Build, Check & Test

> **PowerShell 5.1 note:** Run commands on separate lines (or separated with `;`) — PowerShell 5.1 does not support `&&`.

```powershell
blood --version               # Verify Blood v0.0.28
blood check                   # Type-check & linear ownership -> ok: check
blood lint                    # Workspace lint -> ok: 0 lint findings
blood run gen_cuda_bindings.main -- --check
./tools/check_safety.ps1      # Expected compiler rejections
$env:BLOOD_NO_VERDICT_CACHE = '1'
blood test --show-output      # Inspect SKIP lines on machines missing a driver or DLL
blood test -k 'sum' cuda      # Run a filtered test subset
blood run nvrtc_add.main      # Compile CUDA C at run time & launch on GPU
```

---

## 9. Documentation & Known Gaps

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Layers, `*.sys` FFI boundary, linear ownership, error model, `KernelParams`, threading & capabilities |
| [docs/parity.md](docs/parity.md) | Item-by-item `rust-cuda` → Blood CUDA parity matrix with test evidence and gaps ledger |
| [docs/porting-map.md](docs/porting-map.md) | Crate-by-crate mapping of all 20 `rust-cuda` crates, replacements, and Blood-idiomatic changes |
| [docs/api-surface.md](docs/api-surface.md) | Public API reference across all packages (with as-built deltas) |
| [docs/milestones.md](docs/milestones.md) | M0–M10 roadmap, exit criteria, and detailed as-built notes |
| [docs/abi.md](docs/abi.md) | `nvcuda.dll` ABI, versioned exports, `CUresult` codes, `@repr(C)` layouts, verified PTX JIT notes |
| [docs/conventions.md](docs/conventions.md) | Blood coding rules, FFI validation rules, linear handle conventions, doc hygiene |
| [docs/testing.md](docs/testing.md) | Test tiers, live-GPU test discipline, PTX/cubin fixtures, GPU hygiene |
| [docs/environment.md](docs/environment.md) | Machine state, GPU probes, Windows toolchain bootstrap, CUDA 12.9 wheel extraction guide |
| [docs/glossary.md](docs/glossary.md) | CUDA and Blood FFI terminology |
| [examples/README.md](examples/README.md) | Guide to all six runnable example packages and DLL prerequisites |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Contributor workflow, open areas, repository invariants, and PR checklist |
| [CONTRIBUTORS.md](CONTRIBUTORS.md) | Project maintainer, contributors, and upstream acknowledgments |
| [docs/reference/](docs/reference/) | Raw `nvcuda.dll` exports (717), `cust` symbol set (114), `CUresult` codes, [PTX JIT probe log](docs/reference/probes/2026-12-31-ptx-jit-launch.md) |

<details>
<summary><strong>Architecture Decision Records (ADR 0001 – 0008)</strong></summary>

| ADR | Decision |
|---|---|
| [0001](docs/decisions/0001-runtime-symbol-loading.md) | Runtime symbol loading (`LoadLibraryExA` + `GetProcAddress`) via sealed `@indirect` ops |
| [0002](docs/decisions/0002-linear-handles.md) | Linear resource handles with explicit `close`/`free`/`release`, no RAII `Drop` |
| [0003](docs/decisions/0003-kernel-authoring.md) | Kernel authoring via PTX, NVRTC CUDA C, and NVVM IR without a Blood device compiler |
| [0004](docs/decisions/0004-package-decomposition.md) | One workspace member per DLL/crate family; no `pkg/gpu` rendering backend |
| [0005](docs/decisions/0005-error-model.md) | One `Error` enum per package preserving raw `CUresult` / library status codes |
| [0006](docs/decisions/0006-driver-handle-and-codegen.md) | Explicit `Driver` handle threaded as arg 1; per-symbol typed `@indirect` ops |
| [0007](docs/decisions/0007-pascal-library-baseline.md) | Hybrid baseline on Pascal: CUDA 13.0 driver + CUDA 12.9 libraries; `cuda.nvptx` deferred |
| [0008](docs/decisions/0008-kernel-params.md) | Linear pinned-host `KernelParams` arena for launching without an address-of operator |

</details>

<details>
<summary><strong>Known Gaps &amp; Hardware-Verified Driver Findings (Nothing Hidden)</strong></summary>

Known gaps and measurements on the GTX 1060 with driver 582.66 are tracked in [docs/parity.md §8](docs/parity.md#8-gaps-and-untested-items-nothing-hidden):

- **cuDNN Pascal gap (`M7`):** Current cuDNN 9.29 requires Compute Capability 7.5+ (Turing+); GTX 1060 is `sm_61`.
- **`cuda.optix` (`M9`) & `cuda.ptx` parser:** Not yet implemented (`cuda.ptx` provides the lexer and keyword tables).
- **`cuMemcpyHtoA_v2` / `cuMemcpyAtoH_v2`:** Return `CUDA_ERROR_INVALID_VALUE (1)` on driver `582.66` WDDM; 2-D array copies (`cuMemcpy2D_v2`) succeed and are used instead.
- **64-bit stream memory ops (`write_value64`/`wait_value64`/64-bit `BatchOps`):** Return `CUDA_ERROR_NOT_SUPPORTED (801)` on this driver despite `CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS = 1`; 32-bit ops and GPU barriers pass live.
- **Float-coordinate 1-D linear texture fetch (`tex.1d.v4.f32.f32`):** Returns `0.0` on driver `582.66` / `sm_61`; integer texel fetch `tex.1d.v4.f32.s32` (`tex1Dfetch`) succeeds and is verified live.
- **`cuMemPrefetchAsync_v2`:** Returns `101` (`CUDA_ERROR_INVALID_DEVICE`) under WDDM; `cuMemAdvise_v2` succeeds.
- **External semaphores:** Failure paths verified live (`OPAQUE_WIN32` NT handle → `999`, `KMT` → `1`); `signal_async`/`wait_async` are compile-checked only (no in-process D3D12 fence producer in the test harness).
- **Unwrapped sub-APIs:** `cublasLt` / complex BLAS types, `cufftPlanMany` / `cufftXt*`, stream capture (`cuStreamBeginCapture_v2`), `cuMemPool*`, and `libdevice` auto-linking helper.

</details>

---

## 10. License & Disclaimer

Blood CUDA is dual-licensed under either of the following, at your option:

- **[MIT License](LICENSE-MIT)** ([`LICENSE-MIT`](LICENSE-MIT))
- **[Apache License, Version 2.0](LICENSE-APACHE)** ([`LICENSE-APACHE`](LICENSE-APACHE))

Unless explicitly stated otherwise, any contribution intentionally submitted for inclusion in this repository shall be dual-licensed as above, without any additional terms or conditions. See [CONTRIBUTING.md](CONTRIBUTING.md) and [CONTRIBUTORS.md](CONTRIBUTORS.md).

Blood CUDA is an independent rewrite in Blood. Public ABI constants, struct layouts, and API shapes derive from NVIDIA's published CUDA headers/documentation and from [rust-cuda](https://github.com/Rust-GPU/rust-cuda) (`MIT OR Apache-2.0`). Test fixtures derived from `rust-cuda` (`cuda/fixtures/add.ptx`) retain their original dual license.

> [!IMPORTANT]
> **No Affiliation & Trademarks:** Blood CUDA is an independent open-source project and is **not** affiliated with, endorsed by, sponsored by, or officially connected to **NVIDIA Corporation**, the **Blood** language project, or the **Rust-GPU / rust-cuda** maintainers. *NVIDIA*, *CUDA*, *cuBLAS*, *cuFFT*, *cuDNN*, *NVRTC*, *NVVM*, *PTX*, *OptiX*, *GeForce*, and *Pascal* are trademarks or registered trademarks of NVIDIA Corporation in the United States and other countries. All other trademarks belong to their respective owners.
>
> **No Redistribution of NVIDIA Binaries:** This repository distributes **no** NVIDIA proprietary binaries, DLLs, headers, or SDK installers. Users obtain NVIDIA display drivers and CUDA runtime/compute DLLs directly from NVIDIA subject to NVIDIA's applicable license agreements.
>
> **Experimental Toolchain & No Warranty:** Blood CUDA targets an experimental compiler (`Blood v0.0.28`) and invokes native GPU driver DLLs over FFI. This software is provided **"AS IS"**, without warranty of any kind, express or implied, including without limitation warranties of merchantability, fitness for a particular purpose, or non-infringement. See [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE) for full terms.

### References

[rust-cuda](https://github.com/Rust-GPU/rust-cuda) &middot; [Blood Language](https://blood-lang.org) &middot; [CUDA Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/) &middot; [CUDA Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/) &middot; [NVRTC](https://docs.nvidia.com/cuda/nvrtc/) &middot; [cuBLAS](https://docs.nvidia.com/cuda/cublas/) &middot; [cuFFT](https://docs.nvidia.com/cuda/cufft/) &middot; [libNVVM](https://docs.nvidia.com/cuda/libnvvm-api/)

<p align="center">
  <br/>
  <img src="docs/assets/logo.jpg" alt="Blood CUDA" width="44" />
</p>
