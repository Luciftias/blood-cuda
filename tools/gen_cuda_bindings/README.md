# Regenerating cuda.sys bindings

Run from the workspace root with Blood 0.0.28.

```powershell
blood run gen_cuda_bindings.main -- --check
blood run gen_cuda_bindings.main -- --check-header
blood run gen_cuda_bindings.main -- --write
```

`--check` works on a clean checkout. It checks names against the captured driver exports
and compares the generated source with `cuda/sys_gen.blood`, normalizing CRLF.
`--check-header` also requires the unmodified NVIDIA CUDA 13.0.96
`reference/cuda-13/include/cuda.h` (local only). It verifies the pinned SHA-256 and
parses the selected public declarations to check parameter types and arity.
`--write` requires the same header verification before replacing the generated file.

Each line of `signatures.txt` contains the exact export name, C declaration name,
comma-separated native parameter types and Blood parameters separated by vertical bars.
The mapping specifies pointer direction, optional slices, pass-by-value structs and
versioned aliases explicitly. The generator derives the six typed variants of each
host copy call. `layouts.txt` supplies manually reviewed x64 records and constants.

When upgrading CUDA, review the version macros, mappings, constants and struct layouts
against the new header. The tool only parses the selected function declarations.
A successful offline check establishes reproducibility of the checked-in inputs.
It cannot independently establish the correctness of their ABI mappings.
