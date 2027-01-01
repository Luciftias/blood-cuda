# Compile each negative example independently against this checkout. No GPU is required.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dir = Join-Path ([IO.Path]::GetTempPath()) ("blood-cuda-" + [IO.Path]::GetRandomFileName())
New-Item -ItemType Directory -Path $dir | Out-Null
Push-Location -LiteralPath $dir
try {
    Copy-Item -Recurse -LiteralPath (Join-Path $root 'cuda') -Destination 'cuda'
    New-Item -ItemType Directory -Path probe | Out-Null
    [IO.File]::WriteAllText((Join-Path $dir 'workspace.blood'), 'Workspace { members: ["cuda", "probe"] }')
    [IO.File]::WriteAllText((Join-Path $dir 'probe/package.blood'), 'Package { name: "probe", ffi: Ffi { symbols: ["@indirect"] }, deps: [Dep { name: "cuda", allow_ffi: true }] }')

    $tests = Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'rejected.blood.txt')
    foreach ($case in ($tests -split '(?m)^---\r?\n')) {
        $name, $expected, $code = $case -split '\r?\n', 3
        [IO.File]::WriteAllText((Join-Path $dir 'probe/probe.blood'), "namespace probe;`n$code")
        $output = (& blood check 2>&1 | Out-String)
        if ($LASTEXITCODE -eq 0 -or $output -notmatch $expected) {
            throw "Unexpected result for $name`n$output"
        }
        Write-Host "Rejected $name"
    }
} finally {
    Pop-Location
    if ((Resolve-Path -LiteralPath $dir).Path -eq $dir -and (Split-Path -Leaf $dir) -like 'blood-cuda-*') {
        Remove-Item -Recurse -Force -LiteralPath $dir
    }
}

# Expected compiler failures leave a nonzero native status in the calling shell.
exit 0
