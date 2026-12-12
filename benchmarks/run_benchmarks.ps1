# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
<#
.SYNOPSIS
    Native PowerShell benchmark runner comparing release-optimized `olang.exe` (-O2 / -O3)
    against the official OCaml 5.5.2 native compiler (`ocamlopt.opt.exe -O2`).

.DESCRIPTION
    Builds release-optimized `olang-driver`, `olang-rt`, and `olang-test`, executes the
    clean-room benchmark suite via `hyperfine --shell=none`, and surgically updates ONLY
    the marker-delimited table in `BENCHMARKS.md`.

.EXAMPLE
    pwsh ./benchmarks/run_benchmarks.ps1 --warmup 2 --runs 7 --filter 01
    pwsh ./benchmarks/run_benchmarks.ps1 --wasm --warmup 2 --runs 5
#>

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$RepoRoot = (Resolve-Path -LiteralPath (Join-Path $ScriptDir '..')).Path
$WasmMode = $args -contains '--wasm'

Push-Location -LiteralPath $RepoRoot
try {
    if (-not (Get-Command 'ocamlopt.opt' -ErrorAction SilentlyContinue)) {
        [Console]::Error.WriteLine("error: 'ocamlopt.opt' (OCaml 5.5.2) is required on PATH.")
        exit 1
    }

    if (-not (Get-Command 'hyperfine' -ErrorAction SilentlyContinue)) {
        [Console]::Error.WriteLine(
            "error: 'hyperfine' is required on PATH (e.g. 'cargo install hyperfine' or 'winget install sharkdp.hyperfine')."
        )
        exit 1
    }

    $WorkDir = Join-Path $RepoRoot 'target/benchmarks-work'
    if ($WasmMode) {
        if (-not (Get-Command 'wasmtime' -ErrorAction SilentlyContinue)) {
            $CandidateDirs = @()
            if ($env:WASMTIME_HOME) {
                $CandidateDirs += (Join-Path $env:WASMTIME_HOME 'bin')
            }
            if ($HOME) {
                $CandidateDirs += (Join-Path $HOME '.wasmtime/bin')
            }
            if ($env:USERPROFILE) {
                $CandidateDirs += (Join-Path $env:USERPROFILE '.wasmtime/bin')
            }
            foreach ($Dir in $CandidateDirs) {
                if ((Test-Path -LiteralPath (Join-Path $Dir 'wasmtime.exe')) -or
                    (Test-Path -LiteralPath (Join-Path $Dir 'wasmtime'))) {
                    $env:PATH = "$Dir$([IO.Path]::PathSeparator)$($env:PATH)"
                    break
                }
            }
        }
        if (-not (Get-Command 'wasmtime' -ErrorAction SilentlyContinue)) {
            [Console]::Error.WriteLine(
                "error: 'wasmtime' is required for --wasm benchmarks (checked PATH, WASMTIME_HOME/bin, and ~/.wasmtime/bin)."
            )
            exit 1
        }
        $WorkDir = Join-Path $RepoRoot 'target/benchmarks-wasm-work'
        Write-Host '==> Building release-optimized olang, olang-test, and WASM libolang_rt.a runtimes...'
        & cargo build --release --locked -p olang-driver -p olang-test
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
        & cargo build --release --locked -p olang-rt --target wasm32-wasip1 --target wasm32-wasip1-threads
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    }
    else {
        Write-Host '==> Building release-optimized olang, olang_rt, and olang-test...'
        & cargo build --release --locked -p olang-driver -p olang-rt -p olang-test
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    }

    Write-Host '==> Running benchmark suite and updating table in BENCHMARKS.md...'
    $SuiteDir = Join-Path $RepoRoot 'benchmarks/suite'
    $MarkdownOut = Join-Path $RepoRoot 'BENCHMARKS.md'

    & cargo run --release --locked --quiet -p olang-test -- benchmark `
        --suite-dir $SuiteDir `
        --markdown-out $MarkdownOut `
        --work-dir $WorkDir `
        @args
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
