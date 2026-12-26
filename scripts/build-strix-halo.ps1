# Run from any directory. Example: .\scripts\build-strix-halo.ps1 -Jobs 6 -Targets llama-bench,llama-server
[CmdletBinding()]
param(
    [ValidateRange(1, 256)]
    [int] $Jobs = [Math]::Min(8, [Environment]::ProcessorCount),
    [ValidateNotNullOrEmpty()]
    [ValidatePattern('\A[a-zA-Z0-9][a-zA-Z0-9_-]*\z')]
    [string[]] $Targets = @('llama-bench', 'llama-server', 'llama-cli', 'llama-perplexity', 'test-backend-ops')
)

$ErrorActionPreference = 'Stop'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path -LiteralPath $vswhere)) {
    throw 'Install Visual Studio Build Tools with Desktop development with C++ and a Windows SDK.'
}
$install = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $install) { throw 'Visual Studio x64 C++ tools were not found.' }
$vcvars = Join-Path $install 'VC\Auxiliary\Build\vcvars64.bat'

# Keep the developer environment in a child shell. The preset supplies the local HIP SDK.
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    $command = 'call "{0}" && cmake --preset windows-gfx1151 && cmake --build --preset windows-gfx1151 --parallel {1} --target {2}' -f $vcvars, $Jobs, ($Targets -join ' ')
    # CMake writes status messages to stderr. Check its exit code even when the caller redirects output.
    & $env:ComSpec /d /c "($command) 2>&1"
    if ($LASTEXITCODE -ne 0) { throw "Strix Halo build failed with exit code $LASTEXITCODE" }
    Write-Host "Built $($Targets -join ', ') in $PWD\build-hip\bin"
} finally {
    Pop-Location
}
