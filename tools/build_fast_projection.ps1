# Build only the optional Windows x64 CPU projection library for RealSense.
$ErrorActionPreference = 'Stop'
$here = Join-Path (Split-Path $PSScriptRoot) 'holosync\fast_projection_native'
$source = Join-Path $here 'project.cpp'
$out = Join-Path $here 'build'
$null = New-Item -ItemType Directory -Path $out -Force
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'MSVC x64 C++ tools not found' }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $source).Hash.Substring(0,16).ToLowerInvariant()
$dll = "projection_$hash.dll"
Push-Location -LiteralPath $out
try {
    & $env:ComSpec /d /c "call ""$vcvars"" >nul && cl /nologo /O2 /fp:precise /MT /LD /EHsc ""$source"" /link /OUT:$dll"
    if ($LASTEXITCODE -ne 0) { throw 'Projection build failed' }
    Write-Output (Join-Path $out $dll)
} finally { Pop-Location }
