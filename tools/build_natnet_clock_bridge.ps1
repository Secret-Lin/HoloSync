param(
    [string]$SdkDirectory = (Join-Path $PSScriptRoot '..\vendor\NatNetSDK\NativeClient')
)

$ErrorActionPreference = 'Stop'
$sdk = (Resolve-Path -LiteralPath $SdkDirectory).Path
$source = Join-Path $sdk 'natnet_clock_bridge.cpp'
$library = Join-Path $sdk 'NatNetLib.lib'
$dll = Join-Path $sdk 'NatNetLib.dll'
$output = Join-Path $PSScriptRoot 'natnet_clock_bridge.exe'
$outputDll = Join-Path $PSScriptRoot 'NatNetLib.dll'

foreach ($required in @($source, $library, $dll)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Missing NatNet SDK build input: $required"
    }
}

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path -LiteralPath $vswhere)) {
    throw 'Visual Studio Installer vswhere.exe was not found. Install the Visual C++ x64 build tools.'
}
$vsInstall = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsInstall) {
    throw 'Visual C++ x64 build tools were not found in Visual Studio.'
}
$vcvars = Join-Path $vsInstall 'VC\Auxiliary\Build\vcvars64.bat'
if (-not (Test-Path -LiteralPath $vcvars)) {
    throw "Visual Studio compiler environment was not found: $vcvars"
}

$command = 'call "{0}" >nul && cl.exe /nologo /EHsc /O2 /MT /std:c++14 /DNATNETLIB_IMPORTS /DWIN32 /D_CRT_SECURE_NO_WARNINGS /I "{1}" "{2}" /Fe:"{3}" /link "{4}" ws2_32.lib' -f $vcvars, $sdk, $source, $output, $library
& $env:ComSpec /d /s /c $command
if ($LASTEXITCODE -ne 0) {
    throw "NatNet clock bridge build failed with exit code $LASTEXITCODE"
}
Copy-Item -LiteralPath $dll -Destination $outputDll -Force
Write-Host "Built $output"
