#requires -Version 5.1
<#
.SYNOPSIS
Prepare and verify the Windows build prerequisites for AutoHuman.
.DESCRIPTION
Find UE 5.8 and reuse compatible MSVC, Windows SDK and .NET Framework SDK
installations. Install missing prerequisites using Microsoft VS 2022 Build Tools,
and install the x64 Visual C++ Redistributable if its runtime files are missing.
without installing the Visual Studio IDE. Installation requires Internet access,
may download several GB, and prompts for UAC elevation. No automatic restart.
Use the engine's Windows_SDK.json compatibility rules and build a temporary
MetaHuman plugin to verify compilation. The .NET Framework SDK (NETFXSDK) is a
separate requirement from UE's bundled .NET SDK; SwarmInterface requires it.
This standalone script does not configure SSH, connect to servers, install UE or
MetaHuman content, or modify the AutoHuman repository or project configuration.
Logs: %LOCALAPPDATA%\AutoHuman\WindowsSetup. If the default path is too long
or contains non-ASCII characters, use AutoHumanWindowsSetup in Public Documents.
Exit codes: 0 = requested checks passed; 1 = failed; 3010 = restart and rerun.
.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_autohuman_windows.ps1 -EnginePath D:\UE_5.8
.EXAMPLE
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_autohuman_windows.ps1 -EnginePath D:\UE_5.8 -CheckOnly
.EXAMPLE
# Static checks only; does not install or verify actual compilation.
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_autohuman_windows.ps1 -EnginePath D:\UE_5.8 -CheckOnly -SkipCompile
.EXAMPLE
# Use a pre-downloaded Microsoft bootstrapper (component downloads still require Internet access).
.\setup_autohuman_windows.ps1 -EnginePath D:\UE_5.8 -InstallerPath D:\Downloads\vs_buildtools.exe
.LINK
https://learn.microsoft.com/en-us/visualstudio/install/use-command-line-parameters-to-install-visual-studio?view=vs-2022
.LINK
https://learn.microsoft.com/en-us/visualstudio/install/workload-component-id-vs-build-tools?view=vs-2022
#>
[CmdletBinding()]
param(
    [Alias('Engine')][string]$EnginePath,
    [switch]$CheckOnly,
    [switch]$SkipCompile,
    [string]$InstallerPath,
    [string]$RuntimeInstallerPath,
    [string]$ToolsInstallPath,
    [string]$CacheDirectory = (Join-Path $env:LOCALAPPDATA 'AutoHuman\WindowsSetup')
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$script:Checks = New-Object 'System.Collections.Generic.List[object]'
$script:Report = [ordered]@{
    script_version = '2.0'
    scope = 'local_cpp_only'; status = 'checking'; time = (Get-Date).ToString('o')
    check_only = [bool]$CheckOnly; compile = 'not_run'; engine = $null
    checks = $script:Checks
}
$script:RestartRequired = $false
$script:SetupLock = $null

function Write-Check([string]$Name, [string]$Detail) {
    Write-Host "[OK] $Name - $Detail" -ForegroundColor Green
    $script:Checks.Add([ordered]@{ name = $Name; detail = $Detail })
}

function Write-Utf8([string]$Path, [string]$Text) {
    [System.IO.File]::WriteAllText($Path, $Text, (New-Object System.Text.UTF8Encoding($false)))
}

function Find-Engine {
    if ($EnginePath) { return (Resolve-Path -LiteralPath $EnginePath).ProviderPath }
    $candidates = New-Object 'System.Collections.Generic.List[string]'
    $launcherFile = Join-Path $env:ProgramData 'Epic\UnrealEngineLauncher\LauncherInstalled.dat'
    if (Test-Path -LiteralPath $launcherFile) {
        try {
            foreach ($item in (Get-Content -LiteralPath $launcherFile -Raw | ConvertFrom-Json).InstallationList) {
                if ($item.AppName -eq 'UE_5.8') { $candidates.Add($item.InstallLocation) }
            }
        } catch { Write-Host '[WARNING] Could not read Epic launcher metadata; checking other engine locations.' -ForegroundColor Yellow }
    }
    foreach ($regPath in @('HKLM:\SOFTWARE\EpicGames\Unreal Engine\5.8',
                          'HKLM:\SOFTWARE\WOW6432Node\EpicGames\Unreal Engine\5.8')) {
        $reg = Get-ItemProperty -LiteralPath $regPath -ErrorAction SilentlyContinue
        if ($reg -and $reg.PSObject.Properties['InstalledDirectory']) { $candidates.Add($reg.InstalledDirectory) }
    }
    $candidates.Add((Join-Path $env:ProgramFiles 'Epic Games\UE_5.8'))
    foreach ($drive in Get-PSDrive -PSProvider FileSystem) {
        $candidates.Add((Join-Path $drive.Root 'UE_5.8'))
        $candidates.Add((Join-Path $drive.Root 'Unreal\UE_5.8'))
    }
    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        try {
            if (Test-Path -LiteralPath (Join-Path $candidate 'Engine\Build\Build.version') -ErrorAction SilentlyContinue) {
                $v = Get-Content -LiteralPath (Join-Path $candidate 'Engine\Build\Build.version') -Raw | ConvertFrom-Json
                if ($v.MajorVersion -eq 5 -and $v.MinorVersion -eq 8) { return $candidate }
            }
        } catch { continue }
    }
    throw 'UE 5.8 was not found. Specify -EnginePath "D:\UE_5.8" (the directory containing Engine).'
}

function Test-VersionRange([version]$Version, [string]$Range) {
    $bounds = $Range.Split('-')
    if ($bounds.Count -ne 2) { throw "Cannot parse the UE version range: $Range" }
    return ($Version -ge [version]$bounds[0] -and $Version -le [version]$bounds[1])
}

function Get-VisualStudios([switch]$IncludeIncomplete) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (!(Test-Path -LiteralPath $vswhere)) { return }
    $previousEncoding = [Console]::OutputEncoding
    try {
        [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
        $raw = & $vswhere -all -products '*' -format json -utf8
        if ($LASTEXITCODE -ne 0) { throw 'vswhere failed. Repair Visual Studio Installer and rerun this script.' }
    } finally { [Console]::OutputEncoding = $previousEncoding }
    foreach ($instance in ($raw -join "`n" | ConvertFrom-Json)) {
        if (($IncludeIncomplete -or $instance.isComplete) -and !$instance.isPrerelease) { $instance }
    }
}

function Get-CompatibleCompilers($Rules) {
    foreach ($instance in @(Get-VisualStudios)) {
        $tools = Join-Path $instance.installationPath 'VC\Tools\MSVC'
        if (!(Test-Path -LiteralPath $tools)) { continue }
        foreach ($folder in Get-ChildItem -LiteralPath $tools -Directory) {
            $cl = Join-Path $folder.FullName 'bin\Hostx64\x64\cl.exe'
            if (!(Test-Path -LiteralPath $cl)) { continue }
            $info = (Get-Item -LiteralPath $cl).VersionInfo
            # Read the patched compiler version, not the folder version (14.44.35207 may contain cl.exe 19.44.35229).
            $version = [version]("14.{0}.{1}" -f $info.FileMinorPart, $info.FileBuildPart)
            if ($version -lt [version]$Rules.MinimumVisualCppVersion) { continue }
            $banned = @($Rules.BannedVisualCppVersions | Where-Object { Test-VersionRange $version $_ })
            if ($banned.Count) { continue }
            if (!(Test-Path -LiteralPath (Join-Path $folder.FullName 'include\vector'))) { continue }
            if (!(Test-Path -LiteralPath (Join-Path $folder.FullName 'lib\x64\libcmt.lib'))) { continue }
            $preferred = @($Rules.PreferredVisualCppVersions | Where-Object { Test-VersionRange $version $_ }).Count -gt 0
            [pscustomobject]@{ version = $version; preferred = $preferred; path = $folder.FullName }
        }
    }
}

function Get-CompatibleSDKs($Rules) {
    $roots = @((Join-Path ${env:ProgramFiles(x86)} 'Windows Kits\10'))
    foreach ($regPath in @('HKLM:\SOFTWARE\Microsoft\Windows Kits\Installed Roots',
                          'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows Kits\Installed Roots')) {
        $reg = Get-ItemProperty -LiteralPath $regPath -ErrorAction SilentlyContinue
        if ($reg -and $reg.PSObject.Properties['KitsRoot10']) { $roots += $reg.KitsRoot10 }
    }
    foreach ($root in ($roots | Select-Object -Unique)) {
        $include = Join-Path $root 'Include'
        if (!(Test-Path -LiteralPath $include)) { continue }
        foreach ($folder in Get-ChildItem -LiteralPath $include -Directory) {
            $version = $null
            if (![version]::TryParse($folder.Name, [ref]$version)) { continue }
            if ($version -lt [version]$Rules.MinVersion -or $version -gt [version]$Rules.MaxVersion) { continue }
            $v = $folder.Name
            $files = @("Include\$v\um\Windows.h", "Include\$v\shared\sdkddkver.h", "Include\$v\ucrt\stdio.h",
                       "Lib\$v\um\x64\kernel32.lib", "Lib\$v\ucrt\x64\ucrt.lib", "bin\$v\x64\rc.exe", "bin\$v\x64\mt.exe")
            $missing = @($files | Where-Object { !(Test-Path -LiteralPath (Join-Path $root $_)) })
            if (!$missing.Count) { [pscustomobject]@{ version = $version; path = $root } }
        }
    }
}

function Get-NetFxSDKs {
    # UBT discovers NETFXSDK through KitsInstallationFolder registration.
    # A modern dotnet SDK or a .NET Framework runtime alone does not satisfy this.
    foreach ($regPath in @('HKLM:\SOFTWARE\WOW6432Node\Microsoft\Microsoft SDKs\NETFXSDK',
                          'HKLM:\SOFTWARE\Microsoft\Microsoft SDKs\NETFXSDK')) {
        foreach ($key in @(Get-ChildItem -LiteralPath $regPath -ErrorAction SilentlyContinue)) {
            $version = $null
            if (![version]::TryParse($key.PSChildName, [ref]$version) -or $version -lt [version]'4.6') { continue }
            $entry = Get-ItemProperty -LiteralPath $key.PSPath -ErrorAction SilentlyContinue
            if (!$entry -or !$entry.PSObject.Properties['KitsInstallationFolder'] -or !$entry.KitsInstallationFolder) { continue }
            $root = $entry.KitsInstallationFolder
            $files = @('Include\um\mscoree.h', 'Lib\um\x64\mscoree.lib')
            $missing = @($files | Where-Object { !(Test-Path -LiteralPath (Join-Path $root $_) -PathType Leaf) })
            if (!$missing.Count) { [pscustomobject]@{ version = $version; path = $root } }
        }
    }
}

function Get-RequiredRuntimeVersion($Rules, $Compilers) {
    # The redistributable must be at least as recent as the compiler used by UE.
    $versions = @([version]'14.44')
    foreach ($range in $Rules.PreferredVisualCppVersions) { $versions += [version]($range.Split('-')[0]) }
    foreach ($compiler in $Compilers) { $versions += [version]$compiler.version }
    return ($versions | Sort-Object -Descending | Select-Object -First 1)
}

function Test-VCRuntime([version]$MinimumVersion = [version]'14.44') {
    foreach ($name in @('vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll')) {
        $path = Join-Path $env:SystemRoot ("System32\" + $name)
        if (!(Test-Path -LiteralPath $path -PathType Leaf)) { return $false }
        $info = (Get-Item -LiteralPath $path).VersionInfo
        if ([version]("{0}.{1}.{2}" -f $info.FileMajorPart, $info.FileMinorPart, $info.FileBuildPart) -lt $MinimumVersion) { return $false }
    }
    return $true
}

function Get-MissingPrerequisites($Compilers, $SDKs, $NetFxSDKs, [bool]$RuntimeReady = $true) {
    if (!@($Compilers).Count) { 'UE-compatible MSVC' }
    if (!@($SDKs).Count) { 'complete Windows SDK' }
    if (!@($NetFxSDKs).Count) { '.NET Framework SDK (NETFXSDK; required by SwarmInterface)' }
    if (!$RuntimeReady) { 'compatible x64 Visual C++ runtime' }
}

function Test-MicrosoftSignature([string]$Path) {
    $signature = Get-AuthenticodeSignature -LiteralPath $Path
    return ($signature.Status -eq 'Valid' -and $signature.SignerCertificate -and
            $signature.SignerCertificate.Subject -match 'O=Microsoft Corporation(?:,|$)')
}

function Get-MicrosoftInstaller([string]$ProvidedPath, [string]$Url, [string]$FileName) {
    if ($ProvidedPath) {
        $path = (Resolve-Path -LiteralPath $ProvidedPath).ProviderPath
        if (!(Test-MicrosoftSignature $path)) { throw 'The installer failed Microsoft Corporation signature verification. Execution was blocked.' }
        return $path
    }
    $path = Join-Path $CacheDirectory $FileName
    if ((Test-Path -LiteralPath $path -PathType Leaf) -and (Test-MicrosoftSignature $path)) { return $path }
    $temporary = $path + '.download'
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    $previousProgress = $ProgressPreference
    try {
        $ProgressPreference = 'SilentlyContinue'
        for ($attempt = 1; $attempt -le 3; $attempt++) {
            try {
                Write-Host "Downloading $FileName from Microsoft (attempt $attempt/3)."
                Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $temporary -TimeoutSec 180
                # Validate before replacing a cached installer or executing the download.
                if (!(Test-MicrosoftSignature $temporary)) { throw 'Downloaded file failed Microsoft signature verification.' }
                Move-Item -LiteralPath $temporary -Destination $path -Force
                return $path
            } catch {
                if ($attempt -eq 3) { throw "Unable to obtain a verified Microsoft installer from $Url. Check Internet/proxy access or provide the installer path. Details: $($_.Exception.Message)" }
                Start-Sleep -Seconds (2 * $attempt)
            }
        }
    } finally { $ProgressPreference = $previousProgress }
}

function Invoke-Installer([string]$Exe, [string[]]$InstallerArgs) {
    # Windows PowerShell joins Start-Process arguments; quote each dynamic path explicitly.
    foreach ($value in $InstallerArgs) {
        if ($value.Contains('"') -or $value.Contains("`n") -or $value.Contains("`r")) {
            throw 'Installer arguments must not contain embedded quotes or line breaks.'
        }
    }
    $argumentLine = ($InstallerArgs | ForEach-Object { '"' + $_ + '"' }) -join ' '
    Write-Host ('Starting the Microsoft installer. Approve the UAC elevation prompt. Arguments: ' + $argumentLine)
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        try { $process = Start-Process -FilePath $Exe -ArgumentList $argumentLine -Verb RunAs -WindowStyle Hidden -Wait -PassThru }
        catch { throw "Could not start/elevate the installer. Approve the UAC prompt and rerun. Details: $($_.Exception.Message)" }
        if ($process.ExitCode -ne 1618 -or $attempt -eq 3) { break }
        Write-Host '[WARNING] Another installation is in progress. Retrying in 10 seconds.' -ForegroundColor Yellow
        Start-Sleep -Seconds 10
    }
    if ($process.ExitCode -in @(3010, 1641)) { $script:RestartRequired = $true; return }
    if ($process.ExitCode -ne 0) {
        throw "Microsoft prerequisite installation failed (exit code $($process.ExitCode)). See %TEMP%\dd_*.log or the VC runtime installer log. For code 1618, wait for other installations to finish and retry."
    }
}

function Install-CppTools($Rules, [switch]$NetFxOnly) {
    $component = @($Rules.VisualStudio2022SuggestedComponents | Where-Object { $_ -match '\.x86\.x64$' })
    if ($component.Count -ne 1 -or $component[0] -notmatch '\.VC\.14\.44\.') {
        throw 'This engine specifies an unverified VS2022 toolset. Check Windows_SDK.json before installing tools.'
    }
    $sdkBuild = ([version]$Rules.MainVersion).Build
    $components = @('Microsoft.Net.Component.4.8.SDK', 'Microsoft.Net.Component.4.8.TargetingPack')
    if (!$NetFxOnly) {
        $components += @('Microsoft.VisualStudio.Workload.VCTools', $component[0],
                         'Microsoft.VisualStudio.Component.VC.14.44.17.14.ATL', "Microsoft.VisualStudio.Component.Windows11SDK.$sdkBuild")
    }
    $exe = Get-MicrosoftInstaller $InstallerPath 'https://aka.ms/vs/17/release/vs_buildtools.exe' 'vs_buildtools.exe'
    $existing = @(Get-VisualStudios -IncludeIncomplete | Where-Object {
        $_.productId -eq 'Microsoft.VisualStudio.Product.BuildTools' -and ([version]$_.installationVersion).Major -eq 17
    })
    $target = $ToolsInstallPath
    if (!$target -and $existing.Count) { $target = $existing[0].installationPath }
    if (!$target) { $target = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\2022\BuildTools' }
    $target = [IO.Path]::GetFullPath($target)
    $matches = @($existing | Where-Object { $_.installationPath.TrimEnd('\') -eq $target.TrimEnd('\') })
    $common = @('--installPath', $target, '--passive', '--norestart', '--wait')
    if ($matches.Count) {
        # Apply servicing updates to avoid retaining an installed compiler version banned by UE.
        # NETFXSDK-only repairs keep an already validated compiler unchanged.
        if (!$NetFxOnly) {
            Invoke-Installer $exe (@('update') + $common)
            if ($script:RestartRequired) { return }
        }
        $installArgs = @('modify') + $common
    } else { $installArgs = $common }
    foreach ($componentId in $components) { $installArgs += @('--add', $componentId) }
    Invoke-Installer $exe $installArgs
}

function Install-VCRuntime {
    $exe = Get-MicrosoftInstaller $RuntimeInstallerPath 'https://aka.ms/vc14/vc_redist.x64.exe' 'vc_redist.x64.exe'
    Invoke-Installer $exe @('/install', '/passive', '/norestart', '/log', (Join-Path $CacheDirectory 'vc_runtime_install.log'))
}

function Test-BuildPaths([string]$Engine) {
    if ($CacheDirectory -match '[^\x00-\x7F]|[!%&^|<>]' -or $Engine -match '[^\x00-\x7F]|[!%&^|<>]') {
        throw 'UE batch tools require ASCII paths without shell metacharacters. Use a simple engine path and rerun with -CacheDirectory C:\AHSetup.'
    }
    $longestOutput = Join-Path $CacheDirectory 'p-12345678\Plugins\AHCppProbe\Intermediate\Build\Win64\x64\UnrealEditor\Development\AHCppProbe\UnrealEditor-AHCppProbe.dll.rsp'
    if ($longestOutput.Length -gt 245) {
        throw 'The cache path is too long for UE compilation. Rerun with a shorter path, such as -CacheDirectory C:\AHSetup.'
    }
}

function Test-UnrealCompile([string]$Engine, [string]$Python) {
    Test-BuildPaths $Engine
    $probe = Join-Path $CacheDirectory ('p-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
    $module = Join-Path $probe 'Plugins\AHCppProbe\Source\AHCppProbe'
    New-Item -ItemType Directory -Path $module -Force | Out-Null
    $pluginNames = @('MetaHuman', 'MetaHumanCharacter', 'MetaHumanGenerator', 'PythonScriptPlugin', 'EditorScriptingUtilities')
    $plugins = @($pluginNames | ForEach-Object { @{ Name = $_; Enabled = $true } })
    $project = Join-Path $probe 'AutoHumanCppCheck.uproject'
    Write-Utf8 $project (@{ FileVersion = 3; EngineAssociation = '5.8'; Plugins = @(@{ Name = 'AHCppProbe'; Enabled = $true }) + $plugins } | ConvertTo-Json -Depth 8)
    Write-Utf8 (Join-Path $probe 'Plugins\AHCppProbe\AHCppProbe.uplugin') (@{
        FileVersion = 3; Version = 1; VersionName = '1.0'; FriendlyName = 'AutoHuman C++ check'
        CanContainContent = $false; Modules = @(@{ Name = 'AHCppProbe'; Type = 'Editor'; LoadingPhase = 'Default' })
        Plugins = $plugins
    } | ConvertTo-Json -Depth 8)
    Write-Utf8 (Join-Path $module 'AHCppProbe.Build.cs') @'
using UnrealBuildTool;
public class AHCppProbe : ModuleRules
{
    public AHCppProbe(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PrivateDependencyModuleNames.AddRange(new[] { "Core", "CoreUObject", "Engine", "UnrealEd", "MetaHumanIdentity", "MetaHumanCharacter" });
    }
}
'@
    Write-Utf8 (Join-Path $module 'AHCppProbe.cpp') @'
#include "Modules/ModuleManager.h"
#include "MetaHumanIdentity.h"
#include "MetaHumanCharacter.h"
class FAHCppProbe : public IModuleInterface
{
    virtual void StartupModule() override
    {
        check(UMetaHumanIdentity::StaticClass());
        check(UMetaHumanCharacter::StaticClass());
    }
};
IMPLEMENT_MODULE(FAHCppProbe, AHCppProbe)
'@
    $buildScript = Join-Path $probe 'build_probe.py'
    Write-Utf8 $buildScript @'
import os, subprocess, sys
from pathlib import Path
engine, project, log = map(Path, sys.argv[1:])
env = os.environ.copy()
env["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
env["DOTNET_SKIP_FIRST_TIME_EXPERIENCE"] = "1"
env["DOTNET_CLI_UI_LANGUAGE"] = "en-US"
env["VSLANG"] = "1033"
command = [str(engine / "Engine/Build/BatchFiles/Build.bat"), "UnrealEditor", "Win64", "Development",
           "-Project=" + str(project), "-MaxParallelActions=2", "-NoHotReloadFromIDE", "-NoEngineChanges", "-NoUBA", "-WaitMutex"]
with log.open("wb") as stream:
    process = subprocess.Popen(command, cwd=engine / "Engine/Build/BatchFiles", env=env,
                               stdout=stream, stderr=subprocess.STDOUT)
    try:
        code = process.wait(timeout=1200)
    except subprocess.TimeoutExpired:
        # Only stop this probe's child process tree, never other UE editors/builds.
        subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"], stdout=stream, stderr=subprocess.STDOUT)
        process.wait(timeout=30)
        print("UE build timed out after 1200 seconds; inspect " + str(log), file=sys.stderr)
        code = 1
sys.exit(code)
'@
    $log = Join-Path $probe 'compile.log'
    $script:Report['compile_log'] = $log
    Write-Host "Compiling a MetaHuman test plugin. The first build may take several minutes. Log: $log"
    & $Python -I -B $buildScript $Engine $project $log
    $buildExit = $LASTEXITCODE
    $binary = Join-Path $probe 'Plugins\AHCppProbe\Binaries\Win64\UnrealEditor-AHCppProbe.dll'
    if ($buildExit -ne 0 -or !(Test-Path -LiteralPath $binary)) {
        if (Test-Path -LiteralPath $log) { Get-Content -LiteralPath $log -Tail 35 | ForEach-Object { Write-Host $_ } }
        throw "UE compilation failed (exit code $buildExit). See the build log: $log"
    }
    $script:Report['compile'] = 'passed'
    Write-Check 'UE compilation' $binary
}

try {
    if ($env:OS -ne 'Windows_NT' -or ![Environment]::Is64BitProcess -or $env:PROCESSOR_ARCHITECTURE -ne 'AMD64') {
        throw 'Run 64-bit PowerShell on x64 Windows. ARM64 and 32-bit processes are not supported.'
    }
    $CacheDirectory = [IO.Path]::GetFullPath($CacheDirectory)
    $osBuild = [int](Get-ItemProperty -LiteralPath 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion').CurrentBuildNumber
    if ($osBuild -lt 10240) { throw 'Windows 10/11 x64 is required. Older Windows releases are not supported.' }
    if (!$PSBoundParameters.ContainsKey('CacheDirectory') -and
        ($CacheDirectory -match '[^\x00-\x7F]|[!%&^|<>]' -or $CacheDirectory.Length -gt 105)) {
        $CacheDirectory = Join-Path $env:PUBLIC 'Documents\AutoHumanWindowsSetup'
        Write-Host "Using an alternate cache directory to avoid UE encoding/path-length limits: $CacheDirectory"
    }
    New-Item -ItemType Directory -Path $CacheDirectory -Force | Out-Null
    try {
        $script:SetupLock = [IO.File]::Open((Join-Path $CacheDirectory 'setup.lock'), [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
    } catch {
        throw 'Cannot lock the setup cache. Close other setup instances, or choose a writable cache directory with -CacheDirectory.'
    }
    $EnginePath = Find-Engine
    if (!$SkipCompile) { Test-BuildPaths $EnginePath }
    $script:Report['engine'] = $EnginePath
    $version = Get-Content -LiteralPath (Join-Path $EnginePath 'Engine\Build\Build.version') -Raw | ConvertFrom-Json
    if ($version.MajorVersion -ne 5 -or $version.MinorVersion -ne 8) { throw 'This script supports UE 5.8 only.' }
    foreach ($relative in @('Engine\Binaries\Win64\UnrealEditor-Cmd.exe', 'Engine\Build\BatchFiles\Build.bat',
                            'Engine\Binaries\ThirdParty\Python3\Win64\python.exe', 'Engine\Config\Windows\Windows_SDK.json')) {
        if (!(Test-Path -LiteralPath (Join-Path $EnginePath $relative))) { throw "The UE installation is incomplete: missing $relative. Verify the installation in Epic Games Launcher." }
    }
    Write-Check 'UE 5.8' ("{0}.{1}.{2} - {3}" -f $version.MajorVersion, $version.MinorVersion, $version.PatchVersion, $EnginePath)
    $python = Join-Path $EnginePath 'Engine\Binaries\ThirdParty\Python3\Win64\python.exe'
    $pluginFiles = @(Get-ChildItem -LiteralPath (Join-Path $EnginePath 'Engine\Plugins') -Recurse -Filter '*.uplugin' -File)
    foreach ($name in @('MetaHuman', 'MetaHumanCharacter', 'MetaHumanGenerator', 'PythonScriptPlugin', 'EditorScriptingUtilities')) {
        $found = @($pluginFiles | Where-Object { $_.BaseName -eq $name })
        if (!$found.Count) { throw "Required UE plugin not found: $name. Install the UE 5.8 MetaHuman plugins and content through Epic." }
    }
    Write-Check 'UE plugin descriptors' 'MetaHuman / Character / Generator / Python / EditorScriptingUtilities'
    $rules = Get-Content -LiteralPath (Join-Path $EnginePath 'Engine\Config\Windows\Windows_SDK.json') -Raw | ConvertFrom-Json
    $compilers = @(Get-CompatibleCompilers $rules)
    $sdks = @(Get-CompatibleSDKs $rules)
    $netFxSDKs = @(Get-NetFxSDKs)
    $runtimeMinimum = Get-RequiredRuntimeVersion $rules $compilers
    $script:Report['runtime_minimum_version'] = $runtimeMinimum.ToString()
    $runtimeReady = Test-VCRuntime $runtimeMinimum
    $missing = @(Get-MissingPrerequisites $compilers $sdks $netFxSDKs $runtimeReady)
    $script:Report['missing_prerequisites'] = $missing
    if ($missing.Count) {
        $script:Report['missing_prerequisites'] = $missing
        Write-Host ('[MISSING] ' + ($missing -join '; ')) -ForegroundColor Yellow
        if ($CheckOnly) { throw ('Missing prerequisites: ' + ($missing -join '; ') + '. Rerun without -CheckOnly to install them.') }
        if (!$compilers.Count -or !$sdks.Count -or !$netFxSDKs.Count) {
            $netFxOnly = $compilers.Count -gt 0 -and $sdks.Count -gt 0
            Install-CppTools $rules -NetFxOnly:$netFxOnly
        }
        # Tool installation may also supply runtime DLLs. Recheck before downloading.
        if (!$script:RestartRequired) {
            $compilers = @(Get-CompatibleCompilers $rules)
            $runtimeMinimum = Get-RequiredRuntimeVersion $rules $compilers
            $script:Report['runtime_minimum_version'] = $runtimeMinimum.ToString()
            if (!(Test-VCRuntime $runtimeMinimum)) { Install-VCRuntime }
        }
        if ($script:RestartRequired) {
            $script:Report['status'] = 'restart_required'
            Write-Host '[WARNING] The Microsoft installer requires a restart. Restart Windows and rerun this script to complete verification.' -ForegroundColor Yellow
        } else {
            $compilers = @(Get-CompatibleCompilers $rules)
            $sdks = @(Get-CompatibleSDKs $rules)
            $netFxSDKs = @(Get-NetFxSDKs)
            $runtimeReady = Test-VCRuntime $runtimeMinimum
            $missing = @(Get-MissingPrerequisites $compilers $sdks $netFxSDKs $runtimeReady)
            $script:Report['missing_prerequisites'] = $missing
            if ($missing.Count) { throw ('Prerequisites still missing after installation: ' + ($missing -join '; ') + '. Check %TEMP%\dd_*.log, then restart Windows if requested and rerun.') }
        }
    }
    if (!$script:RestartRequired) {
        $compiler = $compilers | Sort-Object -Property @{ Expression = 'preferred'; Descending = $true }, @{ Expression = 'version'; Descending = $true } | Select-Object -First 1
        $sdk = $sdks | Sort-Object version -Descending | Select-Object -First 1
        Write-Check 'Compatible MSVC' ("{0} - {1}" -f $compiler.version, $compiler.path)
        Write-Check 'Complete Windows SDK' ("{0} - {1}" -f $sdk.version, $sdk.path)
        $netFxSDK = $netFxSDKs | Sort-Object version -Descending | Select-Object -First 1
        Write-Check '.NET Framework SDK (NETFXSDK)' ("{0} - {1}" -f $netFxSDK.version, $netFxSDK.path)
        Write-Check 'Visual C++ x64 runtime' "Required runtime DLLs are present (minimum $runtimeMinimum)."
        # Do not launch Python until missing VC runtime prerequisites have been repaired.
        & $python -I -B -c "import sys; print('UE Python: ' + sys.version.split()[0]); assert sys.version_info >= (3, 10)"
        if ($LASTEXITCODE -ne 0) { throw 'UE Python could not start successfully. Verify the UE installation and prerequisites.' }
        Write-Check 'UE Python' $python
        if ($SkipCompile) {
            $script:Report['compile'] = 'skipped'
            $script:Report['status'] = 'static_checks_passed'
            Write-Host '[WARNING] Static checks passed. UE compilation was skipped; complete build readiness has not been verified.' -ForegroundColor Yellow
        } else {
            Test-UnrealCompile $EnginePath $python
            $script:Report['status'] = 'cpp_ready'
            Write-Host 'Local build prerequisites and UE compilation passed. SSH, server execution, GPU rendering and the full character pipeline were not tested.' -ForegroundColor Green
        }
    }
} catch {
    $script:Report['status'] = 'failed'
    $script:Report['error'] = $_.Exception.Message
    Write-Host ('[FAILED] ' + $_.Exception.Message) -ForegroundColor Red
} finally {
    if ($null -ne $script:SetupLock) {
        $reportFile = Join-Path $CacheDirectory 'latest-report.json'
        try {
            Write-Utf8 $reportFile ($script:Report | ConvertTo-Json -Depth 8)
            Write-Host "Report: $reportFile"
        } catch {
            $script:Report['status'] = 'failed'
            Write-Host "[FAILED] Could not save the report: $reportFile. Check the cache directory permissions." -ForegroundColor Red
        }
        $script:SetupLock.Dispose()
    }
}
if ($script:Report['status'] -eq 'failed') { exit 1 }
if ($script:RestartRequired) { exit 3010 }
exit 0
