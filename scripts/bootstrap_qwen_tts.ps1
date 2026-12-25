#requires -Version 5.1
<#
.SYNOPSIS
  OpenVTS-Live isolated venv installer for xhigh tier: Qwen3-TTS 1.7B.
.DESCRIPTION
  Creates an isolated virtual environment at <TargetDir>\qwen_tts_venv so
  qwen-tts==0.1.1, transformers==4.57.3, and accelerate==1.12.0 never disturb
  the host/system Python environment (e.g. transformers 5.x).
  Uses --system-site-packages when the target Python already provides working
  matching torch + torchaudio (CUDA or AMD ROCm) so large wheels are reused
  without re-downloading.
  Strictly enforces -DeviceMode, invalidates stale ready stamps before
  mutating an existing venv, checks live imports in -CheckOnly with zero
  network dependency, and writes an atomic .qwen_tts_ready.json stamp.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)]
    [string]$TargetDir = '',

    [Parameter(Mandatory = $false)]
    [string]$PythonExe = '',

    [Parameter(Mandatory = $false)]
    [ValidateSet('auto', 'cpu', 'gpu', 'cuda', 'rocm')]
    [string]$DeviceMode = 'auto',

    [Parameter(Mandatory = $false)]
    [ValidateSet('auto', 'cn', 'global')]
    [string]$MirrorMode = 'auto',

    [switch]$CheckOnly
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch { }

Add-Type -AssemblyName System.IO.Compression.FileSystem

$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
try {
    [Console]::OutputEncoding = $Utf8NoBom
} catch { }

function Invoke-StreamingDownload {
    param(
        [Parameter(Mandatory = $true)][string]$Url,
        [Parameter(Mandatory = $true)][string]$Destination,
        [Parameter(Mandatory = $true)][string]$Label,
        [int]$TimeoutSec = 300
    )
    $safeLabel = ([System.IO.Path]::GetFileName($Label) -replace '\s+', '_')
    if ([string]::IsNullOrWhiteSpace($safeLabel)) { $safeLabel = 'download.bin' }
    $req = [System.Net.HttpWebRequest]::Create($Url)
    $req.Method = 'GET'
    $req.AllowAutoRedirect = $true
    $req.Timeout = [Math]::Max(15, $TimeoutSec) * 1000
    $req.ReadWriteTimeout = [Math]::Max(30, $TimeoutSec) * 1000
    $req.UserAgent = 'OpenVTS-Live-Installer/1.0'
    $resp = $null
    $respStream = $null
    $fileStream = $null
    try {
        $resp = [System.Net.HttpWebResponse]$req.GetResponse()
        $contentLen = [int64]$resp.ContentLength
        $totalBytes = if ($contentLen -gt 0) { $contentLen } else { [int64]0 }
        $respStream = $resp.GetResponseStream()
        $fileStream = New-Object System.IO.FileStream($Destination, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
        $buffer = New-Object byte[] 65536
        $received = [int64]0
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $lastEmitMs = [int64]-1000
        while (($read = $respStream.Read($buffer, 0, $buffer.Length)) -gt 0) {
            $fileStream.Write($buffer, 0, $read)
            $received += $read
            $elapsedMs = $sw.ElapsedMilliseconds
            if (($elapsedMs - $lastEmitMs) -ge 200) {
                $lastEmitMs = $elapsedMs
                $speedBps = if ($elapsedMs -gt 0) { [int64](($received * 1000.0) / $elapsedMs) } else { [int64]0 }
                $pct = if ($totalBytes -gt 0) { [int][Math]::Min(99, [Math]::Floor(($received * 100.0) / $totalBytes)) } else { 0 }
                Write-Host ("[DL] file={0} received={1} total={2} speed_bps={3} pct={4}" -f $safeLabel, $received, $totalBytes, $speedBps, $pct)
            }
        }
        $fileStream.Flush()
        $sw.Stop()
        $finalMs = [Math]::Max(1, $sw.ElapsedMilliseconds)
        $finalSpeed = [int64](($received * 1000.0) / $finalMs)
        $finalTotal = if ($totalBytes -gt 0) { $totalBytes } else { $received }
        Write-Host ("[DL] file={0} received={1} total={2} speed_bps={3} pct=100" -f $safeLabel, $received, $finalTotal, $finalSpeed)
        return $true
    } finally {
        if ($null -ne $fileStream) { $fileStream.Dispose() }
        if ($null -ne $respStream) { $respStream.Dispose() }
        if ($null -ne $resp) { $resp.Close() }
    }
}

function Install-PortableUv {
    param(
        [Parameter(Mandatory = $true)][string]$RuntimeTargetDir,
        [Parameter(Mandatory = $true)][string]$Mode
    )
    $uvDir = Join-Path $RuntimeTargetDir 'tools\uv'
    $uvExe = Join-Path $uvDir 'uv.exe'
    if (Test-Path -LiteralPath $uvExe -PathType Leaf) {
        Write-Host "[STAGE] Reusing existing portable uv: $uvExe"
        return $uvExe
    }
    $officialUrl = 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip'
    $chinaUrl = 'https://gh-proxy.com/' + $officialUrl
    $urls = if ($Mode -eq 'global') { @($officialUrl, $chinaUrl) } else { @($chinaUrl, $officialUrl) }
    $tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ('ovts-uv-' + [Guid]::NewGuid().ToString('N'))
    try {
        New-Item -ItemType Directory -Force -Path $tmpRoot, $uvDir | Out-Null
        $zipPath = Join-Path $tmpRoot 'uv-x86_64-pc-windows-msvc.zip'
        $downloaded = $false
        foreach ($url in $urls) {
            Write-Host "[STAGE] Downloading portable uv.exe from $url"
            try {
                if (Test-Path -LiteralPath $zipPath) {
                    Remove-Item -LiteralPath $zipPath -Force -ErrorAction SilentlyContinue
                }
                $null = Invoke-StreamingDownload -Url $url -Destination $zipPath -Label 'uv-x86_64-pc-windows-msvc.zip' -TimeoutSec 180
                if ((Test-Path -LiteralPath $zipPath -PathType Leaf) -and ((Get-Item -LiteralPath $zipPath).Length -gt 100000)) {
                    $downloaded = $true
                    break
                }
            } catch {
                Write-Host "[STAGE] Portable uv download failed from $url : $($_.Exception.Message)"
            }
        }
        if (-not $downloaded) {
            throw 'Failed to download portable uv-x86_64-pc-windows-msvc.zip from GitHub/mirror.'
        }
        $extractDir = Join-Path $tmpRoot 'extracted'
        [System.IO.Compression.ZipFile]::ExtractToDirectory($zipPath, $extractDir)
        $foundUv = Get-ChildItem -LiteralPath $extractDir -Filter 'uv.exe' -Recurse -File | Select-Object -First 1
        if (-not $foundUv) {
            throw 'Downloaded uv archive does not contain uv.exe.'
        }
        Copy-Item -LiteralPath $foundUv.FullName -Destination $uvExe -Force
        Write-Host "[STAGE] Portable uv installed to $uvExe"
        return $uvExe
    } finally {
        if (Test-Path -LiteralPath $tmpRoot) {
            Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

$PinnedTransformers = 'transformers==4.57.3'
$PinnedTransformersVer = '4.57.3'
$PinnedAccelerate = 'accelerate==1.12.0'
$PinnedQwenTTS = 'qwen-tts==0.1.1'

function Resolve-ConsolePython {
    param([string]$Candidate)
    if ([string]::IsNullOrWhiteSpace($Candidate)) {
        $cmd = Get-Command python -ErrorAction SilentlyContinue
        if ($cmd) { return $cmd.Source }
        return ''
    }
    $full = [System.IO.Path]::GetFullPath($Candidate)
    if ([System.IO.Path]::GetFileName($full).ToLowerInvariant() -eq 'pythonw.exe') {
        $sib = Join-Path ([System.IO.Path]::GetDirectoryName($full)) 'python.exe'
        if (Test-Path -LiteralPath $sib) {
            return $sib
        }
    }
    return $full
}

function Invoke-NativeSafe {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(Mandatory = $false)][string[]]$Arguments = @(),
        [switch]$CaptureOnly
    )
    $prevEap = $ErrorActionPreference
    $hasNativePref = $null -ne (Get-Variable -Name PSNativeCommandUseErrorActionPreference -ErrorAction SilentlyContinue)
    $prevNativePref = $false
    if ($hasNativePref) { $prevNativePref = [bool]$PSNativeCommandUseErrorActionPreference }
    $stdoutLines = New-Object System.Collections.Generic.List[string]
    $stderrLines = New-Object System.Collections.Generic.List[string]
    $exitCode = 1
    try {
        $ErrorActionPreference = 'Continue'
        if ($hasNativePref) { $PSNativeCommandUseErrorActionPreference = $false }
        $global:LASTEXITCODE = 0
        & $FilePath @Arguments 2>&1 | ForEach-Object {
            $isErr = $_ -is [System.Management.Automation.ErrorRecord]
            $line = if ($isErr) {
                if ($_.Exception -and -not [string]::IsNullOrWhiteSpace($_.Exception.Message)) {
                    $_.Exception.Message
                } else { $_.ToString() }
            } else { [string]$_ }
            if ($isErr) { $stderrLines.Add($line) } else { $stdoutLines.Add($line) }
            if (-not $CaptureOnly) { Write-Host $line }
        }
        $exitCode = if ($null -eq $LASTEXITCODE) { 0 } else { [int]$LASTEXITCODE }
    } finally {
        $ErrorActionPreference = $prevEap
        if ($hasNativePref) { $PSNativeCommandUseErrorActionPreference = $prevNativePref }
    }
    return [pscustomobject]@{
        ExitCode = $exitCode
        Stdout   = ($stdoutLines -join "`n")
        Stderr   = ($stderrLines -join "`n")
    }
}

function Invoke-IsolatedPythonProbe {
    param(
        [Parameter(Mandatory = $true)][string]$PyExe,
        [Parameter(Mandatory = $true)][string]$Code
    )
    $tmpDir = [System.IO.Path]::Combine([System.IO.Path]::GetTempPath(), "ovts_qwen_probe_$PID")
    $tmpProbe = [System.IO.Path]::Combine($tmpDir, 'probe.py')
    try {
        New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null
        [System.IO.File]::WriteAllText($tmpProbe, $Code, $Utf8NoBom)
        $res = Invoke-NativeSafe -FilePath $PyExe -Arguments @($tmpProbe) -CaptureOnly
        $lines = @($res.Stdout -split "`r?`n" | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
        if ($res.ExitCode -eq 0 -and $lines.Count -gt 0) {
            return [pscustomobject]@{
                Ok     = $true
                Data   = ($lines[-1] | ConvertFrom-Json)
                Stdout = $res.Stdout
                Stderr = $res.Stderr
            }
        }
        return [pscustomobject]@{
            Ok     = $false
            Data   = $null
            Stdout = $res.Stdout
            Stderr = $res.Stderr
        }
    } catch {
        return [pscustomobject]@{
            Ok     = $false
            Data   = $null
            Stdout = ''
            Stderr = [string]$_.Exception.Message
        }
    } finally {
        if (Test-Path -LiteralPath $tmpDir) {
            Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

function Probe-BasePython {
    param([string]$PyExe)
    $code = @'
import importlib.util
import json
import sys
info = {
    "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    "major": sys.version_info.major,
    "minor": sys.version_info.minor,
    "has_venv": importlib.util.find_spec("venv") is not None and importlib.util.find_spec("ensurepip") is not None,
    "has_torch": False,
    "has_torchaudio": False,
    "cuda": False,
    "backend": "cpu",
    "gpu_name": "",
    "torch_version": "",
    "hip": "",
    "cuda_ver": "",
}
try:
    import torch
    info["has_torch"] = True
    info["torch_version"] = str(getattr(torch, "__version__", ""))
    hip = getattr(getattr(torch, "version", None), "hip", None)
    cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)
    info["hip"] = str(hip) if hip else ""
    info["cuda_ver"] = str(cuda_ver) if cuda_ver else ""
    if torch.cuda.is_available():
        info["cuda"] = True
        info["backend"] = "rocm" if hip else "cuda"
        info["gpu_name"] = str(torch.cuda.get_device_name(0))
except Exception as exc:
    info["torch_error"] = str(exc)
try:
    import torchaudio
    import torchaudio.compliance.kaldi  # noqa: F401
    info["has_torchaudio"] = True
except Exception as exc:
    info["torchaudio_error"] = str(exc)
print(json.dumps(info))
'@
    $probe = Invoke-IsolatedPythonProbe -PyExe $PyExe -Code $code
    if ($probe.Ok -and $null -ne $probe.Data) {
        return $probe.Data
    }
    return [pscustomobject]@{
        python_version = ''
        major          = 0
        minor          = 0
        has_venv       = $false
        has_torch      = $false
        has_torchaudio = $false
        cuda           = $false
        backend        = 'cpu'
        gpu_name       = ''
        torch_version  = ''
        hip            = ''
        cuda_ver       = ''
    }
}

function Probe-VenvDeps {
    param([string]$PyExe)
    $code = @'
import json
import torch
import torchaudio
import torchaudio.compliance.kaldi  # noqa: F401
import transformers
import accelerate
import qwen_tts
import numpy
import librosa
import soundfile
import einops
import onnxruntime
import sox
hip = getattr(getattr(torch, "version", None), "hip", None)
cuda_ok = bool(torch.cuda.is_available())
backend = ("rocm" if hip else "cuda") if cuda_ok else "cpu"
gpu_name = str(torch.cuda.get_device_name(0)) if cuda_ok else ""
print(json.dumps({
    "qwen_tts_version": str(getattr(qwen_tts, "__version__", "0.1.1")),
    "transformers_version": str(getattr(transformers, "__version__", "")),
    "accelerate_version": str(getattr(accelerate, "__version__", "")),
    "torch_version": str(getattr(torch, "__version__", "")),
    "torchaudio_version": str(getattr(torchaudio, "__version__", "")),
    "numpy_version": str(getattr(numpy, "__version__", "")),
    "gpu_backend": backend,
    "gpu_name": gpu_name,
    "cuda_available": cuda_ok,
}))
'@
    return (Invoke-IsolatedPythonProbe -PyExe $PyExe -Code $code)
}

function Test-BackendMatchesDeviceMode {
    param(
        [string]$RequestedMode,
        [string]$ActualBackend
    )
    switch ($RequestedMode) {
        'rocm' { return ($ActualBackend -eq 'rocm') }
        'cuda' { return ($ActualBackend -eq 'cuda') }
        'gpu'  { return ($ActualBackend -eq 'cuda' -or $ActualBackend -eq 'rocm') }
        'cpu'  { return $true }
        'auto' { return $true }
        default { return $true }
    }
}

function Find-VenvCapablePython {
    $candidates = New-Object System.Collections.Generic.List[string]
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        $res = Invoke-NativeSafe -FilePath $pyLauncher.Source -Arguments @('-3.11', '-c', 'import sys; print(sys.executable)') -CaptureOnly
        if ($res.ExitCode -eq 0 -and -not [string]::IsNullOrWhiteSpace($res.Stdout)) {
            $lines = @($res.Stdout -split "`r?`n" | Where-Object { $_.Trim() })
            if ($lines.Count -gt 0) { $candidates.Add($lines[-1].Trim()) }
        }
    }
    $cmdPy = Get-Command python -ErrorAction SilentlyContinue
    if ($cmdPy) { $candidates.Add($cmdPy.Source) }
    foreach ($cand in $candidates) {
        if (-not [string]::IsNullOrWhiteSpace($cand) -and (Test-Path -LiteralPath $cand)) {
            $info = Probe-BasePython -PyExe $cand
            if ([bool]$info.has_venv -and [int]$info.major -ge 3 -and [int]$info.minor -ge 11) {
                return $cand
            }
        }
    }
    return ''
}

function Test-VenvUsesSystemSite {
    param([string]$VenvPath)
    $cfgPath = Join-Path $VenvPath 'pyvenv.cfg'
    if (-not (Test-Path -LiteralPath $cfgPath)) { return $false }
    try {
        $raw = Get-Content -LiteralPath $cfgPath -Raw -Encoding UTF8
        return ($raw -match '(?im)^\s*include-system-site-packages\s*=\s*true\s*$')
    } catch { return $false }
}

function Resolve-MirrorSettings {
    param([string]$Mode)
    if ($Mode -eq 'global') {
        return [pscustomobject]@{
            PipIndex   = 'https://pypi.org/simple'
            HfEndpoint = 'https://huggingface.co'
        }
    }
    if ($Mode -eq 'cn') {
        return [pscustomobject]@{
            PipIndex   = 'https://pypi.tuna.tsinghua.edu.cn/simple'
            HfEndpoint = 'https://hf-mirror.com'
        }
    }
    $hfOfficialOk = $false
    try {
        $req = [System.Net.WebRequest]::Create('https://huggingface.co')
        $req.Method = 'HEAD'
        $req.Timeout = 4000
        $resp = $req.GetResponse()
        $resp.Close()
        $hfOfficialOk = $true
    } catch {
        $hfOfficialOk = $false
    }
    if ($hfOfficialOk) {
        return [pscustomobject]@{
            PipIndex   = 'https://pypi.org/simple'
            HfEndpoint = 'https://huggingface.co'
        }
    }
    return [pscustomobject]@{
        PipIndex   = 'https://pypi.tuna.tsinghua.edu.cn/simple'
        HfEndpoint = 'https://hf-mirror.com'
    }
}

if ([string]::IsNullOrWhiteSpace($TargetDir)) {
    $TargetDir = Join-Path (Get-Location).Path 'data\tts_runtime'
}
$TargetDir = [System.IO.Path]::GetFullPath($TargetDir)
$VenvDir = Join-Path $TargetDir 'qwen_tts_venv'
$VenvPython = Join-Path $VenvDir 'Scripts\python.exe'
$StampPath = Join-Path $VenvDir '.qwen_tts_ready.json'
$BasePython = Resolve-ConsolePython -Candidate $PythonExe

# Fast, offline -CheckOnly path (runs BEFORE Resolve-MirrorSettings so zero network calls happen).
if ($CheckOnly) {
    $stampReady = $false
    $stampHf = ''
    if (Test-Path -LiteralPath $StampPath) {
        try {
            $s = Get-Content -LiteralPath $StampPath -Raw -Encoding UTF8 | ConvertFrom-Json
            $stampPyOk = $false
            if ($s.python_exe) {
                try {
                    $stampPyNorm = [System.IO.Path]::GetFullPath([string]$s.python_exe)
                    $venvPyNorm = [System.IO.Path]::GetFullPath($VenvPython)
                    $stampPyOk = $stampPyNorm.Equals($venvPyNorm, [System.StringComparison]::OrdinalIgnoreCase)
                } catch { $stampPyOk = $false }
            }
            $stampReady = [bool]($s.ready -and $stampPyOk -and (Test-Path -LiteralPath $VenvPython))
            if ($s.hf_endpoint) { $stampHf = [string]$s.hf_endpoint }
        } catch { $stampReady = $false }
    }
    $depsReady = $false
    $venvTorch = ''
    $venvBackend = ''
    $venvGpu = ''
    if (Test-Path -LiteralPath $VenvPython) {
        $vProbe = Probe-VenvDeps -PyExe $VenvPython
        if ($vProbe.Ok -and $null -ne $vProbe.Data) {
            $tfOk = ([string]$vProbe.Data.transformers_version -eq $PinnedTransformersVer)
            $backendOk = Test-BackendMatchesDeviceMode -RequestedMode $DeviceMode -ActualBackend ([string]$vProbe.Data.gpu_backend)
            $depsReady = ($tfOk -and $backendOk)
            $venvTorch = [string]$vProbe.Data.torch_version
            $venvBackend = [string]$vProbe.Data.gpu_backend
            $venvGpu = [string]$vProbe.Data.gpu_name
        }
    }
    $basePyVer = ''
    $baseHasVenv = $false
    $baseTorchVer = ''
    $baseBackend = 'cpu'
    $baseGpu = ''
    $useSystemSitePreview = $false
    if (-not [string]::IsNullOrWhiteSpace($BasePython) -and (Test-Path -LiteralPath $BasePython)) {
        $bInfo = Probe-BasePython -PyExe $BasePython
        $basePyVer = [string]$bInfo.python_version
        $baseHasVenv = [bool]$bInfo.has_venv
        $baseTorchVer = [string]$bInfo.torch_version
        $baseBackend = [string]$bInfo.backend
        $baseGpu = [string]$bInfo.gpu_name
        $useSystemSitePreview = [bool](
            $bInfo.has_torch -and $bInfo.has_torchaudio -and (
                ($DeviceMode -eq 'cpu') -or
                ($DeviceMode -eq 'auto' -and $bInfo.cuda) -or
                ($bInfo.cuda -and (Test-BackendMatchesDeviceMode -RequestedMode $DeviceMode -ActualBackend ([string]$bInfo.backend)))
            )
        )
    }
    $report = [ordered]@{
        ready                  = [bool]($stampReady -and $depsReady)
        stamp_ready            = $stampReady
        deps_ready             = $depsReady
        target_dir             = $TargetDir
        venv_dir               = $VenvDir
        python_exe             = $BasePython
        venv_python            = $VenvPython
        python_version         = $basePyVer
        base_has_venv          = $baseHasVenv
        use_system_site        = $useSystemSitePreview
        base_torch_version     = $baseTorchVer
        base_gpu_backend       = $baseBackend
        base_gpu_name          = $baseGpu
        venv_torch_version     = $venvTorch
        venv_gpu_backend       = $venvBackend
        venv_gpu_name          = $venvGpu
        requested_device_mode  = $DeviceMode
        hf_endpoint            = $stampHf
    }
    Write-Output ($report | ConvertTo-Json -Compress)
    exit 0
}

if ([string]::IsNullOrWhiteSpace($BasePython) -or -not (Test-Path -LiteralPath $BasePython)) {
    throw "Base Python executable does not exist: $BasePython"
}

$baseInfo = Probe-BasePython -PyExe $BasePython
$pyVersion = [string]$baseInfo.python_version
if ([string]::IsNullOrWhiteSpace($pyVersion) -or [int]$baseInfo.major -lt 3 -or ([int]$baseInfo.major -eq 3 -and [int]$baseInfo.minor -lt 11)) {
    throw "Python 3.11+ is required for Qwen3-TTS 1.7B venv, detected: '$pyVersion' ($BasePython)."
}

$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
$useSystemSite = [bool](
    $baseInfo.has_torch -and $baseInfo.has_torchaudio -and (
        ($DeviceMode -eq 'cpu') -or
        ($DeviceMode -eq 'auto' -and $baseInfo.cuda) -or
        ($baseInfo.cuda -and (Test-BackendMatchesDeviceMode -RequestedMode $DeviceMode -ActualBackend ([string]$baseInfo.backend)))
    )
)

# Enforce backend compatibility before mutating/creating venv if reusing system site packages.
if (-not $useSystemSite -and $DeviceMode -in @('rocm', 'cuda', 'gpu') -and $baseInfo.has_torch -and $baseInfo.cuda) {
    if (-not (Test-BackendMatchesDeviceMode -RequestedMode $DeviceMode -ActualBackend ([string]$baseInfo.backend))) {
        throw "Requested -DeviceMode '$DeviceMode' does not match base Python GPU backend '$($baseInfo.backend)' ($($baseInfo.torch_version)). Pass matching Python or -DeviceMode auto."
    }
}

Write-Host '[PROGRESS] 5% 正在探测基础 Python 环境与镜像源...'
$mirror = Resolve-MirrorSettings -Mode $MirrorMode
Write-Host "[STAGE] Mirror: pip=$($mirror.PipIndex) hf=$($mirror.HfEndpoint)"
Write-Host "[qwen-tts] TargetDir: $TargetDir"
Write-Host "[qwen-tts] BasePython: $BasePython ($pyVersion, has_venv=$($baseInfo.has_venv))"
Write-Host "[qwen-tts] Base Torch: $($baseInfo.torch_version) torchaudio=$($baseInfo.has_torchaudio) backend=$($baseInfo.backend) gpu=$($baseInfo.gpu_name)"
Write-Host "[qwen-tts] Requested DeviceMode: $DeviceMode (use_system_site=$useSystemSite)"
Write-Host "[qwen-tts] Mirror: pip=$($mirror.PipIndex) hf=$($mirror.HfEndpoint)"

# Invalidate any stale ready stamp BEFORE mutating the venv (P1-5).
if (Test-Path -LiteralPath $StampPath) {
    Write-Host "[qwen-tts] Invalidating previous ready stamp: $StampPath"
    Remove-Item -LiteralPath $StampPath -Force -ErrorAction SilentlyContinue
}

if (-not (Test-Path -LiteralPath $TargetDir)) {
    New-Item -ItemType Directory -Path $TargetDir -Force | Out-Null
}

# Reconcile existing venv system-site-packages mismatch (P2-12).
if (Test-Path -LiteralPath $VenvPython) {
    $actualSysSite = Test-VenvUsesSystemSite -VenvPath $VenvDir
    if ($actualSysSite -ne $useSystemSite) {
        Write-Host "[qwen-tts] Existing venv system-site-packages=$actualSysSite differs from required=$useSystemSite; recreating venv..."
        Remove-Item -LiteralPath $VenvDir -Recurse -Force
    } else {
        Write-Host "[qwen-tts] Reusing existing venv: $VenvDir"
    }
}

$uvExePath = if ($uvCmd) { $uvCmd.Source } else { '' }
Write-Host '[PROGRESS] 15% 正在准备 Qwen3-TTS 隔离运行环境...'
if (-not (Test-Path -LiteralPath $VenvPython)) {
    if ([bool]$baseInfo.has_venv) {
        $venvArgs = @('-m', 'venv')
        if ($useSystemSite) {
            $venvArgs += '--system-site-packages'
            Write-Host '[qwen-tts] Creating isolated venv with --system-site-packages to reuse GPU PyTorch + torchaudio...'
        } else {
            Write-Host '[qwen-tts] Creating clean isolated venv...'
        }
        $venvArgs += $VenvDir
        $res = Invoke-NativeSafe -FilePath $BasePython -Arguments $venvArgs
        if ($res.ExitCode -ne 0) {
            throw "Failed to create venv at $VenvDir (exit $($res.ExitCode)): $($res.Stderr)"
        }
    } elseif ($uvCmd -and -not $useSystemSite) {
        Write-Host '[qwen-tts] Base Python lacks venv/ensurepip (embedded); using uv venv fallback...'
        $res = Invoke-NativeSafe -FilePath $uvCmd.Source -Arguments @('venv', '--python', '3.11', '--seed', $VenvDir)
        if ($res.ExitCode -ne 0) {
            throw "Failed to create venv via uv at $VenvDir (exit $($res.ExitCode)): $($res.Stderr)"
        }
    } else {
        $altPy = Find-VenvCapablePython
        if (-not [string]::IsNullOrWhiteSpace($altPy)) {
            Write-Host "[qwen-tts] Base Python lacks venv/ensurepip; discovered venv-capable Python: $altPy"
            $altInfo = Probe-BasePython -PyExe $altPy
            $useSystemSite = [bool](
                $altInfo.has_torch -and $altInfo.has_torchaudio -and
                (Test-BackendMatchesDeviceMode -RequestedMode $DeviceMode -ActualBackend ([string]$altInfo.backend))
            )
            $venvArgs = @('-m', 'venv')
            if ($useSystemSite) { $venvArgs += '--system-site-packages' }
            $venvArgs += $VenvDir
            $res = Invoke-NativeSafe -FilePath $altPy -Arguments $venvArgs
            if ($res.ExitCode -ne 0) {
                throw "Failed to create venv with $altPy (exit $($res.ExitCode)): $($res.Stderr)"
            }
        } else {
            Write-Host '[PROGRESS] 30% 正在自动下载便携版 uv 工具...'
            $uvExePath = Install-PortableUv -RuntimeTargetDir $TargetDir -Mode $MirrorMode
            $useSystemSite = $false
            Write-Host "[STAGE] Creating isolated Python 3.11 venv via portable uv ($uvExePath)..."
            $res = Invoke-NativeSafe -FilePath $uvExePath -Arguments @('venv', '--python', '3.11', '--seed', $VenvDir)
            if ($res.ExitCode -ne 0) {
                throw "Failed to create venv via portable uv at $VenvDir (exit $($res.ExitCode)): $($res.Stderr)"
            }
        }
    }
}

$pipArgsBase = @('--index-url', $mirror.PipIndex)
if ($mirror.PipIndex -ne 'https://pypi.org/simple') {
    $pipArgsBase += @('--extra-index-url', 'https://pypi.org/simple')
}

$packages = @(
    $PinnedTransformers,
    $PinnedAccelerate,
    'librosa',
    'soundfile',
    'sox',
    'einops',
    'onnxruntime'
)

# If NOT reusing system torch + torchaudio, explicitly install matching torch + torchaudio first (P1-3).
if (-not $useSystemSite) {
    $torchPkgs = @('torch', 'torchaudio')
    $torchIndexArgs = @()
    if ($DeviceMode -eq 'cuda') {
        $torchIndexArgs = @('--index-url', 'https://download.pytorch.org/whl/cu124')
    } elseif ($DeviceMode -eq 'cpu') {
        $torchIndexArgs = @('--index-url', 'https://download.pytorch.org/whl/cpu')
    } elseif ($DeviceMode -eq 'rocm') {
        throw "Requested -DeviceMode 'rocm' requires a base Python with matching AMD ROCm torch + torchaudio installed (detected torch=$($baseInfo.has_torch), torchaudio=$($baseInfo.has_torchaudio), backend=$($baseInfo.backend))."
    } else {
        $torchIndexArgs = $pipArgsBase
    }
    Write-Host "[PROGRESS] 50% 正在安装 PyTorch 与 torchaudio（$DeviceMode）..."
    Write-Host "[STAGE] Installing torch + torchaudio into clean venv ($DeviceMode) via $($mirror.PipIndex)"
    Write-Host "[qwen-tts] Installing torch + torchaudio into clean venv ($DeviceMode)..."
    $useUv = -not [string]::IsNullOrWhiteSpace($uvExePath)
    if ($useUv) {
        $resT = Invoke-NativeSafe -FilePath $uvExePath -Arguments (@('pip', 'install', '--python', $VenvPython) + $torchIndexArgs + $torchPkgs)
    } else {
        $resT = Invoke-NativeSafe -FilePath $VenvPython -Arguments (@('-m', 'pip', 'install') + $torchIndexArgs + $torchPkgs)
    }
    if ($resT.ExitCode -ne 0) {
        throw "Failed installing torch + torchaudio (exit $($resT.ExitCode)): $($resT.Stderr)"
    }
}

Write-Host '[PROGRESS] 70% 正在安装 Qwen3-TTS 依赖包...'
Write-Host "[STAGE] Installing pinned dependencies via $($mirror.PipIndex)"
Write-Host '[qwen-tts] Installing pinned runtime dependencies into isolated venv...'
# Note: uv pip install ignores --system-site-packages when resolving transitive deps (pulling CPU
# torch for accelerate). When reusing system GPU PyTorch, always use python -m pip so existing
# CUDA/ROCm torch, torchaudio, and numpy in system site-packages are preserved without shadowing.
$usePipOnly = [bool]$useSystemSite
if (-not [string]::IsNullOrWhiteSpace($uvExePath) -and -not $usePipOnly) {
    $res = Invoke-NativeSafe -FilePath $uvExePath -Arguments (@('pip', 'install', '--python', $VenvPython) + $pipArgsBase + $packages)
    if ($res.ExitCode -ne 0) {
        Write-Host '[qwen-tts] uv pip install failed; falling back to python -m pip...'
        $res = Invoke-NativeSafe -FilePath $VenvPython -Arguments (@('-m', 'pip', 'install', '--upgrade-strategy', 'only-if-needed') + $pipArgsBase + $packages)
        if ($res.ExitCode -ne 0) {
            throw "Failed installing Qwen3-TTS dependencies (exit $($res.ExitCode)): $($res.Stderr)"
        }
    }
    Write-Host '[PROGRESS] 85% 正在安装 qwen-tts 核心包...'
    $resQwen = Invoke-NativeSafe -FilePath $uvExePath -Arguments (@('pip', 'install', '--python', $VenvPython, '--no-deps') + $pipArgsBase + @($PinnedQwenTTS))
    if ($resQwen.ExitCode -ne 0) {
        $resQwen = Invoke-NativeSafe -FilePath $VenvPython -Arguments (@('-m', 'pip', 'install', '--no-deps') + $pipArgsBase + @($PinnedQwenTTS))
        if ($resQwen.ExitCode -ne 0) {
            throw "Failed installing $PinnedQwenTTS (exit $($resQwen.ExitCode)): $($resQwen.Stderr)"
        }
    }
} else {
    $res = Invoke-NativeSafe -FilePath $VenvPython -Arguments (@('-m', 'pip', 'install', '--upgrade-strategy', 'only-if-needed') + $pipArgsBase + $packages)
    if ($res.ExitCode -ne 0) {
        throw "Failed installing Qwen3-TTS dependencies (exit $($res.ExitCode)): $($res.Stderr)"
    }
    Write-Host '[PROGRESS] 85% 正在安装 qwen-tts 核心包...'
    $resQwen = Invoke-NativeSafe -FilePath $VenvPython -Arguments (@('-m', 'pip', 'install', '--no-deps') + $pipArgsBase + @($PinnedQwenTTS))
    if ($resQwen.ExitCode -ne 0) {
        throw "Failed installing $PinnedQwenTTS (exit $($resQwen.ExitCode)): $($resQwen.Stderr)"
    }
}

Write-Host '[PROGRESS] 95% 正在验证 Qwen3-TTS 隔离环境导入...'
# Verify isolated venv imports cleanly (incl. torchaudio.compliance.kaldi & pinned versions).
$verifyProbe = Probe-VenvDeps -PyExe $VenvPython
if (-not $verifyProbe.Ok) {
    Write-Host "[qwen-tts] Initial import check failed: $($verifyProbe.Stderr)"
    Write-Host '[qwen-tts] Ensuring sox/safetensors/huggingface_hub/pyyaml/scipy/tokenizers are present...'
    $extraDeps = @('sox', 'safetensors', 'huggingface_hub', 'pyyaml', 'scipy', 'tokenizers')
    if (-not [string]::IsNullOrWhiteSpace($uvExePath) -and -not $usePipOnly) {
        $null = Invoke-NativeSafe -FilePath $uvExePath -Arguments (@('pip', 'install', '--python', $VenvPython) + $pipArgsBase + $extraDeps)
    } else {
        $null = Invoke-NativeSafe -FilePath $VenvPython -Arguments (@('-m', 'pip', 'install', '--upgrade-strategy', 'only-if-needed') + $pipArgsBase + $extraDeps)
    }
    $verifyProbe = Probe-VenvDeps -PyExe $VenvPython
    if (-not $verifyProbe.Ok) {
        throw "Verification failed in isolated venv: $($verifyProbe.Stdout) $($verifyProbe.Stderr)"
    }
}

$verifyInfo = $verifyProbe.Data
if ([string]$verifyInfo.transformers_version -ne $PinnedTransformersVer) {
    throw "Expected transformers==$PinnedTransformersVer in isolated venv, got $($verifyInfo.transformers_version)."
}

# Strictly enforce requested DeviceMode before writing ready stamp (P1-4).
if (-not (Test-BackendMatchesDeviceMode -RequestedMode $DeviceMode -ActualBackend ([string]$verifyInfo.gpu_backend))) {
    throw "Device mode verification failed: requested -DeviceMode '$DeviceMode', but venv resolved gpu_backend='$($verifyInfo.gpu_backend)' (torch=$($verifyInfo.torch_version), gpu=$($verifyInfo.gpu_name)). Ready stamp was NOT written."
}

$stamp = [ordered]@{
    ready                 = $true
    requested_device_mode = $DeviceMode
    python_exe            = $VenvPython
    venv_dir              = $VenvDir
    base_python           = $BasePython
    use_system_site       = $useSystemSite
    qwen_tts_version      = $verifyInfo.qwen_tts_version
    transformers_version  = $verifyInfo.transformers_version
    accelerate_version    = $verifyInfo.accelerate_version
    torch_version         = $verifyInfo.torch_version
    torchaudio_version    = $verifyInfo.torchaudio_version
    numpy_version         = $verifyInfo.numpy_version
    gpu_backend           = $verifyInfo.gpu_backend
    gpu_name              = $verifyInfo.gpu_name
    hf_endpoint           = $mirror.HfEndpoint
    updated_at            = (Get-Date).ToUniversalTime().ToString('o')
}

$tmpStamp = "$StampPath.tmp.$PID"
[System.IO.File]::WriteAllText($tmpStamp, ($stamp | ConvertTo-Json -Depth 4), $Utf8NoBom)
Move-Item -LiteralPath $tmpStamp -Destination $StampPath -Force
Write-Host '[PROGRESS] 100% Qwen3-TTS 隔离环境已就绪。'
Write-Host "[qwen-tts] Ready stamp written to $StampPath"
Write-Output ($stamp | ConvertTo-Json -Compress)
