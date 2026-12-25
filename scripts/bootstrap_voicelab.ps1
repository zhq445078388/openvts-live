#requires -Version 5.1
<#
.SYNOPSIS
  OpenVTS-Live unified single-Python 3.11 installer for OpenVoice V2 + MeloTTS (CPU low tier + NVIDIA/AMD GPU medium tier).
.DESCRIPTION
  Installs the OpenVoice V2 + MeloTTS stack directly into the existing
  OpenVTS-Live Python 3.11 interpreter (NO second Python runtime), supporting:
  - CPU (low tier): pinned CPU PyTorch 2.3.1 (never downgrades existing GPU PyTorch)
  - NVIDIA GPU (medium tier): CUDA PyTorch wheels
  - AMD GPU (medium tier): official AMD Windows multi-arch ROCm PyTorch wheels
    (e.g. Radeon AI PRO R9700 / RX 9070 gfx1201, RX 7900 gfx1100, etc.)
  Downloads pinned OpenVoice / MeloTTS source archives without requiring git,
  fetches unidic + NLTK data + OpenVoice V2 checkpoints with mainland China
  mirror fallback, and writes an atomic .voicelab_ready.json stamp.

  LICENSE NOTICE: OpenVoice V2 pretrained weights (myshell-ai/OpenVoiceV2) may
  carry non-commercial restrictions. Review upstream terms before commercial
  use or redistribution.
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

$OpenVoiceCommit = '74a1d147b17a8c3092dd5430504bd83ef6c7eb23'
$MeloTTSCommit = '209145371cff8fc3bd60d7be902ea69cbdb7965a'

# Resolve default paths relative to script location (packaged vs repo layout).
$RepoOrAppRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$ParentName = Split-Path -Leaf (Split-Path -Parent $PSScriptRoot)
$IsPackagedLayout = ((Split-Path -Leaf $PSScriptRoot) -eq 'app' -and $ParentName -eq 'runtime')
if ([string]::IsNullOrWhiteSpace($TargetDir)) {
    if ($IsPackagedLayout) {
        $InstallRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
        $TargetDir = Join-Path $InstallRoot 'data\tts_runtime'
    } else {
        $WorkspaceParent = Split-Path -Parent $RepoOrAppRoot
        if ((Test-Path -LiteralPath (Join-Path $WorkspaceParent 'workspace') -PathType Container) -and (Test-Path -LiteralPath (Join-Path $WorkspaceParent 'AGENTS.md') -PathType Leaf)) {
            $TargetDir = Join-Path $WorkspaceParent 'workspace\data\tts_runtime'
        } else {
            $TargetDir = Join-Path $RepoOrAppRoot 'data\tts_runtime'
        }
    }
}
$TargetDir = [System.IO.Path]::GetFullPath($TargetDir)

function ConvertTo-ConsolePythonPath {
    param([string]$Path)
    if ([string]::IsNullOrWhiteSpace($Path)) { return $Path }
    $full = [System.IO.Path]::GetFullPath($Path)
    $leaf = (Split-Path -Leaf $full).ToLowerInvariant()
    if ($leaf -eq 'pythonw.exe' -or $leaf -eq 'pythonw') {
        $dir = Split-Path -Parent $full
        $siblingName = if ($leaf -eq 'pythonw.exe') { 'python.exe' } else { 'python' }
        $sibling = Join-Path $dir $siblingName
        if (Test-Path -LiteralPath $sibling -PathType Leaf) {
            return [System.IO.Path]::GetFullPath($sibling)
        }
    }
    return $full
}

function Resolve-TargetPython {
    param([string]$Explicit)
    if (-not [string]::IsNullOrWhiteSpace($Explicit)) {
        if (-not (Test-Path -LiteralPath $Explicit -PathType Leaf)) {
            throw "Specified PythonExe not found: $Explicit"
        }
        return ConvertTo-ConsolePythonPath -Path $Explicit
    }
    $candidates = @()
    if ($IsPackagedLayout) {
        $installRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
        $candidates += (Join-Path $installRoot 'runtime\python\python.exe')
    } else {
        $workspaceParent = Split-Path -Parent $RepoOrAppRoot
        $candidates += (Join-Path $workspaceParent 'workspace\python_embeded\python.exe')
        $candidates += (Join-Path $RepoOrAppRoot 'python_embeded\python.exe')
    }
    foreach ($cand in $candidates) {
        if (Test-Path -LiteralPath $cand -PathType Leaf) {
            return ConvertTo-ConsolePythonPath -Path $cand
        }
    }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { return ConvertTo-ConsolePythonPath -Path $cmd.Source }
    throw 'Could not locate OpenVTS-Live Python 3.11 interpreter. Pass -PythonExe explicitly.'
}

function Get-Sha256Hex {
    param([string]$Path)
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $stream = [System.IO.File]::OpenRead($Path)
        try {
            $bytes = $sha.ComputeHash($stream)
        } finally {
            $stream.Dispose()
        }
    } finally {
        $sha.Dispose()
    }
    return ([System.BitConverter]::ToString($bytes) -replace '-', '').ToLowerInvariant()
}

function Test-UrlReachable {
    param([string]$Url, [int]$TimeoutSec = 6)
    try {
        $resp = Invoke-WebRequest -Uri $Url -Method Head -UseBasicParsing -TimeoutSec $TimeoutSec -ErrorAction Stop
        $code = [int]$resp.StatusCode
        return ($code -ge 200 -and $code -lt 400)
    } catch {
        return $false
    }
}

function Test-HfEndpointUsable {
    param([string]$Endpoint, [int]$TimeoutSec = 6)
    $base = $Endpoint.TrimEnd('/')
    $probeUrl = "$base/tohoku-nlp/bert-base-japanese-v3/resolve/main/config.json"
    try {
        $req = [System.Net.HttpWebRequest]::Create($probeUrl)
        $req.Method = 'HEAD'
        $req.AllowAutoRedirect = $false
        $req.Timeout = $TimeoutSec * 1000
        $resp = $req.GetResponse()
        try {
            $code = [int]$resp.StatusCode
            return ($code -ge 200 -and $code -lt 400 -and $code -ne 308)
        } finally {
            $resp.Close()
        }
    } catch [System.Net.WebException] {
        $webResp = $_.Exception.Response
        if ($null -ne $webResp) {
            try {
                $code = [int]$webResp.StatusCode
                $loc = [string]$webResp.Headers['Location']
                if ($code -eq 308 -and $loc -match 'huggingface\.co') {
                    return $false
                }
                if ($code -ge 300 -and $code -lt 400 -and $loc -notmatch 'huggingface\.co') {
                    return $true
                }
            } finally {
                $webResp.Close()
            }
        }
        return $false
    } catch {
        return $false
    }
}

function Get-OrderedCandidates {
    param([string[]]$Official, [string[]]$China, [string]$Mode)
    if ($Mode -eq 'cn') { return @($China + $Official) }
    if ($Mode -eq 'global') { return @($Official + $China) }
    if ($Official.Count -gt 0 -and (Test-UrlReachable -Url $Official[0])) {
        return @($Official + $China)
    }
    return @($China + $Official)
}

function Test-CheckpointFileValid {
    param(
        [string]$Path,
        [int]$MinBytes = 100,
        [switch]$RequireTorchMagic
    )
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    $len = (Get-Item -LiteralPath $Path).Length
    if ($len -lt $MinBytes) { return $false }
    if ($RequireTorchMagic) {
        try {
            $fs = [System.IO.File]::OpenRead($Path)
            try {
                $buf = New-Object byte[] 4
                $read = $fs.Read($buf, 0, 4)
                if ($read -lt 2) { return $false }
                # PyTorch zip archive magic: PK\x03\x04
                $isZip = ($read -ge 4 -and $buf[0] -eq 0x50 -and $buf[1] -eq 0x4B -and $buf[2] -eq 0x03 -and $buf[3] -eq 0x04)
                # Legacy PyTorch pickle magic: \x80[\x02-\x05]
                $isPickle = ($buf[0] -eq 0x80 -and $buf[1] -ge 0x02 -and $buf[1] -le 0x05)
                if (-not ($isZip -or $isPickle)) { return $false }
            } finally {
                $fs.Dispose()
            }
        } catch {
            return $false
        }
    }
    return $true
}

function Invoke-DownloadWithFallback {
    param(
        [string[]]$Urls,
        [string]$Destination,
        [string]$Label,
        [int]$MinBytes = 100,
        [int]$TimeoutSec = 300,
        [switch]$RequireTorchMagic
    )
    $parent = Split-Path -Parent $Destination
    if ($parent -and -not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    foreach ($url in $Urls) {
        if ([string]::IsNullOrWhiteSpace($url)) { continue }
        Write-Host "[STAGE] Downloading $Label from $url"
        $tmpDest = $Destination + '.part'
        try {
            if (Test-Path -LiteralPath $tmpDest) {
                Remove-Item -LiteralPath $tmpDest -Force -ErrorAction SilentlyContinue
            }
            Invoke-WebRequest -Uri $url -OutFile $tmpDest -UseBasicParsing -TimeoutSec $TimeoutSec -ErrorAction Stop
            if (Test-CheckpointFileValid -Path $tmpDest -MinBytes $MinBytes -RequireTorchMagic:$RequireTorchMagic) {
                if (Test-Path -LiteralPath $Destination) {
                    Remove-Item -LiteralPath $Destination -Force -ErrorAction SilentlyContinue
                }
                Move-Item -LiteralPath $tmpDest -Destination $Destination -Force
                return $true
            }
            Write-Host "[STAGE] Downloaded $Label invalid or too small, trying next mirror..."
        } catch {
            Write-Host ("[STAGE] Mirror failed for {0}: {1}" -f $Label, $_.Exception.Message)
        } finally {
            if (Test-Path -LiteralPath $tmpDest) {
                Remove-Item -LiteralPath $tmpDest -Force -ErrorAction SilentlyContinue
            }
        }
    }
    return $false
}

function Get-CheckpointsStatus {
    param([string]$CkptRoot)
    $cfgOk = Test-CheckpointFileValid -Path (Join-Path $CkptRoot 'converter\config.json') -MinBytes 100
    $convOk = Test-CheckpointFileValid -Path (Join-Path $CkptRoot 'converter\checkpoint.pth') -MinBytes 1000000 -RequireTorchMagic
    $zhOk = Test-CheckpointFileValid -Path (Join-Path $CkptRoot 'base_speakers\ses\zh.pth') -MinBytes 1024 -RequireTorchMagic
    $jpOk = Test-CheckpointFileValid -Path (Join-Path $CkptRoot 'base_speakers\ses\jp.pth') -MinBytes 1024 -RequireTorchMagic
    $enDefaultOk = Test-CheckpointFileValid -Path (Join-Path $CkptRoot 'base_speakers\ses\en-default.pth') -MinBytes 1024 -RequireTorchMagic
    $enNewestOk = Test-CheckpointFileValid -Path (Join-Path $CkptRoot 'base_speakers\ses\en-newest.pth') -MinBytes 1024 -RequireTorchMagic
    $enOk = ($enDefaultOk -or $enNewestOk)
    $ready = ($cfgOk -and $convOk -and ($zhOk -or $jpOk -or $enOk))
    return [ordered]@{
        checkpoints_ready = $ready
        zh_ready = $zhOk
        jp_ready = $jpOk
        en_ready = $enOk
        languages_ready = [ordered]@{
            ZH = $zhOk
            JP = $jpOk
            EN = $enOk
        }
    }
}

function Test-CheckpointsReady {
    param([string]$CkptRoot)
    return [bool](Get-CheckpointsStatus -CkptRoot $CkptRoot).checkpoints_ready
}

function Get-DetectedGpuHardware {
    $result = [ordered]@{
        vendor = 'CPU'
        name = ''
        rocm_arch = ''
        has_nvidia = $false
        has_amd = $false
    }
    try {
        $controllers = Get-CimInstance -ClassName Win32_VideoController -ErrorAction Stop
    } catch {
        try {
            $controllers = Get-WmiObject -Class Win32_VideoController -ErrorAction Stop
        } catch {
            return $result
        }
    }
    foreach ($gpu in $controllers) {
        $name = [string]$gpu.Name
        if ([string]::IsNullOrWhiteSpace($name)) { continue }
        $lower = $name.ToLowerInvariant()
        if ($lower -match 'microsoft basic|oray|gameviewer|parsec|virtual|vmware|virtualbox|citrix|todesk|spacedesk|indirect display') {
            continue
        }
        $pnp = [string]$gpu.PNPDeviceID
        if ($pnp -match 'VEN_10DE' -or $lower -match 'nvidia|geforce|\brtx\b|\bgtx\b|quadro|tesla') {
            $result.has_nvidia = $true
            if ($result.vendor -eq 'CPU') {
                $result.vendor = 'NVIDIA'
                $result.name = $name.Trim()
            }
        } elseif (($pnp -match 'VEN_1002' -or $lower -match 'amd|radeon|instinct') -and ($lower -match 'radeon.*\b(rx|pro|ai\s+pro|instinct|vii|w\d{4}|r\d{4})\b' -or $lower -match 'instinct|8060s|8050s')) {
            $result.has_amd = $true
            if ($result.vendor -eq 'CPU') {
                $result.vendor = 'AMD'
                $result.name = $name.Trim()
            }
            if ([string]::IsNullOrWhiteSpace($result.rocm_arch)) {
                if ($lower -match '\brx\s*9060(?![0-9])') {
                    $result.rocm_arch = 'gfx1200'
                } elseif ($lower -match '\b(?:r9700|rx\s*9070|ai\s+pro\s+r9700)(?![0-9])') {
                    $result.rocm_arch = 'gfx1201'
                } elseif ($lower -match '\b(?:8060s|8050s|strix\s*halo|ryzen\s+ai\s+max)(?![0-9])') {
                    $result.rocm_arch = 'gfx1151'
                } elseif ($lower -match '\b(?:rx\s*7900|w7900|w7800)(?![0-9])') {
                    $result.rocm_arch = 'gfx1100'
                } elseif ($lower -match '\b(?:rx\s*7800|rx\s*7700|w7700)(?![0-9])') {
                    $result.rocm_arch = 'gfx1101'
                } elseif ($lower -match '\b(?:rx\s*7600|w7600|w7500)(?![0-9])') {
                    $result.rocm_arch = 'gfx1102'
                }
            }
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_ROCM_ARCH)) {
        $result.rocm_arch = $env:OPENVTS_ROCM_ARCH.Trim()
    }
    return $result
}

function Get-TorchGpuStatus {
    param([string]$PythonPath)
    $fallback = [ordered]@{
        torch_installed = $false
        torchaudio_installed = $false
        torch_version = ''
        gpu_available = $false
        gpu_backend = 'cpu'
        gpu_name = ''
        cuda_version = ''
        hip_version = ''
    }
    if ([string]::IsNullOrWhiteSpace($PythonPath)) { return $fallback }
    $probeCode = @'
import json
out = {
    "torch_installed": False,
    "torchaudio_installed": False,
    "torch_version": "",
    "gpu_available": False,
    "gpu_backend": "cpu",
    "gpu_name": "",
    "cuda_version": "",
    "hip_version": "",
}
try:
    import torch
    out["torch_installed"] = True
    out["torch_version"] = str(getattr(torch, "__version__", "") or "")
    v = getattr(torch, "version", None)
    hip = getattr(v, "hip", None)
    cuda = getattr(v, "cuda", None)
    out["hip_version"] = str(hip) if hip else ""
    out["cuda_version"] = str(cuda) if cuda else ""
    try:
        import torchaudio  # noqa: F401
        out["torchaudio_installed"] = True
    except Exception:
        pass
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        name = str(torch.cuda.get_device_name(0) or "")
        out["gpu_available"] = True
        out["gpu_name"] = name
        out["gpu_backend"] = "rocm" if (hip or "amd" in name.lower() or "radeon" in name.lower()) else "cuda"
    else:
        try:
            import torch_directml
            if torch_directml.is_available() and torch_directml.device_count() > 0:
                out["gpu_available"] = True
                out["gpu_backend"] = "directml"
                out["gpu_name"] = str(torch_directml.device_name(0) or "")
        except Exception:
            pass
except Exception:
    pass
print(json.dumps(out, ensure_ascii=False))
'@
    try {
        # Encode as UTF-8 Base64 so Windows PowerShell 5.1 does not strip embedded double quotes.
        $probeBytes = [System.Text.Encoding]::UTF8.GetBytes($probeCode)
        $probeB64 = [Convert]::ToBase64String($probeBytes)
        $raw = & $PythonPath -c "import base64; exec(base64.b64decode('$probeB64').decode('utf-8'))" 2>$null
        if ($LASTEXITCODE -eq 0 -and $null -ne $raw) {
            $jsonStr = ([string]($raw | Out-String)).Trim()
            if (-not [string]::IsNullOrWhiteSpace($jsonStr)) {
                $parsed = $jsonStr | ConvertFrom-Json
                $fallback.torch_installed = [bool]$parsed.torch_installed
                $fallback.torchaudio_installed = [bool]$parsed.torchaudio_installed
                $fallback.torch_version = [string]$parsed.torch_version
                $fallback.gpu_available = [bool]$parsed.gpu_available
                $fallback.gpu_backend = [string]$parsed.gpu_backend
                $fallback.gpu_name = [string]$parsed.gpu_name
                $fallback.cuda_version = [string]$parsed.cuda_version
                $fallback.hip_version = [string]$parsed.hip_version
            }
        }
    } catch { }
    return $fallback
}

$StampPath = Join-Path $TargetDir '.voicelab_ready.json'
$CkptDir = Join-Path $TargetDir 'checkpoints'
$HfCacheDir = Join-Path $TargetDir 'hf_cache'
$NltkDataDir = Join-Path $TargetDir 'nltk_data'
$SrcCacheDir = Join-Path $TargetDir 'sources'

if ($CheckOnly) {
    $pyFound = ''
    $pyVersion = ''
    $depsReady = $false
    $gpuStatus = Get-TorchGpuStatus -PythonPath ''
    try {
        $pyFound = Resolve-TargetPython -Explicit $PythonExe
        $pyVerRaw = & $pyFound -c "import sys; print('%d.%d.%d' % sys.version_info[:3])" 2>$null
        if ($LASTEXITCODE -eq 0 -and $null -ne $pyVerRaw) {
            $pyVersion = ([string]($pyVerRaw | Out-String)).Trim()
        }
        & $pyFound -c "import torch, openvoice, melo, librosa, transformers, numpy" *> $null
        $depsReady = ($LASTEXITCODE -eq 0)
        $gpuStatus = Get-TorchGpuStatus -PythonPath $pyFound
    } catch { }
    $ckptInfo = Get-CheckpointsStatus -CkptRoot $CkptDir
    $ckptsReady = [bool]$ckptInfo.checkpoints_ready
    $stampReady = $false
    if (Test-Path -LiteralPath $StampPath -PathType Leaf) {
        try {
            $parsed = Get-Content -LiteralPath $StampPath -Raw -Encoding UTF8 | ConvertFrom-Json
            $stampReady = [bool]$parsed.ready
        } catch { }
    }
    $status = [ordered]@{
        ready = ($depsReady -and $ckptsReady)
        stamp_ready = $stampReady
        deps_ready = $depsReady
        checkpoints_ready = $ckptsReady
        zh_ready = [bool]$ckptInfo.zh_ready
        jp_ready = [bool]$ckptInfo.jp_ready
        en_ready = [bool]$ckptInfo.en_ready
        languages_ready = $ckptInfo.languages_ready
        gpu_available = [bool]$gpuStatus.gpu_available
        gpu_backend = [string]$gpuStatus.gpu_backend
        gpu_name = [string]$gpuStatus.gpu_name
        torch_version = [string]$gpuStatus.torch_version
        cuda_version = [string]$gpuStatus.cuda_version
        hip_version = [string]$gpuStatus.hip_version
        python_exe = $pyFound
        python_version = $pyVersion
        target_dir = $TargetDir
        checkpoints_dir = $CkptDir
        hf_home = $HfCacheDir
        nltk_data = $NltkDataDir
    }
    Write-Output ($status | ConvertTo-Json -Depth 4 -Compress)
    exit 0
}

$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) ('ovts-voicelab-' + [Guid]::NewGuid().ToString('N'))

try {
    $ResolvedPy = Resolve-TargetPython -Explicit $PythonExe
    New-Item -ItemType Directory -Force -Path $TargetDir, $CkptDir, $HfCacheDir, $NltkDataDir, $SrcCacheDir, $TempDir | Out-Null

    $env:HF_HOME = $HfCacheDir
    $env:NLTK_DATA = $NltkDataDir
    $env:HF_HUB_DISABLE_XET = '1'
    $env:NLTK_ALLOW_PROXIED_URLOPEN = '1'

    # Capture any user-explicit HF_ENDPOINT before auto-selection so we never discard or overwrite it.
    $preExistingHfEndpoint = [string]$env:HF_ENDPOINT
    $hasPreExistingHfEndpoint = -not [string]::IsNullOrWhiteSpace($preExistingHfEndpoint)

    # Probe HuggingFace reachability before forcing HF_ENDPOINT so proxies where
    # hf-mirror.com fails still use official huggingface.co smoothly.
    $selectedHfEndpoint = ''
    if ($hasPreExistingHfEndpoint) {
        $selectedHfEndpoint = ''
        Write-Host "[STAGE] Preserving user-configured HF_ENDPOINT: $($preExistingHfEndpoint.Trim())"
    } elseif ($MirrorMode -eq 'cn') {
        if (Test-HfEndpointUsable -Endpoint 'https://hf-mirror.com') {
            $env:HF_ENDPOINT = 'https://hf-mirror.com'
            $selectedHfEndpoint = 'https://hf-mirror.com'
            Write-Host '[STAGE] Using HF mirror: https://hf-mirror.com'
        } elseif (Test-UrlReachable -Url 'https://huggingface.co') {
            Remove-Item Env:HF_ENDPOINT -ErrorAction SilentlyContinue
            $selectedHfEndpoint = ''
            Write-Host '[STAGE] hf-mirror.com redirects to huggingface.co (308); keeping default official HF_ENDPOINT.'
        } else {
            Remove-Item Env:HF_ENDPOINT -ErrorAction SilentlyContinue
            $selectedHfEndpoint = ''
            Write-Host '[STAGE] hf-mirror.com HEAD probe failed; not persisting hf_endpoint in ready stamp.'
        }
    } elseif ($MirrorMode -eq 'global') {
        Remove-Item Env:HF_ENDPOINT -ErrorAction SilentlyContinue
        $selectedHfEndpoint = ''
        Write-Host '[STAGE] Using official HuggingFace endpoint.'
    } else {
        if (Test-UrlReachable -Url 'https://huggingface.co') {
            Remove-Item Env:HF_ENDPOINT -ErrorAction SilentlyContinue
            $selectedHfEndpoint = ''
            Write-Host '[STAGE] Official huggingface.co reachable; keeping default HF_ENDPOINT.'
        } elseif (Test-HfEndpointUsable -Endpoint 'https://hf-mirror.com') {
            $env:HF_ENDPOINT = 'https://hf-mirror.com'
            $selectedHfEndpoint = 'https://hf-mirror.com'
            Write-Host '[STAGE] huggingface.co unreachable; switching HF_ENDPOINT to https://hf-mirror.com'
        }
    }

    Write-Host '[PROGRESS] 5% Checking unified Python 3.11 interpreter...'
    $pyVerRaw = & $ResolvedPy -c "import sys; print('%d.%d.%d' % sys.version_info[:3])"
    $pyVerCode = $LASTEXITCODE
    $pyVer = if ($null -ne $pyVerRaw) { ([string]($pyVerRaw | Out-String)).Trim() } else { '' }
    if ($pyVerCode -ne 0 -or [string]::IsNullOrWhiteSpace($pyVer)) {
        throw "Failed to query Python version from $ResolvedPy (exit $pyVerCode)."
    }
    if (-not $pyVer.StartsWith('3.11.')) {
        throw "OpenVTS-Live unified runtime requires Python 3.11.x, got $pyVer ($ResolvedPy)."
    }
    Write-Host "[STAGE] Using unified Python $pyVer at $ResolvedPy"

    $pipOfficial = @('https://pypi.org/simple')
    $pipChina = @(
        'https://pypi.tuna.tsinghua.edu.cn/simple',
        'https://mirrors.aliyun.com/pypi/simple/',
        'https://pypi.mirrors.ustc.edu.cn/simple/'
    )
    $pipIndexes = @(Get-OrderedCandidates -Official $pipOfficial -China $pipChina -Mode $MirrorMode)
    if (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_PIP_INDEX)) {
        $pipIndexes = @($env:OPENVTS_PIP_INDEX.Trim()) + $pipIndexes
    }

    function Invoke-PipInstall {
        param([string[]]$Packages, [string]$Label, [string[]]$ExtraArgs = @())
        $lastCode = 1
        foreach ($idx in $pipIndexes) {
            Write-Host "[STAGE] Installing $Label via $idx"
            $argsList = @('-m', 'pip', 'install', '--disable-pip-version-check', '--no-input', '--no-warn-script-location', '--index-url', $idx) + $ExtraArgs + $Packages
            & $ResolvedPy @argsList
            $lastCode = $LASTEXITCODE
            if ($lastCode -eq 0) { return }
            Write-Host "[STAGE] Mirror $idx failed for $Label (exit $lastCode), trying next..."
        }
        throw "Failed to install $Label (exit $lastCode)."
    }

    Write-Host '[PROGRESS] 15% Ensuring setuptools==80.9.0 and wheel...'
    Invoke-PipInstall -Packages @('setuptools==80.9.0', 'wheel') -Label 'build helpers'

    Write-Host '[PROGRESS] 25% Checking / installing PyTorch (CPU / NVIDIA CUDA / AMD ROCm)...'
    $existingTorch = Get-TorchGpuStatus -PythonPath $ResolvedPy
    $hwGpu = Get-DetectedGpuHardware

    $targetAccel = 'cpu'
    if ($DeviceMode -eq 'cuda') {
        $targetAccel = 'cuda'
    } elseif ($DeviceMode -eq 'rocm') {
        $targetAccel = 'rocm'
    } elseif ($DeviceMode -eq 'gpu') {
        if ($hwGpu.has_nvidia) { $targetAccel = 'cuda' }
        elseif ($hwGpu.has_amd) { $targetAccel = 'rocm' }
        else { $targetAccel = 'cpu' }
    } elseif ($DeviceMode -eq 'auto') {
        if ($existingTorch.gpu_available) {
            $targetAccel = [string]$existingTorch.gpu_backend
        } elseif ($hwGpu.has_nvidia) {
            $targetAccel = 'cuda'
        } elseif ($hwGpu.has_amd -and -not [string]::IsNullOrWhiteSpace($hwGpu.rocm_arch)) {
            $targetAccel = 'rocm'
        } else {
            $targetAccel = 'cpu'
        }
    }

    $keepExistingGpu = (
        $existingTorch.gpu_available -and
        $existingTorch.torchaudio_installed -and
        (
            ($DeviceMode -in @('auto', 'gpu', 'cpu')) -or
            ($existingTorch.gpu_backend -eq $targetAccel)
        )
    )
    if ($keepExistingGpu) {
        Write-Host ("[STAGE] Keeping existing GPU PyTorch {0} ({1}: {2})." -f $existingTorch.torch_version, $existingTorch.gpu_backend, $existingTorch.gpu_name)
    } elseif ($targetAccel -eq 'cpu' -and $existingTorch.torch_installed -and $existingTorch.torchaudio_installed -and $existingTorch.torch_version.StartsWith('2.3.1')) {
        Write-Host '[STAGE] CPU PyTorch 2.3.1 already installed, skipping.'
    } else {
        $torchOk = $false

        if ($targetAccel -eq 'cuda') {
            $cudaIndexes = @(
                'https://download.pytorch.org/whl/cu124',
                'https://download.pytorch.org/whl/cu126',
                'https://download.pytorch.org/whl/cu128'
            )
            foreach ($cidx in $cudaIndexes) {
                Write-Host "[STAGE] Installing NVIDIA CUDA PyTorch via $cidx"
                & $ResolvedPy -m pip install --disable-pip-version-check --no-input --no-warn-script-location --index-url $cidx 'torch' 'torchaudio'
                if ($LASTEXITCODE -eq 0) {
                    $torchOk = $true
                    break
                }
            }
            if (-not $torchOk) {
                Write-Host '[STAGE] CUDA PyTorch install failed; falling back to CPU PyTorch 2.3.1 so low tier remains usable.'
            }
        } elseif ($targetAccel -eq 'rocm') {
            $rocmArch = [string]$hwGpu.rocm_arch
            if ([string]::IsNullOrWhiteSpace($rocmArch)) {
                Write-Host "[STAGE] AMD GPU ($($hwGpu.name)) has no mapped Windows ROCm gfx target; set OPENVTS_ROCM_ARCH (e.g. gfx1201/gfx1100) to override. Falling back to CPU PyTorch 2.3.1."
            } else {
                $rocmIndexes = @(
                    'https://stable.repo.amd.com/rocm/whl-next/',
                    'https://repo.amd.com/rocm/whl-multi-arch/'
                )
                if (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_ROCM_INDEX)) {
                    $rocmIndexes = @($env:OPENVTS_ROCM_INDEX.Trim()) + $rocmIndexes
                }
                $torchSpec = "torch[device-$rocmArch]"
                foreach ($ridx in $rocmIndexes) {
                    Write-Host "[STAGE] Installing AMD ROCm PyTorch ($torchSpec) via $ridx"
                    & $ResolvedPy -m pip install --disable-pip-version-check --no-input --no-warn-script-location --index-url $ridx $torchSpec 'torchaudio'
                    if ($LASTEXITCODE -eq 0) {
                        $torchOk = $true
                        break
                    }
                }
                if (-not $torchOk) {
                    Write-Host "[STAGE] AMD ROCm PyTorch ($torchSpec) install failed; falling back to CPU PyTorch 2.3.1 so low tier remains usable."
                }
            }
        }

        if (-not $torchOk) {
            # Re-probe before falling back so a failed GPU install never overwrites a working GPU torch.
            $postFailTorch = Get-TorchGpuStatus -PythonPath $ResolvedPy
            if ($postFailTorch.gpu_available -and $postFailTorch.torchaudio_installed) {
                $torchOk = $true
                Write-Host ("[STAGE] GPU install failed; retaining existing usable GPU PyTorch {0} ({1}: {2})." -f $postFailTorch.torch_version, $postFailTorch.gpu_backend, $postFailTorch.gpu_name)
            } elseif ($existingTorch.torch_installed -and $existingTorch.torchaudio_installed -and $existingTorch.torch_version.StartsWith('2.3.1')) {
                $torchOk = $true
                Write-Host '[STAGE] Keeping existing CPU PyTorch 2.3.1.'
            } else {
                $torchIndexes = @(
                    'https://download.pytorch.org/whl/cpu',
                    'https://pypi.tuna.tsinghua.edu.cn/simple',
                    'https://pypi.org/simple'
                )
                if ($MirrorMode -eq 'cn') {
                    $torchIndexes = @('https://pypi.tuna.tsinghua.edu.cn/simple', 'https://download.pytorch.org/whl/cpu', 'https://pypi.org/simple')
                }
                foreach ($tidx in $torchIndexes) {
                    Write-Host "[STAGE] Installing CPU torch==2.3.1 torchaudio==2.3.1 via $tidx"
                    & $ResolvedPy -m pip install --disable-pip-version-check --no-input --no-warn-script-location --index-url $tidx 'torch==2.3.1' 'torchaudio==2.3.1'
                    if ($LASTEXITCODE -eq 0) {
                        $torchOk = $true
                        break
                    }
                }
            }
        }

        if (-not $torchOk) {
            throw 'Failed to install PyTorch and torchaudio.'
        }
    }

    Write-Host '[PROGRESS] 45% Installing OpenVoice V2 + MeloTTS dependencies (Python 3.11 unified pins)...'
    $deps = @(
        'numpy==1.26.4',
        'scipy==1.11.4',
        'transformers==4.27.4',
        'tokenizers==0.13.3',
        'huggingface-hub==0.24.7',
        'librosa==0.10.2.post1',
        'soundfile>=0.12',
        'wavmark==0.0.3',
        'pydub==0.25.1',
        'inflect==7.0.0',
        'unidecode==1.3.7',
        'eng_to_ipa==0.0.2',
        'pypinyin==0.50.0',
        'cn2an==0.5.22',
        'jieba==0.42.1',
        'langid==1.1.6',
        'txtsplit',
        'cached_path',
        'num2words==0.5.12',
        'unidic_lite==1.0.8',
        'unidic==1.1.0',
        'mecab-python3==1.0.9',
        'pykakasi==2.2.1',
        'fugashi==1.3.0',
        'g2p_en==2.1.0',
        'anyascii==0.3.2',
        'jamo==0.4.1',
        'gruut[de,es,fr]==2.2.3',
        'g2pkk>=0.1.1',
        'tqdm',
        'loguru==0.7.2'
    )
    Invoke-PipInstall -Packages $deps -Label 'OpenVoice+MeloTTS deps'

    function Install-GitHubArchive {
        param(
            [string]$Repo,
            [string]$Commit,
            [string]$ModuleCheck,
            [string]$DirName
        )
        & $ResolvedPy -c "import $ModuleCheck" *> $null
        if ($LASTEXITCODE -eq 0) {
            Write-Host "[STAGE] $DirName ($ModuleCheck) already importable, skipping."
            return
        }
        $officialZip = "https://codeload.github.com/$Repo/zip/$Commit"
        $chinaZips = @("https://gh-proxy.com/$officialZip")
        if (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_GITHUB_MIRROR)) {
            $prefix = $env:OPENVTS_GITHUB_MIRROR.Trim()
            if (-not $prefix.EndsWith('/')) { $prefix += '/' }
            $chinaZips = @($prefix + $officialZip) + $chinaZips
        }
        $urls = @(Get-OrderedCandidates -Official @($officialZip) -China $chinaZips -Mode $MirrorMode)
        $zipPath = Join-Path $TempDir "$DirName-$Commit.zip"
        if (-not (Invoke-DownloadWithFallback -Urls $urls -Destination $zipPath -Label "$DirName archive" -MinBytes 10000 -TimeoutSec 300)) {
            throw "Failed to download $DirName source archive ($Commit)."
        }
        $extractRoot = Join-Path $SrcCacheDir $DirName
        if (Test-Path -LiteralPath $extractRoot) {
            Remove-Item -LiteralPath $extractRoot -Recurse -Force
        }
        $stageDir = Join-Path $TempDir "extract-$DirName"
        New-Item -ItemType Directory -Force -Path $stageDir | Out-Null
        [System.IO.Compression.ZipFile]::ExtractToDirectory($zipPath, $stageDir)
        $inner = Get-ChildItem -LiteralPath $stageDir -Directory | Select-Object -First 1
        if (-not $inner) {
            throw "Extracted $DirName archive is empty."
        }
        Move-Item -LiteralPath $inner.FullName -Destination $extractRoot -Force
        Write-Host "[STAGE] Installing $DirName (--no-deps --no-build-isolation) from $extractRoot"
        & $ResolvedPy -m pip install --disable-pip-version-check --no-input --no-warn-script-location --no-deps --no-build-isolation -e $extractRoot
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to install $DirName from source."
        }
    }

    Write-Host '[PROGRESS] 65% Installing pinned OpenVoice and MeloTTS from source...'
    Install-GitHubArchive -Repo 'myshell-ai/OpenVoice' -Commit $OpenVoiceCommit -ModuleCheck 'openvoice' -DirName 'OpenVoice'
    Install-GitHubArchive -Repo 'myshell-ai/MeloTTS' -Commit $MeloTTSCommit -ModuleCheck 'melo' -DirName 'MeloTTS'

    Write-Host '[PROGRESS] 75% Checking UniDic dictionary...'
    & $ResolvedPy -c "import unidic, pathlib; p = pathlib.Path(unidic.DICDIR); assert (p / 'sys.dic').is_file()" *> $null
    if ($LASTEXITCODE -ne 0) {
        Write-Host '[STAGE] Downloading UniDic dictionary (~526 MB)...'
        & $ResolvedPy -m unidic download
        if ($LASTEXITCODE -ne 0) {
            throw 'UniDic dictionary download failed.'
        }
    } else {
        Write-Host '[STAGE] UniDic dictionary already present, skipping.'
    }

    Write-Host '[PROGRESS] 82% Downloading NLTK resources...'
    & $ResolvedPy -m nltk.downloader -d $NltkDataDir cmudict averaged_perceptron_tagger averaged_perceptron_tagger_eng
    if ($LASTEXITCODE -ne 0) {
        throw 'NLTK data download failed.'
    }

    Write-Host '[PROGRESS] 88% Downloading OpenVoice V2 checkpoints...'
    $ckptFiles = @(
        @{ Rel = 'converter\config.json'; Hf = 'converter/config.json'; MinBytes = 100; TorchMagic = $false },
        @{ Rel = 'converter\checkpoint.pth'; Hf = 'converter/checkpoint.pth'; MinBytes = 1000000; TorchMagic = $true },
        @{ Rel = 'base_speakers\ses\zh.pth'; Hf = 'base_speakers/ses/zh.pth'; MinBytes = 1024; TorchMagic = $true },
        @{ Rel = 'base_speakers\ses\jp.pth'; Hf = 'base_speakers/ses/jp.pth'; MinBytes = 1024; TorchMagic = $true },
        @{ Rel = 'base_speakers\ses\en-default.pth'; Hf = 'base_speakers/ses/en-default.pth'; MinBytes = 1024; TorchMagic = $true },
        @{ Rel = 'base_speakers\ses\en-newest.pth'; Hf = 'base_speakers/ses/en-newest.pth'; MinBytes = 1024; TorchMagic = $true }
    )
    foreach ($item in $ckptFiles) {
        $dest = Join-Path $CkptDir $item.Rel
        $requireMagic = [bool]$item.TorchMagic
        if (Test-CheckpointFileValid -Path $dest -MinBytes $item.MinBytes -RequireTorchMagic:$requireMagic) {
            Write-Host "[STAGE] Checkpoint $($item.Hf) already present, skipping."
            continue
        }
        $officialUrl = "https://huggingface.co/myshell-ai/OpenVoiceV2/resolve/main/$($item.Hf)"
        $chinaUrl = "https://hf-mirror.com/myshell-ai/OpenVoiceV2/resolve/main/$($item.Hf)"
        $urls = @(Get-OrderedCandidates -Official @($officialUrl) -China @($chinaUrl) -Mode $MirrorMode)
        if (-not (Invoke-DownloadWithFallback -Urls $urls -Destination $dest -Label $item.Hf -MinBytes $item.MinBytes -TimeoutSec 600 -RequireTorchMagic:$requireMagic)) {
            throw "Failed to download OpenVoice V2 checkpoint: $($item.Hf)"
        }
    }

    Write-Host '[PROGRESS] 96% Verifying imports and writing ready stamp...'
    & $ResolvedPy -c "import torch, numpy, librosa, transformers, openvoice, melo; print('OK', torch.__version__, numpy.__version__, librosa.__version__, transformers.__version__)"
    if ($LASTEXITCODE -ne 0) {
        throw 'Unified Python OpenVoice V2 + MeloTTS import self-check failed.'
    }

    $convSha = Get-Sha256Hex -Path (Join-Path $CkptDir 'converter\checkpoint.pth')
    $finalGpu = Get-TorchGpuStatus -PythonPath $ResolvedPy
    $stamp = [ordered]@{
        ready = $true
        architecture = 'unified-python-3.11-in-process'
        device_mode = $DeviceMode
        torch_version = [string]$finalGpu.torch_version
        gpu_available = [bool]$finalGpu.gpu_available
        gpu_backend = [string]$finalGpu.gpu_backend
        gpu_name = [string]$finalGpu.gpu_name
        cuda_version = [string]$finalGpu.cuda_version
        hip_version = [string]$finalGpu.hip_version
        python_exe = $ResolvedPy
        python_version = $pyVer
        openvoice_commit = $OpenVoiceCommit
        melotts_commit = $MeloTTSCommit
        converter_sha256 = $convSha
        checkpoints_dir = $CkptDir
        hf_home = $HfCacheDir
        hf_endpoint = $selectedHfEndpoint
        nltk_data = $NltkDataDir
        license_notice = 'OpenVoice V2 pretrained weights (myshell-ai/OpenVoiceV2) may carry non-commercial restrictions.'
        installed_at_utc = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    }
    $stampTmp = $StampPath + '.tmp'
    [System.IO.File]::WriteAllText($stampTmp, ($stamp | ConvertTo-Json -Depth 4), $Utf8NoBom)
    Move-Item -LiteralPath $stampTmp -Destination $StampPath -Force

    Write-Host '[PROGRESS] 100% Ready.'
    Write-Host "[READY] OpenVoice V2 + MeloTTS installed into unified Python $pyVer ($TargetDir)"
    exit 0
} catch {
    $msg = $_.Exception.Message
    Write-Host "[ERROR] $msg"
    exit 1
} finally {
    if (Test-Path -LiteralPath $TempDir) {
        Remove-Item -LiteralPath $TempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
