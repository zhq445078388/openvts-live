#requires -Version 5.1
<#
.SYNOPSIS
  Install legacy high-tier CosyVoice2-0.5B runtime dependencies (standalone).
.DESCRIPTION
  Standalone script kept for legacy CosyVoice2 environments; 0.7.8 high tier
  uses quantized Fun-CosyVoice3-0.5B-2512 installed in-app via cosyvoice3_assets.
  Preserves existing AMD ROCm or NVIDIA CUDA torch/torchaudio untouched.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)]
    [string]$TargetDir = '',

    [Parameter(Mandatory = $false)]
    [string]$PythonExe = '',

    [Parameter(Mandatory = $false)]
    [string]$DataRoot = '',

    [Parameter(Mandatory = $false)]
    [ValidateSet('auto', 'cn', 'global')]
    [string]$MirrorMode = 'auto',

    [switch]$SkipModels,
    [switch]$SkipWetext
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch { }

Add-Type -AssemblyName System.IO.Compression.FileSystem

$StorageCommon = Join-Path $PSScriptRoot 'storage_common.ps1'
if (-not (Test-Path -LiteralPath $StorageCommon -PathType Leaf)) {
    throw ("缺少存储公共模块：{0}" -f $StorageCommon)
}
. $StorageCommon

$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
try {
    [Console]::OutputEncoding = $Utf8NoBom
} catch { }
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'

$CosyVoiceCommit = '06becc8476ae40d1cb9afe8143e7311e650a301c'
$MatchaTTSCommit = 'dd9105b34bf2be2230f4aa1e4769fb586a3c824e'

# Optional SHA-256 verification overrides (set via env when mirroring archives offline).
$CosyVoiceZipSha256 = if ($env:OPENVTS_COSYVOICE_ZIP_SHA256) { $env:OPENVTS_COSYVOICE_ZIP_SHA256.Trim().ToLowerInvariant() } else { '' }
$MatchaZipSha256 = if ($env:OPENVTS_MATCHA_ZIP_SHA256) { $env:OPENVTS_MATCHA_ZIP_SHA256.Trim().ToLowerInvariant() } else { '' }

$RepoOrAppRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if ([string]::IsNullOrWhiteSpace($TargetDir)) {
    $TargetDir = Join-Path $RepoOrAppRoot 'data\tts_runtime'
}
$TargetDir = [System.IO.Path]::GetFullPath($TargetDir)
$IsPackagedLayout = ((Split-Path -Leaf $PSScriptRoot) -eq 'app' -and (Split-Path -Leaf (Split-Path -Parent $PSScriptRoot)) -eq 'runtime')
if ($IsPackagedLayout) {
    $FallbackDataRoot = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'data'
} else {
    $FallbackDataRoot = Join-Path $RepoOrAppRoot 'data'
}
if ([string]::IsNullOrWhiteSpace($DataRoot)) {
    $DataRoot = $FallbackDataRoot
}
$DataRoot = [System.IO.Path]::GetFullPath($DataRoot)
$script:CurrentStage = '初始化'
$script:ActualSources = New-Object System.Collections.ArrayList
$script:TorchConstraintsPath = ''

try {
if ([string]::IsNullOrWhiteSpace($PythonExe)) {
    $pyCandidates = @()
    if ($IsPackagedLayout) {
        $installRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
        $pyCandidates += (Join-Path $installRoot 'runtime\python\python.exe')
    } else {
        $workspaceParent = Split-Path -Parent $RepoOrAppRoot
        $pyCandidates += (Join-Path $RepoOrAppRoot 'runtime\python\python.exe')
        $pyCandidates += (Join-Path $workspaceParent 'workspace\python_embeded\python.exe')
        $pyCandidates += (Join-Path $RepoOrAppRoot 'python_embeded\python.exe')
    }
    foreach ($cand in $pyCandidates) {
        if (Test-Path -LiteralPath $cand -PathType Leaf) {
            $PythonExe = [System.IO.Path]::GetFullPath($cand)
            break
        }
    }
}
if ([string]::IsNullOrWhiteSpace($PythonExe) -or -not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
    throw '未找到应用私有 Python 3.11 运行时（runtime\python\python.exe 或随包 python_embeded），不会回退使用仓库 .venv 或系统 PATH Python。请先安装/修复应用私有 Python 运行时，或显式传入 -PythonExe。'
}

function Invoke-NativeSafe {
    param(
        [string]$FilePath,
        [string[]]$Arguments
    )
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $FilePath @Arguments 2>&1 | ForEach-Object {
            $line = $_.ToString()
            if (-not [string]::IsNullOrWhiteSpace($line)) {
                Write-Host $line
            }
        }
        return $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

# Validate Python 3.11 requirement for unified runtime compatibility.
$script:CurrentStage = '检查 Python 3.11 环境'
$pyVerOut = & $PythonExe -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}')"
if ($LASTEXITCODE -ne 0 -or ($pyVerOut -notmatch '^3\.11\.')) {
    throw "CosyVoice2 bootstrap requires Python 3.11.x (detected: '$pyVerOut'). Pass -PythonExe pointing to Python 3.11."
}
Write-Host "[STAGE] Using Python $pyVerOut ($PythonExe)"

$requiredBytes = if (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_STORAGE_REQUIRED_BYTES)) {
    [int64]$env:OPENVTS_STORAGE_REQUIRED_BYTES
} else {
    [int64](4GB)
}
$script:CurrentStage = '检查存储目录与空间'
$StoragePaths = Initialize-OpenVtsStorage -DataRoot $DataRoot -RequiredBytes $requiredBytes -Purpose '安装高档语音运行时与模型'
$OpLock = Enter-OpenVtsStorageOperation -DataRoot $DataRoot -Kind 'voice_install' -Info 'cosyvoice'
try {

function Invoke-PipWithFallback {
    param(
        [string[]]$Packages,
        [string]$Label,
        [string[]]$ExtraArgs = @()
    )
    $official = @('https://pypi.org/simple')
    $china = @(
        'https://pypi.tuna.tsinghua.edu.cn/simple',
        'https://mirrors.aliyun.com/pypi/simple/',
        'https://pypi.mirrors.ustc.edu.cn/simple/'
    )
    $indexes = if ($MirrorMode -eq 'cn') { $china + $official } else { $official + $china }
    if (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_PIP_INDEX)) {
        $indexes = @($env:OPENVTS_PIP_INDEX.Trim()) + $indexes
    }
    foreach ($idx in $indexes) {
        $displayIdx = Get-OpenVtsSourceDisplay -Url $idx
        if (-not [string]::IsNullOrWhiteSpace($displayIdx) -and ($script:ActualSources -notcontains $displayIdx)) {
            $null = $script:ActualSources.Add($displayIdx)
        }
        $script:CurrentStage = "安装 $Label"
        Write-Host "[STAGE] Installing $Label via $displayIdx"
        $pipArgs = @('-m', 'pip', 'install', '--disable-pip-version-check', '--no-input', '--no-warn-script-location', '--index-url', $idx)
        if (-not [string]::IsNullOrWhiteSpace($script:TorchConstraintsPath) -and (Test-Path -LiteralPath $script:TorchConstraintsPath -PathType Leaf)) {
            $pipArgs += @('-c', $script:TorchConstraintsPath)
        }
        $pipArgs += $ExtraArgs + $Packages
        $code = Invoke-NativeSafe -FilePath $PythonExe -Arguments $pipArgs
        if ($code -eq 0) { return }
        Write-Host "[STAGE] Mirror $displayIdx failed for $Label (exit $code), trying next..."
    }
    throw "Failed to install $Label"
}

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

function Install-ZipArchive {
    param(
        [string]$Repo,
        [string]$Commit,
        [string]$Destination,
        [string]$MarkerRelativePath,
        [string]$Label,
        [string]$ExpectedSha256 = ''
    )
    if (Test-Path -LiteralPath (Join-Path $Destination $MarkerRelativePath) -PathType Leaf) {
        Write-Host "[STAGE] $Label already present at $Destination, skipping."
        return
    }
    $officialUrl = "https://codeload.github.com/$Repo/zip/$Commit"
    $urls = if ($MirrorMode -eq 'cn') {
        @("https://gh-proxy.com/$officialUrl", $officialUrl)
    } else {
        @($officialUrl, "https://gh-proxy.com/$officialUrl")
    }
    $tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ('ovts-cosy-' + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Force -Path $tmpRoot | Out-Null
    try {
        $zipPath = Join-Path $tmpRoot 'archive.zip'
        $downloaded = $false
        $dlLabel = "$Label-$($Commit.Substring(0, [Math]::Min(8, $Commit.Length))).zip"
        foreach ($url in $urls) {
            $displayUrl = Get-OpenVtsSourceDisplay -Url $url
            if (-not [string]::IsNullOrWhiteSpace($displayUrl) -and ($script:ActualSources -notcontains $displayUrl)) {
                $null = $script:ActualSources.Add($displayUrl)
            }
            $script:CurrentStage = "下载 $Label"
            Write-Host "[STAGE] Downloading $Label from $displayUrl"
            try {
                if (Test-Path -LiteralPath $zipPath) {
                    Remove-Item -LiteralPath $zipPath -Force -ErrorAction SilentlyContinue
                }
                $null = Invoke-StreamingDownload -Url $url -Destination $zipPath -Label $dlLabel -TimeoutSec 300
                $downloaded = $true
                break
            } catch {
                Write-Host "[STAGE] Download failed from $displayUrl : $($_.Exception.Message)"
            }
        }
        if (-not $downloaded) {
            throw "Failed to download $Label ($Commit)"
        }
        $actualSha = (Get-FileHash -LiteralPath $zipPath -Algorithm SHA256).Hash.ToLowerInvariant()
        Write-Host "[STAGE] $Label archive SHA-256: $actualSha"
        if (-not [string]::IsNullOrWhiteSpace($ExpectedSha256) -and $actualSha -ne $ExpectedSha256) {
            throw "$Label archive SHA-256 mismatch (expected $ExpectedSha256, got $actualSha)"
        }
        $extractDir = Join-Path $tmpRoot 'extracted'
        [System.IO.Compression.ZipFile]::ExtractToDirectory($zipPath, $extractDir)
        $inner = Get-ChildItem -LiteralPath $extractDir -Directory | Select-Object -First 1
        if (-not $inner) {
            throw "Extracted archive for $Label is empty"
        }
        $parent = Split-Path -Parent $Destination
        if (-not (Test-Path -LiteralPath $parent)) {
            New-Item -ItemType Directory -Force -Path $parent | Out-Null
        }
        if (Test-Path -LiteralPath $Destination) {
            Remove-Item -LiteralPath $Destination -Recurse -Force
        }
        Move-Item -LiteralPath $inner.FullName -Destination $Destination -Force
    } finally {
        Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}

Write-Host '[PROGRESS] 5% Ensuring build tools and numpy<2 pins...'
$script:CurrentStage = '安装 CosyVoice2 构建依赖'

$torchProbeCode = @'
import json
out = {"torch": "", "torchaudio": ""}
try:
    import torch
    out["torch"] = str(getattr(torch, "__version__", "") or "")
except Exception:
    pass
try:
    import torchaudio
    out["torchaudio"] = str(getattr(torchaudio, "__version__", "") or "")
except Exception:
    pass
print(json.dumps(out))
'@
$torchProbeBytes = [System.Text.Encoding]::UTF8.GetBytes($torchProbeCode)
$torchProbeB64 = [Convert]::ToBase64String($torchProbeBytes)
$prevProbeEap = $ErrorActionPreference
try {
    $ErrorActionPreference = 'Continue'
    $torchProbeRaw = @(& $PythonExe -c "import base64; exec(base64.b64decode('$torchProbeB64').decode('utf-8'))" 2>$null)
    $torchProbeCodeExit = $LASTEXITCODE
} catch {
    $torchProbeRaw = @()
    $torchProbeCodeExit = 1
} finally {
    $ErrorActionPreference = $prevProbeEap
}
if ($torchProbeCodeExit -eq 0) {
    try {
        $torchInfo = (($torchProbeRaw -join "`n").Trim() | ConvertFrom-Json)
        $torchConstraintLines = @()
        if (-not [string]::IsNullOrWhiteSpace([string]$torchInfo.torch)) {
            $torchConstraintLines += "torch==$([string]$torchInfo.torch)"
        }
        if (-not [string]::IsNullOrWhiteSpace([string]$torchInfo.torchaudio)) {
            $torchConstraintLines += "torchaudio==$([string]$torchInfo.torchaudio)"
        }
        if ($torchConstraintLines.Count -gt 0) {
            $constraintPath = Join-Path $StoragePaths.TempDir ('ovts-cosy-torch-' + [Guid]::NewGuid().ToString('N') + '.txt')
            [System.IO.File]::WriteAllText($constraintPath, (($torchConstraintLines -join "`n") + "`n"), $Utf8NoBom)
            $script:TorchConstraintsPath = $constraintPath
        }
    } catch { }
}
Invoke-PipWithFallback -Packages @('setuptools==80.9.0', 'wheel==0.45.1', 'numpy==1.26.4') -Label 'CosyVoice2 build prerequisites'

Write-Host '[PROGRESS] 15% Installing CosyVoice2-0.5B Python dependencies (preserving existing PyTorch)...'
$script:CurrentStage = '安装 CosyVoice2 依赖'
$cosyDeps = @(
    'matplotlib>=3.7,<3.10',
    'onnxruntime==1.18.0',
    'HyperPyYAML==1.2.3',
    'hydra-core==1.3.2',
    'omegaconf==2.3.0',
    'conformer==0.3.2',
    'pyworld==0.3.4',
    'x-transformers==2.11.24',
    'diffusers==0.29.0',
    'lightning==2.2.4',
    'wetext==0.0.4',
    'kaldifst>=1.7,<2.0',
    'modelscope>=1.37.1,<2.0',
    'protobuf>=4.25.8,<5.0',
    'googleapis-common-protos==1.75.0',
    'google-api-core==2.30.0',
    'proto-plus==1.28.2',
    'gdown>=5.0,<6.0',
    'wget==3.2',
    'rich>=13.0,<15.0',
    'tiktoken>=0.7,<1.0',
    'more-itertools>=10.0,<11.0'
)
Invoke-PipWithFallback -Packages $cosyDeps -Label 'CosyVoice2 dependencies'

Write-Host '[PROGRESS] 30% Installing openai-whisper==20231117 (--no-deps --no-build-isolation)...'
$script:CurrentStage = '安装 openai-whisper'
Invoke-PipWithFallback -Packages @('openai-whisper==20231117') -Label 'openai-whisper' -ExtraArgs @('--no-deps', '--no-build-isolation')

Write-Host '[PROGRESS] 45% Downloading pinned CosyVoice + Matcha-TTS sources...'
$script:CurrentStage = '下载 CosyVoice 源码'
$CosySrcDir = Join-Path $TargetDir 'src\CosyVoice'
$MatchaDir = Join-Path $CosySrcDir 'third_party\Matcha-TTS'
Install-ZipArchive -Repo 'FunAudioLLM/CosyVoice' -Commit $CosyVoiceCommit -Destination $CosySrcDir -MarkerRelativePath 'cosyvoice\cli\cosyvoice.py' -Label 'CosyVoice' -ExpectedSha256 $CosyVoiceZipSha256
Install-ZipArchive -Repo 'shivammehta25/Matcha-TTS' -Commit $MatchaTTSCommit -Destination $MatchaDir -MarkerRelativePath 'matcha\utils\utils.py' -Label 'Matcha-TTS' -ExpectedSha256 $MatchaZipSha256

if (-not $SkipModels) {
    Write-Host '[PROGRESS] 60% Downloading iic/CosyVoice2-0.5B model weights via ModelScope...'
    $script:CurrentStage = '下载 CosyVoice2 模型'
    $ModelDir = Join-Path $TargetDir 'models\CosyVoice2-0.5B'
    $RequiredModelFiles = @(
        'cosyvoice2.yaml',
        'llm.pt',
        'flow.pt',
        'hift.pt',
        'campplus.onnx',
        'speech_tokenizer_v2.onnx'
    )
    $RequiredModelDirs = @('CosyVoice-BlankEN')
    $MissingModelItems = @()
    foreach ($f in $RequiredModelFiles) {
        $p = Join-Path $ModelDir $f
        if (-not (Test-Path -LiteralPath $p -PathType Leaf)) {
            $MissingModelItems += $f
        } elseif ((Get-Item -LiteralPath $p).Length -le 0) {
            $MissingModelItems += "$f (empty)"
        }
    }
    foreach ($d in $RequiredModelDirs) {
        $p = Join-Path $ModelDir $d
        if (-not (Test-Path -LiteralPath $p -PathType Container)) {
            $MissingModelItems += "$d/"
        } elseif (-not (Get-ChildItem -LiteralPath $p -Force -ErrorAction SilentlyContinue | Select-Object -First 1)) {
            $MissingModelItems += "$d/ (empty)"
        }
    }
    if ($MissingModelItems.Count -eq 0) {
        Write-Host "[STAGE] CosyVoice2-0.5B already present at $ModelDir, skipping."
    } else {
        if (Test-Path -LiteralPath $ModelDir -PathType Container) {
            Write-Host "[STAGE] CosyVoice2-0.5B incomplete (missing: $($MissingModelItems -join ', ')); repairing via ModelScope download..."
        }
        New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
        $prevModelDir = $env:OPENVTS_DL_MODEL_DIR
        $dlHelperPath = Join-Path $StoragePaths.TempDir ('ovts-cosyvoice-download-' + [Guid]::NewGuid().ToString('N') + '.py')
        try {
            $env:OPENVTS_DL_MODEL_DIR = $ModelDir
            $dlCode = @'
import os
from modelscope import snapshot_download

snapshot_download("iic/CosyVoice2-0.5B", local_dir=os.environ["OPENVTS_DL_MODEL_DIR"])
print("OK")
'@
            [System.IO.File]::WriteAllText($dlHelperPath, $dlCode, $Utf8NoBom)
            $dlExit = Invoke-NativeSafe -FilePath $PythonExe -Arguments @($dlHelperPath)
            if ($dlExit -ne 0) {
                throw "Failed to download iic/CosyVoice2-0.5B via ModelScope (exit $dlExit)"
            }
        } finally {
            $env:OPENVTS_DL_MODEL_DIR = $prevModelDir
            Remove-Item -LiteralPath $dlHelperPath -Force -ErrorAction SilentlyContinue
        }
    }
}

if (-not $SkipWetext) {
    Write-Host '[PROGRESS] 85% Downloading 4 local wetext FST files (zh/en)...'
    $script:CurrentStage = '下载 wetext 资源'
    $WetextDir = Join-Path $TargetDir 'models\wetext'
    New-Item -ItemType Directory -Force -Path $WetextDir | Out-Null
    $prevWtDir = $env:OPENVTS_DL_WETEXT_DIR
    try {
        $env:OPENVTS_DL_WETEXT_DIR = $WetextDir
        $wtCode = @"
import os, pathlib
from modelscope.hub.file_download import model_file_download
root = pathlib.Path(os.environ['OPENVTS_DL_WETEXT_DIR'])
files = [
    'zh/tn/tagger.fst',
    'zh/tn/verbalizer.fst',
    'en/tn/tagger.fst',
    'en/tn/verbalizer.fst',
]
for rel in files:
    dest = root / rel
    if dest.is_file() and dest.stat().st_size > 100:
        print('SKIP', rel)
        continue
    model_file_download(model_id='pengzhendong/wetext', file_path=rel, local_dir=str(root))
    print('OK', rel)
"@
        $wtExit = Invoke-NativeSafe -FilePath $PythonExe -Arguments @('-c', $wtCode)
        if ($wtExit -ne 0) {
            Write-Host "[WARN] Local wetext FST download failed (exit $wtExit). CosyVoice2 will run offline without wetext normalization (no runtime download will be triggered). Re-run scripts/bootstrap_cosyvoice.ps1 to retry."
        }
    } finally {
        $env:OPENVTS_DL_WETEXT_DIR = $prevWtDir
    }
}

Write-Host '[PROGRESS] 100% CosyVoice2-0.5B bootstrap complete.'
try {
    $launcherCleanup = Join-Path $PSScriptRoot 'launch_app.py'
    if (Test-Path -LiteralPath $launcherCleanup -PathType Leaf) {
        & $PythonExe $launcherCleanup --cleanup-install-caches --data-dir $DataRoot *> $null
    }
} catch { }
$null = Clear-OpenVtsAppCache -DataRoot $DataRoot
exit 0
} finally {
    if (-not [string]::IsNullOrWhiteSpace($script:TorchConstraintsPath) -and (Test-Path -LiteralPath $script:TorchConstraintsPath -PathType Leaf)) {
        Remove-Item -LiteralPath $script:TorchConstraintsPath -Force -ErrorAction SilentlyContinue
    }
    if (-not [string]::IsNullOrWhiteSpace($OpLock)) {
        Exit-OpenVtsStorageOperation -LockPath $OpLock
    }
}
} catch {
    $msg = $_.Exception.Message
    $saved = Write-OpenVtsFailureLog -DataRoot $DataRoot -Component 'cosyvoice' -Stage $script:CurrentStage -Message $msg -MirrorMode $MirrorMode -ExitCode 1 -ActualSources @($script:ActualSources)
    if (-not $saved) {
        Write-Host ("日志无法写入：{0}（{1}）" -f (Join-Path $DataRoot 'logs\launch.log'), [string]$script:OpenVtsLastLogError)
    }
    Write-Host ("[ERROR] {0}（阶段：{1}）" -f (Get-OpenVtsRedactedLogText -Text $msg), $script:CurrentStage)
    throw
}
