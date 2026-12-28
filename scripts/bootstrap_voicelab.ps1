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
    [string]$DataRoot = '',

    [Parameter(Mandatory = $false)]
    [ValidateSet('auto', 'cpu', 'gpu', 'cuda', 'rocm')]
    [string]$DeviceMode = 'auto',

    [Parameter(Mandatory = $false)]
    [ValidateSet('auto', 'cn', 'global')]
    [string]$MirrorMode = 'auto',

    [switch]$WithCosyVoice,

    [switch]$CheckOnly
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$env:NLTK_ALLOW_PROXIED_URLOPEN = '1'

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
$InstallLogPath = ''
$script:CurrentStage = '初始化'
$script:ActualSources = New-Object System.Collections.ArrayList
$script:TorchConstraintsPath = ''

function Write-InstallLog {
    param([string]$Text)
    if ([string]::IsNullOrWhiteSpace($InstallLogPath)) { return }
    try {
        $safeLogText = [string]$Text
        if (Get-Command Get-OpenVtsRedactedLogText -ErrorAction SilentlyContinue) {
            $safeLogText = Get-OpenVtsRedactedLogText -Text $Text
        }
        [System.IO.File]::AppendAllText($InstallLogPath, ($safeLogText + [Environment]::NewLine), $Utf8NoBom)
    } catch { }
}

function Write-Step {
    param([string]$Text)
    $safeText = $Text
    if (Get-Command Get-OpenVtsRedactedLogText -ErrorAction SilentlyContinue) {
        $safeText = Get-OpenVtsRedactedLogText -Text $Text
    }
    if (-not [string]::IsNullOrWhiteSpace($Text)) {
        $script:CurrentStage = $safeText.Trim()
    }
    Write-Host $safeText
    Write-InstallLog -Text $safeText
    if (-not [string]::IsNullOrWhiteSpace($DataRoot) -and (Get-Command Write-OpenVtsDataLog -ErrorAction SilentlyContinue)) {
        $null = Write-OpenVtsDataLog -DataRoot $DataRoot -Component 'voicelab' -Message $safeText
    }
}

function Get-RootErrorLine {
    param([string[]]$Lines)
    if ($null -eq $Lines -or $Lines.Count -eq 0) { return '' }
    $nonEmpty = @()
    foreach ($l in $Lines) {
        $t = ([string]$l).Trim()
        if (-not [string]::IsNullOrWhiteSpace($t)) {
            $nonEmpty += $t
        }
    }
    if ($nonEmpty.Count -eq 0) { return '' }
    # Prefer the final explicit error/exception line (never a traceback header or boilerplate).
    for ($i = $nonEmpty.Count - 1; $i -ge 0; $i--) {
        $cand = $nonEmpty[$i]
        if ($cand -match '^Traceback \(most recent call last\):?$') { continue }
        if ($cand -match '^System\.Management\.Automation\.RemoteException$') { continue }
        if ($cand -match '^(ERROR:|CRITICAL:|FATAL:|\[ERROR\])' -or $cand -match '^[A-Za-z_][\w.]*(?:Error|Exception):') {
            return $cand
        }
    }
    # Fallback: last non-empty line that is not the traceback header or boilerplate.
    for ($i = $nonEmpty.Count - 1; $i -ge 0; $i--) {
        $cand = $nonEmpty[$i]
        if ($cand -match '^Traceback \(most recent call last\):?$') { continue }
        if ($cand -match '^During handling of the above exception') { continue }
        if ($cand -match '^The above exception was the direct cause') { continue }
        if ($cand -match '^System\.Management\.Automation\.RemoteException$') { continue }
        return $cand
    }
    return ''
}

function Invoke-NativeCommand {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FilePath,

        [Parameter(Mandatory = $false)]
        [string[]]$Arguments = @(),

        [switch]$Quiet,
        [switch]$NoLog
    )
    $prevEap = $ErrorActionPreference
    $hasNativePref = $null -ne (Get-Variable -Name PSNativeCommandUseErrorActionPreference -ErrorAction SilentlyContinue)
    $prevNativePref = $false
    if ($hasNativePref) {
        $prevNativePref = [bool]$PSNativeCommandUseErrorActionPreference
    }
    $captured = New-Object System.Collections.Generic.List[string]
    $stdoutLines = New-Object System.Collections.Generic.List[string]
    $stderrLines = New-Object System.Collections.Generic.List[string]
    $exitCode = 1
    try {
        # In Windows PowerShell 5.1, $ErrorActionPreference='Stop' converts ANY native
        # stderr line (even harmless warnings or redirected *>$null probes) into a
        # terminating RemoteException on the very first line (e.g. "Traceback (most recent call last):").
        $ErrorActionPreference = 'Continue'
        if ($hasNativePref) {
            $PSNativeCommandUseErrorActionPreference = $false
        }
        $global:LASTEXITCODE = 0
        & $FilePath @Arguments 2>&1 | ForEach-Object {
            $isErr = $_ -is [System.Management.Automation.ErrorRecord]
            $line = if ($isErr) {
                if ($_.Exception -and -not [string]::IsNullOrWhiteSpace($_.Exception.Message)) {
                    $_.Exception.Message
                } else {
                    $_.ToString()
                }
            } else {
                [string]$_
            }
            $captured.Add($line)
            if ($isErr) {
                $stderrLines.Add($line)
            } else {
                $stdoutLines.Add($line)
            }
            if (-not $NoLog) {
                Write-InstallLog -Text $line
            }
            if (-not $Quiet) {
                $safeHostLine = $line
                if (Get-Command Get-OpenVtsRedactedLogText -ErrorAction SilentlyContinue) {
                    $safeHostLine = Get-OpenVtsRedactedLogText -Text $line
                }
                Write-Host $safeHostLine
            }
        }
        $exitCode = if ($null -eq $LASTEXITCODE) { 0 } else { [int]$LASTEXITCODE }
    } finally {
        $ErrorActionPreference = $prevEap
        if ($hasNativePref) {
            $PSNativeCommandUseErrorActionPreference = $prevNativePref
        }
    }
    $outArr = $captured.ToArray()
    $stdOutArr = $stdoutLines.ToArray()
    $stdErrArr = $stderrLines.ToArray()
    $rootErr = if ($exitCode -ne 0) { Get-RootErrorLine -Lines $outArr } else { '' }
    return [ordered]@{
        ExitCode = $exitCode
        StdOut = $stdOutArr
        StdErr = $stdErrArr
        Output = $outArr
        RootError = $rootErr
    }
}

function Test-UnidicReady {
    param([string]$PythonPath)
    $checkRes = Invoke-NativeCommand -FilePath $PythonPath -Arguments @('-c', "import pathlib, sys; import unidic; sys.exit(0 if (pathlib.Path(unidic.DICDIR) / 'sys.dic').is_file() else 1)") -Quiet -NoLog
    return ($checkRes.ExitCode -eq 0)
}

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
$FallbackDataRoot = ''
if ($IsPackagedLayout) {
    $FallbackDataRoot = Join-Path (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path 'data'
} else {
    $WorkspaceParentForData = Split-Path -Parent $RepoOrAppRoot
    if ((Test-Path -LiteralPath (Join-Path $WorkspaceParentForData 'workspace') -PathType Container) -and (Test-Path -LiteralPath (Join-Path $WorkspaceParentForData 'AGENTS.md') -PathType Leaf)) {
        $FallbackDataRoot = Join-Path $WorkspaceParentForData 'workspace\data'
    } else {
        $FallbackDataRoot = Join-Path $RepoOrAppRoot 'data'
    }
}
if ([string]::IsNullOrWhiteSpace($DataRoot)) {
    $DataRoot = $FallbackDataRoot
}
$DataRoot = [System.IO.Path]::GetFullPath($DataRoot)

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

function Invoke-StreamingDownload {
    param(
        [Parameter(Mandatory = $true)][string]$Url,
        [Parameter(Mandatory = $true)][string]$Destination,
        [Parameter(Mandatory = $true)][string]$Label,
        [int]$TimeoutSec = 300,
        [switch]$Resume
    )
    $safeLabel = ([System.IO.Path]::GetFileName($Label) -replace '\s+', '_')
    if ([string]::IsNullOrWhiteSpace($safeLabel)) { $safeLabel = 'download.bin' }
    $existingBytes = [int64]0
    if ($Resume -and (Test-Path -LiteralPath $Destination -PathType Leaf)) {
        try { $existingBytes = [int64](Get-Item -LiteralPath $Destination).Length } catch { $existingBytes = [int64]0 }
    }
    $req = [System.Net.HttpWebRequest]::Create($Url)
    $req.Method = 'GET'
    $req.AllowAutoRedirect = $true
    $req.Timeout = [Math]::Max(15, $TimeoutSec) * 1000
    $req.ReadWriteTimeout = [Math]::Max(30, $TimeoutSec) * 1000
    $req.UserAgent = 'OpenVTS-Live-Installer/1.0'
    if ($existingBytes -gt 0) {
        $req.AddRange($existingBytes)
    }
    $resp = $null
    $respStream = $null
    $fileStream = $null
    try {
        try {
            $resp = [System.Net.HttpWebResponse]$req.GetResponse()
        } catch [System.Net.WebException] {
            $errResp = $_.Exception.Response
            if ($Resume -and $existingBytes -gt 0 -and $null -ne $errResp -and [int]$errResp.StatusCode -eq 416) {
                $errResp.Close()
                Write-Host ("[DL] file={0} received={1} total={2} speed_bps=0 pct=100" -f $safeLabel, $existingBytes, $existingBytes)
                return $true
            }
            throw
        }
        $statusCode = [int]$resp.StatusCode
        if ($statusCode -eq 206 -and $existingBytes -gt 0) {
            $contentLen = [int64]$resp.ContentLength
            $totalBytes = if ($contentLen -gt 0) { $existingBytes + $contentLen } else { [int64]0 }
            $received = $existingBytes
            $fileMode = [System.IO.FileMode]::Append
        } else {
            $contentLen = [int64]$resp.ContentLength
            $totalBytes = if ($contentLen -gt 0) { $contentLen } else { [int64]0 }
            $received = [int64]0
            $fileMode = [System.IO.FileMode]::Create
        }
        $respStream = $resp.GetResponseStream()
        $fileStream = New-Object System.IO.FileStream($Destination, $fileMode, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
        $buffer = New-Object byte[] 65536
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $lastEmitMs = [int64]-1000
        $sessionBytes = [int64]0
        while (($read = $respStream.Read($buffer, 0, $buffer.Length)) -gt 0) {
            $fileStream.Write($buffer, 0, $read)
            $received += $read
            $sessionBytes += $read
            $elapsedMs = $sw.ElapsedMilliseconds
            if (($elapsedMs - $lastEmitMs) -ge 200) {
                $lastEmitMs = $elapsedMs
                $speedBps = if ($elapsedMs -gt 0) { [int64](($sessionBytes * 1000.0) / $elapsedMs) } else { [int64]0 }
                $pct = if ($totalBytes -gt 0) { [int][Math]::Min(99, [Math]::Floor(($received * 100.0) / $totalBytes)) } else { 0 }
                Write-Host ("[DL] file={0} received={1} total={2} speed_bps={3} pct={4}" -f $safeLabel, $received, $totalBytes, $speedBps, $pct)
            }
        }
        $fileStream.Flush()
        $sw.Stop()
        $finalMs = [Math]::Max(1, $sw.ElapsedMilliseconds)
        $finalSpeed = [int64](($sessionBytes * 1000.0) / $finalMs)
        $finalTotal = if ($totalBytes -gt 0) { $totalBytes } else { $received }
        Write-Host ("[DL] file={0} received={1} total={2} speed_bps={3} pct=100" -f $safeLabel, $received, $finalTotal, $finalSpeed)
        return $true
    } finally {
        if ($null -ne $fileStream) { $fileStream.Dispose() }
        if ($null -ne $respStream) { $respStream.Dispose() }
        if ($null -ne $resp) { $resp.Close() }
    }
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
        $displayUrl = Get-OpenVtsSourceDisplay -Url $url
        if (-not [string]::IsNullOrWhiteSpace($displayUrl) -and ($script:ActualSources -notcontains $displayUrl)) {
            $null = $script:ActualSources.Add($displayUrl)
        }
        Write-Step "[STAGE] Downloading $Label from $displayUrl"
        Write-Step ("[SRC] actual={0}" -f $displayUrl)
        $tmpDest = $Destination + '.part'
        try {
            if (Test-Path -LiteralPath $tmpDest) {
                Remove-Item -LiteralPath $tmpDest -Force -ErrorAction SilentlyContinue
            }
            $null = Invoke-StreamingDownload -Url $url -Destination $tmpDest -Label $Label -TimeoutSec $TimeoutSec
            if (Test-CheckpointFileValid -Path $tmpDest -MinBytes $MinBytes -RequireTorchMagic:$RequireTorchMagic) {
                if (Test-Path -LiteralPath $Destination) {
                    Remove-Item -LiteralPath $Destination -Force -ErrorAction SilentlyContinue
                }
                Move-Item -LiteralPath $tmpDest -Destination $Destination -Force
                return $true
            }
            Write-Step "[STAGE] Downloaded $Label invalid or too small, trying next mirror..."
        } catch {
            Write-Step ("[STAGE] Mirror failed for {0}: {1}" -f $Label, $_.Exception.Message)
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
        torchaudio_version = ''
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
    "torchaudio_version": "",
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
        out["torchaudio_version"] = str(getattr(torchaudio, "__version__", "") or "")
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
        $probeRes = Invoke-NativeCommand -FilePath $PythonPath -Arguments @('-c', "import base64; exec(base64.b64decode('$probeB64').decode('utf-8'))") -Quiet -NoLog
        if ($probeRes.ExitCode -eq 0 -and $probeRes.StdOut.Count -gt 0) {
            $jsonStr = ([string]($probeRes.StdOut | Out-String)).Trim()
            if (-not [string]::IsNullOrWhiteSpace($jsonStr)) {
                $parsed = $jsonStr | ConvertFrom-Json
                $fallback.torch_installed = [bool]$parsed.torch_installed
                $fallback.torchaudio_installed = [bool]$parsed.torchaudio_installed
                $fallback.torch_version = [string]$parsed.torch_version
                $fallback.torchaudio_version = [string]$parsed.torchaudio_version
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

function Test-TorchBackendMatchesDeviceMode {
    param(
        [string]$RequestedMode,
        $Status
    )
    if ($null -eq $Status) { return $false }
    if (-not ([bool]$Status.torch_installed -and [bool]$Status.torchaudio_installed)) { return $false }
    $mode = ([string]$RequestedMode).Trim().ToLowerInvariant()
    $backend = ([string]$Status.gpu_backend).Trim().ToLowerInvariant()
    $gpuOk = [bool]$Status.gpu_available -and ($backend -eq 'cuda' -or $backend -eq 'rocm')
    switch ($mode) {
        'cpu' { return $true }
        'auto' { return $true }
        'cuda' { return ($gpuOk -and $backend -eq 'cuda') }
        'rocm' { return ($gpuOk -and $backend -eq 'rocm') }
        'gpu' { return $gpuOk }
        default { return $false }
    }
}

function Get-AvDecoderStatus {
    param([string]$PythonPath)
    $fallback = [ordered]@{
        ready = $false
        version = ''
        error = ''
    }
    if ([string]::IsNullOrWhiteSpace($PythonPath) -or -not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) {
        $fallback.error = 'Python executable not found'
        return $fallback
    }
    $probeCode = @'
import importlib.metadata
import json
import re

out = {"ready": False, "version": "", "error": ""}
version = ""
try:
    try:
        version = str(importlib.metadata.version("av") or "")
    except Exception:
        version = ""
    import av
    from av.audio.resampler import AudioResampler
    version = str(getattr(av, "__version__", "") or version or "")
    out["version"] = version
    match = re.match(r"^\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?", version)
    if match is None:
        raise RuntimeError("PyAV version metadata is missing or invalid")
    parsed = tuple(int(part or 0) for part in match.groups())
    if parsed < (12, 0, 0):
        raise RuntimeError(f"PyAV >= 12.0.0 is required, got {version}")
    if not callable(getattr(av, "open", None)):
        raise RuntimeError("PyAV av.open is unavailable")
    if AudioResampler is None:
        raise RuntimeError("PyAV AudioResampler is unavailable")
    out["ready"] = True
except Exception as exc:
    out["version"] = version
    out["error"] = f"{type(exc).__name__}: {exc}"
print(json.dumps(out))
'@
    try {
        $probeBytes = [System.Text.Encoding]::UTF8.GetBytes($probeCode)
        $probeB64 = [Convert]::ToBase64String($probeBytes)
        $probeRes = Invoke-NativeCommand -FilePath $PythonPath -Arguments @('-c', "import base64; exec(base64.b64decode('$probeB64').decode('utf-8'))") -Quiet -NoLog
        if ($probeRes.ExitCode -eq 0 -and $probeRes.StdOut.Count -gt 0) {
            $nonEmpty = @($probeRes.StdOut | Where-Object { -not [string]::IsNullOrWhiteSpace([string]$_) })
            if ($nonEmpty.Count -gt 0) {
                $parsed = ([string]$nonEmpty[-1]).Trim() | ConvertFrom-Json
                $fallback.ready = [bool]$parsed.ready
                $fallback.version = [string]$parsed.version
                $fallback.error = [string]$parsed.error
            } elseif (-not [string]::IsNullOrWhiteSpace($probeRes.RootError)) {
                $fallback.error = [string]$probeRes.RootError
            }
        } elseif (-not [string]::IsNullOrWhiteSpace($probeRes.RootError)) {
            $fallback.error = [string]$probeRes.RootError
        } else {
            $fallback.error = 'PyAV decoder probe failed'
        }
    } catch {
        $fallback.error = [string]$_.Exception.Message
    }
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
    $avReady = $false
    $avStatus = [ordered]@{ ready = $false; version = ''; error = 'Python executable not found' }
    $gpuStatus = Get-TorchGpuStatus -PythonPath ''
    try {
        $pyFound = Resolve-TargetPython -Explicit $PythonExe
        $pyVerRes = Invoke-NativeCommand -FilePath $pyFound -Arguments @('-c', "import sys; print('%d.%d.%d' % sys.version_info[:3])") -Quiet -NoLog
        if ($pyVerRes.ExitCode -eq 0 -and $pyVerRes.StdOut.Count -gt 0) {
            $pyVersion = ([string]($pyVerRes.StdOut | Out-String)).Trim()
        }
        $depsRes = Invoke-NativeCommand -FilePath $pyFound -Arguments @('-c', 'import torch, openvoice, melo, librosa, transformers, numpy') -Quiet -NoLog
        $avStatus = Get-AvDecoderStatus -PythonPath $pyFound
        $avReady = [bool]$avStatus.ready
        $depsReady = ($depsRes.ExitCode -eq 0 -and $avReady)
        $gpuStatus = Get-TorchGpuStatus -PythonPath $pyFound
    } catch { }
    $ckptInfo = Get-CheckpointsStatus -CkptRoot $CkptDir
    $ckptsReady = [bool]$ckptInfo.checkpoints_ready
    $deviceModeReady = Test-TorchBackendMatchesDeviceMode -RequestedMode $DeviceMode -Status $gpuStatus
    $stampReady = $false
    if (Test-Path -LiteralPath $StampPath -PathType Leaf) {
        try {
            $parsed = Get-Content -LiteralPath $StampPath -Raw -Encoding UTF8 | ConvertFrom-Json
            $stampReady = [bool]$parsed.ready
        } catch { }
    }
    $status = [ordered]@{
        ready = ($depsReady -and $ckptsReady -and $deviceModeReady)
        device_mode_ready = $deviceModeReady
        requested_device_mode = $DeviceMode
        stamp_ready = $stampReady
        deps_ready = $depsReady
        av_ready = $avReady
        av_version = [string]$avStatus.version
        av_error = [string]$avStatus.error
        checkpoints_ready = $ckptsReady
        zh_ready = [bool]$ckptInfo.zh_ready
        jp_ready = [bool]$ckptInfo.jp_ready
        en_ready = [bool]$ckptInfo.en_ready
        languages_ready = $ckptInfo.languages_ready
        gpu_available = [bool]$gpuStatus.gpu_available
        gpu_backend = [string]$gpuStatus.gpu_backend
        gpu_name = [string]$gpuStatus.gpu_name
        torch_version = [string]$gpuStatus.torch_version
        torchaudio_version = [string]$gpuStatus.torchaudio_version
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

$TempDir = ''
$OpLock = ''

try {
    $script:CurrentStage = '检查存储目录与空间'
    $requiredBytes = if (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_STORAGE_REQUIRED_BYTES)) {
        [int64]$env:OPENVTS_STORAGE_REQUIRED_BYTES
    } elseif ($WithCosyVoice) {
        [int64](8GB)
    } else {
        [int64](5GB)
    }
    $StoragePaths = Initialize-OpenVtsStorage -DataRoot $DataRoot -RequiredBytes $requiredBytes -Purpose '安装语音运行时与模型'
    $OpLock = Enter-OpenVtsStorageOperation -DataRoot $DataRoot -Kind 'voice_install' -Info 'voicelab'
    $TempDir = Join-Path $StoragePaths.TempDir ('ovts-voicelab-' + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Force -Path $TargetDir, $CkptDir, $HfCacheDir, $NltkDataDir, $SrcCacheDir, $TempDir | Out-Null
    $InstallLogPath = Join-Path $TargetDir 'install.log'
    $logHeader = "=== OpenVTS-Live VoiceLab install started $((Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')) | DeviceMode=$DeviceMode | MirrorMode=$MirrorMode | PythonExe=$PythonExe ==="
    try {
        [System.IO.File]::WriteAllText($InstallLogPath, ($logHeader + [Environment]::NewLine), $Utf8NoBom)
    } catch { }
    $ResolvedPy = Resolve-TargetPython -Explicit $PythonExe

    $env:HF_HOME = $HfCacheDir
    $env:HF_HUB_CACHE = Join-Path $HfCacheDir 'hub'
    $env:HUGGINGFACE_HUB_CACHE = Join-Path $HfCacheDir 'hub'
    $env:TRANSFORMERS_CACHE = Join-Path $HfCacheDir 'hub'
    $env:NLTK_DATA = $NltkDataDir
    $env:HF_HUB_DISABLE_XET = '1'
    $env:NLTK_ALLOW_PROXIED_URLOPEN = '1'
    $env:PYTHONIOENCODING = 'utf-8'

    # Capture any user-explicit HF_ENDPOINT before auto-selection so we never discard or overwrite it.
    $preExistingHfEndpoint = [string]$env:HF_ENDPOINT
    $hasPreExistingHfEndpoint = -not [string]::IsNullOrWhiteSpace($preExistingHfEndpoint)

    # Probe HuggingFace reachability before forcing HF_ENDPOINT so proxies where
    # hf-mirror.com fails still use official huggingface.co smoothly.
    $selectedHfEndpoint = ''
    if ($hasPreExistingHfEndpoint) {
        $selectedHfEndpoint = ''
        $configuredHfDisplay = Get-OpenVtsSourceDisplay -Url $preExistingHfEndpoint
        Write-Step "[STAGE] Preserving user-configured HF_ENDPOINT: $configuredHfDisplay"
        Write-Step ("[SRC] actual={0}" -f $configuredHfDisplay)
    } elseif ($MirrorMode -eq 'cn') {
        if (Test-HfEndpointUsable -Endpoint 'https://hf-mirror.com') {
            $env:HF_ENDPOINT = 'https://hf-mirror.com'
            $selectedHfEndpoint = 'https://hf-mirror.com'
            Write-Step '[STAGE] Using HF mirror: https://hf-mirror.com'
            Write-Step '[SRC] actual=https://hf-mirror.com'
        } elseif (Test-UrlReachable -Url 'https://huggingface.co') {
            Remove-Item Env:HF_ENDPOINT -ErrorAction SilentlyContinue
            $selectedHfEndpoint = ''
            Write-Step '[STAGE] hf-mirror.com redirects to huggingface.co (308); keeping default official HF_ENDPOINT.'
            Write-Step '[SRC] actual=https://huggingface.co'
        } else {
            Remove-Item Env:HF_ENDPOINT -ErrorAction SilentlyContinue
            $selectedHfEndpoint = ''
            Write-Step '[STAGE] hf-mirror.com HEAD probe failed; not persisting hf_endpoint in ready stamp.'
            Write-Step '[SRC] actual=https://huggingface.co'
        }
    } elseif ($MirrorMode -eq 'global') {
        Remove-Item Env:HF_ENDPOINT -ErrorAction SilentlyContinue
        $selectedHfEndpoint = ''
        Write-Step '[STAGE] Using official HuggingFace endpoint.'
        Write-Step '[SRC] actual=https://huggingface.co'
    } else {
        if (Test-UrlReachable -Url 'https://huggingface.co') {
            Remove-Item Env:HF_ENDPOINT -ErrorAction SilentlyContinue
            $selectedHfEndpoint = ''
            Write-Step '[STAGE] Official huggingface.co reachable; keeping default HF_ENDPOINT.'
            Write-Step '[SRC] actual=https://huggingface.co'
        } elseif (Test-HfEndpointUsable -Endpoint 'https://hf-mirror.com') {
            $env:HF_ENDPOINT = 'https://hf-mirror.com'
            $selectedHfEndpoint = 'https://hf-mirror.com'
            Write-Step '[STAGE] huggingface.co unreachable; switching HF_ENDPOINT to https://hf-mirror.com'
            Write-Step '[SRC] actual=https://hf-mirror.com'
        }
    }

    Write-Step '[PROGRESS] 5% Checking unified Python 3.11 interpreter...'
    $pyVerRes = Invoke-NativeCommand -FilePath $ResolvedPy -Arguments @('-c', "import sys; print('%d.%d.%d' % sys.version_info[:3])") -Quiet
    $pyVerCode = $pyVerRes.ExitCode
    $pyVer = if ($pyVerRes.StdOut.Count -gt 0) { ([string]($pyVerRes.StdOut | Out-String)).Trim() } else { '' }
    if ($pyVerCode -ne 0 -or [string]::IsNullOrWhiteSpace($pyVer)) {
        $detail = if (-not [string]::IsNullOrWhiteSpace($pyVerRes.RootError)) { ": $($pyVerRes.RootError)" } else { '' }
        throw "Failed to query Python version from $ResolvedPy (exit $pyVerCode)$detail"
    }
    if (-not $pyVer.StartsWith('3.11.')) {
        throw "OpenVTS-Live unified runtime requires Python 3.11.x, got $pyVer ($ResolvedPy)."
    }
    Write-Step "[STAGE] Using unified Python $pyVer at $ResolvedPy"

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
        $lastErr = ''
        foreach ($idx in $pipIndexes) {
            $pipDisplay = Get-OpenVtsSourceDisplay -Url $idx
            Write-Step "[STAGE] Installing $Label via $pipDisplay"
            Write-Step ("[SRC] actual={0}" -f $pipDisplay)
            $argsList = @('-m', 'pip', 'install', '--disable-pip-version-check', '--no-input', '--no-warn-script-location', '--index-url', $idx)
            if (-not [string]::IsNullOrWhiteSpace($script:TorchConstraintsPath) -and (Test-Path -LiteralPath $script:TorchConstraintsPath -PathType Leaf)) {
                $argsList += @('-c', $script:TorchConstraintsPath)
            }
            $argsList += $ExtraArgs + $Packages
            $res = Invoke-NativeCommand -FilePath $ResolvedPy -Arguments $argsList
            $lastCode = $res.ExitCode
            if ($lastCode -eq 0) { return }
            $lastErr = $res.RootError
            Write-Step "[STAGE] Mirror $idx failed for $Label (exit $lastCode), trying next..."
        }
        $detail = if (-not [string]::IsNullOrWhiteSpace($lastErr)) { ": $lastErr" } else { '' }
        throw "Failed to install $Label (exit $lastCode)$detail"
    }

    function Ensure-AvDecoderReady {
        $status = Get-AvDecoderStatus -PythonPath $ResolvedPy
        if ([bool]$status.ready) { return $status }
        $detail = if (-not [string]::IsNullOrWhiteSpace([string]$status.error)) { ": $($status.error)" } else { '' }
        Write-Step "[STAGE] PyAV M4A decoder is not ready$detail; repairing av>=12.0.0..."
        Invoke-PipInstall -Packages @('av>=12.0.0') -Label 'PyAV M4A decoder'
        $status = Get-AvDecoderStatus -PythonPath $ResolvedPy
        if ([bool]$status.ready) { return $status }
        $detail = if (-not [string]::IsNullOrWhiteSpace([string]$status.error)) { ": $($status.error)" } else { '' }
        Write-Step "[STAGE] PyAV still not importable$detail; forcing reinstall of av>=12.0.0..."
        Invoke-PipInstall -Packages @('av>=12.0.0') -Label 'PyAV M4A decoder (force reinstall)' -ExtraArgs @('--force-reinstall', '--no-deps')
        $status = Get-AvDecoderStatus -PythonPath $ResolvedPy
        if ([bool]$status.ready) { return $status }
        $detail = if (-not [string]::IsNullOrWhiteSpace([string]$status.error)) { ": $($status.error)" } else { '' }
        throw "PyAV M4A decoder self-check failed after repair$detail. Ready stamp was NOT written."
    }

    $script:CurrentStage = '检查显卡与 PyTorch'
    $existingTorch = Get-TorchGpuStatus -PythonPath $ResolvedPy
    $hwGpu = Get-DetectedGpuHardware
    $strictGpuMode = $DeviceMode -in @('gpu', 'cuda', 'rocm')

    $targetAccel = 'cpu'
    if ($DeviceMode -eq 'cuda') {
        $targetAccel = 'cuda'
    } elseif ($DeviceMode -eq 'rocm') {
        $targetAccel = 'rocm'
    } elseif ($DeviceMode -eq 'gpu') {
        if ($hwGpu.has_nvidia) { $targetAccel = 'cuda' }
        elseif ($hwGpu.has_amd) { $targetAccel = 'rocm' }
        elseif ($existingTorch.gpu_available -and $existingTorch.gpu_backend -in @('cuda', 'rocm')) {
            $targetAccel = [string]$existingTorch.gpu_backend
        } else {
            throw "Requested -DeviceMode 'gpu' but no supported NVIDIA CUDA or AMD ROCm GPU was detected. Ready stamp was NOT written."
        }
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

    $existingRocmUsable = (
        $existingTorch.gpu_available -and
        $existingTorch.torchaudio_installed -and
        $existingTorch.gpu_backend -eq 'rocm'
    )
    if ($targetAccel -eq 'rocm' -and [string]::IsNullOrWhiteSpace([string]$hwGpu.rocm_arch) -and -not $existingRocmUsable) {
        $rocmMissingMsg = "AMD GPU ($($hwGpu.name)) has no mapped Windows ROCm gfx target; set OPENVTS_ROCM_ARCH (e.g. gfx1201/gfx1100) to override."
        if ($strictGpuMode) {
            throw "Requested -DeviceMode '$DeviceMode' failed: $rocmMissingMsg Ready stamp was NOT written."
        }
        Write-Step "[STAGE] $rocmMissingMsg Falling back to CPU PyTorch 2.3.1 so low tier remains usable."
        $targetAccel = 'cpu'
    }

    Write-Step '[PROGRESS] 15% Ensuring setuptools==80.9.0 and wheel...'
    $script:TorchConstraintsPath = ''
    if (-not [string]::IsNullOrWhiteSpace($StampPath) -and (Test-Path -LiteralPath $StampPath -PathType Leaf)) {
        Remove-Item -LiteralPath $StampPath -Force -ErrorAction SilentlyContinue
        Write-Step '[STAGE] Invalidated previous ready stamp before modifying the runtime.'
    }
    Invoke-PipInstall -Packages @('setuptools==80.9.0', 'wheel') -Label 'build helpers'

    Write-Step '[PROGRESS] 25% Checking / installing PyTorch (CPU / NVIDIA CUDA / AMD ROCm)...'

    $keepExistingGpu = (
        $existingTorch.gpu_available -and
        $existingTorch.torchaudio_installed -and
        (
            ($DeviceMode -in @('auto', 'gpu', 'cpu')) -or
            ($existingTorch.gpu_backend -eq $targetAccel)
        )
    )
    if ($keepExistingGpu) {
        Write-Step ("[STAGE] Keeping existing GPU PyTorch {0} ({1}: {2})." -f $existingTorch.torch_version, $existingTorch.gpu_backend, $existingTorch.gpu_name)
    } elseif ($targetAccel -eq 'cpu' -and $existingTorch.torch_installed -and $existingTorch.torchaudio_installed -and -not $existingTorch.gpu_available -and $existingTorch.torch_version.StartsWith('2.3.1')) {
        Write-Step '[STAGE] CPU PyTorch 2.3.1 already installed, skipping.'
    } else {
        $torchOk = $false
        $lastTorchErr = ''
        $torchInstallCandidates = @()
        if ($targetAccel -eq 'cuda') {
            $cudaIndexes = @(
                'https://download.pytorch.org/whl/cu124',
                'https://download.pytorch.org/whl/cu126',
                'https://download.pytorch.org/whl/cu128'
            )
            foreach ($cidx in $cudaIndexes) {
                $torchInstallCandidates += [pscustomobject]@{
                    Label = 'NVIDIA CUDA'
                    Index = $cidx
                    Packages = @('torch', 'torchaudio')
                }
            }
        } elseif ($targetAccel -eq 'rocm') {
            $rocmArch = [string]$hwGpu.rocm_arch
            if (-not [string]::IsNullOrWhiteSpace($rocmArch)) {
                $rocmIndexes = @(
                    'https://stable.repo.amd.com/rocm/whl-next/',
                    'https://repo.amd.com/rocm/whl-multi-arch/'
                )
                if (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_ROCM_INDEX)) {
                    $rocmIndexes = @($env:OPENVTS_ROCM_INDEX.Trim()) + $rocmIndexes
                }
                $torchSpec = "torch[device-$rocmArch]"
                foreach ($ridx in $rocmIndexes) {
                    $torchInstallCandidates += [pscustomobject]@{
                        Label = 'AMD ROCm'
                        Index = $ridx
                        Packages = @($torchSpec, 'torchaudio')
                    }
                }
            }
        }

        $cpuTorchIndexes = @(
            'https://download.pytorch.org/whl/cpu',
            'https://pypi.tuna.tsinghua.edu.cn/simple',
            'https://pypi.org/simple'
        )
        if ($MirrorMode -eq 'cn') {
            $cpuTorchIndexes = @('https://pypi.tuna.tsinghua.edu.cn/simple', 'https://download.pytorch.org/whl/cpu', 'https://pypi.org/simple')
        }

        if ($targetAccel -eq 'cpu') {
            foreach ($tidx in $cpuTorchIndexes) {
                Write-Step "[STAGE] Installing CPU torch==2.3.1 torchaudio==2.3.1 via $tidx"
                $res = Invoke-NativeCommand -FilePath $ResolvedPy -Arguments @('-m', 'pip', 'install', '--disable-pip-version-check', '--no-input', '--no-warn-script-location', '--index-url', $tidx, 'torch==2.3.1', 'torchaudio==2.3.1')
                if ($res.ExitCode -eq 0) {
                    $cpuProbe = Get-TorchGpuStatus -PythonPath $ResolvedPy
                    if ($cpuProbe.torch_installed -and $cpuProbe.torchaudio_installed) {
                        $torchOk = $true
                        break
                    }
                }
                $lastTorchErr = $res.RootError
            }
        } else {
            foreach ($candidate in $torchInstallCandidates) {
                $installArgs = @('-m', 'pip', 'install', '--disable-pip-version-check', '--no-input', '--no-warn-script-location', '--index-url', $candidate.Index)
                if ($existingTorch.torch_installed) {
                    $installArgs += @('--upgrade', '--force-reinstall', '--no-deps')
                }
                $installArgs += $candidate.Packages
                Write-Step ("[STAGE] Installing {0} PyTorch ({1}) via {2}" -f $candidate.Label, ($candidate.Packages -join ' '), $candidate.Index)
                $res = Invoke-NativeCommand -FilePath $ResolvedPy -Arguments $installArgs
                if ($res.ExitCode -ne 0) {
                    $lastTorchErr = $res.RootError
                    Write-Step ("[STAGE] {0} PyTorch install failed via {1} (exit {2})." -f $candidate.Label, $candidate.Index, $res.ExitCode)
                    continue
                }
                $probeAfter = Get-TorchGpuStatus -PythonPath $ResolvedPy
                if (Test-TorchBackendMatchesDeviceMode -RequestedMode $targetAccel -Status $probeAfter) {
                    $torchOk = $true
                    break
                }
                if (-not $existingTorch.torch_installed) {
                    $retryArgs = @('-m', 'pip', 'install', '--disable-pip-version-check', '--no-input', '--no-warn-script-location', '--index-url', $candidate.Index, '--upgrade', '--force-reinstall', '--no-deps') + $candidate.Packages
                    Write-Step ("[STAGE] {0} index returned success but actual backend is {1}; forcing GPU wheel replacement..." -f $candidate.Label, [string]$probeAfter.gpu_backend)
                    $retryRes = Invoke-NativeCommand -FilePath $ResolvedPy -Arguments $retryArgs
                    if ($retryRes.ExitCode -eq 0) {
                        $probeAfter = Get-TorchGpuStatus -PythonPath $ResolvedPy
                        if (Test-TorchBackendMatchesDeviceMode -RequestedMode $targetAccel -Status $probeAfter) {
                            $torchOk = $true
                            break
                        }
                    }
                    $lastTorchErr = $retryRes.RootError
                } else {
                    Write-Step ("[STAGE] {0} index returned success but actual backend is {1} ({2}); trying next source..." -f $candidate.Label, [string]$probeAfter.gpu_backend, [string]$probeAfter.torch_version)
                }
            }

            if (-not $torchOk) {
                # Re-probe before deciding whether a non-strict auto install can retain a usable backend.
                $postFailTorch = Get-TorchGpuStatus -PythonPath $ResolvedPy
                if ($strictGpuMode) {
                    $actual = if ($postFailTorch.torch_installed) {
                        "{0} ({1}, gpu_available={2})" -f $postFailTorch.torch_version, $postFailTorch.gpu_backend, $postFailTorch.gpu_available
                    } else {
                        'torch unavailable'
                    }
                    $detail = if (-not [string]::IsNullOrWhiteSpace($lastTorchErr)) { ": $lastTorchErr" } else { '' }
                    throw ("PyTorch {0} GPU backend verification failed for -DeviceMode '{1}' (actual: {2}){3}. Ready stamp was NOT written." -f $targetAccel, $DeviceMode, $actual, $detail)
                }
                if ($postFailTorch.torch_installed -and $postFailTorch.torchaudio_installed) {
                    $torchOk = $true
                    if ($postFailTorch.gpu_available) {
                        $targetAccel = [string]$postFailTorch.gpu_backend
                        Write-Step ("[STAGE] GPU install failed; retaining existing usable GPU PyTorch {0} ({1}: {2})." -f $postFailTorch.torch_version, $postFailTorch.gpu_backend, $postFailTorch.gpu_name)
                    } else {
                        $targetAccel = 'cpu'
                        Write-Step ("[STAGE] GPU install failed in auto mode; retaining existing usable CPU PyTorch {0}." -f $postFailTorch.torch_version)
                    }
                } else {
                    Write-Step '[STAGE] GPU PyTorch install failed in auto mode; falling back to CPU PyTorch 2.3.1 so low tier remains usable.'
                    foreach ($tidx in $cpuTorchIndexes) {
                        Write-Step "[STAGE] Installing CPU torch==2.3.1 torchaudio==2.3.1 via $tidx"
                        $res = Invoke-NativeCommand -FilePath $ResolvedPy -Arguments @('-m', 'pip', 'install', '--disable-pip-version-check', '--no-input', '--no-warn-script-location', '--index-url', $tidx, 'torch==2.3.1', 'torchaudio==2.3.1')
                        if ($res.ExitCode -eq 0) {
                            $cpuProbe = Get-TorchGpuStatus -PythonPath $ResolvedPy
                            if ($cpuProbe.torch_installed -and $cpuProbe.torchaudio_installed) {
                                $targetAccel = 'cpu'
                                $torchOk = $true
                                break
                            }
                        }
                        $lastTorchErr = $res.RootError
                    }
                }
            }
        }

        if (-not $torchOk) {
            $detail = if (-not [string]::IsNullOrWhiteSpace($lastTorchErr)) { ": $lastTorchErr" } else { '' }
            throw "Failed to install PyTorch and torchaudio$detail. Ready stamp was NOT written."
        }
    }

    $selectedTorch = Get-TorchGpuStatus -PythonPath $ResolvedPy
    if (-not (Test-TorchBackendMatchesDeviceMode -RequestedMode $DeviceMode -Status $selectedTorch)) {
        throw ("Device mode verification failed after PyTorch setup: requested -DeviceMode '{0}', actual backend '{1}' (torch={2}, gpu_available={3}). Ready stamp was NOT written." -f $DeviceMode, $selectedTorch.gpu_backend, $selectedTorch.torch_version, $selectedTorch.gpu_available)
    }
    $torchConstraintLines = @()
    if (-not [string]::IsNullOrWhiteSpace([string]$selectedTorch.torch_version)) {
        $torchConstraintLines += "torch==$([string]$selectedTorch.torch_version)"
    }
    if (-not [string]::IsNullOrWhiteSpace([string]$selectedTorch.torchaudio_version)) {
        $torchConstraintLines += "torchaudio==$([string]$selectedTorch.torchaudio_version)"
    }
    if ($torchConstraintLines.Count -gt 0) {
        $torchConstraintPath = Join-Path $TempDir ('torch-constraints-' + [Guid]::NewGuid().ToString('N') + '.txt')
        [System.IO.File]::WriteAllText($torchConstraintPath, (($torchConstraintLines -join "`n") + "`n"), $Utf8NoBom)
        $script:TorchConstraintsPath = $torchConstraintPath
    }

    Write-Step '[PROGRESS] 45% Installing OpenVoice V2 + MeloTTS dependencies (Python 3.11 unified pins for OpenVoice + optional CosyVoice2)...'
    # transformers==4.51.3 / tokenizers==0.21.4 / huggingface-hub==0.36.2 / inflect==7.3.1
    # are validated across both OpenVoice V2 + MeloTTS and optional CosyVoice2-0.5B.
    $deps = @(
        'numpy==1.26.4',
        'scipy==1.11.4',
        'numba==0.64.0',
        'llvmlite==0.46.0',
        'protobuf>=4.25.8,<5.0.0',
        'googleapis-common-protos==1.75.0',
        'google-api-core==2.30.0',
        'proto-plus==1.28.2',
        'av>=12.0.0',
        'transformers==4.51.3',
        'tokenizers==0.21.4',
        'huggingface-hub==0.36.2',
        'librosa==0.10.2.post1',
        'soundfile>=0.12',
        'wavmark==0.0.3',
        'pydub==0.25.1',
        'inflect==7.3.1',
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
    $avStatus = Ensure-AvDecoderReady

    function Install-GitHubArchive {
        param(
            [string]$Repo,
            [string]$Commit,
            [string]$ModuleCheck,
            [string]$DirName,
            [switch]$Editable
        )
        $modCheckRes = Invoke-NativeCommand -FilePath $ResolvedPy -Arguments @('-c', "import sys; sys.exit(0) if __import__('importlib.util').util.find_spec('$ModuleCheck') else sys.exit(1)") -Quiet -NoLog
        if ($modCheckRes.ExitCode -eq 0) {
            $importRes = Invoke-NativeCommand -FilePath $ResolvedPy -Arguments @('-c', "import $ModuleCheck") -Quiet -NoLog
            if ($importRes.ExitCode -eq 0) {
                Write-Step "[STAGE] $DirName ($ModuleCheck) already importable, skipping."
                return
            }
        }
        $officialZip = "https://codeload.github.com/$Repo/zip/$Commit"
        $chinaZips = @("https://gh-proxy.com/$officialZip")
        if (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_GITHUB_MIRROR)) {
            $prefix = $env:OPENVTS_GITHUB_MIRROR.Trim()
            if (-not $prefix.EndsWith('/')) { $prefix += '/' }
            $chinaZips = @($prefix + $officialZip) + $chinaZips
        }
        if (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_GITHUB_MIRROR)) {
            $urls = @($chinaZips + @($officialZip))
        } else {
            $urls = @(Get-OrderedCandidates -Official @($officialZip) -China $chinaZips -Mode $MirrorMode)
        }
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
        $pipArgs = @('-m', 'pip', 'install', '--disable-pip-version-check', '--no-input', '--no-warn-script-location', '--no-deps', '--no-build-isolation')
        if ($Editable) {
            $pipArgs += '-e'
        }
        $pipArgs += $extractRoot
        Write-Step "[STAGE] Installing $DirName (--no-deps --no-build-isolation$(if ($Editable) { ' -e' } else { '' })) from $extractRoot"
        $pipRes = Invoke-NativeCommand -FilePath $ResolvedPy -Arguments $pipArgs
        if ($pipRes.ExitCode -ne 0) {
            $detail = if (-not [string]::IsNullOrWhiteSpace($pipRes.RootError)) { ": $($pipRes.RootError)" } else { '' }
            throw "Failed to install $DirName from source$detail"
        }
    }

    Write-Step '[PROGRESS] 65% Installing pinned OpenVoice and MeloTTS from source...'
    Install-GitHubArchive -Repo 'myshell-ai/OpenVoice' -Commit $OpenVoiceCommit -ModuleCheck 'openvoice' -DirName 'OpenVoice'
    Install-GitHubArchive -Repo 'myshell-ai/MeloTTS' -Commit $MeloTTSCommit -ModuleCheck 'melo' -DirName 'MeloTTS' -Editable

    Write-Step '[PROGRESS] 75% Checking UniDic dictionary...'
    if (-not (Test-UnidicReady -PythonPath $ResolvedPy)) {
        $unidicOk = $false
        $unidicErr = ''
        $unidicZip = Join-Path $SrcCacheDir 'unidic-3.1.0.zip.part'
        $unidicUrl = 'https://cotonoha-dic.s3-ap-northeast-1.amazonaws.com/unidic-3.1.0.zip'
        $unidicVer = '3.1.0+2021-08-31'
        $unidicDlOk = $false
        Write-Step '[STAGE] Downloading UniDic dictionary (~526 MB, resumable streaming)...'
        try {
            $unidicDlOk = [bool](Invoke-StreamingDownload -Url $unidicUrl -Destination $unidicZip -Label 'unidic-3.1.0.zip' -TimeoutSec 1800 -Resume)
        } catch {
            $unidicErr = $_.Exception.Message
            Write-Step "[STAGE] Streaming UniDic download failed ($unidicErr); trying curl.exe resume fallback..."
        }
        if (-not $unidicDlOk) {
            $curlCmd = Get-Command curl.exe -ErrorAction SilentlyContinue
            if ($curlCmd) {
                Write-Step '[STAGE] Downloading UniDic dictionary (~526 MB, resumable via curl.exe)...'
                $curlRes = Invoke-NativeCommand -FilePath $curlCmd.Source -Arguments @('-sSL', '--fail', '--retry', '5', '--retry-all-errors', '--retry-delay', '2', '--speed-limit', '65536', '--speed-time', '15', '-C', '-', '-o', $unidicZip, $unidicUrl)
                if ($curlRes.ExitCode -eq 0 -and (Test-Path -LiteralPath $unidicZip -PathType Leaf)) {
                    $unidicDlOk = $true
                } else {
                    $unidicErr = $curlRes.RootError
                    Write-Step "[STAGE] Resumable UniDic download failed ($unidicErr); falling back to python -m unidic download..."
                }
            }
        }
        if ($unidicDlOk -and (Test-Path -LiteralPath $unidicZip -PathType Leaf)) {
            $installUnidicCode = @'
import os, shutil, sys, zipfile, unidic
zip_path, version = sys.argv[1], sys.argv[2]
cdir = os.path.dirname(os.path.abspath(unidic.__file__))
with zipfile.ZipFile(zip_path, 'r') as zf:
    zf.extractall(cdir)
outdir = os.path.join(cdir, 'unidic')
if not os.path.isfile(os.path.join(outdir, 'sys.dic')):
    raise RuntimeError('Extracted UniDic archive is missing unidic/sys.dic')
dicdir = os.path.join(cdir, 'dicdir')
if os.path.isdir(dicdir):
    shutil.rmtree(dicdir)
shutil.move(outdir, dicdir)
with open(os.path.join(dicdir, 'version'), 'w', encoding='utf-8') as vf:
    vf.write(f'unidic-{version}')
with open(os.path.join(dicdir, 'mecabrc'), 'w', encoding='utf-8') as mf:
    mf.write('# This is a dummy file.')
print('UniDic installed to', dicdir)
'@
            $unidicBytes = [System.Text.Encoding]::UTF8.GetBytes($installUnidicCode)
            $unidicB64 = [Convert]::ToBase64String($unidicBytes)
            $extractRes = Invoke-NativeCommand -FilePath $ResolvedPy -Arguments @('-c', "import base64; exec(base64.b64decode('$unidicB64').decode('utf-8'))", $unidicZip, $unidicVer)
            if ($extractRes.ExitCode -eq 0 -and (Test-UnidicReady -PythonPath $ResolvedPy)) {
                $unidicOk = $true
                Remove-Item -LiteralPath $unidicZip -Force -ErrorAction SilentlyContinue
            } else {
                $unidicErr = if (-not [string]::IsNullOrWhiteSpace($extractRes.RootError)) {
                    $extractRes.RootError
                } else {
                    'Extracted UniDic dictionary is missing dicdir/sys.dic'
                }
                Remove-Item -LiteralPath $unidicZip -Force -ErrorAction SilentlyContinue
            }
        }
        if (-not $unidicOk) {
            for ($attempt = 1; $attempt -le 2; $attempt++) {
                Write-Step "[STAGE] Downloading UniDic dictionary via unidic (~526 MB, attempt $attempt/2)..."
                $unidicRes = Invoke-NativeCommand -FilePath $ResolvedPy -Arguments @('-m', 'unidic', 'download')
                if ($unidicRes.ExitCode -eq 0 -and (Test-UnidicReady -PythonPath $ResolvedPy)) {
                    $unidicOk = $true
                    break
                }
                $unidicErr = if (-not [string]::IsNullOrWhiteSpace($unidicRes.RootError)) {
                    $unidicRes.RootError
                } else {
                    'Downloaded UniDic dictionary is missing dicdir/sys.dic'
                }
                if ($attempt -lt 2) {
                    Write-Step "[STAGE] UniDic download attempt $attempt failed ($unidicErr); retrying..."
                    Start-Sleep -Seconds 3
                }
            }
        }
        if (-not $unidicOk) {
            $detail = if (-not [string]::IsNullOrWhiteSpace($unidicErr)) { ": $unidicErr" } else { '' }
            throw "UniDic dictionary download failed$detail"
        }
    } else {
        Write-Step '[STAGE] UniDic dictionary already present, skipping.'
    }

    Write-Step '[PROGRESS] 82% Downloading NLTK resources...'
    $nltkRes = Invoke-NativeCommand -FilePath $ResolvedPy -Arguments @('-m', 'nltk.downloader', '-d', $NltkDataDir, 'cmudict', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng')
    if ($nltkRes.ExitCode -ne 0) {
        $detail = if (-not [string]::IsNullOrWhiteSpace($nltkRes.RootError)) { ": $($nltkRes.RootError)" } else { '' }
        throw "NLTK data download failed$detail"
    }

    Write-Step '[PROGRESS] 88% Downloading OpenVoice V2 checkpoints...'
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
            Write-Step "[STAGE] Checkpoint $($item.Hf) already present, skipping."
            continue
        }
        $officialUrl = "https://huggingface.co/myshell-ai/OpenVoiceV2/resolve/main/$($item.Hf)"
        $chinaUrl = "https://hf-mirror.com/myshell-ai/OpenVoiceV2/resolve/main/$($item.Hf)"
        $urls = @(Get-OrderedCandidates -Official @($officialUrl) -China @($chinaUrl) -Mode $MirrorMode)
        if (-not (Invoke-DownloadWithFallback -Urls $urls -Destination $dest -Label $item.Hf -MinBytes $item.MinBytes -TimeoutSec 600 -RequireTorchMagic:$requireMagic)) {
            throw "Failed to download OpenVoice V2 checkpoint: $($item.Hf)"
        }
    }

    Write-Step '[PROGRESS] 92% Pre-downloading Chinese MeloTTS & BERT weights...'
    $hfEndpoints = @()
    $primaryHf = if ($hasPreExistingHfEndpoint) {
        $preExistingHfEndpoint.Trim().TrimEnd('/')
    } elseif (-not [string]::IsNullOrWhiteSpace($selectedHfEndpoint)) {
        $selectedHfEndpoint.Trim().TrimEnd('/')
    } else {
        'https://huggingface.co'
    }
    $hfEndpoints += $primaryHf
    if (-not $hasPreExistingHfEndpoint -and $MirrorMode -ne 'global') {
        $altHf = if ($primaryHf -match 'hf-mirror\.com') { 'https://huggingface.co' } else { 'https://hf-mirror.com' }
        if ($hfEndpoints -notcontains $altHf) {
            $hfEndpoints += $altHf
        }
    }
    $prewarmCode = @'
import os
import sys
from huggingface_hub import snapshot_download

endpoint = sys.argv[1].strip().rstrip("/")
os.environ["HF_ENDPOINT"] = endpoint
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "15"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"

import huggingface_hub.constants as hfc
hfc.ENDPOINT = endpoint
hfc.HUGGINGFACE_CO_URL_TEMPLATE = f"{endpoint}/{{repo_id}}/resolve/{{revision}}/{{filename}}"

print(f"Pre-warming MeloTTS-Chinese via {endpoint}...", flush=True)
snapshot_download(
    repo_id="myshell-ai/MeloTTS-Chinese",
    allow_patterns=["config.json", "checkpoint.pth"],
)
print(f"Pre-warming bert-base-multilingual-uncased via {endpoint}...", flush=True)
snapshot_download(
    repo_id="bert-base-multilingual-uncased",
    ignore_patterns=["flax_model*", "tf_model*", "rust_model*", "*.h5", "*.ot", "*.msgpack"],
)
print("PREWARM_OK", flush=True)
'@
    $prewarmBytes = [System.Text.Encoding]::UTF8.GetBytes($prewarmCode)
    $prewarmB64 = [Convert]::ToBase64String($prewarmBytes)
    $prewarmOk = $false
    $prevEtagTimeout = $env:HF_HUB_ETAG_TIMEOUT
    $prevDlTimeout = $env:HF_HUB_DOWNLOAD_TIMEOUT
    $prevHfEndpointLoop = $env:HF_ENDPOINT
    try {
        $env:HF_HOME = $HfCacheDir
        $env:HF_HUB_DISABLE_XET = '1'
        $env:HF_HUB_ETAG_TIMEOUT = '15'
        $env:HF_HUB_DOWNLOAD_TIMEOUT = '120'
        foreach ($ep in $hfEndpoints) {
            Write-Step "[STAGE] Pre-warming MeloTTS-Chinese & BERT via $ep"
            $env:HF_ENDPOINT = $ep
            $pwRes = Invoke-NativeCommand -FilePath $ResolvedPy -Arguments @('-c', "import base64; exec(base64.b64decode('$prewarmB64').decode('utf-8'))", $ep)
            if ($pwRes.ExitCode -eq 0) {
                $prewarmOk = $true
                break
            }
            if ($ep -ne $hfEndpoints[-1]) {
                Write-Step "[STAGE] Pre-warm via $ep failed ($($pwRes.RootError)); trying fallback endpoint..."
            } else {
                Write-Step "[STAGE] Pre-warm via $ep failed ($($pwRes.RootError))."
            }
        }
    } finally {
        if ($null -eq $prevEtagTimeout) { Remove-Item Env:HF_HUB_ETAG_TIMEOUT -ErrorAction SilentlyContinue } else { $env:HF_HUB_ETAG_TIMEOUT = $prevEtagTimeout }
        if ($null -eq $prevDlTimeout) { Remove-Item Env:HF_HUB_DOWNLOAD_TIMEOUT -ErrorAction SilentlyContinue } else { $env:HF_HUB_DOWNLOAD_TIMEOUT = $prevDlTimeout }
        if ($null -eq $prevHfEndpointLoop) { Remove-Item Env:HF_ENDPOINT -ErrorAction SilentlyContinue } else { $env:HF_ENDPOINT = $prevHfEndpointLoop }
    }
    if (-not $prewarmOk) {
        Write-Step '[WARN] Could not pre-download MeloTTS-Chinese / BERT weights right now; first preview will retry automatically with mirror fallback.'
    }

    Write-Step '[PROGRESS] 96% Verifying imports and writing ready stamp...'
    $env:NLTK_DATA = $NltkDataDir
    $env:NLTK_ALLOW_PROXIED_URLOPEN = '1'
    $verifyRes = Invoke-NativeCommand -FilePath $ResolvedPy -Arguments @('-c', "import torch, numpy, librosa, transformers, openvoice.api, melo.api; print('OK', torch.__version__, numpy.__version__, librosa.__version__, transformers.__version__)")
    if ($verifyRes.ExitCode -ne 0) {
        $detail = if (-not [string]::IsNullOrWhiteSpace($verifyRes.RootError)) { ": $($verifyRes.RootError)" } else { '' }
        throw "Unified Python OpenVoice V2 + MeloTTS import self-check failed$detail"
    }
    $finalAvStatus = Get-AvDecoderStatus -PythonPath $ResolvedPy
    if (-not [bool]$finalAvStatus.ready) {
        $detail = if (-not [string]::IsNullOrWhiteSpace([string]$finalAvStatus.error)) { ": $($finalAvStatus.error)" } else { '' }
        throw "Unified Python PyAV M4A decoder self-check failed$detail. Ready stamp was NOT written."
    }

    $convSha = Get-Sha256Hex -Path (Join-Path $CkptDir 'converter\checkpoint.pth')
    $finalGpu = Get-TorchGpuStatus -PythonPath $ResolvedPy
    if (-not (Test-TorchBackendMatchesDeviceMode -RequestedMode $DeviceMode -Status $finalGpu)) {
        throw ("Device mode verification failed: requested -DeviceMode '{0}', but final backend is '{1}' (torch={2}, gpu_available={3}). Ready stamp was NOT written." -f $DeviceMode, $finalGpu.gpu_backend, $finalGpu.torch_version, $finalGpu.gpu_available)
    }
    $stamp = [ordered]@{
        ready = $true
        architecture = 'unified-python-3.11-in-process'
        device_mode = $DeviceMode
        requested_device_mode = $DeviceMode
        torch_version = [string]$finalGpu.torch_version
        torchaudio_version = [string]$finalGpu.torchaudio_version
        gpu_available = [bool]$finalGpu.gpu_available
        gpu_backend = [string]$finalGpu.gpu_backend
        gpu_name = [string]$finalGpu.gpu_name
        cuda_version = [string]$finalGpu.cuda_version
        hip_version = [string]$finalGpu.hip_version
        python_exe = $ResolvedPy
        python_version = $pyVer
        av_ready = $true
        av_version = [string]$finalAvStatus.version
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

    if ($WithCosyVoice) {
        $cosyScript = Join-Path $PSScriptRoot 'bootstrap_cosyvoice.ps1'
        if (-not (Test-Path -LiteralPath $cosyScript -PathType Leaf)) {
            throw "CosyVoice bootstrap script not found: $cosyScript"
        }
        Write-Step '[PROGRESS] 98% Installing optional high-tier CosyVoice2-0.5B runtime...'
        $cosyArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $cosyScript, '-TargetDir', $TargetDir, '-PythonExe', $ResolvedPy, '-DataRoot', $DataRoot, '-MirrorMode', $MirrorMode)
        $cosyRes = Invoke-NativeCommand -FilePath 'powershell.exe' -Arguments $cosyArgs
        if ($cosyRes.ExitCode -ne 0) {
            $detail = if (-not [string]::IsNullOrWhiteSpace($cosyRes.RootError)) { ": $($cosyRes.RootError)" } else { '' }
            throw "CosyVoice2-0.5B bootstrap failed (exit $($cosyRes.ExitCode))$detail"
        }
    }

    Write-Step '[PROGRESS] 100% Ready.'
    Write-Step "[READY] OpenVoice V2 + MeloTTS installed into unified Python $pyVer ($TargetDir)"
    try {
        $launcherCleanup = Join-Path $PSScriptRoot 'launch_app.py'
        if (Test-Path -LiteralPath $launcherCleanup -PathType Leaf) {
            & $ResolvedPy $launcherCleanup --cleanup-install-caches --data-dir $DataRoot *> $null
        }
    } catch { }
    $null = Clear-OpenVtsAppCache -DataRoot $DataRoot
    exit 0
} catch {
    $msg = $_.Exception.Message
    if ($msg -match '^Traceback \(most recent call last\):?$' -or $msg -match '^System\.Management\.Automation\.RemoteException$') {
        $msg = '安装过程中发生未捕获的 Python 异常'
    }
    if (-not [string]::IsNullOrWhiteSpace($InstallLogPath)) {
        Write-InstallLog -Text "[ERROR] $msg"
        if ((Test-Path -LiteralPath $InstallLogPath -PathType Leaf) -and $msg -notmatch 'install\.log') {
            $msg = "$msg（详看日志：$InstallLogPath）"
        }
    }
    $dataLogSaved = Write-OpenVtsFailureLog -DataRoot $DataRoot -Component 'voicelab' -Stage $script:CurrentStage -Message $msg -MirrorMode $MirrorMode -ExitCode 1 -ActualSources @($script:ActualSources)
    if (-not $dataLogSaved) {
        $msg = "$msg（日志无法写入：$(Join-Path $DataRoot 'logs\launch.log')；$([string]$script:OpenVtsLastLogError)）"
    }
    Write-Host "[ERROR] $msg"
    exit 1
} finally {
    if (-not [string]::IsNullOrWhiteSpace($OpLock)) {
        Exit-OpenVtsStorageOperation -LockPath $OpLock
    }
    if (-not [string]::IsNullOrWhiteSpace($TempDir) -and (Test-Path -LiteralPath $TempDir)) {
        Remove-Item -LiteralPath $TempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
