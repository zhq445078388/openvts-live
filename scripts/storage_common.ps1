#requires -Version 5.1
<#
.SYNOPSIS
  Shared install-root storage policy helpers for OpenVTS-Live bootstrap scripts.
.DESCRIPTION
  Keeps temporary files, pip/uv caches, HuggingFace/ModelScope/Torch caches and
  managed Python environments under the selected data directory.  All environment
  changes are process-local and inherited only by child processes.
#>

param(
    [string]$UninstallCleanupDataRoot = '',
    [string]$UpgradeMergeInstallRoot = '',
    [string]$UpgradeMergeSourceRoot = '',
    [string]$UpgradeMergeFlagFile = '',
    [string]$UninstallRemoveProgramRoot = ''
)

function Format-OpenVtsBytes {
    param([long]$Bytes)
    $value = [Math]::Max([double]0, [double]$Bytes)
    if ($value -ge 1073741824) { return ('{0:N2} GB' -f ($value / 1073741824)) }
    if ($value -ge 1048576) { return ('{0:N1} MB' -f ($value / 1048576)) }
    if ($value -ge 1024) { return ('{0:N1} KB' -f ($value / 1024)) }
    return ('{0} B' -f [int64]$value)
}

function Test-OpenVtsReparsePoint {
    param([string]$Path)
    if ([string]::IsNullOrWhiteSpace($Path)) { return $false }
    try {
        $item = Get-Item -LiteralPath $Path -Force -ErrorAction Stop
        $attrs = [int]$item.Attributes
        $flag = [int][System.IO.FileAttributes]::ReparsePoint
        return (($attrs -band $flag) -ne 0)
    } catch {
        return $false
    }
}

function Assert-OpenVtsNoReparseAncestors {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [string]$Purpose = '写入'
    )
    $full = [System.IO.Path]::GetFullPath($Path)
    $root = [System.IO.Path]::GetPathRoot($full)
    if ([string]::IsNullOrEmpty($root)) { return }
    $remainder = $full.Substring($root.Length)
    $current = $root
    foreach ($segment in ($remainder -split '[\\/]')) {
        if ([string]::IsNullOrEmpty($segment)) { continue }
        $current = Join-Path $current $segment
        if (Test-OpenVtsReparsePoint -Path $current) {
            $avail = Format-OpenVtsBytes -Bytes (Get-OpenVtsAvailableBytes -Path $full)
            throw ("目标位置不可写，无法{0}。目标路径包含符号链接或目录联接点：{1}（目标：{2}）；可用：{3}。为防止写入其他磁盘已停止。" -f $Purpose, $current, $full, $avail)
        }
    }
}

function Get-OpenVtsAvailableBytes {
    param([string]$Path)
    try {
        $probe = [System.IO.Path]::GetFullPath($Path)
        while (-not (Test-Path -LiteralPath $probe)) {
            $parent = Split-Path -Parent $probe
            if ([string]::IsNullOrEmpty($parent) -or $parent -eq $probe) { break }
            $probe = $parent
        }
        $root = [System.IO.Path]::GetPathRoot($probe)
        if ([string]::IsNullOrEmpty($root)) { return [int64]0 }
        $drive = New-Object System.IO.DriveInfo($root)
        return [int64]$drive.AvailableFreeSpace
    } catch {
        return [int64]0
    }
}

function Assert-OpenVtsStorageWritable {
    param(
        [Parameter(Mandatory = $true)][string]$TargetDir,
        [string]$Purpose = '写入'
    )
    $full = [System.IO.Path]::GetFullPath($TargetDir)
    $probe = Join-Path $full ('.openvts-write-probe-' + $PID + '-' + [Guid]::NewGuid().ToString('N'))
    try {
        Assert-OpenVtsNoReparseAncestors -Path $full -Purpose $Purpose
        New-Item -ItemType Directory -Force -Path $full | Out-Null
        if (Test-OpenVtsReparsePoint -Path $full) {
            throw '目标目录是链接或联接点'
        }
        [System.IO.File]::WriteAllText($probe, 'ok')
        Remove-Item -LiteralPath $probe -Force -ErrorAction Stop
    } catch {
        if (Test-Path -LiteralPath $probe) {
            Remove-Item -LiteralPath $probe -Force -ErrorAction SilentlyContinue
        }
        $avail = Format-OpenVtsBytes -Bytes (Get-OpenVtsAvailableBytes -Path $full)
        throw ("目标位置不可写，无法{0}。目标位置：{1}（{2}）。可用：{3}。请检查磁盘是否只读或目录权限后重试。" -f $Purpose, $full, $_.Exception.Message, $avail)
    }
}

function Assert-OpenVtsStorageSpace {
    param(
        [Parameter(Mandatory = $true)][string]$TargetDir,
        [long]$RequiredBytes = 0,
        [string]$Purpose = '写入',
        [long]$ReserveBytes = 0
    )
    $full = [System.IO.Path]::GetFullPath($TargetDir)
    $needed = [Math]::Max([int64]0, $RequiredBytes) + [Math]::Max([int64]0, $ReserveBytes)
    $available = Get-OpenVtsAvailableBytes -Path $full
    if ($available -lt $needed) {
        $needText = Format-OpenVtsBytes -Bytes $needed
        $availText = Format-OpenVtsBytes -Bytes $available
        throw ("磁盘空间不足，无法{0}。目标位置：{1}；需要：{2}；可用：{3}。请清理空间或更换安装位置后重试。" -f $Purpose, $full, $needText, $availText)
    }
}

function Get-OpenVtsAppVersion {
    param([string]$DataRoot = '')
    if (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_APP_VERSION)) {
        return ([string]$env:OPENVTS_APP_VERSION).Trim()
    }
    $candidates = @()
    if (-not [string]::IsNullOrWhiteSpace($DataRoot)) {
        try {
            $installRoot = Split-Path -Parent ([System.IO.Path]::GetFullPath($DataRoot))
            $candidates += (Join-Path $installRoot 'runtime\app\release_manifest.json')
        } catch { }
    }
    if (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_APP_ROOT)) {
        $candidates += (Join-Path $env:OPENVTS_APP_ROOT 'runtime\app\release_manifest.json')
    }
    if (-not [string]::IsNullOrWhiteSpace($PSScriptRoot)) {
        $parent = Split-Path -Parent $PSScriptRoot
        if (-not [string]::IsNullOrWhiteSpace($parent)) {
            $candidates += (Join-Path $parent 'release_manifest.json')
        }
        $candidates += (Join-Path $PSScriptRoot 'release_manifest.json')
    }
    foreach ($path in $candidates) {
        try {
            if (Test-Path -LiteralPath $path -PathType Leaf) {
                $raw = [System.IO.File]::ReadAllText($path, [System.Text.Encoding]::UTF8)
                $match = [Regex]::Match($raw, '"version"\s*:\s*"([^"]+)"')
                if ($match.Success) { return $match.Groups[1].Value }
            }
        } catch { }
    }
    return 'unknown'
}

function Get-OpenVtsMirrorMode {
    param([string]$Mode = '')
    $value = ([string]$Mode).Trim().ToLowerInvariant()
    if ($value -eq 'cn' -or $value -eq 'global' -or $value -eq 'auto') { return $value }
    return 'auto'
}

function Get-OpenVtsMirrorLabel {
    param([string]$Mode = '')
    $normalized = Get-OpenVtsMirrorMode -Mode $Mode
    if ($normalized -eq 'cn') { return '国内源' }
    if ($normalized -eq 'global') { return '海外源' }
    return '自动选择'
}

function Get-OpenVtsRedactedLogText {
    param([string]$Text)
    if ([string]::IsNullOrEmpty($Text)) { return '' }
    $value = [string]$Text
    $value = [Regex]::Replace($value, '(?i)\b(https?|ftp|socks5?)://[^/@\s]+@', '$1://***@')
    $value = [Regex]::Replace($value, '(?i)\b(https?://[^\s"''<>?#]+)\?[^\s"''<>]*', '$1')
    $value = [Regex]::Replace($value, '(?i)\b(https?://[^\s"''<>#]*)#[^\s"''<>]*', '$1')
    $value = [Regex]::Replace($value, '(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=\-]{6,}', '$1 ***')
    $value = [Regex]::Replace($value, '(?i)\bsk-[A-Za-z0-9_\-]{6,}', '***')
    $value = [Regex]::Replace($value, '(?i)(\b(?:proxy[-_]?)?authorization\s*[:=]\s*)[^\r\n]+', '$1***')
    $value = [Regex]::Replace($value, '(?i)(\b(?:proxy[-_]?)?cookie\s*[:=]\s*)("[^"]*"|''[^'']*''|[^\r\n]+)', '$1***')
    $value = [Regex]::Replace($value, '(?i)(\b(?:proxy[-_]?password|api[-_]?key|apikey|access[-_]?token|refresh[-_]?token|token|secret|password|passwd|pwd|credential)\s*[:=]\s*)("[^"]*"|''[^'']*''|[^\s,;}{]+)', '$1***')
    $value = [Regex]::Replace($value, '(?i)([?&](?:key|api[_-]?key|apikey|token|access[_-]?token|refresh[_-]?token|auth|secret|sig|signature|sessdata|password|passwd|proxy|credential|session|code)=)[^&#\s]+', '$1***')
    return $value
}

function Get-OpenVtsSourceDisplay {
    param([string]$Url)
    $value = ([string]$Url).Trim().TrimEnd('.', ',', ';', ':', '!', '?', ')', ']', '}', '>', [char]0x3002, [char]0xff0c, [char]0xff1b, [char]0xff09, [char]0x300b, [char]0x300d)
    if ([string]::IsNullOrWhiteSpace($value)) { return '' }
    $value = [Regex]::Replace($value, '(?i)^([a-z][a-z0-9+.\-]*://)[^/@\s]+@', '$1')
    $hashIndex = $value.IndexOf('#')
    if ($hashIndex -ge 0) { $value = $value.Substring(0, $hashIndex) }
    $queryIndex = $value.IndexOf('?')
    if ($queryIndex -ge 0) { $value = $value.Substring(0, $queryIndex) }
    return Get-OpenVtsRedactedLogText -Text $value
}

function Invoke-OpenVtsLogRotation {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [long]$IncomingBytes = 0,
        [long]$MaxBytes = 1048576,
        [int]$Backups = 2
    )
    try {
        if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return }
        $current = (Get-Item -LiteralPath $Path -ErrorAction Stop).Length
        if (($current + [Math]::Max([int64]0, $IncomingBytes)) -le $MaxBytes) { return }
        for ($index = $Backups; $index -ge 1; $index--) {
            $destination = '{0}.{1}' -f $Path, $index
            $source = if ($index -eq 1) { $Path } else { '{0}.{1}' -f $Path, ($index - 1) }
            if (Test-Path -LiteralPath $destination) {
                Remove-Item -LiteralPath $destination -Force -ErrorAction SilentlyContinue
            }
            if (Test-Path -LiteralPath $source) {
                Move-Item -LiteralPath $source -Destination $destination -Force -ErrorAction SilentlyContinue
            }
        }
    } catch { }
}

function Write-OpenVtsDataLog {
    param(
        [Parameter(Mandatory = $true)][string]$DataRoot,
        [string]$Component = 'bootstrap',
        [string]$Message,
        [long]$MaxBytes = 1048576
    )
    if ([string]::IsNullOrWhiteSpace($DataRoot)) {
        $script:OpenVtsLastLogError = '数据目录为空'
        return $false
    }
    try {
        $dataFull = [System.IO.Path]::GetFullPath($DataRoot)
        $logDir = Join-Path $dataFull 'logs'
        $logPath = Join-Path $logDir 'launch.log'
        Assert-OpenVtsNoReparseAncestors -Path $logPath -Purpose '写入日志'
        if (-not (Test-Path -LiteralPath $logDir -PathType Container)) {
            New-Item -ItemType Directory -Force -Path $logDir | Out-Null
        }
        if (Test-OpenVtsReparsePoint -Path $logDir) {
            throw '日志目录是链接或联接点'
        }
        $stamp = (Get-Date).ToUniversalTime().ToString('yyyy-MM-dd HH:mm:ss')
        $componentSafe = [Regex]::Replace(([string]$Component).Trim(), '[^A-Za-z0-9_.-]', '_')
        if ([string]::IsNullOrWhiteSpace($componentSafe)) { $componentSafe = 'bootstrap' }
        $safe = Get-OpenVtsRedactedLogText -Text $Message
        $line = "[$stamp UTC] [$componentSafe] $safe" + [Environment]::NewLine
        $encoding = New-Object System.Text.UTF8Encoding($false)
        $pending = $encoding.GetByteCount($line)
        Invoke-OpenVtsLogRotation -Path $logPath -IncomingBytes $pending -MaxBytes $MaxBytes
        $attempt = 0
        while ($true) {
            try {
                [System.IO.File]::AppendAllText($logPath, $line, $encoding)
                break
            } catch {
                $attempt++
                if ($attempt -ge 3) { throw }
                Start-Sleep -Milliseconds 40
            }
        }
        $script:OpenVtsLastLogError = ''
        return $true
    } catch {
        $script:OpenVtsLastLogError = $_.Exception.Message
        return $false
    }
}

function Write-OpenVtsFailureLog {
    param(
        [Parameter(Mandatory = $true)][string]$DataRoot,
        [string]$Component = 'bootstrap',
        [string]$Stage = '',
        [string]$Message = '',
        [string]$MirrorMode = 'auto',
        [int]$ExitCode = 1,
        [string[]]$ActualSources = @()
    )
    $version = Get-OpenVtsAppVersion -DataRoot $DataRoot
    $mode = Get-OpenVtsMirrorMode -Mode $MirrorMode
    $label = Get-OpenVtsMirrorLabel -Mode $mode
    $parts = @(
        ('version={0}' -f $version),
        ('mirror_mode={0} ({1})' -f $mode, $label),
        ('stage={0}' -f $Stage),
        ('exit_code={0}' -f $ExitCode),
        ('cause={0}' -f $Message)
    )
    $cleanSources = @()
    foreach ($source in @($ActualSources)) {
        $display = Get-OpenVtsSourceDisplay -Url ([string]$source)
        if (-not [string]::IsNullOrWhiteSpace($display) -and ($cleanSources -notcontains $display)) {
            $cleanSources += $display
        }
    }
    if ($cleanSources.Count -gt 0) {
        $parts += ('actual_sources={0}' -f ($cleanSources -join '; '))
    } else {
        $parts += 'actual_sources=(none recorded)'
    }
    return Write-OpenVtsDataLog -DataRoot $DataRoot -Component $Component -Message ($parts -join ' | ')
}

function Get-OpenVtsStoragePaths {
    param([Parameter(Mandatory = $true)][string]$DataRoot)
    $data = [System.IO.Path]::GetFullPath($DataRoot)
    $cache = Join-Path $data 'cache'
    $runtime = Join-Path $data 'runtime'
    $tts = Join-Path $data 'tts_runtime'
    $hf = Join-Path $tts 'hf_cache'
    return [pscustomobject]@{
        DataRoot = $data
        TempDir = Join-Path $data 'temp'
        CacheRoot = $cache
        PipCacheDir = Join-Path $cache 'pip'
        PipConfigFile = Join-Path $cache 'pip\pip.ini'
        UvCacheDir = Join-Path $cache 'uv'
        UvPythonDir = Join-Path $runtime 'python'
        UvToolDir = Join-Path $cache 'uv-tools'
        UvToolBinDir = Join-Path $runtime 'uv-tools-bin'
        TorchCacheDir = Join-Path $cache 'torch'
        XdgCacheDir = Join-Path $cache 'xdg'
        ModelScopeCacheDir = Join-Path $cache 'modelscope'
        MatplotlibCacheDir = Join-Path $cache 'matplotlib'
        NumbaCacheDir = Join-Path $cache 'numba'
        TritonCacheDir = Join-Path $cache 'triton'
        TorchInductorCacheDir = Join-Path $cache 'torchinductor'
        PythonUserBase = Join-Path $runtime 'python-user'
        TtsRuntimeDir = $tts
        HfHome = $hf
        HfHubCache = Join-Path $hf 'hub'
        NltkDataDir = Join-Path $tts 'nltk_data'
        SttModelsDir = Join-Path $data 'models\stt'
        RuntimeDir = $runtime
    }
}

function Set-OpenVtsStorageEnvironment {
    param([Parameter(Mandatory = $true)]$Paths)

    $hfHub = [string]$Paths.HfHubCache
    $env:TEMP = [string]$Paths.TempDir
    $env:TMP = [string]$Paths.TempDir
    $env:TMPDIR = [string]$Paths.TempDir
    $env:PIP_CACHE_DIR = [string]$Paths.PipCacheDir
    $env:PIP_CONFIG_FILE = [string]$Paths.PipConfigFile
    Remove-Item Env:PIP_TARGET -ErrorAction SilentlyContinue
    Remove-Item Env:PIP_PREFIX -ErrorAction SilentlyContinue
    Remove-Item Env:PIP_ROOT -ErrorAction SilentlyContinue
    Remove-Item Env:PIP_BUILD_TRACKER -ErrorAction SilentlyContinue
    Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
    $env:UV_CACHE_DIR = [string]$Paths.UvCacheDir
    $env:UV_PYTHON_INSTALL_DIR = [string]$Paths.UvPythonDir
    $env:UV_TOOL_DIR = [string]$Paths.UvToolDir
    $env:UV_TOOL_BIN_DIR = [string]$Paths.UvToolBinDir
    $env:HF_HOME = [string]$Paths.HfHome
    $env:HF_HUB_CACHE = $hfHub
    $env:HUGGINGFACE_HUB_CACHE = $hfHub
    $env:TRANSFORMERS_CACHE = $hfHub
    $env:PYTORCH_TRANSFORMERS_CACHE = $hfHub
    $env:PYTORCH_PRETRAINED_BERT_CACHE = $hfHub
    $env:HF_DATASETS_CACHE = Join-Path $Paths.HfHome 'datasets'
    $env:HF_MODULES_CACHE = Join-Path $Paths.HfHome 'modules'
    $env:HF_ASSETS_CACHE = Join-Path $Paths.HfHome 'assets'
    $env:MODELSCOPE_CACHE = [string]$Paths.ModelScopeCacheDir
    $env:MODELSCOPE_CACHE_DIR = [string]$Paths.ModelScopeCacheDir
    $env:TORCH_HOME = [string]$Paths.TorchCacheDir
    $env:TORCH_HUB_DIR = Join-Path $Paths.TorchCacheDir 'hub'
    $env:XDG_CACHE_HOME = Join-Path $Paths.XdgCacheDir 'cache'
    $env:XDG_DATA_HOME = Join-Path $Paths.XdgCacheDir 'data'
    $env:MPLCONFIGDIR = [string]$Paths.MatplotlibCacheDir
    $env:NUMBA_CACHE_DIR = [string]$Paths.NumbaCacheDir
    $env:TRITON_CACHE_DIR = [string]$Paths.TritonCacheDir
    $env:TORCHINDUCTOR_CACHE_DIR = [string]$Paths.TorchInductorCacheDir
    $env:PYTHONUSERBASE = [string]$Paths.PythonUserBase
    $env:NLTK_DATA = [string]$Paths.NltkDataDir
    $env:VOICELAB_CACHE_DIR = Join-Path $Paths.TtsRuntimeDir '.cache'
}

function Initialize-OpenVtsStorage {
    param(
        [Parameter(Mandatory = $true)][string]$DataRoot,
        [long]$RequiredBytes = 0,
        [string]$Purpose = '安装与运行',
        [switch]$SkipSpaceCheck
    )
    $paths = Get-OpenVtsStoragePaths -DataRoot $DataRoot
    $dirs = @(
        $paths.DataRoot, $paths.RuntimeDir, $paths.TempDir, $paths.CacheRoot,
        $paths.PipCacheDir, $paths.UvCacheDir, $paths.UvPythonDir, $paths.UvToolDir,
        $paths.UvToolBinDir, $paths.TorchCacheDir, $paths.XdgCacheDir,
        $paths.ModelScopeCacheDir, $paths.MatplotlibCacheDir, $paths.NumbaCacheDir,
        $paths.TritonCacheDir, $paths.TorchInductorCacheDir, $paths.PythonUserBase,
        $paths.TtsRuntimeDir, $paths.HfHome, $paths.HfHubCache, $paths.NltkDataDir,
        $paths.SttModelsDir
    )
    foreach ($dir in $dirs) {
        try {
            Assert-OpenVtsNoReparseAncestors -Path $dir -Purpose $Purpose
            New-Item -ItemType Directory -Force -Path $dir | Out-Null
        } catch {
            $avail = Format-OpenVtsBytes -Bytes (Get-OpenVtsAvailableBytes -Path $dir)
            throw ("目标位置不可写，无法{0}。目标位置：{1}（{2}）。可用：{3}。请检查磁盘是否只读或目录权限后重试。" -f $Purpose, $dir, $_.Exception.Message, $avail)
        }
    }
    Assert-OpenVtsStorageWritable -TargetDir $paths.DataRoot -Purpose $Purpose
    Assert-OpenVtsStorageWritable -TargetDir $paths.TempDir -Purpose $Purpose
    if (-not $SkipSpaceCheck) {
        Assert-OpenVtsStorageSpace -TargetDir $paths.DataRoot -RequiredBytes $RequiredBytes -Purpose $Purpose
    }
    if (-not (Test-Path -LiteralPath $paths.PipConfigFile -PathType Leaf)) {
        try {
            [System.IO.File]::WriteAllText($paths.PipConfigFile, "[global]`r`n", (New-Object System.Text.UTF8Encoding($false)))
        } catch { }
    }
    $hfRoots = New-Object System.Collections.Generic.List[string]
    $hfSeen = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
    $addHf = {
        param([string]$Value)
        if ([string]::IsNullOrWhiteSpace($Value)) { return }
        try { $expanded = [System.IO.Path]::GetFullPath($Value.Trim()) } catch { return }
        if ($hfSeen.Add($expanded)) { [void]$hfRoots.Add($expanded) }
    }
    if (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_INHERITED_HF_ROOTS)) {
        foreach ($item in $env:OPENVTS_INHERITED_HF_ROOTS.Split(';')) { & $addHf $item }
    }
    foreach ($key in @('HF_HUB_CACHE', 'HUGGINGFACE_HUB_CACHE', 'TRANSFORMERS_CACHE', 'PYTORCH_TRANSFORMERS_CACHE', 'PYTORCH_PRETRAINED_BERT_CACHE')) {
        $raw = [Environment]::GetEnvironmentVariable($key)
        if (-not [string]::IsNullOrWhiteSpace($raw)) {
            & $addHf $raw
            if ((Split-Path -Leaf $raw.TrimEnd('\', '/')) -ne 'hub') { & $addHf (Join-Path $raw 'hub') }
        }
    }
    $hfHomeRaw = [Environment]::GetEnvironmentVariable('HF_HOME')
    if (-not [string]::IsNullOrWhiteSpace($hfHomeRaw)) { & $addHf $hfHomeRaw; & $addHf (Join-Path $hfHomeRaw 'hub') }
    $xdgRaw = [Environment]::GetEnvironmentVariable('XDG_CACHE_HOME')
    if (-not [string]::IsNullOrWhiteSpace($xdgRaw)) { & $addHf (Join-Path $xdgRaw 'huggingface'); & $addHf (Join-Path $xdgRaw 'huggingface\hub') }
    $profileRaw = $env:USERPROFILE
    if ([string]::IsNullOrWhiteSpace($profileRaw)) { $profileRaw = $env:HOME }
    if (-not [string]::IsNullOrWhiteSpace($profileRaw)) {
        & $addHf (Join-Path $profileRaw '.cache\huggingface\hub')
        & $addHf (Join-Path $profileRaw '.cache\huggingface')
    }
    if ($hfRoots.Count -gt 0) { $env:OPENVTS_INHERITED_HF_ROOTS = ($hfRoots -join ';') }
    Set-OpenVtsStorageEnvironment -Paths $paths
    return $paths
}

function Test-OpenVtsProcessAncestor {
    param([int]$OwnerPid)
    if ($OwnerPid -le 0) { return $false }
    if ($OwnerPid -eq $PID) { return $true }
    $current = $PID
    if ([System.IO.Path]::DirectorySeparatorChar -ne '\') {
        for ($i = 0; $i -lt 64; $i++) {
            $parentPid = -1
            $statPath = "/proc/$current/stat"
            if ([System.IO.File]::Exists($statPath)) {
                try {
                    $raw = [System.IO.File]::ReadAllText($statPath)
                    $close = $raw.LastIndexOf(')')
                    if ($close -lt 0) { return $false }
                    $rest = $raw.Substring($close + 1).Trim()
                    $fields = @($rest -split '\s+')
                    if ($fields.Count -lt 2) { return $false }
                    $parentPid = [int]$fields[1]
                } catch { return $false }
            } else {
                try {
                    $out = & ps -o ppid= -p $current 2>$null
                    if ($null -eq $out) { return $false }
                    $line = ([string]($out | Select-Object -First 1)).Trim()
                    if ([string]::IsNullOrWhiteSpace($line)) { return $false }
                    $parentPid = [int]$line
                } catch { return $false }
            }
            if ($parentPid -le 0 -or $parentPid -eq $current) { return $false }
            if ($parentPid -eq $OwnerPid) { return $true }
            $current = $parentPid
        }
        return $false
    }
    for ($i = 0; $i -lt 64; $i++) {
        try {
            $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$current" -ErrorAction Stop
        } catch { return $false }
        if ($null -eq $proc) { return $false }
        $parentPid = [int]$proc.ParentProcessId
        if ($parentPid -le 0 -or $parentPid -eq $current) { return $false }
        if ($parentPid -eq $OwnerPid) { return $true }
        $current = $parentPid
    }
    return $false
}

function Test-OpenVtsPidConfirmedDead {
    param([int]$PidValue)
    if ($PidValue -le 0) { return $false }
    try {
        $proc = [System.Diagnostics.Process]::GetProcessById($PidValue)
    } catch [System.ArgumentException] {
        return $true
    } catch {
        return $false
    }
    try {
        if ($proc.HasExited) { return $true }
    } catch {
        return $false
    }
    return $false
}

function Enter-OpenVtsStorageOperation {
    param(
        [Parameter(Mandatory = $true)][string]$DataRoot,
        [Parameter(Mandatory = $true)][string]$Kind,
        [string]$Info = ''
    )
    $lockDir = Join-Path $DataRoot 'runtime'
    $lockPath = Join-Path $lockDir 'storage_operation.lock'
    Assert-OpenVtsNoReparseAncestors -Path $lockDir -Purpose '创建存储操作锁'
    New-Item -ItemType Directory -Force -Path $lockDir | Out-Null
    $inheritedToken = [string]$env:OPENVTS_OPERATION_LOCK_TOKEN
    if (-not [string]::IsNullOrWhiteSpace($inheritedToken) -and (Test-Path -LiteralPath $lockPath -PathType Leaf)) {
        try {
            $existing = Get-Content -LiteralPath $lockPath -Raw -Encoding UTF8 | ConvertFrom-Json
            if ([string]$existing.token -eq $inheritedToken -and (Test-OpenVtsProcessAncestor -OwnerPid ([int]$existing.pid))) {
                return ''
            }
        } catch { }
    }
    for ($attempt = 0; $attempt -lt 2; $attempt++) {
        try {
            $stream = [System.IO.File]::Open($lockPath, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
            $token = [Guid]::NewGuid().ToString('N')
            $payload = [ordered]@{
                pid = $PID
                kind = $Kind
                info = $Info
                token = $token
                created_epoch = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0
            }
            $bytes = [System.Text.Encoding]::UTF8.GetBytes(($payload | ConvertTo-Json -Compress))
            $stream.Write($bytes, 0, $bytes.Length)
            $stream.Dispose()
            $env:OPENVTS_OPERATION_LOCK_TOKEN = $token
            return $lockPath
        } catch {
            if ($attempt -eq 0 -and (Test-Path -LiteralPath $lockPath)) {
                $confirmedDead = $false
                try {
                    $raw = Get-Content -LiteralPath $lockPath -Raw -Encoding UTF8 | ConvertFrom-Json
                    $confirmedDead = Test-OpenVtsPidConfirmedDead -PidValue ([int]$raw.pid)
                } catch { $confirmedDead = $false }
                if ($confirmedDead) { Remove-Item -LiteralPath $lockPath -Force -ErrorAction SilentlyContinue; continue }
                throw '当前有安装、下载或更新任务正在进行，请等待完成后再操作。'
            }
            throw '当前有安装、下载或更新任务正在进行，请等待完成后再操作。'
        }
    }
    return ''
}

function Exit-OpenVtsStorageOperation {
    param([string]$LockPath = '')
    if (-not [string]::IsNullOrWhiteSpace($LockPath)) {
        $token = [string]$env:OPENVTS_OPERATION_LOCK_TOKEN
        if (-not [string]::IsNullOrWhiteSpace($token) -and (Test-Path -LiteralPath $LockPath -PathType Leaf)) {
            try {
                $raw = Get-Content -LiteralPath $LockPath -Raw -Encoding UTF8 | ConvertFrom-Json
                if ([string]$raw.token -eq $token -and [int]$raw.pid -eq $PID) {
                    Remove-Item -LiteralPath $LockPath -Force -ErrorAction SilentlyContinue
                }
            } catch { }
        }
        $env:OPENVTS_OPERATION_LOCK_TOKEN = ''
    }
}

function Resolve-OpenVtsDataRootForTarget {
    param(
        [string]$TargetDir = '',
        [string]$FallbackDataRoot = ''
    )
    if (-not [string]::IsNullOrWhiteSpace($TargetDir)) {
        $full = [System.IO.Path]::GetFullPath($TargetDir)
        if ((Split-Path -Leaf $full).ToLowerInvariant() -eq 'tts_runtime') {
            return (Split-Path -Parent $full)
        }
        $walk = $full
        for ($i = 0; $i -lt 5; $i++) {
            if (-not [string]::IsNullOrWhiteSpace($walk) -and (Split-Path -Leaf $walk).ToLowerInvariant() -eq 'data') {
                return $walk
            }
            $parent = Split-Path -Parent $walk
            if ([string]::IsNullOrEmpty($parent) -or $parent -eq $walk) { break }
            $walk = $parent
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($FallbackDataRoot)) {
        return [System.IO.Path]::GetFullPath($FallbackDataRoot)
    }
    return [System.IO.Path]::GetFullPath((Join-Path (Get-Location).Path 'data'))
}

function Remove-OpenVtsChildrenSafe {
    param(
        [Parameter(Mandatory = $true)][string]$RootDir,
        [Parameter(Mandatory = $true)][string]$AllowedRoot
    )
    $rootFull = [System.IO.Path]::GetFullPath($RootDir)
    $allowedFull = [System.IO.Path]::GetFullPath($AllowedRoot).TrimEnd('\', '/')
    if (-not $rootFull.StartsWith($allowedFull + [System.IO.Path]::DirectorySeparatorChar, [System.StringComparison]::OrdinalIgnoreCase)) {
        if (-not $rootFull.Equals($allowedFull, [System.StringComparison]::OrdinalIgnoreCase)) { return [int64]0 }
    }
    if (-not (Test-Path -LiteralPath $rootFull -PathType Container)) { return [int64]0 }
    if (Test-OpenVtsReparsePoint -Path $rootFull) { return [int64]0 }
    $freed = [int64]0
    foreach ($child in (Get-ChildItem -LiteralPath $rootFull -Force -ErrorAction SilentlyContinue)) {
        if (Test-OpenVtsReparsePoint -Path $child.FullName) { continue }
        try {
            if (-not $child.PSIsContainer) {
                $freed += [int64]$child.Length
            }
            Remove-Item -LiteralPath $child.FullName -Recurse -Force -ErrorAction Stop
        } catch { }
    }
    return $freed
}

function Clear-OpenVtsAppCache {
    param([Parameter(Mandatory = $true)][string]$DataRoot)
    $paths = Get-OpenVtsStoragePaths -DataRoot $DataRoot
    $cacheDirs = @(
        $paths.TempDir, $paths.PipCacheDir, $paths.UvCacheDir, $paths.TorchCacheDir,
        $paths.XdgCacheDir, $paths.ModelScopeCacheDir, $paths.MatplotlibCacheDir,
        $paths.NumbaCacheDir, $paths.TritonCacheDir, $paths.TorchInductorCacheDir
    )
    $freed = [int64]0
    foreach ($dir in $cacheDirs) {
        $freed += Remove-OpenVtsChildrenSafe -RootDir $dir -AllowedRoot $paths.DataRoot
    }
    return $freed
}

function Test-OpenVtsUninstallUserDocument {
    param([string]$Rel)
    $norm = $Rel.Replace('\', '/').Trim('/').ToLowerInvariant()
    $name = ($norm -split '/')[-1]
    $suffixes = @('.txt', '.md', '.markdown', '.doc', '.docx', '.pdf', '.wav', '.mp3',
        '.flac', '.m4a', '.ogg', '.opus', '.png', '.jpg', '.jpeg', '.gif', '.webp',
        '.bmp', '.psd', '.xlsx', '.xls', '.ppt', '.pptx', '.csv', '.dat', '.db',
        '.sqlite', '.sqlite3')
    foreach ($suffix in $suffixes) {
        if ($name.EndsWith($suffix)) { return $true }
    }
    foreach ($prefix in @('user-', 'user_', 'custom-', 'custom_', 'my-', 'my_', 'keep-', 'keep_', '用户', '我的')) {
        if ($name.StartsWith($prefix)) { return $true }
    }
    return $false
}

function Test-OpenVtsUninstallTtsFile {
    param([string]$Rel)
    $norm = $Rel.Replace('\', '/').Trim('/').ToLowerInvariant()
    if ([string]::IsNullOrWhiteSpace($norm)) { return $false }
    $parts = $norm.Split('/')
    $allowedDirs = @('checkpoints', 'models', 'sources', 'src', 'hf_cache', 'nltk_data', 'tools', '.cache')
    if ($parts.Count -le 1) { return $false }
    if ($allowedDirs -notcontains $parts[0]) { return $false }
    if (Test-OpenVtsUninstallUserDocument -Rel $norm) { return $false }
    $name = $parts[-1]
    if (@('tokens.txt', 'vocab.txt', 'merges.txt', 'requirements.txt', 'cmvn.txt') -contains $name) { return $true }
    if ($parts.Count -ge 5 -and $parts[1] -eq 'hub' -and $parts[2].StartsWith('models--')) {
        if (@('blobs', 'refs') -contains $parts[3]) { return $true }
    }
    $modelSuffixes = @('.pth', '.pt', '.onnx', '.safetensors', '.bin', '.model', '.ckpt', '.h5',
        '.pb', '.tflite', '.pkl', '.pickle', '.npy', '.npz', '.msgpack', '.fst', '.arpa',
        '.json', '.yaml', '.yml', '.toml', '.cfg', '.ini', '.py', '.pyx', '.sh', '.ps1',
        '.bat', '.cmd', '.dll', '.pyd', '.so', '.dylib', '.exe', '.whl', '.zip', '.tar',
        '.tgz', '.gz', '.bz2', '.xz', '.7z', '.c', '.h', '.cpp', '.cu', '.cuh', '.html',
        '.htm', '.xml')
    foreach ($suffix in $modelSuffixes) {
        if ($name.EndsWith($suffix)) { return $true }
    }
    return $false
}

function Test-OpenVtsUninstallQwenVenvFile {
    param([string]$Rel)
    $norm = $Rel.Replace('\', '/').Trim('/').ToLowerInvariant()
    if ($norm -eq 'pyvenv.cfg') { return $true }
    if (Test-OpenVtsUninstallUserDocument -Rel $norm) { return $false }
    $parts = $norm.Split('/')
    if ($parts.Count -lt 2) { return $false }
    if (@('scripts', 'bin', 'lib', 'include', 'dlls', 'share') -notcontains $parts[0]) { return $false }
    $name = $parts[-1]
    if (@('activate', 'deactivate', 'pip', 'pip3', 'metadata', 'record', 'wheel', 'installer', 'python', 'python3') -contains $name) { return $true }
    $venvSuffixes = @('.exe', '.dll', '.pyd', '.py', '.pyc', '.pyo', '.ps1', '.bat', '.cmd', '.sh',
        '.cfg', '.json', '.txt', '.pth', '.so', '.dylib', '.lib', '.h')
    foreach ($suffix in $venvSuffixes) {
        if ($name.EndsWith($suffix)) { return $true }
    }
    return $false
}

function Test-OpenVtsUninstallSttFile {
    param([string]$Rel)
    $norm = $Rel.Replace('\', '/').Trim('/').ToLowerInvariant()
    return @('model.int8.onnx', 'model.onnx', 'tokens.txt', 'silero_vad.onnx',
        'vad/silero_vad.onnx', 'config.json', 'configuration.json', 'am.mvn', 'cmvn.txt') -contains $norm
}

function Test-OpenVtsUninstallCacheFile {
    param([string]$Kind, [string]$Rel)
    $norm = $Rel.Replace('\', '/').Trim('/').ToLowerInvariant()
    if ([string]::IsNullOrWhiteSpace($norm) -or (Test-OpenVtsUninstallUserDocument -Rel $norm)) { return $false }
    $parts = $norm.Split('/')
    $top = $parts[0]
    $artifactSuffixes = @('.whl', '.zip', '.tar', '.tar.gz', '.tgz', '.gz', '.bz2', '.xz', '.7z',
        '.exe', '.msi', '.msix', '.part', '.tmp', '.lock', '.json', '.bin', '.onnx', '.safetensors',
        '.pt', '.pth', '.model', '.node', '.pickle', '.pkl', '.npy', '.npz', '.wasm', '.dll', '.so',
        '.pyd', '.dylib', '.o', '.obj', '.a', '.lib', '.c', '.h', '.cpp')
    if ($Kind -eq 'pip') {
        if (@('pip.ini', 'selfcheck.json', 'wheels', 'wheels-v0') -contains $top) { return $true }
        if ($top.StartsWith('http') -or $top.StartsWith('wheels-v')) { return $true }
        return $norm.EndsWith('.whl') -or $norm.EndsWith('.tar.gz') -or $norm.EndsWith('.zip') -or $norm.EndsWith('.part') -or $norm.EndsWith('.tmp')
    }
    if ($Kind -eq 'uv') {
        foreach ($prefix in @('archive-v', 'built-wheels-v', 'environments-v', 'wheels-v', 'simple-v',
            'sdists-v', 'git-v', 'interpreter-v', 'symlinks-v', 'cache-v', 'source-build-v')) {
            if ($top.StartsWith($prefix)) { return $true }
        }
        return $norm.EndsWith('.whl') -or $norm.EndsWith('.tar.gz') -or $norm.EndsWith('.zip') -or $norm.EndsWith('.part') -or $norm.EndsWith('.tmp')
    }
    if ($Kind -eq 'torch') {
        return (@('hub', 'checkpoints', 'extensions') -contains $top) -or $norm.EndsWith('.pth') -or $norm.EndsWith('.pt') -or $norm.EndsWith('.bin') -or $norm.EndsWith('.json')
    }
    if ($Kind -eq 'modelscope') {
        return (@('hub', 'models') -contains $top) -or $norm.EndsWith('.bin') -or $norm.EndsWith('.safetensors') -or $norm.EndsWith('.json') -or $norm.EndsWith('.model') -or $norm.EndsWith('.onnx') -or $norm.EndsWith('.tar') -or $norm.EndsWith('.gz') -or $norm.EndsWith('.zip')
    }
    if ($Kind -eq 'temp' -or $Kind -eq 'updates') {
        foreach ($suffix in $artifactSuffixes) {
            if ($norm.EndsWith($suffix)) { return $true }
        }
        return $false
    }
    if (@('tex.cache', 'fontlist-v390.json') -contains $top) { return $true }
    foreach ($suffix in $artifactSuffixes) {
        if ($norm.EndsWith($suffix)) { return $true }
    }
    return $false
}

function Invoke-OpenVtsCleanTreeForUninstall {
    param(
        [Parameter(Mandatory = $true)][string]$RootDir,
        [Parameter(Mandatory = $true)][string]$DataRoot,
        [Parameter(Mandatory = $true)][scriptblock]$Predicate
    )
    $result = [pscustomobject]@{ freed = [int64]0; removed = 0; dirs = 0; kept = 0; errors = @(); unsafe = $false }
    if (-not (Test-Path -LiteralPath $RootDir -PathType Container)) { return $result }
    $dataFull = [System.IO.Path]::GetFullPath($DataRoot).TrimEnd('\', '/')
    $rootFull = [System.IO.Path]::GetFullPath($RootDir).TrimEnd('\', '/')
    $sep = [System.IO.Path]::DirectorySeparatorChar
    if (-not $rootFull.StartsWith($dataFull + $sep, [System.StringComparison]::OrdinalIgnoreCase)) {
        $result.kept += 1
        return $result
    }
    try { Assert-OpenVtsNoReparseAncestors -Path $rootFull -Purpose '卸载清理' }
    catch { $result.kept += 1; $result.unsafe = $true; return $result }
    if (Test-OpenVtsReparsePoint -Path $rootFull) { $result.kept += 1; $result.unsafe = $true; return $result }
    $stack = New-Object System.Collections.Generic.Stack[string]
    $dirs = New-Object System.Collections.Generic.List[string]
    $stack.Push($rootFull)
    while ($stack.Count -gt 0) {
        $current = $stack.Pop()
        $dirs.Add($current)
        $entries = @(Get-ChildItem -LiteralPath $current -Force -ErrorAction SilentlyContinue)
        foreach ($entry in $entries) {
            if (Test-OpenVtsReparsePoint -Path $entry.FullName) { $result.kept += 1; continue }
            if ($entry.PSIsContainer) { $stack.Push($entry.FullName); continue }
            $rel = $entry.FullName.Substring($rootFull.Length).TrimStart('\', '/').Replace('\', '/')
            if (-not (& $Predicate $rel)) { $result.kept += 1; continue }
            if (-not $entry.FullName.StartsWith($dataFull + $sep, [System.StringComparison]::OrdinalIgnoreCase)) {
                $result.kept += 1
                continue
            }
            try {
                Assert-OpenVtsNoReparseAncestors -Path $entry.FullName -Purpose '删除旧模型/缓存前'
            } catch {
                $result.kept += 1
                $result.unsafe = $true
                continue
            }
            try {
                $size = [int64]$entry.Length
                Remove-Item -LiteralPath $entry.FullName -Force -ErrorAction Stop
                $result.freed += $size
                $result.removed += 1
            } catch {
                $result.errors += ("无法删除 {0}：{1}" -f $entry.FullName, $_.Exception.Message)
            }
        }
    }
    $sorted = @($dirs | Sort-Object { $_.Length } -Descending)
    foreach ($dir in $sorted) {
        if ($dir.Length -le $dataFull.Length) { continue }
        if (Test-OpenVtsReparsePoint -Path $dir) { continue }
        try {
            Assert-OpenVtsNoReparseAncestors -Path $dir -Purpose '清理旧模型/缓存目录前'
            if ((Test-Path -LiteralPath $dir -PathType Container) -and -not (Get-ChildItem -LiteralPath $dir -Force -ErrorAction SilentlyContinue | Select-Object -First 1)) {
                [System.IO.Directory]::Delete($dir, $false)
                $result.dirs += 1
            }
        } catch { $result.unsafe = $true }
    }
    return $result
}

function Invoke-OpenVtsUninstallCleanup {
    param([Parameter(Mandatory = $true)][string]$DataRoot)
    $out = [ordered]@{
        status = 'ok'; exitCode = 3; freedBytes = [int64]0; removedFiles = 0;
        removedDirs = 0; keptCount = 0; message = ''
    }
    try {
        $full = [System.IO.Path]::GetFullPath($DataRoot)
        $fsRoot = [System.IO.Path]::GetPathRoot($full)
        if ([string]::IsNullOrWhiteSpace($fsRoot) -or $full.TrimEnd('\', '/').Length -le 3) {
            $out.status = 'skipped'; $out.exitCode = 2; $out.message = '数据目录路径不安全，已跳过清理并保留所有文件。'; return [pscustomobject]$out
        }
        if (-not (Test-Path -LiteralPath $full -PathType Container)) {
            $out.status = 'ok'; $out.exitCode = 3; $out.message = '未找到数据目录，无需清理已下载的模型和缓存。'; return [pscustomobject]$out
        }
        try { Assert-OpenVtsNoReparseAncestors -Path $full -Purpose '清理已下载模型' }
        catch { $out.status = 'skipped'; $out.exitCode = 2; $out.message = '数据目录或其上级包含链接/目录联接点，已安全跳过并保留所有文件。'; return [pscustomobject]$out }
        if (Test-OpenVtsReparsePoint -Path $full) {
            $out.status = 'skipped'; $out.exitCode = 2; $out.message = '数据目录是链接或目录联接点，已安全跳过并保留所有文件。'; return [pscustomobject]$out
        }
        $lockPath = Join-Path $full 'runtime\storage_operation.lock'
        try { Assert-OpenVtsNoReparseAncestors -Path $lockPath -Purpose '检查卸载清理锁路径' }
        catch {
            $out.status = 'skipped'; $out.exitCode = 2
            $out.message = '存储操作锁路径包含链接/目录联接点，已安全跳过并保留所有模型与缓存。'
            return [pscustomobject]$out
        }
        $opLock = ''
        try {
            $opLock = Enter-OpenVtsStorageOperation -DataRoot $full -Kind 'uninstall_cleanup' -Info 'uninstaller'
        } catch {
            $out.status = 'skipped'; $out.exitCode = 2
            $out.message = '未能获取存储操作锁（可能有安装、下载或清理任务正在进行），已跳过清理并保留模型与缓存。'
            return [pscustomobject]$out
        }
        try {
          $errors = New-Object System.Collections.Generic.List[string]
          $kept = 0
          $unsafeLinks = $false
        $tts = Join-Path $full 'tts_runtime'
        foreach ($sub in @('checkpoints', 'models', 'sources', 'src', 'hf_cache', 'nltk_data', 'tools', '.cache')) {
            $dir = Join-Path $tts $sub
            $r = Invoke-OpenVtsCleanTreeForUninstall -RootDir $dir -DataRoot $full -Predicate {
                param($rel) Test-OpenVtsUninstallTtsFile -Rel ($sub + '/' + $rel)
            }.GetNewClosure()
            $out.freedBytes += $r.freed; $out.removedFiles += $r.removed; $out.removedDirs += $r.dirs; $kept += $r.kept
            if ($r.unsafe) { $unsafeLinks = $true }
            foreach ($e in $r.errors) { $errors.Add($e) }
        }
        $r = Invoke-OpenVtsCleanTreeForUninstall -RootDir (Join-Path $tts 'qwen_tts_venv') -DataRoot $full -Predicate {
            param($rel) Test-OpenVtsUninstallQwenVenvFile -Rel $rel
        }.GetNewClosure()
        $out.freedBytes += $r.freed; $out.removedFiles += $r.removed; $out.removedDirs += $r.dirs; $kept += $r.kept
        if ($r.unsafe) { $unsafeLinks = $true }
        foreach ($e in $r.errors) { $errors.Add($e) }
        foreach ($name in @('.voicelab_ready.json', '.qwen_tts_ready.json', 'install.log')) {
            $file = Join-Path $tts $name
            if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { continue }
            if (Test-OpenVtsReparsePoint -Path $file) { $kept += 1; continue }
            try {
                Assert-OpenVtsNoReparseAncestors -Path $file -Purpose '删除旧模型/缓存前'
                $size = [int64](Get-Item -LiteralPath $file -Force).Length
                Remove-Item -LiteralPath $file -Force -ErrorAction Stop
                $out.freedBytes += $size; $out.removedFiles += 1
            } catch {
                if ($_.Exception.Message -match '链接|联接点') { $unsafeLinks = $true; $kept += 1 }
                else { $errors.Add(("无法删除 {0}：{1}" -f $file, $_.Exception.Message)) }
            }
        }
        $r = Invoke-OpenVtsCleanTreeForUninstall -RootDir (Join-Path $full 'models\stt') -DataRoot $full -Predicate {
            param($rel) Test-OpenVtsUninstallSttFile -Rel $rel
        }.GetNewClosure()
        $out.freedBytes += $r.freed; $out.removedFiles += $r.removed; $out.removedDirs += $r.dirs; $kept += $r.kept
        if ($r.unsafe) { $unsafeLinks = $true }
        foreach ($e in $r.errors) { $errors.Add($e) }
        $cache = Join-Path $full 'cache'
        foreach ($name in @('pip', 'uv', 'torch', 'xdg', 'modelscope', 'matplotlib', 'numba', 'triton', 'torchinductor', 'uv-tools')) {
            $r = Invoke-OpenVtsCleanTreeForUninstall -RootDir (Join-Path $cache $name) -DataRoot $full -Predicate {
                param($rel) Test-OpenVtsUninstallCacheFile -Kind $name -Rel $rel
            }.GetNewClosure()
            $out.freedBytes += $r.freed; $out.removedFiles += $r.removed; $out.removedDirs += $r.dirs; $kept += $r.kept
            if ($r.unsafe) { $unsafeLinks = $true }
            foreach ($e in $r.errors) { $errors.Add($e) }
        }
        foreach ($pair in @(@('temp', 'temp'), @('updates', 'runtime\updates'))) {
            $kind = $pair[0]; $relPath = $pair[1]
            $r = Invoke-OpenVtsCleanTreeForUninstall -RootDir (Join-Path $full $relPath) -DataRoot $full -Predicate {
                param($rel) Test-OpenVtsUninstallCacheFile -Kind $kind -Rel $rel
            }.GetNewClosure()
            $out.freedBytes += $r.freed; $out.removedFiles += $r.removed; $out.removedDirs += $r.dirs; $kept += $r.kept
            if ($r.unsafe) { $unsafeLinks = $true }
            foreach ($e in $r.errors) { $errors.Add($e) }
        }
        $out.keptCount = $kept
        if ($errors.Count -gt 0) {
            $out.status = 'partial'; $out.exitCode = 1
            $out.message = '部分已下载模型或缓存未能清理，已保留剩余文件：' + $errors[0]
        } elseif ($unsafeLinks -and $out.removedFiles -eq 0) {
            $out.status = 'skipped'; $out.exitCode = 2
            $out.message = '检测到目录链接或目录联接点，已安全跳过清理并保留所有模型与缓存。'
        } elseif ($unsafeLinks) {
            $out.status = 'partial'; $out.exitCode = 1
            $out.message = '已清理部分已下载模型和缓存，但检测到链接/目录联接点，其余文件已安全保留。'
        } elseif ($out.removedFiles -eq 0) {
            $out.status = 'ok'; $out.exitCode = 3
            $out.message = '未发现可清理的已下载模型或应用缓存，未删除任何文件。'
        } else {
            $out.status = 'ok'; $out.exitCode = 0
            $out.message = ('已清理已下载的模型和应用缓存：移除 {0} 个文件，释放 {1}；用户录音、人设、配置和外部/共享缓存已保留。' -f $out.removedFiles, (Format-OpenVtsBytes -Bytes $out.freedBytes))
        }
        } finally {
            if (-not [string]::IsNullOrWhiteSpace($opLock)) {
                Exit-OpenVtsStorageOperation -LockPath $opLock
            }
        }
    } catch {
        $out.status = 'skipped'; $out.exitCode = 2
        $out.message = '清理已下载模型和缓存时遇到链接、权限或路径问题，已安全跳过并保留文件：' + $_.Exception.Message
    }
    return [pscustomobject]$out
}

function Get-OpenVtsFileSha256 {
    param([Parameter(Mandatory = $true)][string]$Path)
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $stream = $null
    try {
        $stream = [System.IO.File]::Open($Path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
        $bytes = $sha.ComputeHash($stream)
        return ([System.BitConverter]::ToString($bytes)).Replace('-', '').ToLowerInvariant()
    } finally {
        if ($null -ne $stream) { $stream.Dispose() }
        $sha.Dispose()
    }
}

function Test-OpenVtsManifestRelativePath {
    param([string]$Rel)
    if ([string]::IsNullOrWhiteSpace($Rel)) { return '' }
    $norm = $Rel.Replace('\', '/').Trim('/')
    if ([string]::IsNullOrWhiteSpace($norm)) { return '' }
    if ($norm.StartsWith('/') -or $norm.Contains(':')) { return '' }
    $parts = $norm.Split('/')
    foreach ($part in $parts) {
        if ($part -eq '' -or $part -eq '.' -or $part -eq '..') { return '' }
    }
    if ($parts.Count -eq 1 -and $parts[0].ToLowerInvariant() -eq 'openvts-live.exe') {
        return 'OpenVTS-Live.exe'
    }
    if (@('runtime', 'skills') -notcontains $parts[0].ToLowerInvariant()) { return '' }
    return $parts -join '/'
}

function Get-OpenVtsMergeTargetPath {
    param(
        [Parameter(Mandatory = $true)][string]$InstallRoot,
        [Parameter(Mandatory = $true)][string]$Rel
    )
    $norm = Test-OpenVtsManifestRelativePath -Rel $Rel
    if ([string]::IsNullOrWhiteSpace($norm)) { throw "非法相对路径：$Rel" }
    $rootFull = [System.IO.Path]::GetFullPath($InstallRoot).TrimEnd('\', '/')
    $full = [System.IO.Path]::GetFullPath((Join-Path $rootFull ($norm.Replace('/', '\'))))
    $sep = [System.IO.Path]::DirectorySeparatorChar
    if (-not $full.StartsWith($rootFull + $sep, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "路径越界：$Rel"
    }
    Assert-OpenVtsNoReparseAncestors -Path $full -Purpose '升级合并'
    return $full
}

function Read-OpenVtsReleaseFileManifest {
    param([Parameter(Mandatory = $true)][string]$Path)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $null }
    if (Test-OpenVtsReparsePoint -Path $Path) { return $null }
    try {
        $json = Get-Content -LiteralPath $Path -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
    } catch { return $null }
    if ($null -eq $json -or $null -eq $json.files) { return $null }
    $map = @{}
    foreach ($prop in $json.files.PSObject.Properties) {
        $rel = Test-OpenVtsManifestRelativePath -Rel ([string]$prop.Name)
        if ([string]::IsNullOrWhiteSpace($rel)) { return $null }
        $meta = $prop.Value
        try {
            $size = [int64]$meta.size
            $sha = [string]$meta.sha256
        } catch { return $null }
        if ($size -lt 0 -or $sha -notmatch '^[0-9a-fA-F]{64}$') { return $null }
        $map[$rel.ToLowerInvariant()] = [pscustomobject]@{
            rel = $rel; size = $size; sha = $sha.ToLowerInvariant()
        }
    }
    if ($map.Count -eq 0) { return $null }
    return $map
}

function Get-OpenVtsManifestMapFromTree {
    param([Parameter(Mandatory = $true)][string]$Root)
    $rootFull = [System.IO.Path]::GetFullPath($Root).TrimEnd('\', '/').Replace('\', '/')
    $map = @{}
    $entryExe = Join-Path $rootFull 'OpenVTS-Live.exe'
    if ((Test-Path -LiteralPath $entryExe -PathType Leaf) -and -not (Test-OpenVtsReparsePoint -Path $entryExe)) {
        $entryItem = Get-Item -LiteralPath $entryExe -Force
        $map['openvts-live.exe'] = [pscustomobject]@{
            rel = 'OpenVTS-Live.exe'
            size = [int64]$entryItem.Length
            sha = (Get-OpenVtsFileSha256 -Path $entryExe)
        }
    }
    foreach ($top in @('runtime', 'skills')) {
        $base = Join-Path $rootFull $top
        if (-not (Test-Path -LiteralPath $base -PathType Container)) { continue }
        $stack = New-Object System.Collections.Generic.Stack[string]
        $stack.Push($base)
        while ($stack.Count -gt 0) {
            $current = $stack.Pop()
            foreach ($entry in @(Get-ChildItem -LiteralPath $current -Force -ErrorAction Stop)) {
                if (Test-OpenVtsReparsePoint -Path $entry.FullName) { continue }
                if ($entry.PSIsContainer) { $stack.Push($entry.FullName); continue }
                $rel = $entry.FullName.Substring($rootFull.Length).TrimStart('\', '/').Replace('\', '/')
                if ($rel.ToLowerInvariant() -eq 'runtime/app/release_files.json') { continue }
                $lower = $entry.Name.ToLowerInvariant()
                if ($lower.EndsWith('.tmp') -or $lower.EndsWith('.part')) { continue }
                $map[$rel.ToLowerInvariant()] = [pscustomobject]@{
                    rel = $rel
                    size = [int64]$entry.Length
                    sha = (Get-OpenVtsFileSha256 -Path $entry.FullName)
                }
            }
        }
    }
    return $map
}

function Write-OpenVtsReleaseFileManifest {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][hashtable]$Map,
        [string]$Version = ''
    )
    $files = [ordered]@{}
    foreach ($key in @($Map.Keys | Sort-Object)) {
        $entry = $Map[$key]
        $files[$entry.rel] = [ordered]@{ size = [int64]$entry.size; sha256 = [string]$entry.sha }
    }
    $payload = [ordered]@{ schema = 1; name = 'OpenVTS-Live'; version = $Version; files = $files }
    $parent = Split-Path -Parent $Path
    if (-not (Test-Path -LiteralPath $parent -PathType Container)) {
        Assert-OpenVtsNoReparseAncestors -Path $parent -Purpose '写入升级文件清单'
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    Assert-OpenVtsNoReparseAncestors -Path $Path -Purpose '写入升级文件清单'
    $tmp = $Path + '.tmp.' + [Guid]::NewGuid().ToString('N')
    try {
        [System.IO.File]::WriteAllText($tmp, ($payload | ConvertTo-Json -Depth 6), (New-Object System.Text.UTF8Encoding($false)))
        Move-Item -LiteralPath $tmp -Destination $Path -Force -ErrorAction Stop
    } finally {
        if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue }
    }
}

function Remove-OpenVtsEmptyDirectoriesSafe {
    param(
        [Parameter(Mandatory = $true)][string]$Root,
        [Parameter(Mandatory = $true)][string]$AllowedRoot
    )
    $removed = 0
    if (-not (Test-Path -LiteralPath $Root -PathType Container)) { return 0 }
    $rootFull = [System.IO.Path]::GetFullPath($Root).TrimEnd('\', '/')
    $allowedFull = [System.IO.Path]::GetFullPath($AllowedRoot).TrimEnd('\', '/')
    $sep = [System.IO.Path]::DirectorySeparatorChar
    if (-not $rootFull.StartsWith($allowedFull + $sep, [System.StringComparison]::OrdinalIgnoreCase)) { return 0 }
    if (Test-OpenVtsReparsePoint -Path $rootFull) { return 0 }
    $stack = New-Object System.Collections.Generic.Stack[string]
    $dirs = New-Object System.Collections.Generic.List[string]
    $stack.Push($rootFull)
    while ($stack.Count -gt 0) {
        $current = $stack.Pop()
        $dirs.Add($current)
        foreach ($entry in @(Get-ChildItem -LiteralPath $current -Force -ErrorAction SilentlyContinue)) {
            if ($entry.PSIsContainer -and -not (Test-OpenVtsReparsePoint -Path $entry.FullName)) {
                $stack.Push($entry.FullName)
            }
        }
    }
    foreach ($dir in @($dirs | Sort-Object { $_.Length } -Descending)) {
        if ($dir.Length -le $allowedFull.Length) { continue }
        if (Test-OpenVtsReparsePoint -Path $dir) { continue }
        try {
            if ((Test-Path -LiteralPath $dir -PathType Container) -and
                -not (Get-ChildItem -LiteralPath $dir -Force -ErrorAction SilentlyContinue | Select-Object -First 1)) {
                [System.IO.Directory]::Delete($dir, $false)
                $removed += 1
            }
        } catch { }
    }
    return $removed
}

function Get-OpenVtsRelativePath {
    param(
        [Parameter(Mandatory = $true)][string]$RootFull,
        [Parameter(Mandatory = $true)][string]$PathFull
    )
    $rootNorm = [System.IO.Path]::GetFullPath($RootFull).TrimEnd('\', '/')
    $pathNorm = [System.IO.Path]::GetFullPath($PathFull)
    $sep = [System.IO.Path]::DirectorySeparatorChar
    if (-not $pathNorm.StartsWith($rootNorm + $sep, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "路径越界：$PathFull"
    }
    return $pathNorm.Substring($rootNorm.Length + 1).Replace('\', '/')
}

function Test-OpenVtsPathUnderRoots {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [object]$Roots
    )
    if ($null -eq $Roots) { return $false }
    $sep = [System.IO.Path]::DirectorySeparatorChar
    foreach ($root in @($Roots)) {
        if ([string]::IsNullOrWhiteSpace([string]$root)) { continue }
        $rootFull = [System.IO.Path]::GetFullPath([string]$root).TrimEnd('\', '/')
        if ($Path.StartsWith($rootFull + $sep, [System.StringComparison]::OrdinalIgnoreCase)) { return $true }
    }
    return $false
}

function Test-OpenVtsLegacyProgramEntryEvidence {
    param([Parameter(Mandatory = $true)][string]$InstallRoot)
    $rootFull = [System.IO.Path]::GetFullPath($InstallRoot).TrimEnd('\', '/')
    foreach ($rel in @('runtime\app\release_manifest.json', 'runtime\app\launch_app.py', 'runtime\app\storage_common.ps1')) {
        $candidate = Join-Path $rootFull $rel
        if ((Test-Path -LiteralPath $candidate -PathType Leaf) -and -not (Test-OpenVtsReparsePoint -Path $candidate)) {
            return $true
        }
    }
    return $false
}

function Set-OpenVtsUpgradeFileVerified {
    param(
        [Parameter(Mandatory = $true)][string]$SourcePath,
        [Parameter(Mandatory = $true)][string]$DestinationPath,
        [Parameter(Mandatory = $true)][string]$ExpectedSha256,
        [Parameter(Mandatory = $true)][int64]$ExpectedSize
    )
    Assert-OpenVtsNoReparseAncestors -Path $DestinationPath -Purpose '写入升级文件'
    if (Test-Path -LiteralPath $DestinationPath -PathType Container) {
        throw "升级冲突：目标位置是目录，无法写入文件：$DestinationPath"
    }
    $parent = Split-Path -Parent $DestinationPath
    $staged = Join-Path $parent ('.openvts-upgrade-stage-' + [Guid]::NewGuid().ToString('N'))
    $rollback = Join-Path $parent ('.openvts-upgrade-rollback-' + [Guid]::NewGuid().ToString('N'))
    try {
        [System.IO.File]::Copy($SourcePath, $staged, $true)
        $stagedItem = Get-Item -LiteralPath $staged -Force
        if ([int64]$stagedItem.Length -ne $ExpectedSize -or (Get-OpenVtsFileSha256 -Path $staged) -ne $ExpectedSha256) {
            throw "暂存文件校验失败：$DestinationPath"
        }
        if (Test-Path -LiteralPath $DestinationPath -PathType Leaf) {
            $replaced = $false
            try {
                [System.IO.File]::Replace($staged, $DestinationPath, $rollback)
                $replaced = $true
                $placed = Get-Item -LiteralPath $DestinationPath -Force
                if ([int64]$placed.Length -ne $ExpectedSize -or (Get-OpenVtsFileSha256 -Path $DestinationPath) -ne $ExpectedSha256) {
                    throw "替换后文件校验失败：$DestinationPath"
                }
            } catch {
                if ($replaced -and (Test-Path -LiteralPath $rollback -PathType Leaf)) {
                    try {
                        if (Test-Path -LiteralPath $DestinationPath -PathType Leaf) {
                            [System.IO.File]::Delete($DestinationPath)
                        }
                        [System.IO.File]::Move($rollback, $DestinationPath)
                    } catch { }
                }
                throw
            }
            if (Test-Path -LiteralPath $rollback -PathType Leaf) {
                Remove-Item -LiteralPath $rollback -Force -ErrorAction Stop
            }
        } else {
            [System.IO.File]::Move($staged, $DestinationPath)
        }
    } finally {
        if (Test-Path -LiteralPath $staged -PathType Leaf) {
            Remove-Item -LiteralPath $staged -Force -ErrorAction SilentlyContinue
        }
        if (Test-Path -LiteralPath $rollback -PathType Leaf) {
            if (-not (Test-Path -LiteralPath $DestinationPath -PathType Leaf)) {
                try { [System.IO.File]::Move($rollback, $DestinationPath) } catch { }
            } else {
                Remove-Item -LiteralPath $rollback -Force -ErrorAction SilentlyContinue
            }
        }
    }
}

function Write-OpenVtsUpgradeRestoreFile {
    param(
        [Parameter(Mandatory = $true)][string]$BackupDir,
        [Parameter(Mandatory = $true)][string]$InstallRoot,
        [object]$BackupList,
        [string]$Note = ''
    )
    $restore = @(
        'OpenVTS-Live 升级备份',
        ('原安装位置：' + $InstallRoot),
        ('备份根目录：' + $BackupDir),
        '',
        '以下原文件/目录因与新版冲突或来自旧版清单而保留，可按对应关系复制回原位置恢复：'
    )
    if ($null -ne $BackupList) {
        foreach ($rel in @($BackupList | Sort-Object)) {
            if ([string]::IsNullOrWhiteSpace([string]$rel)) { continue }
            $restore += ('  ' + $rel + '  ->  files\' + $rel.Replace('/', '\'))
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($Note)) {
        $restore += @('', $Note)
    }
    $restorePath = Join-Path $BackupDir 'RESTORE.txt'
    Assert-OpenVtsNoReparseAncestors -Path $restorePath -Purpose '写入升级恢复说明'
    [System.IO.File]::WriteAllLines($restorePath, $restore, (New-Object System.Text.UTF8Encoding($false)))
}

function Invoke-OpenVtsUpgradeMerge {
    param(
        [Parameter(Mandatory = $true)][string]$InstallRoot,
        [Parameter(Mandatory = $true)][string]$SourceRoot,
        [string]$FlagFile = ''
    )
    $failureContext = ''
    $backupDir = ''
    $backupList = New-Object System.Collections.Generic.List[string]
    try {
        $failureContext = '清理旧备份标记'
        if (-not [string]::IsNullOrWhiteSpace($FlagFile)) {
            Remove-Item -LiteralPath $FlagFile -Force -ErrorAction SilentlyContinue
        }
        $failureContext = '校验升级包与目标根路径'
        $installFull = [System.IO.Path]::GetFullPath($InstallRoot).TrimEnd('\', '/')
        $sourceFull = [System.IO.Path]::GetFullPath($SourceRoot).TrimEnd('\', '/')
        if ($installFull.Length -le 3 -or $sourceFull.Length -le 3) { throw '安装目录路径不安全' }
        Assert-OpenVtsNoReparseAncestors -Path $installFull -Purpose '升级安装'
        Assert-OpenVtsNoReparseAncestors -Path $sourceFull -Purpose '读取升级暂存' 
        if (-not (Test-Path -LiteralPath $sourceFull -PathType Container)) { throw '升级暂存目录不存在' }

        $sourceManifest = Join-Path $sourceFull 'runtime\app\release_files.json'
        $newMap = Read-OpenVtsReleaseFileManifest -Path $sourceManifest
        if ($null -eq $newMap) {
            $newMap = Get-OpenVtsManifestMapFromTree -Root $sourceFull
        }
        if ($null -eq $newMap -or $newMap.Count -eq 0) { throw '升级包缺少可合并的文件' }
        $oldMap = Read-OpenVtsReleaseFileManifest -Path (Join-Path $installFull 'runtime\app\release_files.json')

        $exeKey = 'openvts-live.exe'
        $srcExe = Join-Path $sourceFull 'OpenVTS-Live.exe'
        $dstExe = Join-Path $installFull 'OpenVTS-Live.exe'
        $sourceExeExists = Test-Path -LiteralPath $srcExe -PathType Leaf
        $srcExeSha = ''
        $srcExeSize = [int64]0
        $failureContext = '校验升级包入口'
        if ($sourceExeExists) {
            Assert-OpenVtsNoReparseAncestors -Path $srcExe -Purpose '校验升级包入口'
            $srcExeItem = Get-Item -LiteralPath $srcExe -Force
            $srcExeSize = [int64]$srcExeItem.Length
            $srcExeSha = Get-OpenVtsFileSha256 -Path $srcExe
            if ($newMap.ContainsKey($exeKey)) {
                $entry = $newMap[$exeKey]
                if ($srcExeSize -ne [int64]$entry.size -or $srcExeSha -ne $entry.sha) {
                    throw "升级包入口文件校验失败：$($entry.rel)"
                }
            } else {
                $newMap[$exeKey] = [pscustomobject]@{
                    rel = 'OpenVTS-Live.exe'
                    size = $srcExeSize
                    sha = $srcExeSha
                }
            }
        }

        $failureContext = '校验升级包文件'
        foreach ($entry in $newMap.Values) {
            $src = Join-Path $sourceFull ($entry.rel.Replace('/', '\'))
            Assert-OpenVtsNoReparseAncestors -Path $src -Purpose '校验升级包文件'
            if (-not (Test-Path -LiteralPath $src -PathType Leaf)) { throw "升级包缺少文件：$($entry.rel)" }
            $item = Get-Item -LiteralPath $src -Force
            if ([int64]$item.Length -ne [int64]$entry.size) { throw "升级包文件大小不符：$($entry.rel)" }
            [void](Get-OpenVtsMergeTargetPath -InstallRoot $installFull -Rel $entry.rel)
        }
        if ($null -ne $oldMap) {
            foreach ($entry in $oldMap.Values) {
                [void](Get-OpenVtsMergeTargetPath -InstallRoot $installFull -Rel $entry.rel)
            }
        }
        foreach ($preflight in @('runtime', 'skills', 'data', 'data\runtime')) {
            $p = Join-Path $installFull $preflight
            if (Test-Path -LiteralPath $p) {
                Assert-OpenVtsNoReparseAncestors -Path $p -Purpose '升级目标检查'
            }
        }

        $copyPlan = New-Object System.Collections.Generic.List[object]
        $deletePlan = New-Object System.Collections.Generic.List[object]
        $backupPlan = New-Object System.Collections.Generic.List[object]
        $backupSeen = @{}
        $blockingFiles = @{}
        $dirMoveRoots = New-Object System.Collections.Generic.List[string]

        $failureContext = '预检升级目标'
        foreach ($key in @($newMap.Keys | Sort-Object)) {
            if ($key -eq $exeKey) { continue }
            $entry = $newMap[$key]
            $dst = Get-OpenVtsMergeTargetPath -InstallRoot $installFull -Rel $entry.rel
            $src = Join-Path $sourceFull ($entry.rel.Replace('/', '\'))

            $ancestor = Split-Path -Parent $dst
            while (-not [string]::IsNullOrWhiteSpace($ancestor) -and $ancestor.Length -gt $installFull.Length) {
                if (Test-Path -LiteralPath $ancestor) {
                    if (Test-OpenVtsReparsePoint -Path $ancestor) {
                        throw "升级冲突：新版需要目录，但目标上级路径包含链接或目录联接点：$ancestor。尚未修改任何文件，请检查该路径后重试。"
                    }
                    if (-not (Test-Path -LiteralPath $ancestor -PathType Container)) {
                        $blockRel = Test-OpenVtsManifestRelativePath -Rel (Get-OpenVtsRelativePath -RootFull $installFull -PathFull $ancestor)
                        if ([string]::IsNullOrWhiteSpace($blockRel)) {
                            throw "升级冲突：新版需要目录，但目标同名路径不是普通目录：$ancestor。尚未修改任何文件，请人工处理该路径后重试。"
                        }
                        $bKey = $ancestor.ToLowerInvariant()
                        if (-not $blockingFiles.ContainsKey($bKey)) {
                            $blockingFiles[$bKey] = [pscustomobject]@{
                                target = $ancestor
                                rel = $blockRel
                                sha = (Get-OpenVtsFileSha256 -Path $ancestor)
                            }
                        }
                    }
                }
                $nextAncestor = Split-Path -Parent $ancestor
                if ([string]::IsNullOrWhiteSpace($nextAncestor) -or $nextAncestor -eq $ancestor) { break }
                $ancestor = $nextAncestor
            }

            if (-not (Test-Path -LiteralPath $dst)) {
                $copyPlan.Add([pscustomobject]@{
                    rel = $entry.rel; src = $src; dst = $dst; sha = [string]$entry.sha; size = [int64]$entry.size
                })
                continue
            }
            if (Test-OpenVtsReparsePoint -Path $dst) { throw "目标路径是链接：$($entry.rel)" }
            if (Test-Path -LiteralPath $dst -PathType Container) {
                if (-not $backupSeen.ContainsKey($dst.ToLowerInvariant())) {
                    $backupSeen[$dst.ToLowerInvariant()] = $true
                    $dirMoveRoots.Add($dst)
                    $backupPlan.Add([pscustomobject]@{ target = $dst; rel = $entry.rel; kind = 'dir'; sha = '' })
                }
                $copyPlan.Add([pscustomobject]@{
                    rel = $entry.rel; src = $src; dst = $dst; sha = [string]$entry.sha; size = [int64]$entry.size
                })
                continue
            }
            $st = Get-Item -LiteralPath $dst -Force
            $tSize = [int64]$st.Length
            $tHash = $null
            $same = $false
            $oldOfficial = $false
            $oldEntry = $null
            if ($null -ne $oldMap -and $oldMap.ContainsKey($key)) { $oldEntry = $oldMap[$key] }
            if ($tSize -eq [int64]$entry.size) {
                $tHash = Get-OpenVtsFileSha256 -Path $dst
                if ($tHash -eq $entry.sha) { $same = $true }
            }
            if ($null -ne $oldEntry -and $tSize -eq [int64]$oldEntry.size) {
                if ($null -eq $tHash) { $tHash = Get-OpenVtsFileSha256 -Path $dst }
                if ($tHash -eq $oldEntry.sha) { $oldOfficial = $true }
            }
            if ($same) { continue }
            $isUserConflict = $false
            if ($null -ne $oldMap) {
                if ($null -eq $oldEntry -or -not $oldOfficial) { $isUserConflict = $true }
            }
            if ($isUserConflict -and -not $backupSeen.ContainsKey($dst.ToLowerInvariant())) {
                if ($null -eq $tHash) { $tHash = Get-OpenVtsFileSha256 -Path $dst }
                $backupSeen[$dst.ToLowerInvariant()] = $true
                $backupPlan.Add([pscustomobject]@{ target = $dst; rel = $entry.rel; kind = 'file'; sha = $tHash })
            }
            $copyPlan.Add([pscustomobject]@{
                rel = $entry.rel; src = $src; dst = $dst; sha = [string]$entry.sha; size = [int64]$entry.size
            })
        }

        foreach ($bKey in @($blockingFiles.Keys | Sort-Object)) {
            $bf = $blockingFiles[$bKey]
            if ($backupSeen.ContainsKey($bKey)) { continue }
            $backupSeen[$bKey] = $true
            $backupPlan.Add([pscustomobject]@{ target = $bf.target; rel = $bf.rel; kind = 'movefile'; sha = $bf.sha })
        }

        $failureContext = '预检升级入口'
        $exeCopyNeeded = $false
        Assert-OpenVtsNoReparseAncestors -Path $dstExe -Purpose '检查升级入口'
        if ($sourceExeExists) {
            if (Test-Path -LiteralPath $dstExe -PathType Container) {
                $dstExeKey = $dstExe.ToLowerInvariant()
                if (-not $backupSeen.ContainsKey($dstExeKey)) {
                    $backupSeen[$dstExeKey] = $true
                    $backupPlan.Add([pscustomobject]@{ target = $dstExe; rel = 'OpenVTS-Live.exe'; kind = 'dir'; sha = '' })
                }
                $exeCopyNeeded = $true
            } elseif (Test-Path -LiteralPath $dstExe -PathType Leaf) {
                $dstExeSha = Get-OpenVtsFileSha256 -Path $dstExe
                if ($srcExeSha -ne $dstExeSha) {
                    $exeCopyNeeded = $true
                    $oldExeEntry = $null
                    if ($null -ne $oldMap -and $oldMap.ContainsKey($exeKey)) { $oldExeEntry = $oldMap[$exeKey] }
                    $officialOldExe = $false
                    if ($null -ne $oldExeEntry) {
                        if ($oldExeEntry.sha -eq $dstExeSha) { $officialOldExe = $true }
                    } elseif (($null -ne $oldMap) -or (Test-OpenVtsLegacyProgramEntryEvidence -InstallRoot $installFull)) {
                        $officialOldExe = $true
                    }
                    if (-not $officialOldExe) {
                        $dstExeKey = $dstExe.ToLowerInvariant()
                        if (-not $backupSeen.ContainsKey($dstExeKey)) {
                            $backupSeen[$dstExeKey] = $true
                            $backupPlan.Add([pscustomobject]@{ target = $dstExe; rel = 'OpenVTS-Live.exe'; kind = 'file'; sha = $dstExeSha })
                        }
                    }
                }
            } elseif (Test-Path -LiteralPath $dstExe) {
                throw "升级冲突：目标入口路径既非普通文件也非目录：$dstExe"
            } else {
                $exeCopyNeeded = $true
            }
        }

        if ($null -ne $oldMap) {
            foreach ($key in @($oldMap.Keys | Sort-Object)) {
                if ($newMap.ContainsKey($key)) { continue }
                if ($key -eq $exeKey) { continue }
                $oldEntry = $oldMap[$key]
                $dst = Get-OpenVtsMergeTargetPath -InstallRoot $installFull -Rel $oldEntry.rel
                if (Test-OpenVtsPathUnderRoots -Path $dst -Roots $dirMoveRoots) { continue }
                if (-not (Test-Path -LiteralPath $dst -PathType Leaf)) { continue }
                if (Test-OpenVtsReparsePoint -Path $dst) { throw "目标路径是链接：$($oldEntry.rel)" }
                $st = Get-Item -LiteralPath $dst -Force
                $sameOld = $false
                $staleHash = $null
                if ([int64]$st.Length -eq [int64]$oldEntry.size) {
                    $staleHash = Get-OpenVtsFileSha256 -Path $dst
                    if ($staleHash -eq $oldEntry.sha) { $sameOld = $true }
                }
                if (-not $sameOld -and -not $backupSeen.ContainsKey($dst.ToLowerInvariant())) {
                    if ($null -eq $staleHash) { $staleHash = Get-OpenVtsFileSha256 -Path $dst }
                    $backupSeen[$dst.ToLowerInvariant()] = $true
                    $backupPlan.Add([pscustomobject]@{ target = $dst; rel = $oldEntry.rel; kind = 'file'; sha = $staleHash })
                }
                $deletePlan.Add([pscustomobject]@{ dst = $dst; rel = $oldEntry.rel })
            }
        }

        $wheelDir = Join-Path $installFull 'runtime\app'
        if (Test-Path -LiteralPath $wheelDir -PathType Container) {
            Assert-OpenVtsNoReparseAncestors -Path $wheelDir -Purpose '检查旧应用安装包'
            foreach ($wheel in @(Get-ChildItem -LiteralPath $wheelDir -File -Force -ErrorAction SilentlyContinue | Where-Object { $_.Name -like 'openvts_live-*.whl' })) {
                $rel = 'runtime/app/' + $wheel.Name
                $key = $rel.ToLowerInvariant()
                if ($newMap.ContainsKey($key)) { continue }
                if (Test-OpenVtsReparsePoint -Path $wheel.FullName) { throw "旧应用安装包是链接：$rel" }
                $st = Get-Item -LiteralPath $wheel.FullName -Force
                $oldWheelEntry = $null
                if ($null -ne $oldMap -and $oldMap.ContainsKey($key)) { $oldWheelEntry = $oldMap[$key] }
                $sameOld = $false
                $staleHash = $null
                if ($null -ne $oldWheelEntry) {
                    if ([int64]$st.Length -eq [int64]$oldWheelEntry.size) {
                        $staleHash = Get-OpenVtsFileSha256 -Path $wheel.FullName
                        if ($staleHash -eq $oldWheelEntry.sha) { $sameOld = $true }
                    }
                }
                if ($null -ne $oldWheelEntry -and -not $sameOld -and -not $backupSeen.ContainsKey($wheel.FullName.ToLowerInvariant())) {
                    if ($null -eq $staleHash) { $staleHash = Get-OpenVtsFileSha256 -Path $wheel.FullName }
                    $backupSeen[$wheel.FullName.ToLowerInvariant()] = $true
                    $backupPlan.Add([pscustomobject]@{ target = $wheel.FullName; rel = $rel; kind = 'file'; sha = $staleHash })
                }
                $deletePlan.Add([pscustomobject]@{ dst = $wheel.FullName; rel = $rel })
            }
        }

        if ($backupPlan.Count -gt 0) {
            $failureContext = '创建升级备份目录'
            $backupBase = Join-Path $installFull 'data\runtime\upgrade-backups'
            Assert-OpenVtsNoReparseAncestors -Path $backupBase -Purpose '创建升级备份目录'
            if (-not (Test-Path -LiteralPath (Join-Path $installFull 'data'))) {
                New-Item -ItemType Directory -Force -Path (Join-Path $installFull 'data') | Out-Null
            }
            if (-not (Test-Path -LiteralPath (Join-Path $installFull 'data\runtime'))) {
                New-Item -ItemType Directory -Force -Path (Join-Path $installFull 'data\runtime') | Out-Null
            }
            New-Item -ItemType Directory -Force -Path $backupBase | Out-Null
            $stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMdd-HHmmss')
            $backupDir = Join-Path $backupBase ('upgrade-' + $stamp + '-' + [Guid]::NewGuid().ToString('N').Substring(0, 8))
            Assert-OpenVtsNoReparseAncestors -Path $backupDir -Purpose '创建升级备份目录'
            New-Item -ItemType Directory -Path (Join-Path $backupDir 'files') -Force | Out-Null
            foreach ($bp in $backupPlan) {
                $failureContext = '备份冲突文件：' + $bp.rel
                $dst = Join-Path $backupDir ('files\' + $bp.rel.Replace('/', '\'))
                $parent = Split-Path -Parent $dst
                if (-not (Test-Path -LiteralPath $parent -PathType Container)) {
                    Assert-OpenVtsNoReparseAncestors -Path $parent -Purpose '创建升级备份目录'
                    New-Item -ItemType Directory -Force -Path $parent | Out-Null
                }
                Assert-OpenVtsNoReparseAncestors -Path $dst -Purpose '写入升级备份'
                if (-not (Test-Path -LiteralPath $bp.target)) {
                    throw "待备份冲突路径不存在：$($bp.rel)"
                }
                if (Test-OpenVtsReparsePoint -Path $bp.target) {
                    throw "待备份冲突路径是链接或目录联接点：$($bp.rel)"
                }
                if ($bp.kind -eq 'dir' -or $bp.kind -eq 'movefile') {
                    Move-Item -LiteralPath $bp.target -Destination $dst -Force -ErrorAction Stop
                    $backupList.Add($bp.rel)
                    Write-OpenVtsUpgradeRestoreFile -BackupDir $backupDir -InstallRoot $installFull -BackupList $backupList
                    if ($bp.kind -eq 'dir') {
                        if (-not (Test-Path -LiteralPath $dst -PathType Container) -or (Test-Path -LiteralPath $bp.target)) {
                            throw "冲突目录备份校验失败：$($bp.rel)"
                        }
                    } else {
                        if (-not (Test-Path -LiteralPath $dst -PathType Leaf) -or (Test-Path -LiteralPath $bp.target)) {
                            throw "冲突文件备份校验失败：$($bp.rel)"
                        }
                        if ((Get-OpenVtsFileSha256 -Path $dst) -ne $bp.sha) {
                            throw "冲突文件备份摘要不符：$($bp.rel)"
                        }
                    }
                } else {
                    if (-not (Test-Path -LiteralPath $bp.target -PathType Leaf)) {
                        throw "待备份冲突文件不存在：$($bp.rel)"
                    }
                    Copy-Item -LiteralPath $bp.target -Destination $dst -Force -ErrorAction Stop
                    $backupList.Add($bp.rel)
                    Write-OpenVtsUpgradeRestoreFile -BackupDir $backupDir -InstallRoot $installFull -BackupList $backupList
                    if (-not (Test-Path -LiteralPath $dst -PathType Leaf)) {
                        throw "冲突文件备份未落盘：$($bp.rel)"
                    }
                    if ((Get-OpenVtsFileSha256 -Path $dst) -ne $bp.sha) {
                        throw "冲突文件备份摘要不符：$($bp.rel)"
                    }
                }
            }
            $failureContext = '写入升级备份标记'
            if (-not [string]::IsNullOrWhiteSpace($FlagFile)) {
                Assert-OpenVtsNoReparseAncestors -Path $FlagFile -Purpose '写入升级备份标记'
                [System.IO.File]::WriteAllText($FlagFile, '1', (New-Object System.Text.UTF8Encoding($false)))
            }
        }

        foreach ($cp in @($copyPlan | Sort-Object rel)) {
            $failureContext = '替换文件：' + $cp.rel
            $dst = $cp.dst
            Assert-OpenVtsNoReparseAncestors -Path $dst -Purpose '复制升级文件'
            $parent = Split-Path -Parent $dst
            if (Test-Path -LiteralPath $parent -PathType Leaf) {
                $parentRel = Get-OpenVtsRelativePath -RootFull $installFull -PathFull $parent
                throw ("升级冲突：新版需要目录，但目标同名路径是普通文件：{0}。请查看 {1} 中 RESTORE.txt 后重试。" -f $parentRel, (Join-Path $installFull 'data\runtime\upgrade-backups'))
            }
            if (-not (Test-Path -LiteralPath $parent -PathType Container)) {
                Assert-OpenVtsNoReparseAncestors -Path $parent -Purpose '创建升级目录'
                New-Item -ItemType Directory -Force -Path $parent | Out-Null
            }
            if (Test-Path -LiteralPath $dst -PathType Container) {
                throw ("升级冲突：新版需要文件，但目标同名路径是目录：{0}。" -f $cp.rel)
            }
            Assert-OpenVtsNoReparseAncestors -Path $cp.src -Purpose '读取升级文件'
            Set-OpenVtsUpgradeFileVerified -SourcePath $cp.src -DestinationPath $dst -ExpectedSha256 ([string]$cp.sha) -ExpectedSize ([int64]$cp.size)
        }

        if ($sourceExeExists -and $exeCopyNeeded) {
            $failureContext = '更新入口：OpenVTS-Live.exe'
            Assert-OpenVtsNoReparseAncestors -Path $srcExe -Purpose '读取升级入口'
            Assert-OpenVtsNoReparseAncestors -Path $dstExe -Purpose '更新升级入口'
            if (Test-Path -LiteralPath $dstExe -PathType Container) {
                throw '升级冲突：新版需要入口文件，但目标同名路径是目录：OpenVTS-Live.exe'
            }
            Set-OpenVtsUpgradeFileVerified -SourcePath $srcExe -DestinationPath $dstExe -ExpectedSha256 $srcExeSha -ExpectedSize $srcExeSize
        }

        foreach ($dp in @($deletePlan | Sort-Object rel)) {
            $failureContext = '清理旧版文件：' + $dp.rel
            Assert-OpenVtsNoReparseAncestors -Path $dp.dst -Purpose '清理旧版官方文件'
            if (Test-Path -LiteralPath $dp.dst -PathType Leaf) {
                if (Test-OpenVtsReparsePoint -Path $dp.dst) { throw "旧文件是链接：$($dp.rel)" }
                Remove-Item -LiteralPath $dp.dst -Force -ErrorAction Stop
            }
        }

        $failureContext = '写入升级文件清单'
        $manifestPath = Join-Path $installFull 'runtime\app\release_files.json'
        $version = ''
        $releaseManifestPath = Join-Path $sourceFull 'runtime\app\release_manifest.json'
        if (Test-Path -LiteralPath $releaseManifestPath -PathType Leaf) {
            try {
                $rm = Get-Content -LiteralPath $releaseManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
                if ($null -ne $rm -and $null -ne $rm.version) { $version = [string]$rm.version }
            } catch { }
        }
        Write-OpenVtsReleaseFileManifest -Path $manifestPath -Map $newMap -Version $version
        return 0
    } catch {
        $failureMessage = $_.Exception.Message
        try {
            $installFullForLog = [System.IO.Path]::GetFullPath($InstallRoot).TrimEnd('\', '/')
            $errorDir = Join-Path $installFullForLog 'data\runtime\upgrade-backups'
            Assert-OpenVtsNoReparseAncestors -Path $errorDir -Purpose '写入升级错误日志'
            if (-not (Test-Path -LiteralPath $errorDir -PathType Container)) {
                New-Item -ItemType Directory -Force -Path $errorDir | Out-Null
            }
            $stageText = '预检或初始化'
            if (-not [string]::IsNullOrWhiteSpace($failureContext)) { $stageText = $failureContext }
            $logLines = @(
                (Get-Date).ToUniversalTime().ToString('o'),
                ('失败阶段：' + $stageText),
                ('错误：' + $failureMessage),
                ('恢复办法：请查看 ' + $errorDir + ' 内本次升级备份目录的 RESTORE.txt（如有），按其中对应关系复制回原位置；预检阶段失败时目标文件尚未改动。')
            )
            $logPath = Join-Path $errorDir 'upgrade-error.log'
            $logText = ($logLines -join [Environment]::NewLine) + [Environment]::NewLine
            [System.IO.File]::WriteAllText($logPath, $logText, (New-Object System.Text.UTF8Encoding($false)))
            if (-not [string]::IsNullOrWhiteSpace($backupDir) -and (Test-Path -LiteralPath $backupDir -PathType Container)) {
                try {
                    $restoreNote = '升级在完成前中止。请核对上方备份清单；如有已备份文件，可按对应关系复制回原位置恢复。'
                    if (-not [string]::IsNullOrWhiteSpace($failureContext)) {
                        $restoreNote += (' 失败阶段：' + $failureContext)
                    }
                    Write-OpenVtsUpgradeRestoreFile -BackupDir $backupDir -InstallRoot $installFullForLog -BackupList $backupList -Note $restoreNote
                } catch { }
            }
        } catch { }
        Write-Output ('升级合并失败：' + $failureMessage)
        return 1
    }
}

function Invoke-OpenVtsRemoveProgramFiles {
    param([Parameter(Mandatory = $true)][string]$InstallRoot)
    try {
        $installFull = [System.IO.Path]::GetFullPath($InstallRoot).TrimEnd('\', '/')
        if ($installFull.Length -le 3) { return 2 }
        Assert-OpenVtsNoReparseAncestors -Path $installFull -Purpose '卸载程序文件'
        if (-not (Test-Path -LiteralPath $installFull -PathType Container)) { return 0 }
        $manifestPath = Join-Path $installFull 'runtime\app\release_files.json'
        $map = Read-OpenVtsReleaseFileManifest -Path $manifestPath
        if ($null -eq $map) { return 3 }
        $kept = 0
        foreach ($key in @($map.Keys | Sort-Object)) {
            $entry = $map[$key]
            try {
                $dst = Get-OpenVtsMergeTargetPath -InstallRoot $installFull -Rel $entry.rel
            } catch { $kept += 1; continue }
            if (-not (Test-Path -LiteralPath $dst)) { continue }
            if (Test-OpenVtsReparsePoint -Path $dst) { $kept += 1; continue }
            if (Test-Path -LiteralPath $dst -PathType Container) { $kept += 1; continue }
            try {
                $st = Get-Item -LiteralPath $dst -Force
                if ([int64]$st.Length -eq [int64]$entry.size -and ((Get-OpenVtsFileSha256 -Path $dst) -eq $entry.sha)) {
                    Remove-Item -LiteralPath $dst -Force -ErrorAction Stop
                } else {
                    $kept += 1
                }
            } catch { $kept += 1 }
        }
        if (Test-Path -LiteralPath $manifestPath -PathType Leaf) {
            if (-not (Test-OpenVtsReparsePoint -Path $manifestPath)) {
                try { Remove-Item -LiteralPath $manifestPath -Force -ErrorAction Stop } catch { $kept += 1 }
            } else { $kept += 1 }
        }
        foreach ($top in @((Join-Path $installFull 'runtime'), (Join-Path $installFull 'skills'))) {
            [void](Remove-OpenVtsEmptyDirectoriesSafe -Root $top -AllowedRoot $installFull)
            if ((Test-Path -LiteralPath $top -PathType Container) -and -not (Test-OpenVtsReparsePoint -Path $top)) {
                $remaining = @(Get-ChildItem -LiteralPath $top -Recurse -File -Force -ErrorAction SilentlyContinue | Where-Object { -not (Test-OpenVtsReparsePoint -Path $_.FullName) })
                if ($remaining.Count -gt 0) { $kept += 1 }
            }
        }
        if ($kept -gt 0) { return 3 }
        return 0
    } catch {
        Write-Output ('卸载程序清理失败：' + $_.Exception.Message)
        return 1
    }
}

if (-not [string]::IsNullOrWhiteSpace($UpgradeMergeInstallRoot) -and -not [string]::IsNullOrWhiteSpace($UpgradeMergeSourceRoot)) {
    $mergeOutput = @(Invoke-OpenVtsUpgradeMerge -InstallRoot $UpgradeMergeInstallRoot -SourceRoot $UpgradeMergeSourceRoot -FlagFile $UpgradeMergeFlagFile)
    $mergeCode = 1
    if ($mergeOutput.Count -gt 0) { $mergeCode = [int]$mergeOutput[$mergeOutput.Count - 1] }
    exit $mergeCode
}

if (-not [string]::IsNullOrWhiteSpace($UninstallRemoveProgramRoot)) {
    $programOutput = @(Invoke-OpenVtsRemoveProgramFiles -InstallRoot $UninstallRemoveProgramRoot)
    $programCode = 1
    if ($programOutput.Count -gt 0) { $programCode = [int]$programOutput[$programOutput.Count - 1] }
    exit $programCode
}

if (-not [string]::IsNullOrWhiteSpace($UninstallCleanupDataRoot)) {
    $cleanupResult = Invoke-OpenVtsUninstallCleanup -DataRoot $UninstallCleanupDataRoot
    if (-not [string]::IsNullOrWhiteSpace([string]$cleanupResult.message)) {
        Write-Output ([string]$cleanupResult.message)
    }
    exit ([int]$cleanupResult.exitCode)
}
