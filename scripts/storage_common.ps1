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
    [string]$UninstallRemoveProgramRoot = '',
    [string]$UninstallLegacyOpenVtsDir = '',
    [string]$UninstallLegacyRegUninstallString = '',
    [string]$UninstallLegacyRegKey = '',
    [string]$UninstallLegacyAppPathsRegKey = '',
    [string]$UninstallLegacySoftwareRegKey = '',
    [string]$UninstallLegacyDisplayName = '',
    [string]$UninstallLegacyTargetInstallDir = '',
    [string]$UninstallLegacyStageDir = '',
    [string]$UninstallLegacyTxnIndexPath = '',
    [string]$UninstallLegacyRecoverDir = '',
    [switch]$UninstallLegacySkipRegistryCheck,
    [switch]$UninstallLegacySkipProcessKill,
    [switch]$UninstallLegacyVerifyIdentityOnly,
    [switch]$UninstallLegacyVerifyTargetUninstallerOnly,
    [switch]$UninstallLegacyVerifyShortcutsOnly,
    [switch]$InstallPreflight,
    [switch]$UninstallRemoveOwnedShortcutsForInstall,
    [switch]$UninstallRemoveOwnedShortcuts,
    [switch]$UninstallLegacyRecoverOnly,
    [switch]$UninstallLegacyDeferCommit,
    [switch]$UninstallLegacyCommitPending,
    [switch]$UninstallLegacyRequireHandoff,
    [switch]$UninstallLegacyBackupShortcuts
)

function Format-OpenVtsBytes {
    param([long]$Bytes)
    $value = [Math]::Max([double]0, [double]$Bytes)
    if ($value -ge 1073741824) { return ('{0:N2} GB' -f ($value / 1073741824)) }
    if ($value -ge 1048576) { return ('{0:N1} MB' -f ($value / 1048576)) }
    if ($value -ge 1024) { return ('{0:N1} KB' -f ($value / 1024)) }
    return ('{0} B' -f [int64]$value)
}

$script:OpenVtsReparseFlag = [int][System.IO.FileAttributes]::ReparsePoint

function Test-OpenVtsReparsePoint {
    param([string]$Path)
    if ([string]::IsNullOrWhiteSpace($Path)) { return $false }
    try {
        $attrs = [int][System.IO.File]::GetAttributes($Path)
        return (($attrs -band $script:OpenVtsReparseFlag) -ne 0)
    } catch {
        return $false
    }
}

function Read-NakaLiveIniText {
    param([Parameter(Mandatory = $true)][string]$Path)
    $bytes = [System.IO.File]::ReadAllBytes($Path)
    if ($bytes.Length -ge 2 -and $bytes[0] -eq 0xFF -and $bytes[1] -eq 0xFE) {
        return [System.Text.Encoding]::Unicode.GetString($bytes, 2, $bytes.Length - 2)
    }
    if ($bytes.Length -ge 2 -and $bytes[0] -eq 0xFE -and $bytes[1] -eq 0xFF) {
        return [System.Text.Encoding]::BigEndianUnicode.GetString($bytes, 2, $bytes.Length - 2)
    }
    if ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF) {
        return [System.Text.Encoding]::UTF8.GetString($bytes, 3, $bytes.Length - 3)
    }
    try {
        $strictUtf8 = New-Object System.Text.UTF8Encoding($false, $true)
        return $strictUtf8.GetString($bytes)
    } catch {
        return [System.Text.Encoding]::Default.GetString($bytes)
    }
}

$script:OpenVtsCleanAncestorCache = @{}

function Reset-OpenVtsCleanAncestorCache {
    $script:OpenVtsCleanAncestorCache = @{}
}

function Assert-OpenVtsNoReparseAncestors {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [string]$Purpose = '写入',
        [hashtable]$CleanCache = $null
    )
    $cache = if ($null -ne $CleanCache) { $CleanCache } else { $script:OpenVtsCleanAncestorCache }
    $full = [System.IO.Path]::GetFullPath($Path)
    $root = [System.IO.Path]::GetPathRoot($full)
    if ([string]::IsNullOrEmpty($root)) { return }
    $remainder = $full.Substring($root.Length)
    $current = $root
    foreach ($segment in ($remainder -split '[\\/]')) {
        if ([string]::IsNullOrEmpty($segment)) { continue }
        $current = Join-Path $current $segment
        $key = $current.ToLowerInvariant()
        if ($null -ne $cache -and $cache.ContainsKey($key)) { continue }
        if (Test-OpenVtsReparsePoint -Path $current) {
            $avail = Format-OpenVtsBytes -Bytes (Get-OpenVtsAvailableBytes -Path $full)
            throw ("目标位置不可写，无法{0}。目标路径包含符号链接或目录联接点：{1}（目标：{2}）；可用：{3}。为防止写入其他磁盘已停止。" -f $Purpose, $current, $full, $avail)
        }
        if ($null -ne $cache) {
            $cache[$key] = $true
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
        VoiceDepsDir = Join-Path $tts 'deps'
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
    Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
    $env:PYTHONNOUSERSITE = '1'
    $pathSeparator = [System.IO.Path]::PathSeparator
    $isWindowsHost = [System.IO.Path]::DirectorySeparatorChar -eq '\'
    if ($isWindowsHost) {
        $sysRoot = if ($env:SYSTEMROOT) { $env:SYSTEMROOT } elseif ($env:WINDIR) { $env:WINDIR } else { 'C:\Windows' }
        $progFiles = if ($env:ProgramFiles) { $env:ProgramFiles } else { 'C:\Program Files' }
        $minPathEntries = @(
            (Join-Path $sysRoot 'System32'),
            $sysRoot,
            (Join-Path $sysRoot 'System32\Wbem'),
            (Join-Path $sysRoot 'System32\WindowsPowerShell\v1.0')
        )
        $nvsmiDir = Join-Path $progFiles 'NVIDIA Corporation\NVSMI'
        if (Test-Path -LiteralPath $nvsmiDir) {
            $minPathEntries += $nvsmiDir
        }
    } else {
        $minPathEntries = @('/usr/local/bin', '/usr/bin', '/bin')
    }
    $env:PATH = ($minPathEntries -join $pathSeparator)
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
    $env:OPENVTS_VOICE_DEPS_DIR = [string]$Paths.VoiceDepsDir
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
        $paths.TtsRuntimeDir, $paths.VoiceDepsDir, $paths.HfHome, $paths.HfHubCache,
        $paths.NltkDataDir, $paths.SttModelsDir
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
        foreach ($item in $env:OPENVTS_INHERITED_HF_ROOTS.Split([System.IO.Path]::PathSeparator)) { & $addHf $item }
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
    if ($hfRoots.Count -gt 0) { $env:OPENVTS_INHERITED_HF_ROOTS = ($hfRoots -join [System.IO.Path]::PathSeparator) }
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
        foreach ($name in @('.voicelab_ready.json', 'install.log')) {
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
    param(
        [string]$Rel,
        [switch]$AllowLegacyEntryExe
    )
    if ([string]::IsNullOrWhiteSpace($Rel)) { return '' }
    $norm = $Rel.Replace('\', '/').Trim('/')
    if ([string]::IsNullOrWhiteSpace($norm)) { return '' }
    if ($norm.StartsWith('/') -or $norm.Contains(':')) { return '' }
    $parts = $norm.Split('/')
    foreach ($part in $parts) {
        if ($part -eq '' -or $part -eq '.' -or $part -eq '..') { return '' }
    }
    if ($parts.Count -eq 1) {
        $entryLower = $parts[0].ToLowerInvariant()
        if ($entryLower -eq 'nakalive.exe') {
            return 'NakaLive.exe'
        }
        if ($AllowLegacyEntryExe -and $entryLower -eq 'openvts-live.exe') {
            return 'OpenVTS-Live.exe'
        }
        return ''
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
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [switch]$AllowLegacyEntryExe
    )
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $null }
    if (Test-OpenVtsReparsePoint -Path $Path) { return $null }
    try {
        $json = Get-Content -LiteralPath $Path -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
    } catch { return $null }
    if ($null -eq $json -or $null -eq $json.files) { return $null }
    if ($AllowLegacyEntryExe) {
        $mName = ([string]$json.name).Trim()
        if (-not [string]::IsNullOrWhiteSpace($mName) -and $mName -ne 'OpenVTS-Live') {
            return $null
        }
    }
    $map = @{}
    foreach ($prop in $json.files.PSObject.Properties) {
        $rel = Test-OpenVtsManifestRelativePath -Rel ([string]$prop.Name) -AllowLegacyEntryExe:$AllowLegacyEntryExe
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
    $entryExe = Join-Path $rootFull 'NakaLive.exe'
    if ((Test-Path -LiteralPath $entryExe -PathType Leaf) -and -not (Test-OpenVtsReparsePoint -Path $entryExe)) {
        $entryItem = Get-Item -LiteralPath $entryExe -Force
        $map['nakalive.exe'] = [pscustomobject]@{
            rel = 'NakaLive.exe'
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
        [string]$FlagFile = '',
        [string]$ActiveTxnId = ''
    )
    $failureContext = ''
    $backupDir = ''
    $backupList = New-Object System.Collections.Generic.List[string]
    try {
        $failureContext = '检查未决升级事务'
        if (Get-Command -Name 'Test-NakaLiveHasBlockingPendingTxn' -ErrorAction SilentlyContinue) {
            $pendingCheck = Test-NakaLiveHasBlockingPendingTxn -TargetDir $InstallRoot -AllowActiveTxnId $ActiveTxnId
            if ($pendingCheck.blocked) {
                throw $pendingCheck.reason
            }
        }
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

        $exeNames = @('NakaLive.exe')
        $exeKeySet = @{}
        $exePlans = New-Object System.Collections.Generic.List[object]
        $failureContext = '校验升级包入口'
        foreach ($exeName in $exeNames) {
            $exeKey = $exeName.ToLowerInvariant()
            $exeKeySet[$exeKey] = $true
            $srcExe = Join-Path $sourceFull $exeName
            $dstExe = Join-Path $installFull $exeName
            $sourceExeExists = Test-Path -LiteralPath $srcExe -PathType Leaf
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
                        rel = $exeName
                        size = $srcExeSize
                        sha = $srcExeSha
                    }
                }
                $exePlans.Add([pscustomobject]@{
                    name = $exeName; key = $exeKey; src = $srcExe; dst = $dstExe; size = $srcExeSize; sha = $srcExeSha; copyNeeded = $false
                })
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
            if ($exeKeySet.ContainsKey($key)) { continue }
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
        foreach ($ep in $exePlans) {
            Assert-OpenVtsNoReparseAncestors -Path $ep.dst -Purpose '检查升级入口'
            if (Test-Path -LiteralPath $ep.dst -PathType Container) {
                $dstExeKey = $ep.dst.ToLowerInvariant()
                if (-not $backupSeen.ContainsKey($dstExeKey)) {
                    $backupSeen[$dstExeKey] = $true
                    $backupPlan.Add([pscustomobject]@{ target = $ep.dst; rel = $ep.name; kind = 'dir'; sha = '' })
                }
                $ep.copyNeeded = $true
            } elseif (Test-Path -LiteralPath $ep.dst -PathType Leaf) {
                $dstExeSha = Get-OpenVtsFileSha256 -Path $ep.dst
                if ($ep.sha -ne $dstExeSha) {
                    $ep.copyNeeded = $true
                    $oldExeEntry = $null
                    if ($null -ne $oldMap -and $oldMap.ContainsKey($ep.key)) { $oldExeEntry = $oldMap[$ep.key] }
                    $officialOldExe = $false
                    if ($null -ne $oldExeEntry) {
                        if ($oldExeEntry.sha -eq $dstExeSha) { $officialOldExe = $true }
                    } elseif (($null -ne $oldMap) -or (Test-OpenVtsLegacyProgramEntryEvidence -InstallRoot $installFull)) {
                        $officialOldExe = $true
                    }
                    if (-not $officialOldExe) {
                        $dstExeKey = $ep.dst.ToLowerInvariant()
                        if (-not $backupSeen.ContainsKey($dstExeKey)) {
                            $backupSeen[$dstExeKey] = $true
                            $backupPlan.Add([pscustomobject]@{ target = $ep.dst; rel = $ep.name; kind = 'file'; sha = $dstExeSha })
                        }
                    }
                }
            } elseif (Test-Path -LiteralPath $ep.dst) {
                throw "升级冲突：目标入口路径既非普通文件也非目录：$($ep.dst)"
            } else {
                $ep.copyNeeded = $true
            }
        }

        if ($null -ne $oldMap) {
            # 若新版清单不包含 runtime/python/（例如在线 Lite 包），跳过旧清单中的 runtime/python/ 条目，
            # 避免将其加入备份或删除计划而误删现用私有 Python 运行时。
            $newHasRuntimePython = $false
            foreach ($newKey in $newMap.Keys) {
                if (([string]$newKey).StartsWith('runtime/python/', [System.StringComparison]::OrdinalIgnoreCase)) {
                    $newHasRuntimePython = $true
                    break
                }
            }
            foreach ($key in @($oldMap.Keys | Sort-Object)) {
                if ($newMap.ContainsKey($key)) { continue }
                if ($exeKeySet.ContainsKey($key)) { continue }
                if (-not $newHasRuntimePython -and $key.StartsWith('runtime/python/', [System.StringComparison]::OrdinalIgnoreCase)) { continue }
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

        foreach ($ep in $exePlans) {
            if (-not $ep.copyNeeded) { continue }
            $failureContext = '更新入口：' + $ep.name
            Assert-OpenVtsNoReparseAncestors -Path $ep.src -Purpose '读取升级入口'
            Assert-OpenVtsNoReparseAncestors -Path $ep.dst -Purpose '更新升级入口'
            if (Test-Path -LiteralPath $ep.dst -PathType Container) {
                throw ('升级冲突：新版需要入口文件，但目标同名路径是目录：' + $ep.name)
            }
            Set-OpenVtsUpgradeFileVerified -SourcePath $ep.src -DestinationPath $ep.dst -ExpectedSha256 $ep.sha -ExpectedSize $ep.size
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
                $foundNonReparse = $false
                try {
                    foreach ($fPath in [System.IO.Directory]::EnumerateFiles($top, '*', [System.IO.SearchOption]::AllDirectories)) {
                        if (-not (Test-OpenVtsReparsePoint -Path $fPath)) {
                            $foundNonReparse = $true
                            break
                        }
                    }
                } catch {
                    $foundNonReparse = $true
                }
                if ($foundNonReparse) { $kept += 1 }
            }
        }
        if ($kept -gt 0) { return 3 }
        return 0
    } catch {
        Write-Output ('卸载程序清理失败：' + $_.Exception.Message)
        return 1
    }
}

function Write-NakaLiveJsonAtomic {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][object]$Data
    )
    $parent = Split-Path -Parent $Path
    if (-not [string]::IsNullOrWhiteSpace($parent) -and -not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    $tmp = $Path + '.tmp.' + $PID + '.' + [Guid]::NewGuid().ToString('N').Substring(0, 8)
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    $text = $Data | ConvertTo-Json -Depth 10
    $bytes = $utf8NoBom.GetBytes($text)
    $fs = [System.IO.File]::Open($tmp, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
    try {
        $fs.Write($bytes, 0, $bytes.Length)
        $fs.Flush($true)
    } finally {
        $fs.Close()
    }
    Move-Item -LiteralPath $tmp -Destination $Path -Force -ErrorAction Stop
}

function ConvertTo-Win32QuotedArg {
    param([string]$Arg)
    if ($null -eq $Arg) { return '""' }
    $escaped = $Arg -replace '(\\*)"', '$1$1\"'
    $escaped = $escaped -replace '(\\+)$', '$1$1'
    return ('"' + $escaped + '"')
}

function ConvertTo-RegExeHiveKey {
    param([string]$KeyPath)
    if ([string]::IsNullOrWhiteSpace($KeyPath)) { return '' }
    $k = $KeyPath.Trim()
    if ($k -match '^([A-Za-z]+):\\(.*)$') {
        return ($Matches[1].ToUpperInvariant() + '\' + $Matches[2])
    }
    return $k
}

function ConvertTo-PsRegKey {
    param([string]$KeyPath)
    if ([string]::IsNullOrWhiteSpace($KeyPath)) { return '' }
    $k = $KeyPath.Trim()
    if ($k -match '^([A-Za-z]+):\\') { return $k }
    if ($k -match '^([A-Za-z]+)\\(.*)$') {
        return ($Matches[1].ToUpperInvariant() + ':\' + $Matches[2])
    }
    return $k
}

function Get-NakaLiveLegacyRegKeys {
    param(
        [string]$UninstallKey = '',
        [string]$AppPathsKey = '',
        [string]$SoftwareKey = ''
    )
    $uk = if (-not [string]::IsNullOrWhiteSpace($UninstallKey)) { $UninstallKey } elseif (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_LEGACY_UNINST_KEY)) { [string]$env:OPENVTS_LEGACY_UNINST_KEY } else { 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\OpenVTS-Live' }
    $ak = if (-not [string]::IsNullOrWhiteSpace($AppPathsKey)) { $AppPathsKey } elseif (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_LEGACY_APP_PATHS_KEY)) { [string]$env:OPENVTS_LEGACY_APP_PATHS_KEY } else { 'HKCU:\Software\Microsoft\Windows\CurrentVersion\App Paths\OpenVTS-Live.exe' }
    $sk = if (-not [string]::IsNullOrWhiteSpace($SoftwareKey)) { $SoftwareKey } elseif (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_LEGACY_SOFTWARE_KEY)) { [string]$env:OPENVTS_LEGACY_SOFTWARE_KEY } else { 'HKCU:\Software\OpenVTS-Live' }
    return @(
        @{ file = 'uninstall.reg'; psKey = (ConvertTo-PsRegKey $uk); regKey = (ConvertTo-RegExeHiveKey $uk) },
        @{ file = 'app_paths.reg'; psKey = (ConvertTo-PsRegKey $ak); regKey = (ConvertTo-RegExeHiveKey $ak) },
        @{ file = 'software_openvts.reg'; psKey = (ConvertTo-PsRegKey $sk); regKey = (ConvertTo-RegExeHiveKey $sk) }
    )
}

function Get-NakaLiveTxnIndexPath {
    param([string]$ExplicitPath = '')
    if (-not [string]::IsNullOrWhiteSpace($ExplicitPath)) {
        return [System.IO.Path]::GetFullPath($ExplicitPath)
    }
    if (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_TXN_INDEX_PATH)) {
        return [System.IO.Path]::GetFullPath($env:OPENVTS_TXN_INDEX_PATH)
    }
    $localApp = $env:LOCALAPPDATA
    if ([string]::IsNullOrWhiteSpace($localApp)) {
        $localApp = [Environment]::GetFolderPath('LocalApplicationData')
    }
    return [System.IO.Path]::GetFullPath((Join-Path $localApp 'NakaLive\pending_legacy_upgrade.json'))
}

function Get-NakaLivePreserveJournalPath {
    param([Parameter(Mandatory = $true)][string]$LegacyDir)
    $dirFull = [System.IO.Path]::GetFullPath($LegacyDir).TrimEnd('\', '/')
    $parentDir = Split-Path -Parent $dirFull
    return (Join-Path $parentDir '.nakalive-preserve-journal.json')
}

function Get-NakaLiveProcessStartUtc {
    param([int]$ProcessId)
    try {
        $p = Get-Process -Id $ProcessId -ErrorAction Stop
        return $p.StartTime.ToUniversalTime().ToString('o')
    } catch {
        return ''
    }
}

function Test-NakaLiveProcessAlive {
    param(
        [int]$ProcessId = 0,
        [string]$StartUtc = ''
    )
    if ($ProcessId -le 0 -or $ProcessId -eq $PID) { return $false }
    try {
        $p = Get-Process -Id $ProcessId -ErrorAction Stop
        if (-not [string]::IsNullOrWhiteSpace($StartUtc)) {
            $recorded = [DateTimeOffset]::Parse($StartUtc).UtcDateTime
            $actual = $p.StartTime.ToUniversalTime()
            if ([Math]::Abs(($actual - $recorded).TotalSeconds) -gt 5) {
                return $false
            }
        }
        return $true
    } catch {
        return $false
    }
}

function Test-NakaLiveDirFingerprint {
    param([Parameter(Mandatory = $true)][string]$DirFull)
    # Require BOTH a valid OpenVTS-Live manifest marker AND genuine OpenVTS-Live.exe PE identity
    # (prevents accepting reused directories that only contain an orphan launch_app.py / SKILL.md).
    $hasManifestMarker = $false
    $rmPath = Join-Path $DirFull 'runtime\app\release_manifest.json'
    if ((Test-Path -LiteralPath $rmPath -PathType Leaf) -and -not (Test-OpenVtsReparsePoint -Path $rmPath)) {
        try {
            $rm = Get-Content -LiteralPath $rmPath -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
            if ($null -ne $rm -and [string]$rm.name -eq 'OpenVTS-Live') { $hasManifestMarker = $true }
        } catch { }
    }
    if (-not $hasManifestMarker) {
        $rfPath = Join-Path $DirFull 'runtime\app\release_files.json'
        if ((Test-Path -LiteralPath $rfPath -PathType Leaf) -and -not (Test-OpenVtsReparsePoint -Path $rfPath)) {
            try {
                $rf = Get-Content -LiteralPath $rfPath -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
                if ($null -ne $rf -and [string]$rf.name -eq 'OpenVTS-Live') { $hasManifestMarker = $true }
            } catch { }
        }
    }
    if (-not $hasManifestMarker) { return $false }

    $legacyExe = Join-Path $DirFull 'OpenVTS-Live.exe'
    if (-not (Test-Path -LiteralPath $legacyExe -PathType Leaf) -or (Test-OpenVtsReparsePoint -Path $legacyExe)) {
        return $false
    }
    try {
        $vi = [System.Diagnostics.FileVersionInfo]::GetVersionInfo($legacyExe)
        $prod = ([string]$vi.ProductName).Trim()
        $comp = ([string]$vi.CompanyName).Trim()
        if ($prod -match '^OpenVTS-Live(\s|$)' -and $comp.Equals('OpenVTS-Live Contributors', [StringComparison]::OrdinalIgnoreCase)) {
            return $true
        }
    } catch { }
    return $false
}

function Test-NakaLiveUninstallerIdentity {
    param(
        [Parameter(Mandatory = $true)][string]$UninstExe,
        [Parameter(Mandatory = $true)][string]$DirFull
    )
    if (-not (Test-Path -LiteralPath $UninstExe -PathType Leaf)) {
        return @{ ok = $false; reason = ('旧版卸载程序不存在：' + $UninstExe) }
    }
    if (Test-OpenVtsReparsePoint -Path $UninstExe) {
        return @{ ok = $false; reason = ('旧版卸载程序是符号链接或联接点：' + $UninstExe) }
    }
    # Note: release_files.json intentionally excludes uninst.exe (verified on real v0.7.0 & v0.7.7);
    # manifest write/delete boundaries remain strictly unchanged. Verify pure-ASCII PE identity directly:
    # ProductName starts with "OpenVTS-Live" AND CompanyName equals "OpenVTS-Live Contributors".
    # Do NOT require Authenticode signature or non-empty OriginalFilename/InternalName (both real versions are NotSigned & blank).
    try {
        $vi = [System.Diagnostics.FileVersionInfo]::GetVersionInfo($UninstExe)
        $prod = ([string]$vi.ProductName).Trim()
        $comp = ([string]$vi.CompanyName).Trim()
        if ($prod -match '^OpenVTS-Live(\s|$)' -and $comp.Equals('OpenVTS-Live Contributors', [StringComparison]::OrdinalIgnoreCase)) {
            return @{ ok = $true }
        }
        $shown = if ([string]::IsNullOrWhiteSpace($prod)) { '缺少产品版本信息' } else { $prod + ' / ' + $comp }
        return @{ ok = $false; reason = ('旧版 uninst.exe 本身缺少可信 OpenVTS-Live 产品身份（当前：' + $shown + '），疑似被其他程序覆盖或无法确认来源，已安全停止。') }
    } catch {
        return @{ ok = $false; reason = ('无法读取旧版 uninst.exe 版本身份：' + $_.Exception.Message) }
    }
}

function Test-NakaLiveTargetUninstallerSafe {
    param(
        [Parameter(Mandatory = $true)][string]$TargetDir,
        [string]$LegacyDir = ''
    )
    if ([string]::IsNullOrWhiteSpace($TargetDir)) {
        return @{ ok = $false; reason = '目标安装目录为空' }
    }
    try {
        $tFull = [System.IO.Path]::GetFullPath($TargetDir).TrimEnd('\', '/')
        Assert-OpenVtsNoReparseAncestors -Path $tFull -Purpose '检查目标卸载器'
    } catch {
        return @{ ok = $false; reason = ('目标安装目录含符号链接或路径无效：' + $_.Exception.Message) }
    }
    $targetUninst = Join-Path $tFull 'uninst.exe'
    if (-not (Test-Path -LiteralPath $targetUninst)) {
        return @{ ok = $true; kind = 'none'; reason = '' }
    }
    if (Test-OpenVtsReparsePoint -Path $targetUninst) {
        return @{ ok = $false; kind = 'reparse'; reason = ('目标目录已有 uninst.exe 为符号链接或联接点，已拒绝覆盖：' + $targetUninst) }
    }
    if (Test-Path -LiteralPath $targetUninst -PathType Container) {
        return @{ ok = $false; kind = 'dir_conflict'; reason = ('目标目录存在同名 uninst.exe 目录，已拒绝覆盖：' + $targetUninst) }
    }
    $isSameDir = $false
    if (-not [string]::IsNullOrWhiteSpace($LegacyDir)) {
        try {
            $lFull = [System.IO.Path]::GetFullPath($LegacyDir).TrimEnd('\', '/')
            $isSameDir = $tFull.Equals($lFull, [StringComparison]::OrdinalIgnoreCase)
        } catch { }
    }
    try {
        $vi = [System.Diagnostics.FileVersionInfo]::GetVersionInfo($targetUninst)
        $prod = ([string]$vi.ProductName).Trim()
        $comp = ([string]$vi.CompanyName).Trim()
        if ($prod -match '^NakaLive(\s|$)' -and $comp.Equals('NakaLive Contributors', [StringComparison]::OrdinalIgnoreCase)) {
            return @{ ok = $true; kind = 'nakalive'; reason = '' }
        }
        if ($isSameDir -and $prod -match '^OpenVTS-Live(\s|$)' -and $comp.Equals('OpenVTS-Live Contributors', [StringComparison]::OrdinalIgnoreCase)) {
            return @{ ok = $true; kind = 'legacy_same_dir'; reason = '' }
        }
        $shown = if ([string]::IsNullOrWhiteSpace($prod)) { '缺少产品版本信息' } else { $prod + ' / ' + $comp }
        return @{ ok = $false; kind = 'foreign'; reason = ('目标目录已存在非本产品的 uninst.exe（' + $targetUninst + '，当前身份：' + $shown + '），为防止覆盖其他程序卸载器已安全停止；请更换空白目录或先手动处理该程序。') }
    } catch {
        return @{ ok = $false; kind = 'unreadable'; reason = ('无法验证目标目录已有 uninst.exe 身份（' + $targetUninst + '）：' + $_.Exception.Message) }
    }
}

function Test-NakaLiveTrustedLegacyUninstaller {
    param(
        [Parameter(Mandatory = $true)][string]$LegacyDir,
        [string]$RecordedUninstallString = '',
        [string]$LegacyUninstRegKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\OpenVTS-Live',
        [string]$ExpectedDisplayName = '',
        [switch]$SkipRegistryCheck
    )
    $dirFull = [System.IO.Path]::GetFullPath($LegacyDir).TrimEnd('\', '/')
    if ($dirFull.Length -le 3) { return @{ ok = $false; reason = '旧版安装目录路径过短或为磁盘根目录' } }
    $forbiddenRoots = @(
        $env:WINDIR, $env:SystemRoot, $env:ProgramFiles, ${env:ProgramFiles(x86)},
        $env:LOCALAPPDATA, $env:APPDATA, $env:USERPROFILE,
        [Environment]::GetFolderPath('Desktop'),
        [Environment]::GetFolderPath('MyDocuments')
    )
    foreach ($fr in $forbiddenRoots) {
        if ([string]::IsNullOrWhiteSpace($fr)) { continue }
        $frFull = [System.IO.Path]::GetFullPath($fr).TrimEnd('\', '/')
        if ($dirFull.Equals($frFull, [StringComparison]::OrdinalIgnoreCase)) {
            return @{ ok = $false; reason = ('拒绝将系统或用户根目录作为旧版安装目录：' + $dirFull) }
        }
    }
    try {
        Assert-OpenVtsNoReparseAncestors -Path $dirFull -Purpose '校验旧版安装目录'
    } catch {
        return @{ ok = $false; reason = ('旧版安装目录包含符号链接或目录联接点：' + $_.Exception.Message) }
    }
    if (-not (Test-Path -LiteralPath $dirFull -PathType Container)) {
        return @{ ok = $false; reason = ('旧版安装目录不存在：' + $dirFull) }
    }
    $legacyExe = [System.IO.Path]::GetFullPath((Join-Path $dirFull 'OpenVTS-Live.exe'))
    if (-not (Test-Path -LiteralPath $legacyExe -PathType Leaf)) {
        return @{ ok = $false; reason = ('旧版主程序 OpenVTS-Live.exe 不存在（拒绝仅凭孤立 uninst.exe 卸载）：' + $legacyExe) }
    }
    if (Test-OpenVtsReparsePoint -Path $legacyExe) {
        return @{ ok = $false; reason = ('旧版主程序是链接，已拒绝执行：' + $legacyExe) }
    }
    $expectedUninst = [System.IO.Path]::GetFullPath((Join-Path $dirFull 'uninst.exe'))
    if (-not (Test-Path -LiteralPath $expectedUninst -PathType Leaf)) {
        return @{ ok = $false; reason = ('未找到受信任的旧版卸载程序：' + $expectedUninst) }
    }
    if (Test-OpenVtsReparsePoint -Path $expectedUninst) {
        return @{ ok = $false; reason = ('旧版卸载程序是链接，已拒绝执行：' + $expectedUninst) }
    }
    if ([string]::IsNullOrWhiteSpace($RecordedUninstallString)) {
        return @{ ok = $false; reason = '注册表卸载命令为空，拒绝猜测执行 uninst.exe（仅 App Paths 或孤立卸载器不足以确认身份）' }
    }
    $cand = $RecordedUninstallString.Trim()
    $cand = [regex]::Replace($cand, '\s+/S$', '', [System.Text.RegularExpressions.RegexOptions]::IgnoreCase).Trim()
    if ($cand.StartsWith('"') -and $cand.EndsWith('"') -and $cand.Length -ge 2) {
        $cand = $cand.Substring(1, $cand.Length - 2).Trim()
    }
    try {
        $candFull = [System.IO.Path]::GetFullPath($cand)
    } catch {
        return @{ ok = $false; reason = ('注册表卸载命令格式无效：' + $RecordedUninstallString) }
    }
    if (-not $candFull.Equals($expectedUninst, [StringComparison]::OrdinalIgnoreCase)) {
        return @{ ok = $false; reason = ('注册表卸载入口指向非预期程序，已安全拒绝执行：' + $candFull) }
    }
    if (-not [string]::IsNullOrWhiteSpace($ExpectedDisplayName)) {
        if ($ExpectedDisplayName.Trim() -notmatch '^OpenVTS-Live(\s|$)') {
            return @{ ok = $false; reason = ('旧版注册表产品名不匹配（已拒绝）：' + $ExpectedDisplayName) }
        }
    }
    if (-not $SkipRegistryCheck) {
        $psUninstKey = ConvertTo-PsRegKey $LegacyUninstRegKey
        if (-not (Test-Path -LiteralPath $psUninstKey)) {
            return @{ ok = $false; reason = ('缺少正式卸载注册表项（拒绝仅凭 App Paths 卸载）：' + $psUninstKey) }
        }
        try {
            $regProps = Get-ItemProperty -LiteralPath $psUninstKey -ErrorAction Stop
            $regName = [string]$regProps.DisplayName
            if ($regName.Trim() -notmatch '^OpenVTS-Live(\s|$)') {
                return @{ ok = $false; reason = ('正式卸载注册表 DisplayName 非 OpenVTS-Live（已拒绝）：' + $regName) }
            }
            $regPub = ([string]$regProps.Publisher).Trim()
            if (-not [string]::IsNullOrWhiteSpace($regPub) -and -not $regPub.Equals('OpenVTS-Live Contributors', [StringComparison]::OrdinalIgnoreCase)) {
                return @{ ok = $false; reason = ('正式卸载注册表 Publisher 非 OpenVTS-Live Contributors（已拒绝）：' + $regPub) }
            }
            $regLoc = [string]$regProps.InstallLocation
            if (-not [string]::IsNullOrWhiteSpace($regLoc)) {
                $regLocFull = [System.IO.Path]::GetFullPath($regLoc).TrimEnd('\', '/')
                if (-not $regLocFull.Equals($dirFull, [StringComparison]::OrdinalIgnoreCase)) {
                    return @{ ok = $false; reason = ('正式卸载注册表 InstallLocation 与目标不一致：' + $regLocFull) }
                }
            }
            $regUninst = [string]$regProps.UninstallString
            if ([string]::IsNullOrWhiteSpace($regUninst)) {
                return @{ ok = $false; reason = '正式卸载注册表 UninstallString 为空，已拒绝执行' }
            }
            $regCand = [regex]::Replace($regUninst.Trim(), '\s+/S$', '', [System.Text.RegularExpressions.RegexOptions]::IgnoreCase).Trim()
            if ($regCand.StartsWith('"') -and $regCand.EndsWith('"') -and $regCand.Length -ge 2) {
                $regCand = $regCand.Substring(1, $regCand.Length - 2).Trim()
            }
            $regCandFull = [System.IO.Path]::GetFullPath($regCand)
            if (-not $regCandFull.Equals($expectedUninst, [StringComparison]::OrdinalIgnoreCase)) {
                return @{ ok = $false; reason = ('正式卸载注册表 UninstallString 指向非预期程序：' + $regCandFull) }
            }
        } catch {
            return @{ ok = $false; reason = ('读取正式卸载注册表失败：' + $_.Exception.Message) }
        }
    }
    if (-not (Test-NakaLiveDirFingerprint -DirFull $dirFull)) {
        return @{ ok = $false; reason = ('目录缺少 OpenVTS-Live 真实安装特征文件或版本信息（疑似路径被其他软件复用）：' + $dirFull) }
    }
    # Verify uninst.exe ITSELF belongs to OpenVTS-Live (catches foreign uninst.exe overwrite!)
    $uId = Test-NakaLiveUninstallerIdentity -UninstExe $expectedUninst -DirFull $dirFull
    if (-not $uId.ok) {
        return @{ ok = $false; reason = $uId.reason }
    }
    foreach ($sub in @('data', 'runtime', 'skills')) {
        $sp = Join-Path $dirFull $sub
        if ((Test-Path -LiteralPath $sp) -and (Test-OpenVtsReparsePoint -Path $sp)) {
            return @{ ok = $false; reason = ('旧版子目录是符号链接或联接点，已拒绝卸载：' + $sp) }
        }
    }
    return @{ ok = $true; uninstExe = $expectedUninst; legacyExe = $legacyExe; dirFull = $dirFull }
}

function Test-NakaLiveSameVolume {
    param(
        [Parameter(Mandatory = $true)][string]$PathA,
        [Parameter(Mandatory = $true)][string]$PathB
    )
    if ([string]::IsNullOrWhiteSpace($PathA) -or [string]::IsNullOrWhiteSpace($PathB)) {
        return $false
    }
    try {
        $rootA = [System.IO.Path]::GetPathRoot([System.IO.Path]::GetFullPath($PathA))
        $rootB = [System.IO.Path]::GetPathRoot([System.IO.Path]::GetFullPath($PathB))
        if ([string]::IsNullOrWhiteSpace($rootA) -or [string]::IsNullOrWhiteSpace($rootB)) {
            return $false
        }
        return $rootA.TrimEnd('\', '/').Equals($rootB.TrimEnd('\', '/'), [StringComparison]::OrdinalIgnoreCase)
    } catch {
        return $false
    }
}

function Test-NakaLiveLegacyPythonMovable {
    param(
        [Parameter(Mandatory = $true)][string]$LegacyDir
    )
    try {
        $dirFull = [System.IO.Path]::GetFullPath($LegacyDir).TrimEnd('\', '/')
        $rtDir = Join-Path $dirFull 'runtime'
        $pyDir = Join-Path $rtDir 'python'
        if (-not (Test-Path -LiteralPath $pyDir -PathType Container)) { return $false }
        if (Test-OpenVtsReparsePoint -Path $rtDir) { return $false }
        if (Test-OpenVtsReparsePoint -Path $pyDir) { return $false }
        return $true
    } catch {
        return $false
    }
}

function Move-NakaLiveRuntimePythonDir {
    param(
        [Parameter(Mandatory = $true)][string]$SrcDir,
        [Parameter(Mandatory = $true)][string]$DstDir
    )
    if (-not (Test-Path -LiteralPath $SrcDir -PathType Container)) {
        return @{ ok = $true; moved = $false; reason = 'source_missing' }
    }
    if (Test-OpenVtsReparsePoint -Path $SrcDir) {
        return @{ ok = $false; moved = $false; reason = ('源运行环境目录是符号链接或联接点：' + $SrcDir) }
    }
    if (-not (Test-NakaLiveSameVolume -PathA $SrcDir -PathB $DstDir)) {
        return @{ ok = $false; moved = $false; reason = ('运行环境源与目标不在同一卷，拒绝整目录移动：' + $SrcDir + ' -> ' + $DstDir) }
    }
    Assert-OpenVtsNoReparseAncestors -Path $DstDir -Purpose '移动运行环境目录'
    if (Test-Path -LiteralPath $DstDir) {
        if (Test-OpenVtsReparsePoint -Path $DstDir) {
            return @{ ok = $false; moved = $false; reason = ('目标运行环境路径是符号链接或联接点：' + $DstDir) }
        }
        if (Test-Path -LiteralPath $DstDir -PathType Container) {
            $existing = @(Get-ChildItem -LiteralPath $DstDir -Force -ErrorAction SilentlyContinue)
            if ($existing.Count -eq 0) {
                Remove-Item -LiteralPath $DstDir -Force -ErrorAction Stop
            } else {
                return @{ ok = $false; moved = $false; reason = ('目标运行环境目录已存在非空内容：' + $DstDir) }
            }
        } else {
            return @{ ok = $false; moved = $false; reason = ('目标运行环境路径已存在同名文件：' + $DstDir) }
        }
    }
    $dstParent = Split-Path -Parent $DstDir
    if (-not (Test-Path -LiteralPath $dstParent)) {
        New-Item -ItemType Directory -Force -Path $dstParent | Out-Null
    }
    Move-Item -LiteralPath $SrcDir -Destination $DstDir -Force -ErrorAction Stop
    return @{ ok = $true; moved = $true; reason = '' }
}

function Get-NakaLiveProtectedAssetFiles {
    param(
        [Parameter(Mandatory = $true)][string]$LegacyDir,
        [switch]$ExcludeRuntimePython
    )
    $dirFull = [System.IO.Path]::GetFullPath($LegacyDir).TrimEnd('\', '/')
    $pyRootFull = (Join-Path $dirFull 'runtime\python').TrimEnd('\', '/')
    $items = New-Object System.Collections.Generic.List[object]
    $dataRoot = Join-Path $dirFull 'data'
    if ((Test-Path -LiteralPath $dataRoot -PathType Container) -and -not (Test-OpenVtsReparsePoint -Path $dataRoot)) {
        $stack = New-Object System.Collections.Generic.Stack[string]
        $stack.Push($dataRoot)
        while ($stack.Count -gt 0) {
            $cur = $stack.Pop()
            foreach ($e in @(Get-ChildItem -LiteralPath $cur -Force -ErrorAction SilentlyContinue)) {
                if (Test-OpenVtsReparsePoint -Path $e.FullName) { continue }
                if ($e.PSIsContainer) { $stack.Push($e.FullName); continue }
                $rel = $e.FullName.Substring($dirFull.Length).TrimStart('\', '/').Replace('\', '/')
                $items.Add([pscustomobject]@{
                    rel = $rel
                    group = 'data'
                    size = [int64]$e.Length
                    sha256 = (Get-OpenVtsFileSha256 -Path $e.FullName)
                })
            }
        }
    }
    # Protect ALL non-official / unknown / modified files under runtime/ and skills/.
    # - With release_files.json: ONLY exclude files matching exact rel + size + sha256.
    # - Without release_files.json (e.g. 0.7.0): NO blanket exemption of runtime/ or
    #   skills/openvts-live/ — except runtime/python when protected via whole-directory move.
    $manifestPath = Join-Path $dirFull 'runtime\app\release_files.json'
    $officialMap = Read-OpenVtsReleaseFileManifest -Path $manifestPath -AllowLegacyEntryExe
    foreach ($topName in @('runtime', 'skills')) {
        $topRoot = Join-Path $dirFull $topName
        if (-not ((Test-Path -LiteralPath $topRoot -PathType Container) -and -not (Test-OpenVtsReparsePoint -Path $topRoot))) { continue }
        $groupName = if ($topName -eq 'runtime') { 'runtime_asset' } else { 'skills_asset' }
        $stack = New-Object System.Collections.Generic.Stack[string]
        $stack.Push($topRoot)
        while ($stack.Count -gt 0) {
            $cur = $stack.Pop()
            foreach ($e in @(Get-ChildItem -LiteralPath $cur -Force -ErrorAction SilentlyContinue)) {
                if (Test-OpenVtsReparsePoint -Path $e.FullName) { continue }
                if ($e.PSIsContainer) {
                    if ($ExcludeRuntimePython -and $topName -eq 'runtime' -and $e.FullName.TrimEnd('\', '/').Equals($pyRootFull, [StringComparison]::OrdinalIgnoreCase)) {
                        continue
                    }
                    $stack.Push($e.FullName)
                    continue
                }
                $rel = $e.FullName.Substring($dirFull.Length).TrimStart('\', '/').Replace('\', '/')
                $relKey = $rel.ToLowerInvariant()
                $computedSha = $null
                if ($null -ne $officialMap) {
                    if ($relKey -eq 'runtime/app/release_files.json') { continue }
                    if ($officialMap.ContainsKey($relKey)) {
                        $oe = $officialMap[$relKey]
                        if ([int64]$e.Length -eq [int64]$oe.size) {
                            $computedSha = Get-OpenVtsFileSha256 -Path $e.FullName
                            if ($computedSha -eq $oe.sha) {
                                continue
                            }
                        }
                    }
                }
                if ($null -eq $computedSha) {
                    $computedSha = Get-OpenVtsFileSha256 -Path $e.FullName
                }
                $items.Add([pscustomobject]@{
                    rel = $rel
                    group = $groupName
                    size = [int64]$e.Length
                    sha256 = $computedSha
                })
            }
        }
    }
    return $items
}

function Move-NakaLiveFileSafeMerge {
    param(
        [Parameter(Mandatory = $true)][string]$SrcPath,
        [Parameter(Mandatory = $true)][string]$DstPath,
        [ref]$ConflictList
    )
    $dstParent = Split-Path -Parent $DstPath
    if (-not (Test-Path -LiteralPath $dstParent)) {
        New-Item -ItemType Directory -Force -Path $dstParent | Out-Null
    }
    if (-not (Test-Path -LiteralPath $DstPath)) {
        Move-Item -LiteralPath $SrcPath -Destination $DstPath -Force -ErrorAction Stop
        return
    }
    if (Test-Path -LiteralPath $DstPath -PathType Container) {
        $renamed = $DstPath + '.nakalive-recreated-' + [Guid]::NewGuid().ToString('N').Substring(0, 6)
        Move-Item -LiteralPath $DstPath -Destination $renamed -Force -ErrorAction Stop
        if ($null -ne $ConflictList -and $null -ne $ConflictList.Value) { $ConflictList.Value.Add($renamed) }
        Move-Item -LiteralPath $SrcPath -Destination $DstPath -Force -ErrorAction Stop
        return
    }
    $srcItem = Get-Item -LiteralPath $SrcPath -Force
    $dstItem = Get-Item -LiteralPath $DstPath -Force
    if ([int64]$srcItem.Length -eq [int64]$dstItem.Length -and (Get-OpenVtsFileSha256 -Path $SrcPath) -eq (Get-OpenVtsFileSha256 -Path $DstPath)) {
        Remove-Item -LiteralPath $SrcPath -Force -ErrorAction Stop
        return
    }
    $conflictCopy = $DstPath + '.nakalive-recreated-' + [Guid]::NewGuid().ToString('N').Substring(0, 6)
    Move-Item -LiteralPath $DstPath -Destination $conflictCopy -Force -ErrorAction Stop
    if ($null -ne $ConflictList -and $null -ne $ConflictList.Value) { $ConflictList.Value.Add($conflictCopy) }
    Move-Item -LiteralPath $SrcPath -Destination $DstPath -Force -ErrorAction Stop
}

function Restore-NakaLiveDirMerge {
    param(
        [Parameter(Mandatory = $true)][string]$HoldSubDir,
        [Parameter(Mandatory = $true)][string]$OrigSubDir,
        [ref]$FailedList,
        [ref]$ConflictList
    )
    if (-not (Test-Path -LiteralPath $HoldSubDir -PathType Container)) { return }
    if (-not (Test-Path -LiteralPath $OrigSubDir)) {
        Move-Item -LiteralPath $HoldSubDir -Destination $OrigSubDir -Force -ErrorAction Stop
        return
    }
    $existingItems = @(Get-ChildItem -LiteralPath $OrigSubDir -Force -ErrorAction SilentlyContinue)
    if ($existingItems.Count -eq 0 -and -not (Test-OpenVtsReparsePoint -Path $OrigSubDir)) {
        Remove-Item -LiteralPath $OrigSubDir -Force -ErrorAction Stop
        Move-Item -LiteralPath $HoldSubDir -Destination $OrigSubDir -Force -ErrorAction Stop
        return
    }
    $holdFull = [System.IO.Path]::GetFullPath($HoldSubDir).TrimEnd('\', '/')
    $stack = New-Object System.Collections.Generic.Stack[string]
    $stack.Push($holdFull)
    while ($stack.Count -gt 0) {
        $cur = $stack.Pop()
        foreach ($e in @(Get-ChildItem -LiteralPath $cur -Force -ErrorAction Stop)) {
            if ($e.PSIsContainer) {
                if (-not (Test-OpenVtsReparsePoint -Path $e.FullName)) { $stack.Push($e.FullName) }
                continue
            }
            $rel = $e.FullName.Substring($holdFull.Length).TrimStart('\', '/')
            $dst = Join-Path $OrigSubDir $rel
            try {
                Move-NakaLiveFileSafeMerge -SrcPath $e.FullName -DstPath $dst -ConflictList $ConflictList
            } catch {
                if ($null -ne $FailedList -and $null -ne $FailedList.Value) {
                    $FailedList.Value.Add($rel + ': ' + $_.Exception.Message)
                }
            }
        }
    }
    [void](Remove-OpenVtsEmptyDirectoriesSafe -Root $HoldSubDir -AllowedRoot (Split-Path -Parent $HoldSubDir))
}

function Get-NakaLiveDesktopDir {
    if (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_DESKTOP_DIR)) {
        return [string]$env:OPENVTS_DESKTOP_DIR
    }
    return [Environment]::GetFolderPath('Desktop')
}

function Get-NakaLiveProgramsDir {
    if (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_PROGRAMS_DIR)) {
        return [string]$env:OPENVTS_PROGRAMS_DIR
    }
    return [Environment]::GetFolderPath('Programs')
}

function Get-NakaLiveTargetRegKeys {
    param(
        [string]$NakaUninstRegKey = '',
        [string]$NakaAppPathsRegKey = '',
        [string]$LegacySoftwareRegKey = ''
    )
    $uk = if (-not [string]::IsNullOrWhiteSpace($NakaUninstRegKey)) { $NakaUninstRegKey } elseif (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_NAKA_UNINST_KEY)) { [string]$env:OPENVTS_NAKA_UNINST_KEY } else { 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\NakaLive' }
    $ak = if (-not [string]::IsNullOrWhiteSpace($NakaAppPathsRegKey)) { $NakaAppPathsRegKey } elseif (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_NAKA_APP_PATHS_KEY)) { [string]$env:OPENVTS_NAKA_APP_PATHS_KEY } else { 'HKCU:\Software\Microsoft\Windows\CurrentVersion\App Paths\NakaLive.exe' }
    $sk = if (-not [string]::IsNullOrWhiteSpace($LegacySoftwareRegKey)) { $LegacySoftwareRegKey } elseif (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_LEGACY_SOFTWARE_KEY)) { [string]$env:OPENVTS_LEGACY_SOFTWARE_KEY } else { 'HKCU:\Software\OpenVTS-Live' }
    return @(
        @{ name = 'naka_uninstall'; file = 'naka_uninstall.reg'; psKey = (ConvertTo-PsRegKey $uk); regKey = (ConvertTo-RegExeHiveKey $uk) },
        @{ name = 'naka_app_paths'; file = 'naka_app_paths.reg'; psKey = (ConvertTo-PsRegKey $ak); regKey = (ConvertTo-RegExeHiveKey $ak) },
        @{ name = 'legacy_software'; file = 'legacy_software.reg'; psKey = (ConvertTo-PsRegKey $sk); regKey = (ConvertTo-RegExeHiveKey $sk) }
    )
}

function Get-NakaLiveTargetShortcutPaths {
    $desktop = Get-NakaLiveDesktopDir
    $programs = Get-NakaLiveProgramsDir
    $paths = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrWhiteSpace($desktop)) {
        $paths.Add((Join-Path $desktop 'NakaLive.lnk'))
    }
    if (-not [string]::IsNullOrWhiteSpace($programs)) {
        $smDir = Join-Path $programs 'NakaLive'
        $paths.Add((Join-Path $smDir 'NakaLive.lnk'))
        $paths.Add((Join-Path $smDir 'NakaLive 更新与环境管理.lnk'))
        $paths.Add((Join-Path $smDir '卸载 NakaLive.lnk'))
    }
    return @($paths)
}

function Test-NakaLiveFilePeBrand {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(Mandatory = $true)][string]$Pattern
    )
    if (-not (Test-Path -LiteralPath $FilePath -PathType Leaf)) { return $false }
    if (Test-OpenVtsReparsePoint -Path $FilePath) { return $false }
    try {
        $vi = [System.Diagnostics.FileVersionInfo]::GetVersionInfo($FilePath)
        $meta = @([string]$vi.ProductName, [string]$vi.FileDescription, [string]$vi.Comments, [string]$vi.CompanyName) -join ' '
        return ($meta -match $Pattern)
    } catch {
        return $false
    }
}

function Test-NakaLiveIsTerminalState {
    param([string]$State)
    return ($State -in @('committed', 'cleaned', 'completed', 'rolled_back'))
}

function Get-NakaLiveManualRecoverHint {
    param([string]$LegacyDir = '')
    $dirHint = if (-not [string]::IsNullOrWhiteSpace($LegacyDir)) { $LegacyDir } else { '<原旧版安装目录>' }
    return ('若独立事务索引丢失且旧版位于其他磁盘非默认目录，请勿删除 .nakalive-preserve-* 目录或扫描整盘；可指定已知旧目录执行：powershell -NoProfile -ExecutionPolicy Bypass -File storage_common.ps1 -UninstallLegacyRecoverOnly -UninstallLegacyRecoverDir "' + $dirHint + '"')
}

$script:OpenVtsShellLinkInteropReady = $false

function Initialize-OpenVtsShellLinkInterop {
    if ($script:OpenVtsShellLinkInteropReady) { return }
    if ('OpenVtsLive.Storage.ShellLinkInterop' -as [type]) {
        $script:OpenVtsShellLinkInteropReady = $true
        return
    }
    $source = @'
using System;
using System.Runtime.InteropServices;
using System.Text;

namespace OpenVtsLive.Storage
{
    [ComImport]
    [Guid("00021401-0000-0000-C000-000000000046")]
    [ClassInterface(ClassInterfaceType.None)]
    public class ShellLink
    {
    }

    [ComImport]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    [Guid("000214F9-0000-0000-C000-000000000046")]
    public interface IShellLinkW
    {
        void GetPath([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszFile, int cchMaxPath, IntPtr pfd, int fFlags);
        void GetIDList(out IntPtr ppidl);
        void SetIDList(IntPtr pidl);
        void GetDescription([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszName, int cchMaxName);
        void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string pszName);
        void GetWorkingDirectory([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszDir, int cchMaxPath);
        void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string pszDir);
        void GetArguments([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszArgs, int cchMaxPath);
        void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string pszArgs);
        void GetHotkey(out short pwHotkey);
        void SetHotkey(short wHotkey);
        void GetShowCmd(out int piShowCmd);
        void SetShowCmd(int iShowCmd);
        void GetIconLocation([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder pszIconPath, int cchIconPath, out int piIcon);
        void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string pszIconPath, int iIcon);
        void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string pszPathRel, int dwReserved);
        void Resolve(IntPtr hwnd, int fFlags);
        void SetPath([MarshalAs(UnmanagedType.LPWStr)] string pszFile);
    }

    [ComImport]
    [InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    [Guid("0000010b-0000-0000-C000-000000000046")]
    public interface IPersistFile
    {
        void GetClassID(out Guid pClassID);
        [PreserveSig]
        int IsDirty();
        void Load([MarshalAs(UnmanagedType.LPWStr)] string pszFileName, uint dwMode);
        void Save([MarshalAs(UnmanagedType.LPWStr)] string pszFileName, [MarshalAs(UnmanagedType.Bool)] bool fRemember);
        void SaveCompleted([MarshalAs(UnmanagedType.LPWStr)] string pszFileName);
        void GetCurFile([MarshalAs(UnmanagedType.LPWStr)] out string ppszFileName);
    }

    public static class ShellLinkInterop
    {
        public static string[] Read(string path)
        {
            object comObject = null;
            try
            {
                comObject = new ShellLink();
                IPersistFile persistFile = (IPersistFile)comObject;
                persistFile.Load(path, 0);
                IShellLinkW shellLink = (IShellLinkW)comObject;
                StringBuilder target = new StringBuilder(32768);
                shellLink.GetPath(target, target.Capacity, IntPtr.Zero, 0);
                if (target.Length == 0)
                {
                    shellLink.GetPath(target, target.Capacity, IntPtr.Zero, 4);
                }
                StringBuilder arguments = new StringBuilder(32768);
                shellLink.GetArguments(arguments, arguments.Capacity);
                return new string[] { target.ToString(), arguments.ToString() };
            }
            catch (Exception)
            {
                return null;
            }
            finally
            {
                if (comObject != null)
                {
                    try { Marshal.FinalReleaseComObject(comObject); } catch (Exception) { }
                }
            }
        }
    }
}
'@
    Add-Type -TypeDefinition $source -Language CSharp
    $script:OpenVtsShellLinkInteropReady = $true
}

function Get-NakaLiveShortcutInfo {
    param([Parameter(Mandatory = $true)][string]$Path)
    $info = @{ exists = $false; sha256 = ''; target = ''; args = '' }
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf) -or (Test-OpenVtsReparsePoint -Path $Path)) {
        return $info
    }
    $info.exists = $true
    $info.sha256 = Get-OpenVtsFileSha256 -Path $Path
    try {
        $fullPath = [System.IO.Path]::GetFullPath($Path)
        Initialize-OpenVtsShellLinkInterop
        $pair = [OpenVtsLive.Storage.ShellLinkInterop]::Read($fullPath)
        if ($null -ne $pair -and $pair.Length -ge 2) {
            $info.target = [string]$pair[0]
            $info.args = [string]$pair[1]
        }
    } catch { }
    return $info
}

function Test-NakaLiveShortcutTargetsDir {
    param(
        [hashtable]$ShortcutInfo,
        [Parameter(Mandatory = $true)][string]$BaseDir,
        [string[]]$ExeNames = @('NakaLive.exe', 'uninst.exe'),
        [string]$ExpectedArgs = '',
        [switch]$CheckArgs
    )
    if ($null -eq $ShortcutInfo -or [string]::IsNullOrWhiteSpace([string]$ShortcutInfo.target)) {
        return $false
    }
    try {
        $curFull = [System.IO.Path]::GetFullPath([string]$ShortcutInfo.target).TrimEnd('\', '/')
        $baseFull = [System.IO.Path]::GetFullPath($BaseDir).TrimEnd('\', '/')
        $matchedExe = $false
        foreach ($en in $ExeNames) {
            $cand = [System.IO.Path]::GetFullPath((Join-Path $baseFull $en)).TrimEnd('\', '/')
            if ($curFull.Equals($cand, [StringComparison]::OrdinalIgnoreCase)) {
                $matchedExe = $true
                break
            }
        }
        if (-not $matchedExe) { return $false }
        if ($CheckArgs) {
            $curArgs = ([string]$ShortcutInfo.args).Trim()
            $expArgs = ([string]$ExpectedArgs).Trim()
            if (-not $curArgs.Equals($expArgs, [StringComparison]::Ordinal)) {
                return $false
            }
        }
        return $true
    } catch { }
    return $false
}

function Get-NakaLiveShortcutExpectedArgs {
    param([Parameter(Mandatory = $true)][string]$ShortcutPath)
    $leaf = Split-Path -Leaf $ShortcutPath
    if ($leaf -eq 'NakaLive 更新与环境管理.lnk' -or $leaf -eq 'OpenVTS-Live 更新与环境管理.lnk') {
        return '--manage'
    }
    return ''
}

function Get-NakaLiveAllShortcutSpecs {
    param(
        [switch]$IncludeLegacy
    )
    $desktop = Get-NakaLiveDesktopDir
    $programs = Get-NakaLiveProgramsDir
    $specs = New-Object System.Collections.Generic.List[object]
    if (-not [string]::IsNullOrWhiteSpace($desktop)) {
        $specs.Add([pscustomobject]@{ brand = 'nakalive'; path = (Join-Path $desktop 'NakaLive.lnk'); exe = 'NakaLive.exe'; args = '' })
        if ($IncludeLegacy) {
            $specs.Add([pscustomobject]@{ brand = 'legacy'; path = (Join-Path $desktop 'OpenVTS-Live.lnk'); exe = 'OpenVTS-Live.exe'; args = '' })
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($programs)) {
        $nSm = Join-Path $programs 'NakaLive'
        $specs.Add([pscustomobject]@{ brand = 'nakalive'; path = (Join-Path $nSm 'NakaLive.lnk'); exe = 'NakaLive.exe'; args = '' })
        $specs.Add([pscustomobject]@{ brand = 'nakalive'; path = (Join-Path $nSm 'NakaLive 更新与环境管理.lnk'); exe = 'NakaLive.exe'; args = '--manage' })
        $specs.Add([pscustomobject]@{ brand = 'nakalive'; path = (Join-Path $nSm '卸载 NakaLive.lnk'); exe = 'uninst.exe'; args = '' })
        if ($IncludeLegacy) {
            $lSm = Join-Path $programs 'OpenVTS-Live'
            $specs.Add([pscustomobject]@{ brand = 'legacy'; path = (Join-Path $lSm 'OpenVTS-Live.lnk'); exe = 'OpenVTS-Live.exe'; args = '' })
            $specs.Add([pscustomobject]@{ brand = 'legacy'; path = (Join-Path $lSm 'OpenVTS-Live 更新与环境管理.lnk'); exe = 'OpenVTS-Live.exe'; args = '--manage' })
            $specs.Add([pscustomobject]@{ brand = 'legacy'; path = (Join-Path $lSm '卸载 OpenVTS-Live.lnk'); exe = 'uninst.exe'; args = '' })
        }
    }
    return $specs.ToArray()
}

function Test-NakaLiveSingleShortcutEntry {
    param(
        [Parameter(Mandatory = $true)][pscustomobject]$Spec,
        [string[]]$AllowedBaseDirs = @()
    )
    $p = [string]$Spec.path
    $parent = Split-Path -Parent $p
    # Reject parent directories containing symlinks/junctions even if the .lnk itself doesn't exist yet
    if (-not [string]::IsNullOrWhiteSpace($parent) -and (Test-Path -LiteralPath $parent)) {
        try {
            Assert-OpenVtsNoReparseAncestors -Path $parent -Purpose '校验快捷方式父目录'
        } catch {
            return @{ ok = $false; state = 'parent_reparse'; reason = ('快捷方式父目录含符号链接或联接点：' + $parent) }
        }
    }
    if (-not (Test-Path -LiteralPath $p)) {
        return @{ ok = $true; state = 'missing'; reason = '' }
    }
    if (Test-OpenVtsReparsePoint -Path $p) {
        return @{ ok = $false; state = 'reparse'; reason = ('快捷方式本身是符号链接或联接点：' + $p) }
    }
    if (Test-Path -LiteralPath $p -PathType Container) {
        return @{ ok = $false; state = 'dir_conflict'; reason = ('快捷方式同名路径是目录：' + $p) }
    }
    $info = Get-NakaLiveShortcutInfo -Path $p
    if ([string]::IsNullOrWhiteSpace([string]$info.target)) {
        return @{ ok = $false; state = 'invalid'; reason = ('快捷方式无效或无法读取目标（拒绝覆盖/删除）：' + $p) }
    }
    foreach ($bd in @($AllowedBaseDirs)) {
        if ([string]::IsNullOrWhiteSpace($bd)) { continue }
        if (Test-NakaLiveShortcutTargetsDir -ShortcutInfo $info -BaseDir $bd -ExeNames @([string]$Spec.exe) -ExpectedArgs ([string]$Spec.args) -CheckArgs) {
            return @{ ok = $true; state = 'owned'; baseDir = $bd; reason = '' }
        }
    }
    $shown = [string]$info.target + $(if (-not [string]::IsNullOrWhiteSpace([string]$info.args)) { ' ' + [string]$info.args } else { '' })
    return @{ ok = $false; state = 'foreign'; reason = ('检测到异源或自定义参数的同名快捷方式（拒绝覆盖/删除）：' + $p + ' -> ' + $shown) }
}

function Test-NakaLiveShortcutsSafe {
    param(
        [string]$TargetDir = '',
        [string]$ExistingDir = '',
        [string]$LegacyDir = '',
        [switch]$IncludeLegacy
    )
    $nakaBases = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrWhiteSpace($TargetDir)) { $nakaBases.Add($TargetDir) }
    if (-not [string]::IsNullOrWhiteSpace($ExistingDir)) { $nakaBases.Add($ExistingDir) }
    $legacyBases = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrWhiteSpace($LegacyDir)) { $legacyBases.Add($LegacyDir) }

    $issues = New-Object System.Collections.Generic.List[string]
    foreach ($spec in (Get-NakaLiveAllShortcutSpecs -IncludeLegacy:$IncludeLegacy)) {
        $bases = if ($spec.brand -eq 'legacy') { $legacyBases.ToArray() } else { $nakaBases.ToArray() }
        $chk = Test-NakaLiveSingleShortcutEntry -Spec $spec -AllowedBaseDirs $bases
        if (-not $chk.ok) {
            $issues.Add([string]$chk.reason)
        }
    }
    if ($issues.Count -gt 0) {
        return @{
            ok = $false
            issues = $issues.ToArray()
            reason = ('快捷方式归属预检未通过，已安全停止且未改动任何程序或快捷方式：' + ($issues.ToArray() -join '; '))
        }
    }
    return @{ ok = $true; issues = @(); reason = '' }
}

function Remove-NakaLiveOwnedShortcuts {
    param(
        [string]$TargetDir = '',
        [string]$ExistingDir = '',
        [string]$LegacyDir = '',
        [switch]$IncludeLegacy,
        [switch]$AbortOnConflict
    )
    $nakaBases = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrWhiteSpace($TargetDir)) { $nakaBases.Add($TargetDir) }
    if (-not [string]::IsNullOrWhiteSpace($ExistingDir)) { $nakaBases.Add($ExistingDir) }
    $legacyBases = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrWhiteSpace($LegacyDir)) { $legacyBases.Add($LegacyDir) }

    $specs = Get-NakaLiveAllShortcutSpecs -IncludeLegacy:$IncludeLegacy
    $removed = New-Object System.Collections.Generic.List[string]
    $kept = New-Object System.Collections.Generic.List[string]
    $conflicts = New-Object System.Collections.Generic.List[string]

    if ($AbortOnConflict) {
        $pre = Test-NakaLiveShortcutsSafe -TargetDir $TargetDir -ExistingDir $ExistingDir -LegacyDir $LegacyDir -IncludeLegacy:$IncludeLegacy
        if (-not $pre.ok) {
            return @{ ok = $false; removed = @(); kept = @(); conflicts = @($pre.issues); reason = [string]$pre.reason }
        }
    }

    foreach ($spec in $specs) {
        $bases = if ($spec.brand -eq 'legacy') { $legacyBases.ToArray() } else { $nakaBases.ToArray() }
        $chk = Test-NakaLiveSingleShortcutEntry -Spec $spec -AllowedBaseDirs $bases
        if ($chk.state -eq 'missing') { continue }
        if ($chk.state -eq 'owned') {
            try {
                Remove-Item -LiteralPath ([string]$spec.path) -Force -ErrorAction Stop
                $removed.Add([string]$spec.path)
            } catch {
                $conflicts.Add(([string]$spec.path) + ': ' + $_.Exception.Message)
            }
        } else {
            $kept.Add([string]$spec.path)
            $conflicts.Add([string]$chk.reason)
        }
    }

    # Remove Start Menu folders ONLY when completely empty and NOT reparse points
    $programs = Get-NakaLiveProgramsDir
    if (-not [string]::IsNullOrWhiteSpace($programs)) {
        $smNames = @('NakaLive')
        if ($IncludeLegacy) { $smNames += 'OpenVTS-Live' }
        foreach ($sn in $smNames) {
            $smDir = Join-Path $programs $sn
            if ((Test-Path -LiteralPath $smDir -PathType Container) -and -not (Test-OpenVtsReparsePoint -Path $smDir)) {
                $rem = @(Get-ChildItem -LiteralPath $smDir -Force -ErrorAction SilentlyContinue)
                if ($rem.Count -eq 0) {
                    Remove-Item -LiteralPath $smDir -Force -ErrorAction SilentlyContinue
                }
            }
        }
    }

    if ($AbortOnConflict -and $conflicts.Count -gt 0) {
        return @{
            ok = $false
            removed = $removed.ToArray()
            kept = $kept.ToArray()
            conflicts = $conflicts.ToArray()
            reason = ('快捷方式清理遇到冲突，已保留无关快捷方式：' + ($conflicts.ToArray() -join '; '))
        }
    }
    return @{
        ok = $true
        removed = $removed.ToArray()
        kept = $kept.ToArray()
        conflicts = $conflicts.ToArray()
        reason = $(if ($kept.Count -gt 0) { '已保留非本产品或自定义快捷方式：' + ($kept.ToArray() -join '; ') } else { '' })
    }
}

function Split-NakaLiveRegKeyPath {
    param([Parameter(Mandatory = $true)][string]$KeyPath)
    $k = $KeyPath.Trim()
    if ($k -match '^(HKCU|HKEY_CURRENT_USER):?\\(.+)$') {
        return @{ root = [Microsoft.Win32.Registry]::CurrentUser; subKey = $Matches[2] }
    }
    if ($k -match '^(HKLM|HKEY_LOCAL_MACHINE):?\\(.+)$') {
        return @{ root = [Microsoft.Win32.Registry]::LocalMachine; subKey = $Matches[2] }
    }
    throw ('不支持的注册表根键：' + $KeyPath)
}

function Export-NakaLiveRegKeyValues {
    param([Parameter(Mandatory = $true)][string]$KeyPath)
    $sp = Split-NakaLiveRegKeyPath -KeyPath $KeyPath
    $rk = $null
    try {
        $rk = $sp.root.OpenSubKey($sp.subKey, $false)
        if ($null -eq $rk) {
            return [ordered]@{ existed = $false; subkey_count = 0; values = @() }
        }
        $vals = New-Object System.Collections.Generic.List[object]
        foreach ($vName in @($rk.GetValueNames())) {
            $kind = $rk.GetValueKind($vName)
            $raw = $rk.GetValue($vName, $null, [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
            $encData = $null
            if ($kind -eq [Microsoft.Win32.RegistryValueKind]::Binary) {
                $encData = [Convert]::ToBase64String([byte[]]$raw)
            } elseif ($kind -eq [Microsoft.Win32.RegistryValueKind]::MultiString) {
                $encData = @([string[]]$raw)
            } elseif ($kind -eq [Microsoft.Win32.RegistryValueKind]::DWord -or $kind -eq [Microsoft.Win32.RegistryValueKind]::QWord) {
                $encData = [int64]$raw
            } else {
                $encData = [string]$raw
            }
            $vals.Add([pscustomobject]@{
                name = [string]$vName
                kind = [string]$kind
                data = $encData
            })
        }
        return [ordered]@{
            existed = $true
            subkey_count = [int](@($rk.GetSubKeyNames()).Count)
            values = $vals.ToArray()
        }
    } finally {
        if ($null -ne $rk) { $rk.Close() }
    }
}

function Test-NakaLiveRegValueMatches {
    param(
        [Parameter(Mandatory = $true)][string]$KindA,
        $DataA,
        [Parameter(Mandatory = $true)][string]$KindB,
        $DataB
    )
    if ($KindA -ne $KindB) { return $false }
    if ($KindA -eq 'Binary') {
        return ([string]$DataA -eq [string]$DataB)
    }
    if ($KindA -eq 'MultiString') {
        $arrA = @($DataA | ForEach-Object { [string]$_ })
        $arrB = @($DataB | ForEach-Object { [string]$_ })
        if ($arrA.Count -ne $arrB.Count) { return $false }
        for ($i = 0; $i -lt $arrA.Count; $i++) {
            if ($arrA[$i] -cne $arrB[$i]) { return $false }
        }
        return $true
    }
    if ($KindA -eq 'DWord' -or $KindA -eq 'QWord') {
        return ([int64]$DataA -eq [int64]$DataB)
    }
    return ([string]$DataA -ceq [string]$DataB)
}

function Set-NakaLiveRegTypedValue {
    param(
        [Parameter(Mandatory = $true)][Microsoft.Win32.RegistryKey]$Key,
        [Parameter(Mandatory = $true)][AllowEmptyString()][string]$Name,
        [Parameter(Mandatory = $true)][string]$Kind,
        $Data
    )
    $rkKind = [Microsoft.Win32.RegistryValueKind]::Parse([Microsoft.Win32.RegistryValueKind], $Kind)
    if ($Kind -eq 'Binary') {
        $Key.SetValue($Name, [Convert]::FromBase64String([string]$Data), $rkKind)
    } elseif ($Kind -eq 'MultiString') {
        $arr = [string[]]@($Data | ForEach-Object { [string]$_ })
        $Key.SetValue($Name, $arr, $rkKind)
    } elseif ($Kind -eq 'DWord') {
        $Key.SetValue($Name, [int32]([int64]$Data), $rkKind)
    } elseif ($Kind -eq 'QWord') {
        $Key.SetValue($Name, [int64]$Data, $rkKind)
    } else {
        $Key.SetValue($Name, [string]$Data, $rkKind)
    }
}

function Test-NakaLiveValueMatchesExpectedSpec {
    param(
        [Parameter(Mandatory = $true)][AllowEmptyString()][string]$Name,
        [Parameter(Mandatory = $true)][string]$Kind,
        $Data,
        [Parameter(Mandatory = $true)][hashtable]$ExpectedSpecs
    )
    if (-not $ExpectedSpecs.ContainsKey($Name)) { return $false }
    $spec = $ExpectedSpecs[$Name]
    if ($Kind -ne [string]$spec.kind) { return $false }
    if ($spec.ContainsKey('exact')) {
        return (Test-NakaLiveRegValueMatches -KindA $Kind -DataA $Data -KindB ([string]$spec.kind) -DataB $spec.exact)
    }
    if ($spec.ContainsKey('regex')) {
        return ([string]$Data -match [string]$spec.regex)
    }
    if ($spec.ContainsKey('any_nonneg_int') -and $spec.any_nonneg_int) {
        return ([int64]$Data -ge 0)
    }
    return $false
}

function Get-NakaLiveExpectedTargetRegSpecs {
    param(
        [Parameter(Mandatory = $true)][string]$KeyRole,
        [Parameter(Mandatory = $true)][string]$TargetDir,
        [Parameter(Mandatory = $true)][string]$LegacyDir,
        [string]$StageVersion = ''
    )
    $tFull = [System.IO.Path]::GetFullPath($TargetDir).TrimEnd('\', '/')
    $lFull = [System.IO.Path]::GetFullPath($LegacyDir).TrimEnd('\', '/')
    $specs = New-Object System.Collections.Hashtable([StringComparer]::OrdinalIgnoreCase)
    if ($KeyRole -eq 'naka_uninstall') {
        if (-not [string]::IsNullOrWhiteSpace($StageVersion)) {
            $specs['DisplayName'] = @{ kind = 'String'; exact = ('NakaLive ' + $StageVersion) }
            $specs['DisplayVersion'] = @{ kind = 'String'; exact = $StageVersion }
        } else {
            $specs['DisplayName'] = @{ kind = 'String'; regex = '^NakaLive\s+\d+\.\d+' }
            $specs['DisplayVersion'] = @{ kind = 'String'; regex = '^\d+\.\d+' }
        }
        $specs['Publisher'] = @{ kind = 'String'; exact = 'NakaLive Contributors' }
        $specs['DisplayIcon'] = @{ kind = 'String'; exact = ((Join-Path $tFull 'NakaLive.exe') + ',0') }
        $specs['InstallLocation'] = @{ kind = 'String'; exact = $tFull }
        $specs['URLInfoAbout'] = @{ kind = 'String'; exact = 'https://github.com/OpenVTS-Live/OpenVTS-Live' }
        $specs['UninstallString'] = @{ kind = 'String'; exact = ('"' + (Join-Path $tFull 'uninst.exe') + '"') }
        $specs['QuietUninstallString'] = @{ kind = 'String'; exact = ('"' + (Join-Path $tFull 'uninst.exe') + '" /S') }
        $specs['NoModify'] = @{ kind = 'DWord'; exact = 1 }
        $specs['NoRepair'] = @{ kind = 'DWord'; exact = 1 }
        $specs['EstimatedSize'] = @{ kind = 'DWord'; any_nonneg_int = $true }
    } elseif ($KeyRole -eq 'naka_app_paths') {
        $specs[''] = @{ kind = 'String'; exact = (Join-Path $tFull 'NakaLive.exe') }
        $specs['Path'] = @{ kind = 'String'; exact = $tFull }
    } elseif ($KeyRole -eq 'legacy_software') {
        $specs['PreservedDataDir'] = @{ kind = 'String'; exact = (Join-Path $lFull 'data') }
        $specs['PreviousInstallDir'] = @{ kind = 'String'; exact = $lFull }
    }
    return $specs
}

function Restore-NakaLiveRegKeyValueLevel {
    param(
        [Parameter(Mandatory = $true)][string]$KeyPath,
        [Parameter(Mandatory = $true)][string]$KeyRole,
        [Parameter(Mandatory = $true)][bool]$OrigExisted,
        [object[]]$OrigValues = @(),
        [hashtable]$ExpectedWritten = @{},
        [ref]$FailedList,
        [ref]$ConflictList
    )
    $sp = Split-NakaLiveRegKeyPath -KeyPath $KeyPath
    $origMap = New-Object System.Collections.Hashtable([StringComparer]::OrdinalIgnoreCase)
    foreach ($ov in @($OrigValues)) {
        $origMap[[string]$ov.name] = $ov
    }
    $rk = $null
    try {
        if (-not $OrigExisted) {
            # New key created by this transaction: delete ONLY values matching ExpectedWritten;
            # keep any foreign/third-party values & subkeys intact, and delete key ONLY if completely empty!
            $rk = $sp.root.OpenSubKey($sp.subKey, $true)
            if ($null -eq $rk) { return }
            $hadConflict = $false
            foreach ($vName in @($rk.GetValueNames())) {
                $kind = [string]$rk.GetValueKind($vName)
                $raw = $rk.GetValue($vName, $null, [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
                $cmpData = if ($kind -eq 'Binary') { [Convert]::ToBase64String([byte[]]$raw) } elseif ($kind -eq 'MultiString') { @([string[]]$raw) } elseif ($kind -eq 'DWord' -or $kind -eq 'QWord') { [int64]$raw } else { [string]$raw }
                if (Test-NakaLiveValueMatchesExpectedSpec -Name $vName -Kind $kind -Data $cmpData -ExpectedSpecs $ExpectedWritten) {
                    $rk.DeleteValue($vName, $false)
                } else {
                    $hadConflict = $true
                    $msg = ('reg_new_key_foreign_value/' + $KeyRole + '/' + $(if ($vName -eq '') { '(Default)' } else { $vName }))
                    if ($null -ne $ConflictList -and $null -ne $ConflictList.Value) { $ConflictList.Value.Add($msg) }
                    if ($null -ne $FailedList -and $null -ne $FailedList.Value) { $FailedList.Value.Add($msg) }
                }
            }
            $remVals = @($rk.GetValueNames()).Count
            $remSubs = @($rk.GetSubKeyNames()).Count
            $rk.Close(); $rk = $null
            if (-not $hadConflict -and $remVals -eq 0 -and $remSubs -eq 0) {
                $sp.root.DeleteSubKey($sp.subKey, $false)
            } elseif ($remSubs -gt 0 -and -not $hadConflict) {
                $msg = ('reg_new_key_has_subkeys_kept/' + $KeyRole)
                if ($null -ne $ConflictList -and $null -ne $ConflictList.Value) { $ConflictList.Value.Add($msg) }
                if ($null -ne $FailedList -and $null -ne $FailedList.Value) { $FailedList.Value.Add($msg) }
            }
            return
        }

        # Pre-existing key: restore missing/our-overwritten values EXACTLY (name + kind + data),
        # remove ONLY extra values matching ExpectedWritten, NEVER clobber or delete third-party values!
        $rk = $sp.root.OpenSubKey($sp.subKey, $true)
        if ($null -eq $rk) {
            $rk = $sp.root.CreateSubKey($sp.subKey, $true)
        }
        $liveNames = New-Object System.Collections.Generic.HashSet[string]([StringComparer]::OrdinalIgnoreCase)
        foreach ($ln in @($rk.GetValueNames())) { [void]$liveNames.Add([string]$ln) }

        # Restore original values (or conflict if third-party changed them)
        foreach ($ov in @($OrigValues)) {
            $vName = [string]$ov.name
            $oKind = [string]$ov.kind
            $oData = $ov.data
            if (-not $liveNames.Contains($vName)) {
                Set-NakaLiveRegTypedValue -Key $rk -Name $vName -Kind $oKind -Data $oData
                continue
            }
            $cKind = [string]$rk.GetValueKind($vName)
            $cRaw = $rk.GetValue($vName, $null, [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
            $cData = if ($cKind -eq 'Binary') { [Convert]::ToBase64String([byte[]]$cRaw) } elseif ($cKind -eq 'MultiString') { @([string[]]$cRaw) } elseif ($cKind -eq 'DWord' -or $cKind -eq 'QWord') { [int64]$cRaw } else { [string]$cRaw }
            if (Test-NakaLiveRegValueMatches -KindA $cKind -DataA $cData -KindB $oKind -DataB $oData) {
                continue
            }
            if (Test-NakaLiveValueMatchesExpectedSpec -Name $vName -Kind $cKind -Data $cData -ExpectedSpecs $ExpectedWritten) {
                Set-NakaLiveRegTypedValue -Key $rk -Name $vName -Kind $oKind -Data $oData
            } else {
                $msg = ('reg_value_modified_foreign_kept/' + $KeyRole + '/' + $(if ($vName -eq '') { '(Default)' } else { $vName }))
                if ($null -ne $ConflictList -and $null -ne $ConflictList.Value) { $ConflictList.Value.Add($msg) }
                if ($null -ne $FailedList -and $null -ne $FailedList.Value) { $FailedList.Value.Add($msg) }
            }
        }

        # Remove ONLY extra values added by this install; KEEP third-party extra values!
        foreach ($vName in @($rk.GetValueNames())) {
            if ($origMap.ContainsKey($vName)) { continue }
            $cKind = [string]$rk.GetValueKind($vName)
            $cRaw = $rk.GetValue($vName, $null, [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
            $cData = if ($cKind -eq 'Binary') { [Convert]::ToBase64String([byte[]]$cRaw) } elseif ($cKind -eq 'MultiString') { @([string[]]$cRaw) } elseif ($cKind -eq 'DWord' -or $cKind -eq 'QWord') { [int64]$cRaw } else { [string]$cRaw }
            if (Test-NakaLiveValueMatchesExpectedSpec -Name $vName -Kind $cKind -Data $cData -ExpectedSpecs $ExpectedWritten) {
                $rk.DeleteValue($vName, $false)
            } else {
                $msg = ('reg_extra_foreign_value_kept/' + $KeyRole + '/' + $(if ($vName -eq '') { '(Default)' } else { $vName }))
                if ($null -ne $ConflictList -and $null -ne $ConflictList.Value) { $ConflictList.Value.Add($msg) }
                if ($null -ne $FailedList -and $null -ne $FailedList.Value) { $FailedList.Value.Add($msg) }
            }
        }
    } catch {
        $msg = ('reg_value_rollback_error/' + $KeyRole + ': ' + $_.Exception.Message)
        if ($null -ne $FailedList -and $null -ne $FailedList.Value) { $FailedList.Value.Add($msg) }
    } finally {
        if ($null -ne $rk) { $rk.Close() }
    }
}

function Backup-NakaLiveTargetState {
    param(
        [Parameter(Mandatory = $true)][string]$TargetDir,
        [Parameter(Mandatory = $true)][string]$LegacyDir,
        [Parameter(Mandatory = $true)][string]$HoldDir,
        [string]$StageDir = '',
        [string]$TxId = '',
        [switch]$SkipRegistryCheck,
        [switch]$BackupShortcuts
    )
    $tFull = [System.IO.Path]::GetFullPath($TargetDir).TrimEnd('\', '/')
    $lFull = [System.IO.Path]::GetFullPath($LegacyDir).TrimEnd('\', '/')
    $isSameDir = $tFull.Equals($lFull, [StringComparison]::OrdinalIgnoreCase)
    $trDir = Join-Path $HoldDir 'target_rollback'
    New-Item -ItemType Directory -Force -Path $trDir | Out-Null

    $stageVersion = ''
    if (-not [string]::IsNullOrWhiteSpace($StageDir)) {
        $sRm = Join-Path $StageDir 'runtime\app\release_manifest.json'
        if (Test-Path -LiteralPath $sRm -PathType Leaf) {
            try {
                $srmObj = Get-Content -LiteralPath $sRm -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
                if ($null -ne $srmObj -and -not [string]::IsNullOrWhiteSpace([string]$srmObj.version)) {
                    $stageVersion = ([string]$srmObj.version).Trim()
                }
            } catch { }
        }
    }

    $targetExisted = (Test-Path -LiteralPath $tFull -PathType Container)
    $trackedRels = New-Object System.Collections.Generic.HashSet[string]([StringComparer]::OrdinalIgnoreCase)
    $stageMap = @{}
    if (-not [string]::IsNullOrWhiteSpace($StageDir) -and (Test-Path -LiteralPath $StageDir -PathType Container)) {
        $sFull = [System.IO.Path]::GetFullPath($StageDir).TrimEnd('\', '/')
        $stack = New-Object System.Collections.Generic.Stack[string]
        $stack.Push($sFull)
        while ($stack.Count -gt 0) {
            $cur = $stack.Pop()
            foreach ($e in @(Get-ChildItem -LiteralPath $cur -Force -ErrorAction SilentlyContinue)) {
                if (Test-OpenVtsReparsePoint -Path $e.FullName) { continue }
                if ($e.PSIsContainer) { $stack.Push($e.FullName); continue }
                $rel = $e.FullName.Substring($sFull.Length).TrimStart('\', '/').Replace('\', '/')
                [void]$trackedRels.Add($rel)
                $stageMap[$rel.ToLowerInvariant()] = [pscustomobject]@{
                    size = [int64]$e.Length
                    sha256 = (Get-OpenVtsFileSha256 -Path $e.FullName)
                }
            }
        }
    }
    foreach ($fixedRel in @('NakaLive.exe', 'uninst.exe', 'runtime/app/release_files.json', 'runtime/app/release_manifest.json', 'data/runtime/installer_handoff.ini')) {
        [void]$trackedRels.Add($fixedRel)
    }

    $fileEntries = New-Object System.Collections.Generic.List[object]
    $filesBackupRoot = Join-Path $trDir 'files'
    foreach ($rel in @($trackedRels | Sort-Object)) {
        $dst = Join-Path $tFull ($rel.Replace('/', '\'))
        $rk = $rel.ToLowerInvariant()
        $sInfo = if ($stageMap.ContainsKey($rk)) { $stageMap[$rk] } else { $null }
        $existed = $false
        $origSize = [int64]0
        $origSha = ''
        $backupRel = ''
        if ((Test-Path -LiteralPath $dst -PathType Leaf) -and -not (Test-OpenVtsReparsePoint -Path $dst)) {
            $existed = $true
            $st = Get-Item -LiteralPath $dst -Force
            $origSize = [int64]$st.Length
            $origSha = Get-OpenVtsFileSha256 -Path $dst
            $backupRel = $rel.Replace('/', '\')
            $bp = Join-Path $filesBackupRoot $backupRel
            $bpp = Split-Path -Parent $bp
            if (-not (Test-Path -LiteralPath $bpp)) { New-Item -ItemType Directory -Force -Path $bpp | Out-Null }
            Copy-Item -LiteralPath $dst -Destination $bp -Force -ErrorAction Stop
        }
        $fileEntries.Add([pscustomobject]@{
            rel = $rel
            existed = $existed
            orig_size = $origSize
            orig_sha256 = $origSha
            backup_rel = $backupRel
            stage_size = $(if ($null -ne $sInfo) { [int64]$sInfo.size } else { [int64]-1 })
            stage_sha256 = $(if ($null -ne $sInfo) { [string]$sInfo.sha256 } else { '' })
        })
    }

    $regEntries = New-Object System.Collections.Generic.List[object]
    if (-not $SkipRegistryCheck) {
        $regDir = Join-Path $trDir 'registry'
        New-Item -ItemType Directory -Force -Path $regDir | Out-Null
        foreach ($rk in (Get-NakaLiveTargetRegKeys)) {
            $snap = Export-NakaLiveRegKeyValues -KeyPath $rk.psKey
            $rExisted = [bool]$snap.existed
            $rFile = ''
            if ($rExisted) {
                $rFile = $rk.file
                $outReg = Join-Path $regDir $rFile
                $exportArgs = 'export ' + (ConvertTo-Win32QuotedArg $rk.regKey) + ' ' + (ConvertTo-Win32QuotedArg $outReg) + ' /y'
                $ep = Start-Process -FilePath 'reg.exe' -ArgumentList $exportArgs -Wait -PassThru -WindowStyle Hidden -ErrorAction Stop
                if ($null -eq $ep -or $ep.ExitCode -ne 0) {
                    $ec = if ($null -eq $ep) { -1 } else { $ep.ExitCode }
                    throw ('导出目标注册表回滚快照失败（' + $rk.regKey + '，exit=' + $ec + '）')
                }
                if (-not (Test-Path -LiteralPath $outReg -PathType Leaf) -or (Get-Item -LiteralPath $outReg -Force).Length -le 0) {
                    throw ('导出目标注册表回滚快照为空（' + $rk.regKey + '）')
                }
            }
            $regEntries.Add([pscustomobject]@{
                name = [string]$rk.name
                ps_key = [string]$rk.psKey
                reg_key = [string]$rk.regKey
                existed = $rExisted
                backup_file = $rFile
                orig_values = @($snap.values)
            })
        }
    }

    $scEntries = New-Object System.Collections.Generic.List[object]
    $smExisted = $false
    if ($BackupShortcuts -or (-not $SkipRegistryCheck)) {
        $programs = Get-NakaLiveProgramsDir
        if (-not [string]::IsNullOrWhiteSpace($programs)) {
            $smExisted = (Test-Path -LiteralPath (Join-Path $programs 'NakaLive') -PathType Container)
        }
        $scDir = Join-Path $trDir 'shortcuts'
        $scIdx = 0
        foreach ($sp in (Get-NakaLiveTargetShortcutPaths)) {
            $sInfo = Get-NakaLiveShortcutInfo -Path $sp
            $sExisted = [bool]$sInfo.exists
            $sBackup = ''
            $sOrigSha = [string]$sInfo.sha256
            if ($sExisted) {
                if (-not (Test-Path -LiteralPath $scDir)) { New-Item -ItemType Directory -Force -Path $scDir | Out-Null }
                $scIdx += 1
                $sBackup = Join-Path $scDir ($scIdx.ToString() + '_' + (Split-Path -Leaf $sp))
                Copy-Item -LiteralPath $sp -Destination $sBackup -Force -ErrorAction Stop
            }
            $scEntries.Add([pscustomobject]@{
                original = $sp
                existed = $sExisted
                backup = $sBackup
                orig_sha256 = $sOrigSha
                orig_target = [string]$sInfo.target
                orig_args = [string]$sInfo.args
            })
        }
    }

    Write-NakaLiveJsonAtomic -Path (Join-Path $HoldDir 'target_rollback_manifest.json') -Data ([ordered]@{
        schema = 4
        owner = 'nakalive-legacy-upgrade'
        tx_id = $TxId
        target_dir = $tFull
        legacy_dir = $lFull
        stage_version = $stageVersion
        is_same_dir = $isSameDir
        target_dir_existed = [bool]$targetExisted
        naka_sm_dir_existed = [bool]$smExisted
        files = $fileEntries.ToArray()
        registry = $regEntries.ToArray()
        shortcuts = $scEntries.ToArray()
    })
}

function Remove-NakaLiveEmptyParentDirsUpTo {
    param(
        [Parameter(Mandatory = $true)][string]$StartDir,
        [Parameter(Mandatory = $true)][string]$StopRoot
    )
    try {
        $stopFull = [System.IO.Path]::GetFullPath($StopRoot).TrimEnd('\', '/')
        $cur = [System.IO.Path]::GetFullPath($StartDir).TrimEnd('\', '/')
        while (-not [string]::IsNullOrWhiteSpace($cur) -and $cur.Length -gt $stopFull.Length -and $cur.StartsWith($stopFull, [StringComparison]::OrdinalIgnoreCase)) {
            if (-not (Test-Path -LiteralPath $cur -PathType Container)) { break }
            if (Test-OpenVtsReparsePoint -Path $cur) { break }
            $rem = @(Get-ChildItem -LiteralPath $cur -Force -ErrorAction SilentlyContinue)
            if ($rem.Count -gt 0) { break }
            Remove-Item -LiteralPath $cur -Force -ErrorAction SilentlyContinue
            $next = Split-Path -Parent $cur
            if ([string]::IsNullOrWhiteSpace($next) -or $next -eq $cur) { break }
            $cur = $next.TrimEnd('\', '/')
        }
    } catch { }
}

function Restore-NakaLiveTargetState {
    param(
        [Parameter(Mandatory = $true)][string]$HoldDir,
        [switch]$SkipRegistryRestore,
        [switch]$SkipShortcutRestore
    )
    $tmPath = Join-Path $HoldDir 'target_rollback_manifest.json'
    if (-not (Test-Path -LiteralPath $tmPath -PathType Leaf)) {
        return @{ ok = $true; failed = @(); conflicts = @() }
    }
    $failed = New-Object System.Collections.Generic.List[string]
    $conflicts = New-Object System.Collections.Generic.List[string]
    try {
        if (Test-OpenVtsReparsePoint -Path $tmPath) {
            return @{ ok = $false; failed = @('target_rollback_manifest_reparse'); conflicts = @() }
        }
        $tm = Get-Content -LiteralPath $tmPath -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
        $tFull = [System.IO.Path]::GetFullPath([string]$tm.target_dir).TrimEnd('\', '/')
        $lFull = [System.IO.Path]::GetFullPath([string]$tm.legacy_dir).TrimEnd('\', '/')
        $isSameDir = [bool]$tm.is_same_dir
        $trFilesRoot = Join-Path $HoldDir 'target_rollback\files'

        Assert-OpenVtsNoReparseAncestors -Path $tFull -Purpose '回滚目标目录改动'

        # 1. Undo ONLY tracked files added or replaced by this transaction
        foreach ($fe in @($tm.files)) {
            $rel = [string]$fe.rel
            $relNorm = $rel.Replace('/', '\')
            $relLower = $rel.ToLowerInvariant()
            $dst = Join-Path $tFull $relNorm
            try {
                Assert-OpenVtsNoReparseAncestors -Path $dst -Purpose ('回滚目标文件 ' + $rel)
            } catch {
                $failed.Add('target_reparse/' + $rel + ': ' + $_.Exception.Message)
                continue
            }
            if ([bool]$fe.existed) {
                $bPath = Join-Path $trFilesRoot ([string]$fe.backup_rel)
                if (-not (Test-Path -LiteralPath $bPath -PathType Leaf)) {
                    $failed.Add('target_backup_missing/' + $rel)
                    continue
                }
                if (Test-Path -LiteralPath $dst -PathType Leaf) {
                    $curSt = Get-Item -LiteralPath $dst -Force
                    $curSha = Get-OpenVtsFileSha256 -Path $dst
                    if ([int64]$curSt.Length -eq [int64]$fe.orig_size -and $curSha -eq [string]$fe.orig_sha256) {
                        continue
                    }
                    # If same-dir and legacy_program_backup already restored uninst.exe, leave it alone
                    if ($isSameDir -and $relLower -eq 'uninst.exe' -and (Test-NakaLiveFilePeBrand -FilePath $dst -Pattern 'OpenVTS-Live')) {
                        continue
                    }
                    # For payload files, only overwrite if it matches what this install wrote (or uninst/handoff changed)
                    $stageSha = [string]$fe.stage_sha256
                    $isKnownOurs = ($stageSha -ne '' -and $curSha -eq $stageSha) -or ($relLower -eq 'uninst.exe' -and (Test-NakaLiveFilePeBrand -FilePath $dst -Pattern 'NakaLive')) -or ($relLower -eq 'data/runtime/installer_handoff.ini') -or ($relLower -eq 'runtime/app/release_files.json')
                    if (-not $isKnownOurs) {
                        $conflicts.Add('target_conflict_kept/' + $rel)
                        $failed.Add('target_conflict_kept/' + $rel)
                        continue
                    }
                } elseif (Test-Path -LiteralPath $dst -PathType Container) {
                    $conflicts.Add('target_type_conflict/' + $rel)
                    $failed.Add('target_type_conflict/' + $rel)
                    continue
                }
                try {
                    $dp = Split-Path -Parent $dst
                    if (-not (Test-Path -LiteralPath $dp)) { New-Item -ItemType Directory -Force -Path $dp | Out-Null }
                    Copy-Item -LiteralPath $bPath -Destination $dst -Force -ErrorAction Stop
                    $rst = Get-Item -LiteralPath $dst -Force
                    if ([int64]$rst.Length -ne [int64]$fe.orig_size -or (Get-OpenVtsFileSha256 -Path $dst) -ne [string]$fe.orig_sha256) {
                        $failed.Add('target_restore_sha_mismatch/' + $rel)
                    }
                } catch {
                    $failed.Add('target_restore/' + $rel + ': ' + $_.Exception.Message)
                }
            } else {
                if (-not (Test-Path -LiteralPath $dst)) { continue }
                if (Test-OpenVtsReparsePoint -Path $dst) {
                    $failed.Add('target_added_reparse/' + $rel)
                    continue
                }
                if (Test-Path -LiteralPath $dst -PathType Container) { continue }
                $curSt = Get-Item -LiteralPath $dst -Force
                $curSha = Get-OpenVtsFileSha256 -Path $dst
                $stageSha = [string]$fe.stage_sha256
                $safeToRemove = $false
                if ($stageSha -ne '' -and [int64]$curSt.Length -eq [int64]$fe.stage_size -and $curSha -eq $stageSha) {
                    $safeToRemove = $true
                } elseif ($relLower -eq 'uninst.exe' -and (Test-NakaLiveFilePeBrand -FilePath $dst -Pattern 'NakaLive')) {
                    $safeToRemove = $true
                } elseif ($relLower -eq 'data/runtime/installer_handoff.ini') {
                    try {
                        $iniRaw = Read-NakaLiveIniText -Path $dst
                        if ($iniRaw -match [regex]::Escape($lFull)) { $safeToRemove = $true }
                    } catch { }
                } elseif ($relLower -eq 'runtime/app/release_files.json') {
                    try {
                        $rf = Get-Content -LiteralPath $dst -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
                        if ($null -ne $rf -and [string]$rf.name -eq 'NakaLive') { $safeToRemove = $true }
                    } catch { }
                }
                if ($safeToRemove) {
                    try {
                        Remove-Item -LiteralPath $dst -Force -ErrorAction Stop
                        Remove-NakaLiveEmptyParentDirsUpTo -StartDir (Split-Path -Parent $dst) -StopRoot $tFull
                    } catch {
                        $failed.Add('target_remove/' + $rel + ': ' + $_.Exception.Message)
                    }
                } else {
                    # Do NOT delete an unrelated/unverified file placed later at the same path!
                    $conflicts.Add('target_added_foreign_kept/' + $rel)
                }
            }
        }
        if (-not [bool]$tm.target_dir_existed -and (Test-Path -LiteralPath $tFull -PathType Container)) {
            $rem = @(Get-ChildItem -LiteralPath $tFull -Force -ErrorAction SilentlyContinue)
            if ($rem.Count -eq 0 -and -not (Test-OpenVtsReparsePoint -Path $tFull)) {
                Remove-Item -LiteralPath $tFull -Force -ErrorAction SilentlyContinue
            }
        }

        # 2. Undo target shortcuts added/replaced by this transaction (NEVER overwrite/delete foreign shortcuts!)
        if (-not $SkipShortcutRestore) {
            foreach ($se in @($tm.shortcuts)) {
                $origSc = [string]$se.original
                if ([string]::IsNullOrWhiteSpace($origSc)) { continue }
                try {
                    if ([bool]$se.existed) {
                        $bakSc = [string]$se.backup
                        if (-not (Test-Path -LiteralPath $bakSc -PathType Leaf)) {
                            $failed.Add('target_shortcut_backup_missing/' + $origSc)
                            continue
                        }
                        if (-not (Test-Path -LiteralPath $origSc)) {
                            $sp = Split-Path -Parent $origSc
                            if (-not (Test-Path -LiteralPath $sp)) { New-Item -ItemType Directory -Force -Path $sp | Out-Null }
                            Copy-Item -LiteralPath $bakSc -Destination $origSc -Force -ErrorAction Stop
                            continue
                        }
                        $curInfo = Get-NakaLiveShortcutInfo -Path $origSc
                        if ($curInfo.exists -and $curInfo.sha256 -eq [string]$se.orig_sha256) {
                            continue
                        }
                        $expScArgs = Get-NakaLiveShortcutExpectedArgs -ShortcutPath $origSc
                        if (Test-NakaLiveShortcutTargetsDir -ShortcutInfo $curInfo -BaseDir $tFull -ExeNames @('NakaLive.exe', 'uninst.exe') -ExpectedArgs $expScArgs -CheckArgs) {
                            Copy-Item -LiteralPath $bakSc -Destination $origSc -Force -ErrorAction Stop
                        } else {
                            $conflicts.Add('target_shortcut_foreign_kept/' + $origSc)
                            $failed.Add('target_shortcut_foreign_kept/' + $origSc)
                        }
                    } else {
                        if (-not (Test-Path -LiteralPath $origSc)) { continue }
                        if (Test-OpenVtsReparsePoint -Path $origSc) {
                            $conflicts.Add('target_shortcut_reparse_kept/' + $origSc)
                            $failed.Add('target_shortcut_reparse_kept/' + $origSc)
                            continue
                        }
                        $curInfo = Get-NakaLiveShortcutInfo -Path $origSc
                        $expScArgs = Get-NakaLiveShortcutExpectedArgs -ShortcutPath $origSc
                        if (Test-NakaLiveShortcutTargetsDir -ShortcutInfo $curInfo -BaseDir $tFull -ExeNames @('NakaLive.exe', 'uninst.exe') -ExpectedArgs $expScArgs -CheckArgs) {
                            Remove-Item -LiteralPath $origSc -Force -ErrorAction Stop
                        } else {
                            $conflicts.Add('target_shortcut_added_foreign_kept/' + $origSc)
                            $failed.Add('target_shortcut_added_foreign_kept/' + $origSc)
                        }
                    }
                } catch {
                    $failed.Add('target_shortcut/' + $origSc + ': ' + $_.Exception.Message)
                }
            }
            if (-not [bool]$tm.naka_sm_dir_existed) {
                $programs = Get-NakaLiveProgramsDir
                if (-not [string]::IsNullOrWhiteSpace($programs)) {
                    $nakaSm = Join-Path $programs 'NakaLive'
                    if ((Test-Path -LiteralPath $nakaSm -PathType Container) -and -not (Test-OpenVtsReparsePoint -Path $nakaSm)) {
                        $remSm = @(Get-ChildItem -LiteralPath $nakaSm -Force -ErrorAction SilentlyContinue)
                        if ($remSm.Count -eq 0) {
                            Remove-Item -LiteralPath $nakaSm -Force -ErrorAction SilentlyContinue
                        }
                    }
                }
            }
        }

        # 3. Value-level rollback of NakaLive HKCU registry keys (and legacy_software handoff values)
        if (-not $SkipRegistryRestore) {
            $stageVer = if ($null -ne $tm.stage_version) { [string]$tm.stage_version } else { '' }
            foreach ($re in @($tm.registry)) {
                $psKey = [string]$re.ps_key
                $rName = [string]$re.name
                $expectedSpecs = Get-NakaLiveExpectedTargetRegSpecs -KeyRole $rName -TargetDir $tFull -LegacyDir $lFull -StageVersion $stageVer
                $origVals = if ($null -ne $re.orig_values) { @($re.orig_values) } else { @() }
                Restore-NakaLiveRegKeyValueLevel -KeyPath $psKey -KeyRole $rName -OrigExisted ([bool]$re.existed) -OrigValues $origVals -ExpectedWritten $expectedSpecs -FailedList ([ref]$failed) -ConflictList ([ref]$conflicts)
            }
        }
    } catch {
        $failed.Add('target_rollback_exception: ' + $_.Exception.Message)
    }
    return @{
        ok = ($failed.Count -eq 0)
        failed = $failed.ToArray()
        conflicts = $conflicts.ToArray()
    }
}

function Test-NakaLiveLegacyRestoreTargetSafe {
    param(
        [Parameter(Mandatory = $true)][string]$LegacyDir,
        [Parameter(Mandatory = $true)][string]$HoldDir,
        [switch]$InProcessRollback
    )
    $conflicts = New-Object System.Collections.Generic.List[string]
    try {
        Assert-OpenVtsNoReparseAncestors -Path $LegacyDir -Purpose '校验恢复目标父链'
    } catch {
        return @{ ok = $false; reason = ('恢复目标路径含符号链接或目录联接点：' + $_.Exception.Message); conflicts = @() }
    }
    if (-not (Test-Path -LiteralPath $LegacyDir)) {
        return @{ ok = $true; reason = ''; conflicts = @() }
    }
    if (Test-OpenVtsReparsePoint -Path $LegacyDir) {
        return @{ ok = $false; reason = ('恢复目标目录本身是符号链接或联接点：' + $LegacyDir); conflicts = @() }
    }

    # Check whether target_rollback_manifest tells us is_same_dir & stage hashes
    $isSameDir = $false
    $stageHashes = @{}
    $tmPath = Join-Path $HoldDir 'target_rollback_manifest.json'
    if (Test-Path -LiteralPath $tmPath -PathType Leaf) {
        try {
            $tm = Get-Content -LiteralPath $tmPath -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
            if ($null -ne $tm) {
                $isSameDir = [bool]$tm.is_same_dir
                foreach ($fe in @($tm.files)) {
                    if (-not [string]::IsNullOrWhiteSpace([string]$fe.stage_sha256)) {
                        $stageHashes[([string]$fe.rel).ToLowerInvariant()] = [string]$fe.stage_sha256
                    }
                }
            }
        } catch { }
    }

    # Ownership check: refuse to overwrite a DIFFERENT program installed later into LegacyDir!
    if (-not $InProcessRollback) {
        $progBackup = Join-Path $HoldDir 'legacy_program_backup'
        $legExe = Join-Path $LegacyDir 'OpenVTS-Live.exe'
        $bakExe = Join-Path $progBackup 'OpenVTS-Live.exe'
        if (Test-Path -LiteralPath $legExe) {
            if (Test-OpenVtsReparsePoint -Path $legExe) {
                return @{ ok = $false; reason = ('恢复目标 OpenVTS-Live.exe 是符号链接：' + $legExe); conflicts = @($legExe) }
            }
            if ((Test-Path -LiteralPath $legExe -PathType Leaf) -and (Test-Path -LiteralPath $bakExe -PathType Leaf)) {
                $curSha = Get-OpenVtsFileSha256 -Path $legExe
                $bakSha = Get-OpenVtsFileSha256 -Path $bakExe
                if ($curSha -ne $bakSha) {
                    $conflicts.Add('OpenVTS-Live.exe（目标已存在内容不同的同名主程序，拒绝覆盖）')
                }
            }
        }
        $legUn = Join-Path $LegacyDir 'uninst.exe'
        $bakUn = Join-Path $progBackup 'uninst.exe'
        if (Test-Path -LiteralPath $legUn) {
            if (Test-OpenVtsReparsePoint -Path $legUn) {
                return @{ ok = $false; reason = ('恢复目标 uninst.exe 是符号链接：' + $legUn); conflicts = @($legUn) }
            }
            if ((Test-Path -LiteralPath $legUn -PathType Leaf) -and (Test-Path -LiteralPath $bakUn -PathType Leaf)) {
                $curSha = Get-OpenVtsFileSha256 -Path $legUn
                $bakSha = Get-OpenVtsFileSha256 -Path $bakUn
                $isOurNakaUninst = ($isSameDir -and (Test-NakaLiveFilePeBrand -FilePath $legUn -Pattern 'NakaLive'))
                if ($curSha -ne $bakSha -and -not $isOurNakaUninst) {
                    $conflicts.Add('uninst.exe（目标已存在来源不同的卸载器，拒绝覆盖）')
                }
            }
        }
        $legRm = Join-Path $LegacyDir 'runtime\app\release_manifest.json'
        if ((Test-Path -LiteralPath $legRm -PathType Leaf) -and -not (Test-OpenVtsReparsePoint -Path $legRm)) {
            try {
                $rm = Get-Content -LiteralPath $legRm -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
                $rmName = [string]$rm.name
                if (-not [string]::IsNullOrWhiteSpace($rmName) -and $rmName -ne 'OpenVTS-Live' -and -not ($isSameDir -and $rmName -eq 'NakaLive')) {
                    $conflicts.Add('runtime/app/release_manifest.json（检测到其他程序：' + $rmName + '，拒绝覆盖）')
                }
            } catch { }
        }
        # Pre-check per-file reparse / type / non-empty foreign conflict in legacy_program_backup/
        if (Test-Path -LiteralPath $progBackup -PathType Container) {
            $pbFull = [System.IO.Path]::GetFullPath($progBackup).TrimEnd('\', '/')
            $stack = New-Object System.Collections.Generic.Stack[string]
            $stack.Push($pbFull)
            while ($stack.Count -gt 0) {
                $cur = $stack.Pop()
                foreach ($e in @(Get-ChildItem -LiteralPath $cur -Force -ErrorAction SilentlyContinue)) {
                    if ($e.PSIsContainer) {
                        if (-not (Test-OpenVtsReparsePoint -Path $e.FullName)) { $stack.Push($e.FullName) }
                        continue
                    }
                    $rel = $e.FullName.Substring($pbFull.Length).TrimStart('\', '/').Replace('\', '/')
                    $relLower = $rel.ToLowerInvariant()
                    $dst = Join-Path $LegacyDir ($rel.Replace('/', '\'))
                    try {
                        Assert-OpenVtsNoReparseAncestors -Path $dst -Purpose ('恢复旧程序文件 ' + $rel)
                    } catch {
                        $conflicts.Add($rel + '（目标路径含链接/联接点）')
                        continue
                    }
                    if (-not (Test-Path -LiteralPath $dst)) { continue }
                    if (Test-Path -LiteralPath $dst -PathType Container) {
                        $conflicts.Add($rel + '（目标同名路径已变成目录，拒绝覆盖）')
                        continue
                    }
                    if ($relLower -in @('openvts-live.exe', 'uninst.exe')) { continue }
                    $curSt = Get-Item -LiteralPath $dst -Force
                    if ([int64]$curSt.Length -eq 0) { continue }
                    $curSha = Get-OpenVtsFileSha256 -Path $dst
                    $bakSha = Get-OpenVtsFileSha256 -Path $e.FullName
                    if ($curSha -eq $bakSha) { continue }
                    if ($isSameDir -and $stageHashes.ContainsKey($relLower) -and $curSha -eq $stageHashes[$relLower]) { continue }
                    $conflicts.Add($rel + '（目标已存在内容不同的非空同名文件，拒绝覆盖）')
                }
            }
        }
    }

    if ($conflicts.Count -gt 0) {
        return @{
            ok = $false
            reason = ('恢复目标可能已被重建或被其他程序复用，已安全停止且未覆盖任何文件：' + ($conflicts.ToArray() -join '; '))
            conflicts = $conflicts.ToArray()
        }
    }
    return @{ ok = $true; reason = ''; conflicts = @() }
}

function Remove-NakaLiveTerminalTxnArtifacts {
    param(
        [string]$HoldDir = '',
        [string]$LegacyDir = '',
        [string]$JournalPath = '',
        [string]$IndexPath = '',
        [string]$ExpectedTxId = ''
    )
    $remaining = New-Object System.Collections.Generic.List[string]
    $errors = New-Object System.Collections.Generic.List[string]

    # 1. Remove hold_dir ONLY if it exists AND passes strict structural + manifest identity checks
    if (-not [string]::IsNullOrWhiteSpace($HoldDir) -and (Test-Path -LiteralPath $HoldDir)) {
        $hv = Test-NakaLiveValidHoldDir -HoldDir $HoldDir -ExpectedLegacyDir $LegacyDir -ExpectedTxId $ExpectedTxId
        if (-not $hv.ok) {
            return @{ ok = $false; remaining = @($HoldDir); reason = ('终态清理拒绝触碰异常暂存目录：' + $hv.reason) }
        }
        $leftoverPyHold = Join-Path $hv.holdFull 'runtime_python_hold'
        if (Test-Path -LiteralPath $leftoverPyHold) {
            return @{ ok = $false; remaining = @($hv.holdFull); reason = ('终态清理检测到暂存目录仍包含未移回的 runtime_python_hold，拒绝删除以保护运行环境：' + $leftoverPyHold) }
        }
        try {
            Remove-Item -LiteralPath $hv.holdFull -Recurse -Force -ErrorAction Stop
        } catch {
            $errors.Add('hold_dir: ' + $_.Exception.Message)
            $remaining.Add($hv.holdFull)
        }
    }

    # 2. Remove journal ONLY if hold_dir is already gone and journal matches owner/tx_id/hold_dir
    if ($remaining.Count -eq 0 -and -not [string]::IsNullOrWhiteSpace($JournalPath) -and (Test-Path -LiteralPath $JournalPath -PathType Leaf)) {
        if (Test-OpenVtsReparsePoint -Path $JournalPath) {
            return @{ ok = $false; remaining = @($JournalPath); reason = ('终态清理拒绝触碰符号链接日志：' + $JournalPath) }
        }
        try {
            $j = Get-Content -LiteralPath $JournalPath -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
            if ($null -eq $j -or [string]$j.owner -ne 'nakalive-legacy-upgrade') {
                return @{ ok = $false; remaining = @($JournalPath); reason = ('终态清理发现归属不匹配的日志，已保留：' + $JournalPath) }
            }
            if (-not [string]::IsNullOrWhiteSpace($ExpectedTxId) -and [string]$j.tx_id -ne $ExpectedTxId) {
                return @{ ok = $false; remaining = @($JournalPath); reason = ('终态清理发现 tx_id 不匹配的日志，已保留：' + $JournalPath) }
            }
            if (-not [string]::IsNullOrWhiteSpace($HoldDir) -and -not [string]::IsNullOrWhiteSpace([string]$j.hold_dir)) {
                $jHold = [System.IO.Path]::GetFullPath([string]$j.hold_dir).TrimEnd('\', '/')
                $eHold = [System.IO.Path]::GetFullPath($HoldDir).TrimEnd('\', '/')
                if (-not $jHold.Equals($eHold, [StringComparison]::OrdinalIgnoreCase)) {
                    return @{ ok = $false; remaining = @($JournalPath); reason = ('终态清理发现 hold_dir 不匹配的日志，已保留：' + $JournalPath) }
                }
            }
            Remove-Item -LiteralPath $JournalPath -Force -ErrorAction Stop
        } catch {
            $errors.Add('journal: ' + $_.Exception.Message)
            $remaining.Add($JournalPath)
        }
    }

    # 3. Remove index LAST, ONLY if hold_dir & journal are gone and index matches owner/tx_id/terminal
    if ($remaining.Count -eq 0 -and -not [string]::IsNullOrWhiteSpace($IndexPath) -and (Test-Path -LiteralPath $IndexPath -PathType Leaf)) {
        if (Test-OpenVtsReparsePoint -Path $IndexPath) {
            return @{ ok = $false; remaining = @($IndexPath); reason = ('终态清理拒绝触碰符号链接索引：' + $IndexPath) }
        }
        try {
            $ix = Get-Content -LiteralPath $IndexPath -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
            if ($null -eq $ix -or [string]$ix.owner -ne 'nakalive-legacy-upgrade') {
                return @{ ok = $false; remaining = @($IndexPath); reason = ('终态清理发现归属不匹配的索引，已保留：' + $IndexPath) }
            }
            if (-not [string]::IsNullOrWhiteSpace($ExpectedTxId) -and [string]$ix.tx_id -ne $ExpectedTxId) {
                return @{ ok = $false; remaining = @($IndexPath); reason = ('终态清理发现 tx_id 不匹配的索引，已保留：' + $IndexPath) }
            }
            if (-not (Test-NakaLiveIsTerminalState ([string]$ix.state))) {
                return @{ ok = $false; remaining = @($IndexPath); reason = ('终态清理发现非终态索引（state=' + [string]$ix.state + '），已保留：' + $IndexPath) }
            }
            Remove-Item -LiteralPath $IndexPath -Force -ErrorAction Stop
        } catch {
            $errors.Add('index: ' + $_.Exception.Message)
            $remaining.Add($IndexPath)
        }
    }

    return @{
        ok = ($remaining.Count -eq 0 -and $errors.Count -eq 0)
        remaining = $remaining.ToArray()
        reason = ($errors.ToArray() -join '; ')
    }
}

function Complete-NakaLiveRollbackCleanup {
    param(
        [Parameter(Mandatory = $true)][string]$IndexPath,
        [Parameter(Mandatory = $true)][string]$JournalPath,
        [Parameter(Mandatory = $true)][string]$ManifestPath,
        [Parameter(Mandatory = $true)][System.Collections.IDictionary]$ManifestPayload,
        [Parameter(Mandatory = $true)][string]$HoldDir,
        [Parameter(Mandatory = $true)][string]$LegacyDir
    )
    # Single atomic terminal marker FIRST so interrupted cleanup stays idempotent!
    Write-NakaLiveTxnState -IndexPath $IndexPath -JournalPath $JournalPath -ManifestPath $ManifestPath -ManifestPayload $ManifestPayload -State 'rolled_back'
    return (Remove-NakaLiveTerminalTxnArtifacts -HoldDir $HoldDir -LegacyDir $LegacyDir -JournalPath $JournalPath -IndexPath $IndexPath -ExpectedTxId ([string]$ManifestPayload.tx_id))
}

function Test-NakaLiveHandoffVerified {
    param(
        [Parameter(Mandatory = $true)][string]$TargetDir,
        [Parameter(Mandatory = $true)][string]$LegacyDir,
        [switch]$SkipRegistryCheck
    )
    $tFull = [System.IO.Path]::GetFullPath($TargetDir).TrimEnd('\', '/')
    $lFull = [System.IO.Path]::GetFullPath($LegacyDir).TrimEnd('\', '/')
    if ($tFull.Equals($lFull, [StringComparison]::OrdinalIgnoreCase)) {
        return @{ ok = $true; reason = '' }
    }
    $legacyData = (Join-Path $lFull 'data').TrimEnd('\', '/')
    if (-not (Test-Path -LiteralPath $legacyData -PathType Container)) {
        return @{ ok = $true; reason = '' }
    }
    $handoffIni = Join-Path $tFull 'data\runtime\installer_handoff.ini'
    if (-not (Test-Path -LiteralPath $handoffIni -PathType Leaf) -or (Test-OpenVtsReparsePoint -Path $handoffIni)) {
        return @{ ok = $false; reason = ('缺少迁移交接文件（拒绝提前提交并销毁备份）：' + $handoffIni) }
    }
    try {
        $iniText = Read-NakaLiveIniText -Path $handoffIni
        $foundPrevData = ''
        $foundPreserved = ''
        foreach ($ln in ($iniText -split '\r?\n')) {
            if ($ln -match '^\s*previous_data_dir\s*=\s*(.+)$') { $foundPrevData = $Matches[1].Trim() }
            if ($ln -match '^\s*preserved_data_dir\s*=\s*(.+)$') { $foundPreserved = $Matches[1].Trim() }
        }
        if ([string]::IsNullOrWhiteSpace($foundPrevData) -or [string]::IsNullOrWhiteSpace($foundPreserved)) {
            return @{ ok = $false; reason = ('迁移交接文件字段不完整（拒绝提前提交）：' + $handoffIni) }
        }
        $p1 = [System.IO.Path]::GetFullPath($foundPrevData).TrimEnd('\', '/')
        $p2 = [System.IO.Path]::GetFullPath($foundPreserved).TrimEnd('\', '/')
        if (-not $p1.Equals($legacyData, [StringComparison]::OrdinalIgnoreCase) -or -not $p2.Equals($legacyData, [StringComparison]::OrdinalIgnoreCase)) {
            return @{ ok = $false; reason = ('迁移交接文件指向与旧版数据目录不一致：' + $p1 + ' / ' + $p2 + ' != ' + $legacyData) }
        }
    } catch {
        return @{ ok = $false; reason = ('读回校验迁移交接文件失败：' + $_.Exception.Message) }
    }
    if (-not $SkipRegistryCheck) {
        $swKey = if (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_LEGACY_SOFTWARE_KEY)) { ConvertTo-PsRegKey ([string]$env:OPENVTS_LEGACY_SOFTWARE_KEY) } else { 'HKCU:\Software\OpenVTS-Live' }
        if (-not (Test-Path -LiteralPath $swKey)) {
            return @{ ok = $false; reason = ('缺少旧版数据保留注册项（拒绝提前提交）：' + $swKey) }
        }
        try {
            $props = Get-ItemProperty -LiteralPath $swKey -ErrorAction Stop
            $regPd = [string]$props.PreservedDataDir
            if ([string]::IsNullOrWhiteSpace($regPd)) {
                return @{ ok = $false; reason = ('旧版数据保留注册项 PreservedDataDir 为空：' + $swKey) }
            }
            $regPdFull = [System.IO.Path]::GetFullPath($regPd).TrimEnd('\', '/')
            if (-not $regPdFull.Equals($legacyData, [StringComparison]::OrdinalIgnoreCase)) {
                return @{ ok = $false; reason = ('旧版数据保留注册项指向不一致：' + $regPdFull + ' != ' + $legacyData) }
            }
        } catch {
            return @{ ok = $false; reason = ('读回校验旧版数据保留注册项失败：' + $_.Exception.Message) }
        }
    }
    return @{ ok = $true; reason = '' }
}

function Restore-NakaLiveQuarantine {
    param(
        [Parameter(Mandatory = $true)][string]$HoldDir,
        [Parameter(Mandatory = $true)][string]$LegacyDir,
        [object[]]$ProtectedFiles = @(),
        [switch]$RestoreLegacyProgram,
        [switch]$InProcessRollback,
        [switch]$SkipTargetRollback,
        [switch]$SkipRegistryRestore,
        [switch]$SkipShortcutRestore,
        [switch]$SkipPythonRuntimeRestore
    )
    $failed = New-Object System.Collections.Generic.List[string]
    $conflicts = New-Object System.Collections.Generic.List[string]
    try {
        Assert-OpenVtsNoReparseAncestors -Path $LegacyDir -Purpose '恢复受保护数据'
        if ($RestoreLegacyProgram) {
            $safe = Test-NakaLiveLegacyRestoreTargetSafe -LegacyDir $LegacyDir -HoldDir $HoldDir -InProcessRollback:$InProcessRollback
            if (-not $safe.ok) {
                foreach ($cItem in @($safe.conflicts)) { $conflicts.Add([string]$cItem) }
                $failed.Add($safe.reason)
                return @{
                    ok = $false
                    failed = $failed.ToArray()
                    conflicts = $conflicts.ToArray()
                    holdDir = $HoldDir
                }
            }
        }
        if (-not (Test-Path -LiteralPath $LegacyDir)) {
            New-Item -ItemType Directory -Force -Path $LegacyDir | Out-Null
        }
        # 0. If whole-directory runtime/python was already moved into a different target dir for reuse,
        #    move it BACK to LegacyDir BEFORE target-state cleanup so empty target dir can be removed cleanly.
        if ($RestoreLegacyProgram -and -not $SkipPythonRuntimeRestore) {
            $pmPath = Join-Path $HoldDir 'protected_assets_manifest.json'
            if ((Test-Path -LiteralPath $pmPath -PathType Leaf) -and -not (Test-OpenVtsReparsePoint -Path $pmPath)) {
                try {
                    $pmObj = Get-Content -LiteralPath $pmPath -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
                    if ($null -ne $pmObj -and $null -ne $pmObj.python_runtime) {
                        $pyMeta = $pmObj.python_runtime
                        $reusedTarget = [string]$pyMeta.reused_target_dir
                        if ([string]$pyMeta.state -eq 'reused_in_target' -and -not [string]::IsNullOrWhiteSpace($reusedTarget)) {
                            $reusedPyDir = Join-Path $reusedTarget 'runtime\python'
                            $origPyDir = Join-Path $LegacyDir 'runtime\python'
                            if ((Test-Path -LiteralPath $reusedPyDir -PathType Container) -and -not (Test-OpenVtsReparsePoint -Path $reusedPyDir)) {
                                $mvBack = Move-NakaLiveRuntimePythonDir -SrcDir $reusedPyDir -DstDir $origPyDir
                                if (-not $mvBack.ok) {
                                    $failed.Add('runtime_python_rollback_from_target: ' + $mvBack.reason)
                                } else {
                                    Remove-NakaLiveEmptyParentDirsUpTo -StartDir (Join-Path $reusedTarget 'runtime') -StopRoot $reusedTarget
                                }
                            }
                        }
                    }
                } catch { }
            }
        }
        # 1. Undo target-side writes FIRST when rolling back the full transaction
        #    (in same-dir mode this restores original release_manifest.json / uninst.exe / scripts
        #    and removes NakaLive.exe BEFORE verifying protected legacy asset SHA-256s;
        #    in diff-dir mode this removes newly installed target files/shortcuts/registry keys).
        if ($RestoreLegacyProgram -and -not $SkipTargetRollback) {
            $tr = Restore-NakaLiveTargetState -HoldDir $HoldDir -SkipRegistryRestore:$SkipRegistryRestore -SkipShortcutRestore:$SkipShortcutRestore
            foreach ($tc in @($tr.conflicts)) { $conflicts.Add([string]$tc) }
            if (-not $tr.ok) {
                foreach ($tf in @($tr.failed)) { $failed.Add([string]$tf) }
            }
        }
        # 2. Restore data/ + runtime_python_hold/ + runtime_assets/ + skills_assets/
        $holdData = Join-Path $HoldDir 'data'
        $origData = Join-Path $LegacyDir 'data'
        if (Test-Path -LiteralPath $holdData -PathType Container) {
            Restore-NakaLiveDirMerge -HoldSubDir $holdData -OrigSubDir $origData -FailedList ([ref]$failed) -ConflictList ([ref]$conflicts)
        }
        if (-not $SkipPythonRuntimeRestore) {
            $holdPyDir = Join-Path $HoldDir 'runtime_python_hold'
            $origPyDir = Join-Path $LegacyDir 'runtime\python'
            if (Test-Path -LiteralPath $holdPyDir -PathType Container) {
                $mvPy = Move-NakaLiveRuntimePythonDir -SrcDir $holdPyDir -DstDir $origPyDir
                if (-not $mvPy.ok) {
                    Restore-NakaLiveDirMerge -HoldSubDir $holdPyDir -OrigSubDir $origPyDir -FailedList ([ref]$failed) -ConflictList ([ref]$conflicts)
                }
            }
        }
        foreach ($bucket in @('runtime_assets', 'skills_assets')) {
            $bucketDir = Join-Path $HoldDir $bucket
            if (-not (Test-Path -LiteralPath $bucketDir -PathType Container)) { continue }
            $bFull = [System.IO.Path]::GetFullPath($bucketDir).TrimEnd('\', '/')
            $stack = New-Object System.Collections.Generic.Stack[string]
            $stack.Push($bFull)
            while ($stack.Count -gt 0) {
                $cur = $stack.Pop()
                foreach ($e in @(Get-ChildItem -LiteralPath $cur -Force -ErrorAction SilentlyContinue)) {
                    if ($e.PSIsContainer) {
                        if (-not (Test-OpenVtsReparsePoint -Path $e.FullName)) { $stack.Push($e.FullName) }
                        continue
                    }
                    $rel = $e.FullName.Substring($bFull.Length).TrimStart('\', '/')
                    $dst = Join-Path $LegacyDir $rel
                    try {
                        Assert-OpenVtsNoReparseAncestors -Path $dst -Purpose ('恢复受保护文件 ' + $rel)
                        Move-NakaLiveFileSafeMerge -SrcPath $e.FullName -DstPath $dst -ConflictList ([ref]$conflicts)
                    } catch {
                        $failed.Add($rel + ': ' + $_.Exception.Message)
                    }
                }
            }
        }
        # 3. Verify SHA-256 of EVERY protected asset file BEFORE touching legacy registry/shortcuts
        foreach ($pf in @($ProtectedFiles)) {
            $restoredPath = Join-Path $LegacyDir ([string]$pf.rel).Replace('/', '\')
            if (-not (Test-Path -LiteralPath $restoredPath -PathType Leaf)) {
                $failed.Add('missing_after_restore: ' + [string]$pf.rel)
                continue
            }
            $st = Get-Item -LiteralPath $restoredPath -Force
            if ([int64]$st.Length -ne [int64]$pf.size -or (Get-OpenVtsFileSha256 -Path $restoredPath) -ne [string]$pf.sha256) {
                $failed.Add('sha_mismatch_after_restore: ' + [string]$pf.rel)
            }
        }
        # 4. Restore FULL legacy program backup (independent copies) and verify SHA-256!
        if ($RestoreLegacyProgram) {
            $progBackup = Join-Path $HoldDir 'legacy_program_backup'
            if (Test-Path -LiteralPath $progBackup -PathType Container) {
                $pbFull = [System.IO.Path]::GetFullPath($progBackup).TrimEnd('\', '/')
                $stack = New-Object System.Collections.Generic.Stack[string]
                $stack.Push($pbFull)
                while ($stack.Count -gt 0) {
                    $cur = $stack.Pop()
                    foreach ($e in @(Get-ChildItem -LiteralPath $cur -Force -ErrorAction SilentlyContinue)) {
                        if ($e.PSIsContainer) {
                            if (-not (Test-OpenVtsReparsePoint -Path $e.FullName)) { $stack.Push($e.FullName) }
                            continue
                        }
                        $rel = $e.FullName.Substring($pbFull.Length).TrimStart('\', '/')
                        $dst = Join-Path $LegacyDir $rel
                        try {
                            Assert-OpenVtsNoReparseAncestors -Path $dst -Purpose ('恢复旧程序文件 ' + $rel)
                            $dp = Split-Path -Parent $dst
                            if (-not (Test-Path -LiteralPath $dp)) { New-Item -ItemType Directory -Force -Path $dp | Out-Null }
                            if (Test-Path -LiteralPath $dst -PathType Container) {
                                $failed.Add('legacy_program_type_conflict/' + $rel)
                                continue
                            }
                            Copy-Item -LiteralPath $e.FullName -Destination $dst -Force -ErrorAction Stop
                        } catch {
                            $failed.Add('legacy_program/' + $rel + ': ' + $_.Exception.Message)
                        }
                    }
                }
                $progManifestPath = Join-Path $HoldDir 'program_backup_manifest.json'
                if (Test-Path -LiteralPath $progManifestPath -PathType Leaf) {
                    try {
                        $pm = Get-Content -LiteralPath $progManifestPath -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
                        foreach ($pfe in @($pm.files)) {
                            $rp = Join-Path $LegacyDir ([string]$pfe.rel).Replace('/', '\')
                            if (-not (Test-Path -LiteralPath $rp -PathType Leaf)) {
                                $failed.Add('missing_program_after_restore: ' + [string]$pfe.rel)
                                continue
                            }
                            $rst = Get-Item -LiteralPath $rp -Force
                            if ([int64]$rst.Length -ne [int64]$pfe.size -or (Get-OpenVtsFileSha256 -Path $rp) -ne [string]$pfe.sha256) {
                                $failed.Add('sha_mismatch_program_after_restore: ' + [string]$pfe.rel)
                            }
                        }
                    } catch {
                        $failed.Add('program_backup_manifest_invalid: ' + $_.Exception.Message)
                    }
                }
            }
            # 4. ONLY restore legacy registry & shortcuts AFTER assets, target rollback, AND legacy program passed 100%!
            if ($failed.Count -eq 0) {
                if (-not $SkipRegistryRestore) {
                    $regDir = Join-Path $HoldDir 'rollback_registry'
                    $legRegSnapPath = Join-Path $regDir 'reg_values_snapshot.json'
                    if (Test-Path -LiteralPath $legRegSnapPath -PathType Leaf) {
                        try {
                            $legSnaps = Get-Content -LiteralPath $legRegSnapPath -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
                            foreach ($ls in @($legSnaps)) {
                                if (-not [bool]$ls.existed) { continue }
                                $role = if ([string]$ls.file -eq 'software_openvts.reg') { 'legacy_software' } else { 'legacy_' + ([string]$ls.file) }
                                $expSpecs = if ($role -eq 'legacy_software') {
                                    Get-NakaLiveExpectedTargetRegSpecs -KeyRole 'legacy_software' -TargetDir $LegacyDir -LegacyDir $LegacyDir
                                } else { @{} }
                                Restore-NakaLiveRegKeyValueLevel -KeyPath ([string]$ls.ps_key) -KeyRole $role -OrigExisted $true -OrigValues @($ls.values) -ExpectedWritten $expSpecs -FailedList ([ref]$failed) -ConflictList ([ref]$conflicts)
                            }
                        } catch {
                            $failed.Add('legacy_registry_snapshot: ' + $_.Exception.Message)
                        }
                    } elseif (Test-Path -LiteralPath $regDir -PathType Container) {
                        # Older snapshot without reg_values_snapshot.json: import only when key is absent (never overwrite foreign live values)
                        foreach ($rf in @(Get-ChildItem -LiteralPath $regDir -Filter '*.reg' -File -ErrorAction SilentlyContinue)) {
                            try {
                                $importArgs = 'import ' + (ConvertTo-Win32QuotedArg $rf.FullName)
                                $rp = Start-Process -FilePath 'reg.exe' -ArgumentList $importArgs -Wait -PassThru -WindowStyle Hidden -ErrorAction Stop
                                if ($null -eq $rp -or $rp.ExitCode -ne 0) {
                                    $failed.Add('registry/' + $rf.Name + ': exit=' + $(if ($null -eq $rp) { -1 } else { $rp.ExitCode }))
                                }
                            } catch {
                                $failed.Add('registry/' + $rf.Name + ': ' + $_.Exception.Message)
                            }
                        }
                    }
                }
                if (-not $SkipShortcutRestore) {
                    $scDir = Join-Path $HoldDir 'rollback_shortcuts'
                    $scMapPath = Join-Path $scDir 'shortcuts_map.json'
                    if (Test-Path -LiteralPath $scMapPath -PathType Leaf) {
                        try {
                            $scEntries = Get-Content -LiteralPath $scMapPath -Raw -Encoding UTF8 | ConvertFrom-Json
                            foreach ($se in @($scEntries)) {
                                $srcSc = [string]$se.backup
                                $dstSc = [string]$se.original
                                if (-not (Test-Path -LiteralPath $srcSc -PathType Leaf)) { continue }
                                if (-not (Test-Path -LiteralPath $dstSc)) {
                                    $sp = Split-Path -Parent $dstSc
                                    if (-not (Test-Path -LiteralPath $sp)) { New-Item -ItemType Directory -Force -Path $sp | Out-Null }
                                    Copy-Item -LiteralPath $srcSc -Destination $dstSc -Force -ErrorAction Stop
                                    continue
                                }
                                $curInfo = Get-NakaLiveShortcutInfo -Path $dstSc
                                $origSha = if ($null -ne $se.orig_sha256) { [string]$se.orig_sha256 } else { (Get-OpenVtsFileSha256 -Path $srcSc) }
                                if ($curInfo.exists -and $curInfo.sha256 -eq $origSha) { continue }
                                $expLegScArgs = Get-NakaLiveShortcutExpectedArgs -ShortcutPath $dstSc
                                if (Test-NakaLiveShortcutTargetsDir -ShortcutInfo $curInfo -BaseDir $LegacyDir -ExeNames @('OpenVTS-Live.exe', 'uninst.exe') -ExpectedArgs $expLegScArgs -CheckArgs) {
                                    Copy-Item -LiteralPath $srcSc -Destination $dstSc -Force -ErrorAction Stop
                                } else {
                                    $conflicts.Add('legacy_shortcut_foreign_kept/' + $dstSc)
                                    $failed.Add('legacy_shortcut_foreign_kept/' + $dstSc)
                                }
                            }
                        } catch {
                            $failed.Add('shortcuts: ' + $_.Exception.Message)
                        }
                    }
                }
            }
        }
    } catch {
        $failed.Add('restore_exception: ' + $_.Exception.Message)
    }
    return @{
        ok = ($failed.Count -eq 0)
        failed = $failed.ToArray()
        conflicts = $conflicts.ToArray()
        holdDir = $HoldDir
    }
}

function Get-NakaLiveLegacyProgramBytes {
    param(
        [Parameter(Mandatory = $true)][string]$LegacyDir,
        [switch]$ExcludeRuntimePython
    )
    $dirFull = [System.IO.Path]::GetFullPath($LegacyDir).TrimEnd('\', '/')
    $pyRootFull = (Join-Path $dirFull 'runtime\python').TrimEnd('\', '/')
    $total = [int64]0
    foreach ($topExe in @('OpenVTS-Live.exe', 'uninst.exe')) {
        $sp = Join-Path $dirFull $topExe
        if ((Test-Path -LiteralPath $sp -PathType Leaf) -and -not (Test-OpenVtsReparsePoint -Path $sp)) {
            $total += [int64](Get-Item -LiteralPath $sp -Force).Length
        }
    }
    foreach ($topName in @('runtime', 'skills')) {
        $topRoot = Join-Path $dirFull $topName
        if (-not ((Test-Path -LiteralPath $topRoot -PathType Container) -and -not (Test-OpenVtsReparsePoint -Path $topRoot))) { continue }
        $stack = New-Object System.Collections.Generic.Stack[string]
        $stack.Push($topRoot)
        while ($stack.Count -gt 0) {
            $cur = $stack.Pop()
            foreach ($e in @(Get-ChildItem -LiteralPath $cur -Force -ErrorAction SilentlyContinue)) {
                if (Test-OpenVtsReparsePoint -Path $e.FullName) { continue }
                if ($e.PSIsContainer) {
                    if ($ExcludeRuntimePython -and $topName -eq 'runtime' -and $e.FullName.TrimEnd('\', '/').Equals($pyRootFull, [StringComparison]::OrdinalIgnoreCase)) {
                        continue
                    }
                    $stack.Push($e.FullName)
                    continue
                }
                $total += [int64]$e.Length
            }
        }
    }
    return $total
}

function Backup-NakaLiveLegacyProgramAndMeta {
    param(
        [Parameter(Mandatory = $true)][string]$LegacyDir,
        [Parameter(Mandatory = $true)][string]$HoldDir,
        [string]$LegacyUninstRegKey = '',
        [string]$LegacyAppPathsRegKey = '',
        [string]$LegacySoftwareRegKey = '',
        [switch]$SkipRegistryCheck,
        [switch]$BackupShortcuts,
        [switch]$ExcludeRuntimePython
    )
    $dirFull = [System.IO.Path]::GetFullPath($LegacyDir).TrimEnd('\', '/')
    $pyRootFull = (Join-Path $dirFull 'runtime\python').TrimEnd('\', '/')
    $progBackup = Join-Path $HoldDir 'legacy_program_backup'
    New-Item -ItemType Directory -Force -Path $progBackup | Out-Null
    $progEntries = New-Object System.Collections.Generic.List[object]

    # Always make INDEPENDENT COPIES for small legacy program files (runtime/python is protected via whole-dir Move-Item!).
    foreach ($topExe in @('OpenVTS-Live.exe', 'uninst.exe')) {
        $sp = Join-Path $dirFull $topExe
        if ((Test-Path -LiteralPath $sp -PathType Leaf) -and -not (Test-OpenVtsReparsePoint -Path $sp)) {
            $dst = Join-Path $progBackup $topExe
            Copy-Item -LiteralPath $sp -Destination $dst -Force -ErrorAction Stop
            $st = Get-Item -LiteralPath $dst -Force
            $progEntries.Add([pscustomobject]@{ rel = $topExe; size = [int64]$st.Length; sha256 = (Get-OpenVtsFileSha256 -Path $dst) })
        }
    }
    foreach ($topName in @('runtime', 'skills')) {
        $topRoot = Join-Path $dirFull $topName
        if (-not ((Test-Path -LiteralPath $topRoot -PathType Container) -and -not (Test-OpenVtsReparsePoint -Path $topRoot))) { continue }
        $stack = New-Object System.Collections.Generic.Stack[string]
        $stack.Push($topRoot)
        while ($stack.Count -gt 0) {
            $cur = $stack.Pop()
            foreach ($e in @(Get-ChildItem -LiteralPath $cur -Force -ErrorAction Stop)) {
                if (Test-OpenVtsReparsePoint -Path $e.FullName) { continue }
                if ($e.PSIsContainer) {
                    if ($ExcludeRuntimePython -and $topName -eq 'runtime' -and $e.FullName.TrimEnd('\', '/').Equals($pyRootFull, [StringComparison]::OrdinalIgnoreCase)) {
                        continue
                    }
                    $stack.Push($e.FullName)
                    continue
                }
                $rel = $e.FullName.Substring($dirFull.Length).TrimStart('\', '/')
                $dst = Join-Path $progBackup $rel
                $dp = Split-Path -Parent $dst
                if (-not (Test-Path -LiteralPath $dp)) { New-Item -ItemType Directory -Force -Path $dp | Out-Null }
                Copy-Item -LiteralPath $e.FullName -Destination $dst -Force -ErrorAction Stop
                $st = Get-Item -LiteralPath $dst -Force
                $progEntries.Add([pscustomobject]@{ rel = $rel.Replace('\', '/'); size = [int64]$st.Length; sha256 = (Get-OpenVtsFileSha256 -Path $dst) })
            }
        }
    }
    Write-NakaLiveJsonAtomic -Path (Join-Path $HoldDir 'program_backup_manifest.json') -Data ([ordered]@{
        schema = 3
        owner = 'nakalive-legacy-upgrade'
        legacy_dir = $dirFull
        excluded_runtime_python = [bool]$ExcludeRuntimePython
        file_count = $progEntries.Count
        files = $progEntries.ToArray()
    })

    if (-not $SkipRegistryCheck) {
        $regDir = Join-Path $HoldDir 'rollback_registry'
        New-Item -ItemType Directory -Force -Path $regDir | Out-Null
        $regKeys = Get-NakaLiveLegacyRegKeys -UninstallKey $LegacyUninstRegKey -AppPathsKey $LegacyAppPathsRegKey -SoftwareKey $LegacySoftwareRegKey
        $regSnaps = New-Object System.Collections.Generic.List[object]
        foreach ($rk in $regKeys) {
            $snap = Export-NakaLiveRegKeyValues -KeyPath $rk.psKey
            if ([bool]$snap.existed) {
                $outReg = Join-Path $regDir $rk.file
                $exportArgs = 'export ' + (ConvertTo-Win32QuotedArg $rk.regKey) + ' ' + (ConvertTo-Win32QuotedArg $outReg) + ' /y'
                $ep = Start-Process -FilePath 'reg.exe' -ArgumentList $exportArgs -Wait -PassThru -WindowStyle Hidden -ErrorAction Stop
                if ($null -eq $ep -or $ep.ExitCode -ne 0) {
                    $ec = if ($null -eq $ep) { -1 } else { $ep.ExitCode }
                    throw ('导出旧注册表回滚备份失败（' + $rk.regKey + '，exit=' + $ec + '）')
                }
                if (-not (Test-Path -LiteralPath $outReg -PathType Leaf) -or (Get-Item -LiteralPath $outReg -Force).Length -le 0) {
                    throw ('导出旧注册表回滚备份为空（' + $rk.regKey + '）')
                }
                $regSnaps.Add([pscustomobject]@{
                    file = [string]$rk.file
                    ps_key = [string]$rk.psKey
                    reg_key = [string]$rk.regKey
                    existed = $true
                    values = @($snap.values)
                })
            }
        }
        Write-NakaLiveJsonAtomic -Path (Join-Path $regDir 'reg_values_snapshot.json') -Data ($regSnaps.ToArray())
    }

    if ($BackupShortcuts -or (-not $SkipRegistryCheck)) {
        $scDir = Join-Path $HoldDir 'rollback_shortcuts'
        $scMap = New-Object System.Collections.Generic.List[object]
        $desktop = Get-NakaLiveDesktopDir
        $programs = Get-NakaLiveProgramsDir
        $smDir = if (-not [string]::IsNullOrWhiteSpace($programs)) { Join-Path $programs 'OpenVTS-Live' } else { '' }
        $candidates = @()
        if (-not [string]::IsNullOrWhiteSpace($desktop) -and (Test-Path -LiteralPath (Join-Path $desktop 'OpenVTS-Live.lnk') -PathType Leaf)) {
            $candidates += (Join-Path $desktop 'OpenVTS-Live.lnk')
        }
        if (-not [string]::IsNullOrWhiteSpace($smDir) -and (Test-Path -LiteralPath $smDir -PathType Container)) {
            $candidates += @(Get-ChildItem -LiteralPath $smDir -Filter '*.lnk' -File -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
        }
        if ($candidates.Count -gt 0) {
            New-Item -ItemType Directory -Force -Path $scDir | Out-Null
            $idx = 0
            foreach ($cp in $candidates) {
                $idx += 1
                $sInfo = Get-NakaLiveShortcutInfo -Path $cp
                $bp = Join-Path $scDir ($idx.ToString() + '_' + (Split-Path -Leaf $cp))
                Copy-Item -LiteralPath $cp -Destination $bp -Force -ErrorAction Stop
                $scMap.Add([pscustomobject]@{
                    original = $cp
                    backup = $bp
                    orig_sha256 = [string]$sInfo.sha256
                    orig_target = [string]$sInfo.target
                    orig_args = [string]$sInfo.args
                })
            }
            Write-NakaLiveJsonAtomic -Path (Join-Path $scDir 'shortcuts_map.json') -Data ($scMap.ToArray())
        }
    }
}

function Write-NakaLiveAuditManifestUnique {
    param(
        [Parameter(Mandatory = $true)][string]$LegacyDir,
        [Parameter(Mandatory = $true)][string]$SourceManifestPath
    )
    $auditDir = Join-Path $LegacyDir 'data\runtime'
    New-Item -ItemType Directory -Force -Path $auditDir | Out-Null
    $primary = Join-Path $auditDir 'legacy_protected_manifest.json'
    if (-not (Test-Path -LiteralPath $primary)) {
        Copy-Item -LiteralPath $SourceManifestPath -Destination $primary -ErrorAction Stop
        return $primary
    }
    $stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssZ')
    $uniq = Join-Path $auditDir ('legacy_protected_manifest.' + $stamp + '-' + [Guid]::NewGuid().ToString('N').Substring(0, 6) + '.json')
    Copy-Item -LiteralPath $SourceManifestPath -Destination $uniq -ErrorAction Stop
    return $uniq
}

function Test-NakaLiveValidHoldDir {
    param(
        [Parameter(Mandatory = $true)][string]$HoldDir,
        [string]$ExpectedLegacyDir = '',
        [string]$ExpectedTxId = ''
    )
    if ([string]::IsNullOrWhiteSpace($HoldDir)) {
        return @{ ok = $false; reason = '暂存目录路径为空' }
    }
    try {
        $holdFull = [System.IO.Path]::GetFullPath($HoldDir).TrimEnd('\', '/')
        Assert-OpenVtsNoReparseAncestors -Path $holdFull -Purpose '校验恢复暂存目录'
    } catch {
        return @{ ok = $false; reason = ('恢复暂存目录含符号链接或联接点：' + $_.Exception.Message) }
    }
    if (-not (Test-Path -LiteralPath $holdFull -PathType Container)) {
        return @{ ok = $false; reason = ('恢复暂存目录不存在：' + $holdFull) }
    }
    $leaf = Split-Path -Leaf $holdFull
    if ($leaf -notmatch '^\.nakalive-preserve-[0-9a-f]{8,}$') {
        return @{ ok = $false; reason = ('恢复暂存目录命名非法：' + $holdFull) }
    }
    $mp = Join-Path $holdFull 'protected_assets_manifest.json'
    if (-not (Test-Path -LiteralPath $mp -PathType Leaf)) {
        return @{ ok = $false; reason = ('缺少保护清单 protected_assets_manifest.json（拒绝无清单恢复）：' + $holdFull) }
    }
    if (Test-OpenVtsReparsePoint -Path $mp) {
        return @{ ok = $false; reason = ('保护清单是符号链接或联接点：' + $mp) }
    }
    try {
        $m = Get-Content -LiteralPath $mp -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
    } catch {
        return @{ ok = $false; reason = ('保护清单损坏无法解析：' + $mp + '（' + $_.Exception.Message + '）') }
    }
    if ($null -eq $m) { return @{ ok = $false; reason = ('保护清单为空：' + $mp) } }
    $mOwner = [string]$m.owner
    if (-not [string]::IsNullOrWhiteSpace($mOwner) -and $mOwner -ne 'nakalive-legacy-upgrade') {
        return @{ ok = $false; reason = ('保护清单归属不匹配：' + $mOwner) }
    }
    $mLeg = ''
    try { $mLeg = [System.IO.Path]::GetFullPath([string]$m.legacy_dir).TrimEnd('\', '/') } catch { return @{ ok = $false; reason = '保护清单 legacy_dir 无效' } }
    if (-not [string]::IsNullOrWhiteSpace($ExpectedLegacyDir)) {
        $expLeg = [System.IO.Path]::GetFullPath($ExpectedLegacyDir).TrimEnd('\', '/')
        if (-not $mLeg.Equals($expLeg, [StringComparison]::OrdinalIgnoreCase)) {
            return @{ ok = $false; reason = ('保护清单 legacy_dir 与事务不一致：' + $mLeg + ' != ' + $expLeg) }
        }
    }
    $expectedParent = Split-Path -Parent $mLeg
    $holdParent = Split-Path -Parent $holdFull
    if (-not $holdParent.Equals($expectedParent, [StringComparison]::OrdinalIgnoreCase)) {
        return @{ ok = $false; reason = ('恢复暂存目录不在旧安装同父目录下（拒绝越界恢复）：' + $holdFull) }
    }
    if (-not [string]::IsNullOrWhiteSpace([string]$m.hold_dir)) {
        $mHold = [System.IO.Path]::GetFullPath([string]$m.hold_dir).TrimEnd('\', '/')
        if (-not $mHold.Equals($holdFull, [StringComparison]::OrdinalIgnoreCase)) {
            return @{ ok = $false; reason = ('保护清单 hold_dir 与实际路径不一致：' + $mHold + ' != ' + $holdFull) }
        }
    }
    $mTxId = [string]$m.tx_id
    if (-not [string]::IsNullOrWhiteSpace($ExpectedTxId) -and $mTxId -ne $ExpectedTxId) {
        return @{ ok = $false; reason = ('保护清单 tx_id 与事务不一致：' + $mTxId + ' != ' + $ExpectedTxId) }
    }
    if ($null -eq $m.files) {
        return @{ ok = $false; reason = ('保护清单缺少 files 列表：' + $mp) }
    }
    return @{ ok = $true; holdFull = $holdFull; manifestPath = $mp; manifest = $m; legacyFull = $mLeg; txId = $mTxId }
}

function Write-NakaLiveTxnState {
    param(
        [Parameter(Mandatory = $true)][string]$IndexPath,
        [Parameter(Mandatory = $true)][string]$JournalPath,
        [Parameter(Mandatory = $true)][string]$ManifestPath,
        [Parameter(Mandatory = $true)][System.Collections.IDictionary]$ManifestPayload,
        [Parameter(Mandatory = $true)][string]$State,
        [int]$UninstPid = 0,
        [string]$UninstStartUtc = ''
    )
    $nowUtc = (Get-Date).ToUniversalTime().ToString('o')
    $ManifestPayload.state = $State
    $ManifestPayload.updated_at = $nowUtc
    if ($UninstPid -gt 0) {
        $ManifestPayload.uninst_pid = $UninstPid
        $ManifestPayload.uninst_pid_start_utc = $UninstStartUtc
    }
    $summary = [ordered]@{
        schema = 3
        owner = 'nakalive-legacy-upgrade'
        tx_id = [string]$ManifestPayload.tx_id
        state = $State
        legacy_dir = [string]$ManifestPayload.legacy_dir
        target_dir = [string]$ManifestPayload.target_dir
        hold_dir = [string]$ManifestPayload.hold_dir
        manifest_path = $ManifestPath
        journal_path = $JournalPath
        pid = [int]$ManifestPayload.pid
        pid_start_utc = [string]$ManifestPayload.pid_start_utc
        uninst_pid = [int]$ManifestPayload.uninst_pid
        uninst_pid_start_utc = [string]$ManifestPayload.uninst_pid_start_utc
        updated_at = $nowUtc
    }
    if ($State -in @('committed', 'rolled_back')) {
        # Single atomic terminal marker: index FIRST so crash during cleanup NEVER flips outcome!
        Write-NakaLiveJsonAtomic -Path $IndexPath -Data $summary
        Write-NakaLiveJsonAtomic -Path $JournalPath -Data $summary
        Write-NakaLiveJsonAtomic -Path $ManifestPath -Data $ManifestPayload
    } else {
        Write-NakaLiveJsonAtomic -Path $ManifestPath -Data $ManifestPayload
        Write-NakaLiveJsonAtomic -Path $JournalPath -Data $summary
        Write-NakaLiveJsonAtomic -Path $IndexPath -Data $summary
    }
}

function Test-NakaLiveHoldDirStructural {
    param(
        [Parameter(Mandatory = $true)][string]$HoldDir,
        [Parameter(Mandatory = $true)][string]$LegacyDir
    )
    if ([string]::IsNullOrWhiteSpace($HoldDir) -or [string]::IsNullOrWhiteSpace($LegacyDir)) {
        return @{ ok = $false; reason = '暂存目录或旧版目录为空' }
    }
    try {
        $holdFull = [System.IO.Path]::GetFullPath($HoldDir).TrimEnd('\', '/')
        $legFull = [System.IO.Path]::GetFullPath($LegacyDir).TrimEnd('\', '/')
        Assert-OpenVtsNoReparseAncestors -Path $holdFull -Purpose '校验暂存目录结构'
    } catch {
        return @{ ok = $false; reason = ('暂存目录含符号链接或路径无效：' + $_.Exception.Message) }
    }
    $leaf = Split-Path -Leaf $holdFull
    if ($leaf -notmatch '^\.nakalive-preserve-[0-9a-f]{8,}$') {
        return @{ ok = $false; reason = ('暂存目录命名非法：' + $holdFull) }
    }
    $holdParent = Split-Path -Parent $holdFull
    $legParent = Split-Path -Parent $legFull
    if ([string]::IsNullOrWhiteSpace($holdParent) -or [string]::IsNullOrWhiteSpace($legParent) -or -not $holdParent.Equals($legParent, [StringComparison]::OrdinalIgnoreCase)) {
        return @{ ok = $false; reason = ('暂存目录不在旧安装同父目录下（拒绝越界指针）：' + $holdFull) }
    }
    return @{ ok = $true; holdFull = $holdFull; legacyFull = $legFull }
}

function Get-NakaLiveCandidateParentDirs {
    param(
        [string]$LegacyDir = '',
        [string]$TargetDir = '',
        [string]$RecoverLegacyDir = '',
        [switch]$SkipRegistryHint
    )
    $dirs = New-Object System.Collections.Generic.List[string]
    $hintDirs = New-Object System.Collections.Generic.List[string]
    foreach ($d in @($LegacyDir, $TargetDir, $RecoverLegacyDir)) {
        if (-not [string]::IsNullOrWhiteSpace($d)) { $hintDirs.Add($d) }
    }
    if (-not $SkipRegistryHint) {
        # Read-only hints for cross-drive non-default legacy dirs when index was deleted (NO whole-disk scan!)
        $swKey = if (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_LEGACY_SOFTWARE_KEY)) { ConvertTo-PsRegKey ([string]$env:OPENVTS_LEGACY_SOFTWARE_KEY) } else { 'HKCU:\Software\OpenVTS-Live' }
        if (Test-Path -LiteralPath $swKey) {
            try {
                $props = Get-ItemProperty -LiteralPath $swKey -ErrorAction SilentlyContinue
                if (-not [string]::IsNullOrWhiteSpace([string]$props.PreviousInstallDir)) { $hintDirs.Add([string]$props.PreviousInstallDir) }
                if (-not [string]::IsNullOrWhiteSpace([string]$props.PreservedDataDir)) {
                    $pd = ([string]$props.PreservedDataDir).TrimEnd('\', '/')
                    if ((Split-Path -Leaf $pd) -ieq 'data') { $hintDirs.Add((Split-Path -Parent $pd)) }
                }
            } catch { }
        }
    }
    foreach ($d in $hintDirs) {
        if ([string]::IsNullOrWhiteSpace($d)) { continue }
        try {
            $full = [System.IO.Path]::GetFullPath($d).TrimEnd('\', '/')
            if ($full.Length -le 3) { continue }
            $leaf = Split-Path -Leaf $full
            if ($leaf -match '^\.nakalive-preserve-[0-9a-f]{8,}$') {
                $parent = Split-Path -Parent $full
            } else {
                $parent = Split-Path -Parent $full
            }
            if (-not [string]::IsNullOrWhiteSpace($parent) -and (Test-Path -LiteralPath $parent -PathType Container)) {
                if (-not (Test-OpenVtsReparsePoint -Path $parent) -and -not ($dirs -contains $parent)) { $dirs.Add($parent) }
            }
        } catch { }
    }
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $prog = Join-Path $env:LOCALAPPDATA 'Programs'
        if ((Test-Path -LiteralPath $prog -PathType Container) -and -not (Test-OpenVtsReparsePoint -Path $prog) -and -not ($dirs -contains $prog)) {
            $dirs.Add($prog)
        }
    }
    return @($dirs)
}

function Test-NakaLiveHasBlockingPendingTxn {
    param(
        [string]$TargetDir = '',
        [string]$LegacyDir = '',
        [string]$TxnIndexPath = '',
        [string]$AllowActiveTxnId = ''
    )
    $indexPath = Get-NakaLiveTxnIndexPath -ExplicitPath $TxnIndexPath
    if (Test-Path -LiteralPath $indexPath -PathType Leaf) {
        if (Test-OpenVtsReparsePoint -Path $indexPath) {
            return @{ blocked = $true; reason = ('事务索引文件是符号链接，已拒绝继续：' + $indexPath) }
        }
        try {
            $ix = Get-Content -LiteralPath $indexPath -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
            if ($null -ne $ix) {
                $ixState = [string]$ix.state
                $ixTx = [string]$ix.tx_id
                if (-not (Test-NakaLiveIsTerminalState $ixState)) {
                    if ([string]::IsNullOrWhiteSpace($AllowActiveTxnId) -or $ixTx -ne $AllowActiveTxnId) {
                        return @{ blocked = $true; reason = ('检测到未决的旧版升级事务（tx=' + $ixTx + '，state=' + $ixState + '），请先完成恢复再继续：' + $indexPath) }
                    }
                }
            }
        } catch {
            return @{ blocked = $true; reason = ('事务索引文件损坏无法解析，已拒绝覆盖：' + $indexPath) }
        }
    }
    foreach ($pd in (Get-NakaLiveCandidateParentDirs -LegacyDir $LegacyDir -TargetDir $TargetDir)) {
        $jp = Join-Path $pd '.nakalive-preserve-journal.json'
        if (Test-Path -LiteralPath $jp -PathType Leaf) {
            try {
                $j = Get-Content -LiteralPath $jp -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
                if ($null -ne $j -and -not (Test-NakaLiveIsTerminalState ([string]$j.state))) {
                    $jTx = [string]$j.tx_id
                    if ([string]::IsNullOrWhiteSpace($AllowActiveTxnId) -or $jTx -ne $AllowActiveTxnId) {
                        return @{ blocked = $true; reason = ('检测到未决的恢复日志（state=' + [string]$j.state + '），请先完成恢复再继续：' + $jp) }
                    }
                }
            } catch {
                return @{ blocked = $true; reason = ('恢复日志损坏无法解析，已拒绝覆盖：' + $jp) }
            }
        }
    }
    return @{ blocked = $false; reason = '' }
}

function Invoke-NakaLiveCommitPendingTxn {
    param(
        [string]$TargetDir = '',
        [string]$TxnIndexPath = '',
        [switch]$RequireHandoff,
        [switch]$SkipRegistryCheck
    )
    $indexPath = Get-NakaLiveTxnIndexPath -ExplicitPath $TxnIndexPath
    if (-not (Test-Path -LiteralPath $indexPath -PathType Leaf)) {
        Write-Output 'LEGACY_COMMIT_ABORT: 未找到待提交的旧版升级事务索引。'
        return 18
    }
    try {
        $ix = Get-Content -LiteralPath $indexPath -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
    } catch {
        Write-Output ('LEGACY_COMMIT_ABORT: 事务索引损坏无法解析：' + $indexPath)
        return 18
    }
    if ($null -eq $ix -or [string]$ix.owner -ne 'nakalive-legacy-upgrade') {
        Write-Output 'LEGACY_COMMIT_ABORT: 事务索引归属无效。'
        return 18
    }
    $txId = [string]$ix.tx_id
    $holdDir = [string]$ix.hold_dir
    $legDir = [string]$ix.legacy_dir
    $journalPath = if (-not [string]::IsNullOrWhiteSpace([string]$ix.journal_path)) { [string]$ix.journal_path } else { Get-NakaLivePreserveJournalPath -LegacyDir $legDir }
    $effTarget = if (-not [string]::IsNullOrWhiteSpace($TargetDir)) { [System.IO.Path]::GetFullPath($TargetDir).TrimEnd('\', '/') } else { [string]$ix.target_dir }

    # Idempotent retry for already-committed transaction (works even if hold_dir is already gone!)
    if ([string]$ix.state -in @('committed', 'cleaned', 'completed')) {
        $cl = Remove-NakaLiveTerminalTxnArtifacts -HoldDir $holdDir -LegacyDir $legDir -JournalPath $journalPath -IndexPath $indexPath -ExpectedTxId $txId
        if (-not $cl.ok) {
            Write-Output ('LEGACY_COMMIT_PENDING_CLEANUP: 事务已提交，残留指针待下次清理（' + $cl.reason + '）。')
            return 0
        }
        Write-Output ('LEGACY_COMMIT_OK: 事务已提交并完成残留清理（' + $txId + '）。')
        return 0
    }
    if ([string]$ix.state -ne 'finalizing') {
        Write-Output ('LEGACY_COMMIT_ABORT: 事务状态不允许提交（state=' + [string]$ix.state + '）。')
        return 18
    }
    $hv = Test-NakaLiveValidHoldDir -HoldDir $holdDir -ExpectedLegacyDir $legDir -ExpectedTxId $txId
    if (-not $hv.ok) {
        Write-Output ('LEGACY_COMMIT_ABORT: ' + $hv.reason)
        return 18
    }
    if (-not [string]::IsNullOrWhiteSpace($effTarget)) {
        if (-not (Test-Path -LiteralPath (Join-Path $effTarget 'NakaLive.exe') -PathType Leaf) -or -not (Test-Path -LiteralPath (Join-Path $effTarget 'uninst.exe') -PathType Leaf)) {
            Write-Output ('LEGACY_COMMIT_ABORT: 新版 NakaLive.exe 或 uninst.exe 尚未完整落地，拒绝提交：' + $effTarget)
            return 18
        }
    }
    if ($RequireHandoff -and -not [string]::IsNullOrWhiteSpace($effTarget)) {
        $hf = Test-NakaLiveHandoffVerified -TargetDir $effTarget -LegacyDir $legDir -SkipRegistryCheck:$SkipRegistryCheck
        if (-not $hf.ok) {
            Write-Output ('LEGACY_COMMIT_ABORT: ' + $hf.reason)
            return 18
        }
    }
    $manifestHt = [ordered]@{}
    foreach ($prop in $hv.manifest.PSObject.Properties) { $manifestHt[$prop.Name] = $prop.Value }
    if ((Test-Path -LiteralPath (Join-Path $legDir 'data') -PathType Container) -or (@($hv.manifest.files).Count -gt 0)) {
        [void](Write-NakaLiveAuditManifestUnique -LegacyDir $legDir -SourceManifestPath $hv.manifestPath)
    }
    # SINGLE ATOMIC COMMIT POINT (index written first!)
    Write-NakaLiveTxnState -IndexPath $indexPath -JournalPath $journalPath -ManifestPath $hv.manifestPath -ManifestPayload $manifestHt -State 'committed'
    [void](Remove-NakaLiveTerminalTxnArtifacts -HoldDir $hv.holdFull -LegacyDir $legDir -JournalPath $journalPath -IndexPath $indexPath -ExpectedTxId $txId)
    Write-Output ('LEGACY_COMMIT_OK: 已提交旧版升级事务并清理备份（' + $txId + '）。')
    return 0
}

function Invoke-NakaLiveRecoverPendingPreserve {
    param(
        [string]$LegacyDir = '',
        [string]$TargetDir = '',
        [string]$TxnIndexPath = '',
        [string]$RecoverLegacyDir = '',
        [switch]$SkipRegistryRestore,
        [switch]$SkipShortcutRestore
    )
    $indexPath = Get-NakaLiveTxnIndexPath -ExplicitPath $TxnIndexPath
    $candidates = New-Object System.Collections.Generic.List[hashtable]
    $seenHolds = New-Object System.Collections.Generic.HashSet[string]([StringComparer]::OrdinalIgnoreCase)

    # Validate explicit RecoverLegacyDir strictly (never silently ignore an untrusted pointer!)
    $explicitRecFull = ''
    if (-not [string]::IsNullOrWhiteSpace($RecoverLegacyDir)) {
        try {
            $explicitRecFull = [System.IO.Path]::GetFullPath($RecoverLegacyDir).TrimEnd('\', '/')
            if ($explicitRecFull.Length -le 3) {
                return @{ ok = $false; found = $true; action = 'error'; reason = ('指定的恢复路径不能是磁盘根目录：' + $explicitRecFull) }
            }
            Assert-OpenVtsNoReparseAncestors -Path $explicitRecFull -Purpose '校验指定恢复路径'
        } catch {
            return @{ ok = $false; found = $true; action = 'error'; reason = ('指定的恢复路径不可信或含链接：' + $_.Exception.Message) }
        }
        $recLeaf = Split-Path -Leaf $explicitRecFull
        if ($recLeaf -match '^\.nakalive-preserve-[0-9a-f]{8,}$') {
            $hvExp = Test-NakaLiveValidHoldDir -HoldDir $explicitRecFull
            if (-not $hvExp.ok) {
                return @{ ok = $false; found = $true; action = 'error'; reason = ('指定的暂存目录校验失败：' + $hvExp.reason) }
            }
            $candidates.Add(@{ source = 'explicit_hold'; state = [string]$hvExp.manifest.state; txId = $hvExp.txId; legacyDir = $hvExp.legacyFull; holdDir = $explicitRecFull; journalPath = (Get-NakaLivePreserveJournalPath -LegacyDir $hvExp.legacyFull) })
            [void]$seenHolds.Add($explicitRecFull)
        }
    }

    $ixObj = $null
    if (Test-Path -LiteralPath $indexPath -PathType Leaf) {
        if (Test-OpenVtsReparsePoint -Path $indexPath) {
            return @{ ok = $false; found = $true; action = 'error'; reason = ('事务索引文件是符号链接，已停止恢复：' + $indexPath) }
        }
        try {
            $ixObj = Get-Content -LiteralPath $indexPath -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
        } catch {
            return @{ ok = $false; found = $true; action = 'error'; reason = ('事务索引文件损坏无法解析，请勿删除相关暂存目录：' + $indexPath + '（' + $_.Exception.Message + '）') }
        }
        if ($null -eq $ixObj -or [string]::IsNullOrWhiteSpace([string]$ixObj.legacy_dir) -or [string]::IsNullOrWhiteSpace([string]$ixObj.hold_dir)) {
            return @{ ok = $false; found = $true; action = 'error'; reason = ('事务索引内容不完整：' + $indexPath) }
        }
        if ([string]$ixObj.owner -ne 'nakalive-legacy-upgrade') {
            return @{ ok = $false; found = $true; action = 'error'; reason = ('事务索引归属无效：' + [string]$ixObj.owner) }
        }
        if ((Test-NakaLiveProcessAlive -ProcessId ([int]$ixObj.pid) -StartUtc ([string]$ixObj.pid_start_utc)) -or (Test-NakaLiveProcessAlive -ProcessId ([int]$ixObj.uninst_pid) -StartUtc ([string]$ixObj.uninst_pid_start_utc))) {
            return @{ ok = $false; found = $true; action = 'busy'; reason = ('检测到旧版升级事务仍在运行（tx=' + [string]$ixObj.tx_id + '，pid=' + [string]$ixObj.pid + '，uninst_pid=' + [string]$ixObj.uninst_pid + '），已拒绝并发重入。') }
        }
        $ixHold = [System.IO.Path]::GetFullPath([string]$ixObj.hold_dir).TrimEnd('\', '/')
        $ixLeg = [System.IO.Path]::GetFullPath([string]$ixObj.legacy_dir).TrimEnd('\', '/')
        $ixJournal = if (-not [string]::IsNullOrWhiteSpace([string]$ixObj.journal_path)) { [string]$ixObj.journal_path } else { Get-NakaLivePreserveJournalPath -LegacyDir $ixLeg }
        if (-not $seenHolds.Contains($ixHold)) {
            $candidates.Add(@{ source = 'index'; state = [string]$ixObj.state; txId = [string]$ixObj.tx_id; legacyDir = $ixLeg; holdDir = $ixHold; journalPath = $ixJournal })
            [void]$seenHolds.Add($ixHold)
        }
    }

    # Fallback scan of known parent directories (no whole-disk scan!)
    foreach ($parentDir in (Get-NakaLiveCandidateParentDirs -LegacyDir $LegacyDir -TargetDir $TargetDir -RecoverLegacyDir $explicitRecFull -SkipRegistryHint:$SkipRegistryRestore)) {
        $jp = Join-Path $parentDir '.nakalive-preserve-journal.json'
        if (Test-Path -LiteralPath $jp -PathType Leaf) {
            if (Test-OpenVtsReparsePoint -Path $jp) {
                return @{ ok = $false; found = $true; action = 'error'; reason = ('恢复日志是符号链接，已停止：' + $jp) }
            }
            try {
                $j = Get-Content -LiteralPath $jp -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
            } catch {
                return @{ ok = $false; found = $true; action = 'error'; reason = ('无法读取恢复日志：' + $jp + '（' + $_.Exception.Message + '）') }
            }
            if ($null -eq $j -or [string]::IsNullOrWhiteSpace([string]$j.legacy_dir) -or [string]::IsNullOrWhiteSpace([string]$j.hold_dir)) {
                return @{ ok = $false; found = $true; action = 'error'; reason = ('恢复日志内容不完整：' + $jp) }
            }
            if (-not [string]::IsNullOrWhiteSpace([string]$j.owner) -and [string]$j.owner -ne 'nakalive-legacy-upgrade') {
                return @{ ok = $false; found = $true; action = 'error'; reason = ('恢复日志归属无效：' + [string]$j.owner) }
            }
            if ((Test-NakaLiveProcessAlive -ProcessId ([int]$j.pid) -StartUtc ([string]$j.pid_start_utc)) -or (Test-NakaLiveProcessAlive -ProcessId ([int]$j.uninst_pid) -StartUtc ([string]$j.uninst_pid_start_utc))) {
                return @{ ok = $false; found = $true; action = 'busy'; reason = ('检测到未决旧版升级事务仍在运行（pid=' + [string]$j.pid + '，uninst_pid=' + [string]$j.uninst_pid + '），已拒绝并发重入。') }
            }
            $jHold = [System.IO.Path]::GetFullPath([string]$j.hold_dir).TrimEnd('\', '/')
            $jLeg = [System.IO.Path]::GetFullPath([string]$j.legacy_dir).TrimEnd('\', '/')
            if (-not $seenHolds.Contains($jHold)) {
                $candidates.Add(@{ source = 'journal'; state = [string]$j.state; txId = [string]$j.tx_id; legacyDir = $jLeg; holdDir = $jHold; journalPath = $jp })
                [void]$seenHolds.Add($jHold)
            }
        }
        foreach ($hd in @(Get-ChildItem -LiteralPath $parentDir -Directory -Filter '.nakalive-preserve-*' -Force -ErrorAction SilentlyContinue)) {
            $hdFull = [System.IO.Path]::GetFullPath($hd.FullName).TrimEnd('\', '/')
            if ($seenHolds.Contains($hdFull)) { continue }
            $hvScan = Test-NakaLiveValidHoldDir -HoldDir $hdFull
            if (-not $hvScan.ok) {
                return @{ ok = $false; found = $true; action = 'error'; reason = ('发现异常遗留暂存目录（拒绝盲目跳过或删除）：' + $hdFull + '；' + $hvScan.reason) }
            }
            $candidates.Add(@{ source = 'scan'; state = [string]$hvScan.manifest.state; txId = $hvScan.txId; legacyDir = $hvScan.legacyFull; holdDir = $hdFull; journalPath = (Get-NakaLivePreserveJournalPath -LegacyDir $hvScan.legacyFull) })
            [void]$seenHolds.Add($hdFull)
        }
    }

    if ($candidates.Count -eq 0) {
        return @{ ok = $true; found = $false; action = 'none'; recovered_count = 0 }
    }

    $totalRecovered = 0
    $didRecover = $false
    foreach ($c in $candidates) {
        # Always verify structural validity of hold_dir path FIRST (even if hold_dir was already removed!)
        $hs = Test-NakaLiveHoldDirStructural -HoldDir $c.holdDir -LegacyDir $c.legacyDir
        if (-not $hs.ok) {
            return @{ ok = $false; found = $true; action = 'error'; holdDir = $c.holdDir; reason = ('遗留事务暂存路径校验失败，已安全停止：' + $hs.reason) }
        }
        $jState = ''
        if (Test-Path -LiteralPath $c.journalPath -PathType Leaf) {
            if (Test-OpenVtsReparsePoint -Path $c.journalPath) {
                return @{ ok = $false; found = $true; action = 'error'; holdDir = $c.holdDir; reason = ('恢复日志是符号链接，已安全停止：' + $c.journalPath) }
            }
            try {
                $jCheck = Get-Content -LiteralPath $c.journalPath -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
                if ($null -ne $jCheck) {
                    if (-not [string]::IsNullOrWhiteSpace([string]$jCheck.owner) -and [string]$jCheck.owner -ne 'nakalive-legacy-upgrade') {
                        return @{ ok = $false; found = $true; action = 'error'; holdDir = $c.holdDir; reason = ('恢复日志归属无效：' + $c.journalPath) }
                    }
                    if (-not [string]::IsNullOrWhiteSpace($c.txId) -and -not [string]::IsNullOrWhiteSpace([string]$jCheck.tx_id) -and [string]$jCheck.tx_id -ne $c.txId) {
                        return @{ ok = $false; found = $true; action = 'error'; holdDir = $c.holdDir; reason = ('事务索引与恢复日志 tx_id 冲突：' + $c.txId + ' != ' + [string]$jCheck.tx_id) }
                    }
                    $jState = [string]$jCheck.state
                }
            } catch {
                return @{ ok = $false; found = $true; action = 'error'; holdDir = $c.holdDir; reason = ('恢复日志损坏无法交叉校验：' + $c.journalPath) }
            }
        }

        $holdExists = Test-Path -LiteralPath $hs.holdFull
        $cIsTerminal = Test-NakaLiveIsTerminalState ([string]$c.state)

        # Idempotent terminal cleanup when hold_dir was ALREADY deleted by an interrupted cleanup!
        if (-not $holdExists) {
            if ($cIsTerminal -and (($c.source -eq 'index') -or ($c.source -eq 'journal' -and -not [string]::IsNullOrWhiteSpace($c.txId)))) {
                $cl = Remove-NakaLiveTerminalTxnArtifacts -HoldDir '' -LegacyDir $c.legacyDir -JournalPath $c.journalPath -IndexPath $(if ($c.source -eq 'index') { $indexPath } else { '' }) -ExpectedTxId $c.txId
                if (-not $cl.ok) {
                    return @{ ok = $false; found = $true; action = 'error'; holdDir = $c.holdDir; reason = ('终态残留指针清理失败：' + $cl.reason) }
                }
                continue
            }
            return @{
                ok = $false
                found = $true
                action = 'error'
                holdDir = $c.holdDir
                reason = ('未决事务的暂存目录不存在（tx=' + $c.txId + '，state=' + $c.state + '），已安全停止；请勿删除索引/日志，' + (Get-NakaLiveManualRecoverHint -LegacyDir $c.legacyDir))
            }
        }

        # hold_dir EXISTS -> strict manifest & ownership cross-validation
        $hv = Test-NakaLiveValidHoldDir -HoldDir $c.holdDir -ExpectedLegacyDir $c.legacyDir -ExpectedTxId $c.txId
        if (-not $hv.ok) {
            return @{ ok = $false; found = $true; action = 'error'; holdDir = $c.holdDir; reason = ('遗留事务交叉校验失败，已安全停止：' + $hv.reason) }
        }
        $mState = [string]$hv.manifest.state

        # Single commit point: index.state is authoritative when present!
        if ($c.source -eq 'index') {
            $isTerminal = $cIsTerminal
        } else {
            if ((Test-NakaLiveIsTerminalState $mState) -and -not [string]::IsNullOrWhiteSpace($jState) -and -not (Test-NakaLiveIsTerminalState $jState)) {
                return @{ ok = $false; found = $true; action = 'error'; holdDir = $c.holdDir; reason = ('缺少事务索引且清单与日志状态冲突（manifest=' + $mState + ', journal=' + $jState + '），已停止以防误删或误回滚：' + $c.holdDir) }
            }
            $isTerminal = ($cIsTerminal -and (Test-NakaLiveIsTerminalState $mState))
        }

        if ($isTerminal) {
            # Restricted cleanup ONLY: NEVER touch legacy_dir or target_dir files!
            $cl = Remove-NakaLiveTerminalTxnArtifacts -HoldDir $hv.holdFull -LegacyDir $c.legacyDir -JournalPath $c.journalPath -IndexPath $(if ($c.source -eq 'index') { $indexPath } else { '' }) -ExpectedTxId $c.txId
            if (-not $cl.ok) {
                return @{ ok = $false; found = $true; action = 'error'; holdDir = $hv.holdFull; reason = ('终态备份清理失败：' + $cl.reason) }
            }
            continue
        }

        # Uncommitted state: ALWAYS restore full legacy program + assets + undo target writes + verify SHA-256 FIRST,
        # then registry & shortcuts! Do NOT gate on whether OpenVTS-Live.exe exists!
        $protFiles = @($hv.manifest.files)
        $needProgRestore = ($mState -in @('uninstalling', 'restoring', 'merging', 'finalizing', 'merge_failed', 'rolling_back')) -or ($c.state -in @('uninstalling', 'restoring', 'merging', 'finalizing', 'merge_failed', 'rolling_back'))
        $res = Restore-NakaLiveQuarantine -HoldDir $hv.holdFull -LegacyDir $hv.legacyFull -ProtectedFiles $protFiles -RestoreLegacyProgram:$needProgRestore -SkipRegistryRestore:$SkipRegistryRestore -SkipShortcutRestore:$SkipShortcutRestore
        if (-not $res.ok) {
            return @{
                ok = $false
                found = $true
                action = 'error'
                holdDir = $hv.holdFull
                reason = ('遗留暂存恢复未完成，请勿删除目录 ' + $hv.holdFull + '；失败项：' + (($res.failed) -join '; '))
            }
        }
        $didRecover = $true
        $totalRecovered += $protFiles.Count
        if (Test-Path -LiteralPath $hv.manifestPath -PathType Leaf) {
            [void](Write-NakaLiveAuditManifestUnique -LegacyDir $hv.legacyFull -SourceManifestPath $hv.manifestPath)
        }
        $manifestHt = [ordered]@{}
        foreach ($prop in $hv.manifest.PSObject.Properties) { $manifestHt[$prop.Name] = $prop.Value }
        # Write terminal 'rolled_back' marker FIRST so interrupted cleanup stays idempotent!
        $idxToWrite = if ($c.source -eq 'index') { $indexPath } else { Join-Path $env:TEMP ('nakalive-noop-idx-' + $PID + '.json') }
        if ($c.source -eq 'index') {
            [void](Complete-NakaLiveRollbackCleanup -IndexPath $indexPath -JournalPath $c.journalPath -ManifestPath $hv.manifestPath -ManifestPayload $manifestHt -HoldDir $hv.holdFull -LegacyDir $hv.legacyFull)
        } else {
            $nowUtc = (Get-Date).ToUniversalTime().ToString('o')
            $manifestHt.state = 'rolled_back'
            $manifestHt.updated_at = $nowUtc
            $jSum = [ordered]@{
                schema = 3; owner = 'nakalive-legacy-upgrade'; tx_id = [string]$manifestHt.tx_id; state = 'rolled_back'
                legacy_dir = [string]$manifestHt.legacy_dir; target_dir = [string]$manifestHt.target_dir; hold_dir = [string]$manifestHt.hold_dir
                manifest_path = $hv.manifestPath; journal_path = $c.journalPath; pid = [int]$manifestHt.pid; pid_start_utc = [string]$manifestHt.pid_start_utc
                uninst_pid = [int]$manifestHt.uninst_pid; uninst_pid_start_utc = [string]$manifestHt.uninst_pid_start_utc; updated_at = $nowUtc
            }
            Write-NakaLiveJsonAtomic -Path $c.journalPath -Data $jSum
            Write-NakaLiveJsonAtomic -Path $hv.manifestPath -Data $manifestHt
            [void](Remove-NakaLiveTerminalTxnArtifacts -HoldDir $hv.holdFull -LegacyDir $hv.legacyFull -JournalPath $c.journalPath -IndexPath '' -ExpectedTxId ([string]$manifestHt.tx_id))
        }
    }
    return @{ ok = $true; found = $true; action = $(if ($didRecover) { 'recovered' } else { 'cleaned' }); recovered_count = $totalRecovered }
}

function Invoke-NakaLiveLegacyUninstall {
    param(
        [string]$LegacyDir = '',
        [string]$RecordedUninstallString = '',
        [string]$LegacyUninstRegKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\OpenVTS-Live',
        [string]$LegacyAppPathsRegKey = '',
        [string]$LegacySoftwareRegKey = '',
        [string]$ExpectedDisplayName = '',
        [string]$TargetInstallDir = '',
        [string]$NewPayloadStageDir = '',
        [string]$TxnIndexPath = '',
        [string]$RecoverLegacyDir = '',
        [switch]$SkipRegistryCheck,
        [switch]$SkipProcessKill,
        [switch]$VerifyIdentityOnly,
        [switch]$RecoverOnly,
        [switch]$DeferCommit,
        [switch]$BackupShortcuts
    )
    $indexPath = Get-NakaLiveTxnIndexPath -ExplicitPath $TxnIndexPath
    $dirFull = ''
    if (-not [string]::IsNullOrWhiteSpace($LegacyDir)) {
        $dirFull = [System.IO.Path]::GetFullPath($LegacyDir).TrimEnd('\', '/')
    }

    # Step 0: Recover any interrupted pending transaction BEFORE legacy detection or new operations!
    $recoverRes = Invoke-NakaLiveRecoverPendingPreserve -LegacyDir $dirFull -TargetDir $TargetInstallDir -TxnIndexPath $indexPath -RecoverLegacyDir $RecoverLegacyDir -SkipRegistryRestore:$SkipRegistryCheck -SkipShortcutRestore:(-not $BackupShortcuts -and $SkipRegistryCheck)
    if (-not $recoverRes.ok) {
        Write-Output ('LEGACY_UNINSTALL_ABORT: ' + $recoverRes.reason)
        return 18
    }
    if ($recoverRes.found) {
        if ($recoverRes.action -eq 'cleaned') {
            Write-Output 'LEGACY_RECOVER_CLEANED: 已清理已完成事务的残留备份，继续当前操作。'
            if ($RecoverOnly) { return 0 }
        } else {
            Write-Output ('LEGACY_RECOVER_OK: 已从上次中断的保护暂存恢复并核验 ' + $recoverRes.recovered_count + ' 个文件。')
            if ($RecoverOnly) { return 20 }
        }
    } elseif ($RecoverOnly) {
        Write-Output 'LEGACY_RECOVER_NONE: 未发现需要恢复的中断暂存。'
        return 0
    }

    if ([string]::IsNullOrWhiteSpace($dirFull)) {
        Write-Output 'LEGACY_UNINSTALL_ABORT: 旧版安装目录为空。'
        return 10
    }
    $parentDir = Split-Path -Parent $dirFull
    $journalPath = Get-NakaLivePreserveJournalPath -LegacyDir $dirFull

    # Step 1: Strict identity & uninstaller-self verification (no destructive op, no process kill)
    $check = Test-NakaLiveTrustedLegacyUninstaller -LegacyDir $dirFull -RecordedUninstallString $RecordedUninstallString -LegacyUninstRegKey $LegacyUninstRegKey -ExpectedDisplayName $ExpectedDisplayName -SkipRegistryCheck:$SkipRegistryCheck
    if (-not $check.ok) {
        Write-Output ('LEGACY_UNINSTALL_ABORT: ' + $check.reason)
        return 10
    }
    if ($VerifyIdentityOnly) {
        Write-Output ('LEGACY_IDENTITY_OK: ' + $check.dirFull)
        return 0
    }
    $uninstExe = $check.uninstExe
    $legacyExe = $check.legacyExe

    # Step 2: Pre-check running processes strictly scoped to $dirFull
    if (-not $SkipProcessKill) {
        $dirPrefix = $dirFull.TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
        $running = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
            $_.ProcessId -ne $PID -and $_.ExecutablePath -and $_.ExecutablePath.StartsWith($dirPrefix, [StringComparison]::OrdinalIgnoreCase) -and ($_.Name -eq 'OpenVTS-Live.exe' -or $_.Name -like 'python*.exe')
        })
        if ($running.Count -gt 0) {
            Write-Output ('LEGACY_UNINSTALL_ABORT: 旧版程序仍在运行（PID ' + (($running | ForEach-Object { $_.ProcessId }) -join ',') + '），请先关闭后重试。')
            return 12
        }
    }

    # Step 3: Validate staged new payload & check free space on BOTH drives BEFORE uninstalling!
    $stageFull = ''
    $targetFull = ''
    $stageBytes = [int64]0
    if (-not [string]::IsNullOrWhiteSpace($NewPayloadStageDir)) {
        $stageFull = [System.IO.Path]::GetFullPath($NewPayloadStageDir).TrimEnd('\', '/')
        if (-not (Test-Path -LiteralPath (Join-Path $stageFull 'NakaLive.exe') -PathType Leaf) -or -not (Test-Path -LiteralPath (Join-Path $stageFull 'runtime\app\storage_common.ps1') -PathType Leaf)) {
            Write-Output ('LEGACY_UNINSTALL_ABORT: 新版载荷暂存目录不完整，未执行旧版卸载：' + $stageFull)
            return 11
        }
        $stageBytes = [int64]((Get-ChildItem -LiteralPath $stageFull -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum)
    }
    if (-not [string]::IsNullOrWhiteSpace($TargetInstallDir)) {
        $targetFull = [System.IO.Path]::GetFullPath($TargetInstallDir).TrimEnd('\', '/')
        try {
            Assert-OpenVtsNoReparseAncestors -Path $targetFull -Purpose '检查新安装目标目录'
        } catch {
            Write-Output ('LEGACY_UNINSTALL_ABORT: 新安装目标路径含链接/联接点，已停止（未卸载旧版）：' + $_.Exception.Message)
            return 11
        }
        $targetUninstCheck = Test-NakaLiveTargetUninstallerSafe -TargetDir $targetFull -LegacyDir $dirFull
        if (-not $targetUninstCheck.ok) {
            Write-Output ('LEGACY_UNINSTALL_ABORT: ' + $targetUninstCheck.reason)
            return 11
        }
        if ($BackupShortcuts -or (-not $SkipRegistryCheck)) {
            $scCheck = Test-NakaLiveShortcutsSafe -TargetDir $targetFull -LegacyDir $dirFull -IncludeLegacy
            if (-not $scCheck.ok) {
                Write-Output ('LEGACY_UNINSTALL_ABORT: ' + $scCheck.reason)
                return 11
            }
        }
        $targetAvail = Get-OpenVtsAvailableBytes -Path $targetFull
        $targetNeed = $stageBytes + (128 * 1024 * 1024)
        if ($targetAvail -lt $targetNeed) {
            Write-Output ('LEGACY_UNINSTALL_ABORT: 目标磁盘可用空间不足（需要 ' + (Format-OpenVtsBytes -Bytes $targetNeed) + '，可用 ' + (Format-OpenVtsBytes -Bytes $targetAvail) + '），已停止且未卸载旧版。')
            return 13
        }
        $targetExe = Join-Path $targetFull 'NakaLive.exe'
        if ((Test-Path -LiteralPath $targetExe -PathType Leaf) -and -not (Test-OpenVtsReparsePoint -Path $targetExe)) {
            try {
                $fs = [System.IO.File]::Open($targetExe, [System.IO.FileMode]::Open, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
                $fs.Close()
            } catch {
                Write-Output ('LEGACY_UNINSTALL_ABORT: 目标文件被占用无法写入（' + $targetExe + '），已停止且未卸载旧版。')
                return 12
            }
        }
    }

    # Whole-directory same-volume preservation for runtime/python (O(1) Move-Item, no full copy/hash!)
    $useWholeDirPythonMove = Test-NakaLiveLegacyPythonMovable -LegacyDir $dirFull

    # Check old drive free space for small legacy program backup + manifest buffer (runtime/python excluded when whole-dir moved)
    $legacyProgBytes = Get-NakaLiveLegacyProgramBytes -LegacyDir $dirFull -ExcludeRuntimePython:$useWholeDirPythonMove
    $legacyAvail = Get-OpenVtsAvailableBytes -Path $parentDir
    $legacyNeed = $legacyProgBytes + [int64](128 * 1024 * 1024)
    if ($legacyAvail -lt $legacyNeed) {
        Write-Output ('LEGACY_UNINSTALL_ABORT: 旧版所在磁盘可用空间不足（需至少 ' + (Format-OpenVtsBytes -Bytes $legacyNeed) + ' 用于独立回滚副本与保护清单），已停止卸载以保护用户数据。')
        return 13
    }

    # Step 4: Build pre-uninstall SHA-256 manifest of ALL data/ + non-official runtime/ (excl. whole-dir moved python) & skills/
    $protected = @(Get-NakaLiveProtectedAssetFiles -LegacyDir $dirFull -ExcludeRuntimePython:$useWholeDirPythonMove)
    $txId = [Guid]::NewGuid().ToString('N')
    $holdDir = Join-Path $parentDir ('.nakalive-preserve-' + $txId.Substring(0, 12))
    $holdManifestPath = Join-Path $holdDir 'protected_assets_manifest.json'
    $myStartUtc = Get-NakaLiveProcessStartUtc -ProcessId $PID
    try {
        New-Item -ItemType Directory -Force -Path $holdDir | Out-Null
        $pythonRuntimeMeta = [ordered]@{
            mode = $(if ($useWholeDirPythonMove) { 'whole_dir_move' } else { 'none' })
            source_rel = 'runtime/python'
            hold_rel = 'runtime_python_hold'
            reused_target_dir = ''
            state = 'none'
        }
        $manifestPayload = [ordered]@{
            schema = 3
            owner = 'nakalive-legacy-upgrade'
            tx_id = $txId
            state = 'prepared'
            legacy_dir = $dirFull
            target_dir = $targetFull
            hold_dir = $holdDir
            pid = $PID
            pid_start_utc = $myStartUtc
            uninst_pid = 0
            uninst_pid_start_utc = ''
            captured_at = (Get-Date).ToUniversalTime().ToString('o')
            updated_at = (Get-Date).ToUniversalTime().ToString('o')
            python_runtime = $pythonRuntimeMeta
            file_count = $protected.Count
            total_bytes = [int64](($protected | Measure-Object -Property size -Sum).Sum)
            files = @($protected)
        }
        Write-NakaLiveTxnState -IndexPath $indexPath -JournalPath $journalPath -ManifestPath $holdManifestPath -ManifestPayload $manifestPayload -State 'prepared'

        # Step 4a: Independent copy backup of small legacy program files (runtime/python excluded when whole-dir moved) + registry + shortcuts
        Backup-NakaLiveLegacyProgramAndMeta -LegacyDir $dirFull -HoldDir $holdDir -LegacyUninstRegKey $LegacyUninstRegKey -LegacyAppPathsRegKey $LegacyAppPathsRegKey -LegacySoftwareRegKey $LegacySoftwareRegKey -SkipRegistryCheck:$SkipRegistryCheck -BackupShortcuts:$BackupShortcuts -ExcludeRuntimePython:$useWholeDirPythonMove

        # Step 4a2: Snapshot target dir prior state (files, stage hashes, NakaLive registry keys & shortcuts)
        # so rollback undoes ONLY what this install added/replaced (no dual entries, no broken uninstall keys!).
        $effectiveTargetForSnap = if (-not [string]::IsNullOrWhiteSpace($targetFull)) { $targetFull } else { $dirFull }
        Backup-NakaLiveTargetState -TargetDir $effectiveTargetForSnap -LegacyDir $dirFull -HoldDir $holdDir -StageDir $stageFull -TxId $txId -SkipRegistryCheck:$SkipRegistryCheck -BackupShortcuts:$BackupShortcuts

        # Step 4b: Transition -> quarantining, then move ALL data/ + whole-dir runtime/python + non-official runtime/ & skills/
        Write-NakaLiveTxnState -IndexPath $indexPath -JournalPath $journalPath -ManifestPath $holdManifestPath -ManifestPayload $manifestPayload -State 'quarantining'

        $origData = Join-Path $dirFull 'data'
        if ((Test-Path -LiteralPath $origData -PathType Container) -and -not (Test-OpenVtsReparsePoint -Path $origData)) {
            Move-Item -LiteralPath $origData -Destination (Join-Path $holdDir 'data') -Force -ErrorAction Stop
        }
        if ($useWholeDirPythonMove) {
            $origPyDir = Join-Path $dirFull 'runtime\python'
            $holdPyDir = Join-Path $holdDir 'runtime_python_hold'
            $pyMoveOut = Move-NakaLiveRuntimePythonDir -SrcDir $origPyDir -DstDir $holdPyDir
            if (-not $pyMoveOut.ok) {
                throw ('同卷整目录隔离旧版 Python 运行环境失败：' + $pyMoveOut.reason)
            }
            if ($pyMoveOut.moved) {
                $manifestPayload.python_runtime.state = 'held'
                Write-NakaLiveTxnState -IndexPath $indexPath -JournalPath $journalPath -ManifestPath $holdManifestPath -ManifestPayload $manifestPayload -State 'quarantining'
            }
        }
        foreach ($pf in $protected) {
            if ($pf.group -eq 'data') { continue }
            $bucket = if ($pf.group -eq 'skills_asset') { 'skills_assets' } else { 'runtime_assets' }
            $origPath = Join-Path $dirFull ($pf.rel.Replace('/', '\'))
            if (-not (Test-Path -LiteralPath $origPath -PathType Leaf)) { continue }
            $holdPath = Join-Path $holdDir ($bucket + '\' + $pf.rel.Replace('/', '\'))
            $hp = Split-Path -Parent $holdPath
            if (-not (Test-Path -LiteralPath $hp)) { New-Item -ItemType Directory -Force -Path $hp | Out-Null }
            Move-Item -LiteralPath $origPath -Destination $holdPath -Force -ErrorAction Stop
        }

        # Step 5: Transition -> uninstalling, launch uninst.exe, record uninst_pid, WAIT until real exit (no kill!)
        Write-NakaLiveTxnState -IndexPath $indexPath -JournalPath $journalPath -ManifestPath $holdManifestPath -ManifestPayload $manifestPayload -State 'uninstalling'

        # NSIS requires _?=<dir> as the last argument (no quotes around path; handles spaces cleanly).
        $uninstArgs = '/S _?=' + $dirFull
        $proc = Start-Process -FilePath $uninstExe -ArgumentList $uninstArgs -PassThru -ErrorAction Stop
        if ($null -eq $proc) {
            throw '无法启动旧版卸载程序'
        }
        $uStartUtc = Get-NakaLiveProcessStartUtc -ProcessId $proc.Id
        Write-NakaLiveTxnState -IndexPath $indexPath -JournalPath $journalPath -ManifestPath $holdManifestPath -ManifestPayload $manifestPayload -State 'uninstalling' -UninstPid $proc.Id -UninstStartUtc $uStartUtc
        $proc.WaitForExit()
        if ($proc.ExitCode -ne 0) {
            $ec = $proc.ExitCode
            $rb = Restore-NakaLiveQuarantine -HoldDir $holdDir -LegacyDir $dirFull -ProtectedFiles $protected -RestoreLegacyProgram -InProcessRollback -SkipRegistryRestore:$SkipRegistryCheck -SkipShortcutRestore:(-not $BackupShortcuts -and $SkipRegistryCheck)
            if ($rb.ok) {
                [void](Complete-NakaLiveRollbackCleanup -IndexPath $indexPath -JournalPath $journalPath -ManifestPath $holdManifestPath -ManifestPayload $manifestPayload -HoldDir $holdDir -LegacyDir $dirFull)
                Write-Output ('LEGACY_UNINSTALL_ABORT: 旧版卸载程序退出异常（代码 ' + $ec + '），已完整回滚旧程序、受保护数据并核验 SHA-256。')
            } else {
                Write-Output ('LEGACY_UNINSTALL_ABORT: 旧版卸载程序退出异常（代码 ' + $ec + '）且自动回滚未完全成功，请勿删除暂存目录 ' + $holdDir + '（日志：' + $journalPath + '，索引：' + $indexPath + '）；失败项：' + (($rb.failed) -join '; '))
            }
            return 14
        }

        # Step 6: Post-uninstall verification
        $psUninstKey = ConvertTo-PsRegKey $LegacyUninstRegKey
        if (-not $SkipRegistryCheck -and (Test-Path -LiteralPath $psUninstKey)) {
            $rb = Restore-NakaLiveQuarantine -HoldDir $holdDir -LegacyDir $dirFull -ProtectedFiles $protected -RestoreLegacyProgram -InProcessRollback -SkipRegistryRestore:$SkipRegistryCheck -SkipShortcutRestore:(-not $BackupShortcuts -and $SkipRegistryCheck)
            if ($rb.ok) {
                [void](Complete-NakaLiveRollbackCleanup -IndexPath $indexPath -JournalPath $journalPath -ManifestPath $holdManifestPath -ManifestPayload $manifestPayload -HoldDir $holdDir -LegacyDir $dirFull)
                Write-Output 'LEGACY_UNINSTALL_ABORT: 旧版卸载项仍存在（卸载未完成），已完整回滚旧程序、受保护数据并核验 SHA-256。'
            } else {
                Write-Output ('LEGACY_UNINSTALL_ABORT: 旧版卸载项仍存在且回滚未完全成功，请勿删除暂存目录 ' + $holdDir + '；失败项：' + (($rb.failed) -join '; '))
            }
            return 15
        }
        if (Test-Path -LiteralPath $legacyExe -PathType Leaf) {
            $rb = Restore-NakaLiveQuarantine -HoldDir $holdDir -LegacyDir $dirFull -ProtectedFiles $protected -RestoreLegacyProgram -InProcessRollback -SkipRegistryRestore:$SkipRegistryCheck -SkipShortcutRestore:(-not $BackupShortcuts -and $SkipRegistryCheck)
            if ($rb.ok) {
                [void](Complete-NakaLiveRollbackCleanup -IndexPath $indexPath -JournalPath $journalPath -ManifestPath $holdManifestPath -ManifestPayload $manifestPayload -HoldDir $holdDir -LegacyDir $dirFull)
                Write-Output 'LEGACY_UNINSTALL_ABORT: 旧版主程序 OpenVTS-Live.exe 仍存在，已完整回滚旧程序、受保护数据并核验 SHA-256。'
            } else {
                Write-Output ('LEGACY_UNINSTALL_ABORT: 旧版主程序仍存在且回滚未完全成功，请勿删除暂存目录 ' + $holdDir + '；失败项：' + (($rb.failed) -join '; '))
            }
            return 16
        }

        # Step 7: Restore ALL quarantined data & unknown assets, then place whole-dir runtime/python
        #         (same-volume reuse in target when safe and target has no existing env; otherwise preserve in legacy_dir)
        Write-NakaLiveTxnState -IndexPath $indexPath -JournalPath $journalPath -ManifestPath $holdManifestPath -ManifestPayload $manifestPayload -State 'restoring'
        $restRes = Restore-NakaLiveQuarantine -HoldDir $holdDir -LegacyDir $dirFull -ProtectedFiles $protected -InProcessRollback -SkipPythonRuntimeRestore
        if (-not $restRes.ok) {
            Write-Output ('LEGACY_UNINSTALL_ABORT: 受保护资产恢复或 SHA-256 校验未通过，已保留暂存目录 ' + $holdDir + '（日志：' + $journalPath + '，索引：' + $indexPath + '）；失败项：' + (($restRes.failed) -join '; '))
            return 17
        }
        $holdPyDir = Join-Path $holdDir 'runtime_python_hold'
        if ($useWholeDirPythonMove -and (Test-Path -LiteralPath $holdPyDir -PathType Container)) {
            $isSameDirUpgrade = (-not [string]::IsNullOrWhiteSpace($targetFull)) -and $targetFull.Equals($dirFull, [StringComparison]::OrdinalIgnoreCase)
            $canReuseInDiffTarget = $false
            if ((-not [string]::IsNullOrWhiteSpace($targetFull)) -and (-not $isSameDirUpgrade) -and (Test-NakaLiveSameVolume -PathA $dirFull -PathB $targetFull)) {
                $targetPyDir = Join-Path $targetFull 'runtime\python'
                try {
                    Assert-OpenVtsNoReparseAncestors -Path $targetPyDir -Purpose '复用旧版运行环境到目标目录'
                    if (-not (Test-Path -LiteralPath $targetPyDir)) {
                        $canReuseInDiffTarget = $true
                    } elseif ((Test-Path -LiteralPath $targetPyDir -PathType Container) -and -not (Test-OpenVtsReparsePoint -Path $targetPyDir)) {
                        $existingTargetPy = @(Get-ChildItem -LiteralPath $targetPyDir -Force -ErrorAction SilentlyContinue)
                        if ($existingTargetPy.Count -eq 0) {
                            $canReuseInDiffTarget = $true
                        }
                    }
                } catch {
                    $canReuseInDiffTarget = $false
                }
            }
            if ($canReuseInDiffTarget) {
                $manifestPayload.python_runtime.reused_target_dir = $targetFull
                $manifestPayload.python_runtime.state = 'reused_in_target'
                Write-NakaLiveTxnState -IndexPath $indexPath -JournalPath $journalPath -ManifestPath $holdManifestPath -ManifestPayload $manifestPayload -State 'restoring'
                $reuseMove = Move-NakaLiveRuntimePythonDir -SrcDir $holdPyDir -DstDir (Join-Path $targetFull 'runtime\python')
                if (-not $reuseMove.ok) {
                    $manifestPayload.python_runtime.reused_target_dir = ''
                    $manifestPayload.python_runtime.state = 'restored_to_legacy'
                    Write-NakaLiveTxnState -IndexPath $indexPath -JournalPath $journalPath -ManifestPath $holdManifestPath -ManifestPayload $manifestPayload -State 'restoring'
                    $fallbackMove = Move-NakaLiveRuntimePythonDir -SrcDir $holdPyDir -DstDir (Join-Path $dirFull 'runtime\python')
                    if (-not $fallbackMove.ok) {
                        throw ('恢复旧版 Python 运行环境失败：' + $fallbackMove.reason)
                    }
                }
            } else {
                $backMove = Move-NakaLiveRuntimePythonDir -SrcDir $holdPyDir -DstDir (Join-Path $dirFull 'runtime\python')
                if (-not $backMove.ok) {
                    throw ('恢复旧版 Python 运行环境失败：' + $backMove.reason)
                }
                $manifestPayload.python_runtime.reused_target_dir = ''
                $manifestPayload.python_runtime.state = 'restored_to_legacy'
                Write-NakaLiveTxnState -IndexPath $indexPath -JournalPath $journalPath -ManifestPath $holdManifestPath -ManifestPayload $manifestPayload -State 'restoring'
            }
        }

        # Step 8: Merge new payload inside the SAME rollback boundary
        if (-not [string]::IsNullOrWhiteSpace($stageFull) -and -not [string]::IsNullOrWhiteSpace($targetFull)) {
            Write-NakaLiveTxnState -IndexPath $indexPath -JournalPath $journalPath -ManifestPath $holdManifestPath -ManifestPayload $manifestPayload -State 'merging'
            $mergeOut = @(Invoke-OpenVtsUpgradeMerge -InstallRoot $targetFull -SourceRoot $stageFull -FlagFile $UpgradeMergeFlagFile -ActiveTxnId $txId)
            $mergeRc = if ($mergeOut.Count -gt 0) { [int]$mergeOut[$mergeOut.Count - 1] } else { 1 }
            if ($mergeRc -ne 0) {
                Write-NakaLiveTxnState -IndexPath $indexPath -JournalPath $journalPath -ManifestPath $holdManifestPath -ManifestPayload $manifestPayload -State 'merge_failed'
                $rb = Restore-NakaLiveQuarantine -HoldDir $holdDir -LegacyDir $dirFull -ProtectedFiles $protected -RestoreLegacyProgram -InProcessRollback -SkipRegistryRestore:$SkipRegistryCheck -SkipShortcutRestore:(-not $BackupShortcuts -and $SkipRegistryCheck)
                if ($rb.ok) {
                    [void](Complete-NakaLiveRollbackCleanup -IndexPath $indexPath -JournalPath $journalPath -ManifestPath $holdManifestPath -ManifestPayload $manifestPayload -HoldDir $holdDir -LegacyDir $dirFull)
                    Write-Output ('LEGACY_UNINSTALL_ABORT: 新版载荷合并失败（代码 ' + $mergeRc + '），已完整回滚旧版 OpenVTS-Live 程序、数据、注册项与快捷方式。')
                } else {
                    Write-Output ('LEGACY_UNINSTALL_ABORT: 新版载荷合并失败（代码 ' + $mergeRc + '）且回滚未完全成功，请勿删除暂存目录 ' + $holdDir + '（日志：' + $journalPath + '，索引：' + $indexPath + '）；失败项：' + (($rb.failed) -join '; '))
                }
                return 19
            }
        }

        # Step 9: Late commit point!
        # When called from NSIS (-DeferCommit): keep backups intact until NSIS writes & verifies
        # new uninst.exe, HKCU registry keys, shortcuts, and migration handoff, then calls -UninstallLegacyCommitPending!
        if ($DeferCommit) {
            Write-NakaLiveTxnState -IndexPath $indexPath -JournalPath $journalPath -ManifestPath $holdManifestPath -ManifestPayload $manifestPayload -State 'finalizing'
            Write-Output ('LEGACY_TXN_ID: ' + $txId)
            Write-Output ('LEGACY_HOLD_DIR: ' + $holdDir)
            Write-Output ('LEGACY_UNINSTALL_FINALIZING: 已完成旧程序卸载、资产恢复与新版载荷合并，等待提交新卸载器/注册项/快捷方式与交接文件（' + $protected.Count + ' 个受保护文件已核验）。')
            return 0
        }

        if ((Test-Path -LiteralPath (Join-Path $dirFull 'data') -PathType Container) -or $protected.Count -gt 0) {
            [void](Write-NakaLiveAuditManifestUnique -LegacyDir $dirFull -SourceManifestPath $holdManifestPath)
        }
        Write-NakaLiveTxnState -IndexPath $indexPath -JournalPath $journalPath -ManifestPath $holdManifestPath -ManifestPayload $manifestPayload -State 'committed'
        [void](Remove-NakaLiveTerminalTxnArtifacts -HoldDir $holdDir -LegacyDir $dirFull -JournalPath $journalPath -IndexPath $indexPath -ExpectedTxId $txId)
        Write-Output ('LEGACY_UNINSTALL_OK: 已安全卸载旧程序并核验恢复 ' + $protected.Count + ' 个受保护文件（0 字节丢失）。')
        return 0
    } catch {
        $errMsg = $_.Exception.Message
        $rbMsg = ''
        try {
            $rb = Restore-NakaLiveQuarantine -HoldDir $holdDir -LegacyDir $dirFull -ProtectedFiles $protected -RestoreLegacyProgram -InProcessRollback -SkipRegistryRestore:$SkipRegistryCheck -SkipShortcutRestore:(-not $BackupShortcuts -and $SkipRegistryCheck)
            if ($rb.ok) {
                if ($null -ne $manifestPayload -and -not [string]::IsNullOrWhiteSpace($holdManifestPath) -and (Test-Path -LiteralPath $holdManifestPath -PathType Leaf)) {
                    [void](Complete-NakaLiveRollbackCleanup -IndexPath $indexPath -JournalPath $journalPath -ManifestPath $holdManifestPath -ManifestPayload $manifestPayload -HoldDir $holdDir -LegacyDir $dirFull)
                }
                $rbMsg = '（已完整回滚旧程序与受保护数据并核验 SHA-256）'
            } else {
                $rbMsg = ('（自动回滚未完全成功，请勿删除暂存目录：' + $holdDir + '，日志：' + $journalPath + '，索引：' + $indexPath + '；失败项：' + (($rb.failed) -join '; ') + '）')
            }
        } catch {
            $rbMsg = ('（回滚异常，请勿删除暂存目录：' + $holdDir + '，日志：' + $journalPath + '，索引：' + $indexPath + '）')
        }
        Write-Output ('LEGACY_UNINSTALL_ABORT: ' + $errMsg + ' ' + $rbMsg)
        return 17
    }
}

if ($InstallPreflight) {
    $tDir = if (-not [string]::IsNullOrWhiteSpace($UninstallLegacyTargetInstallDir)) { $UninstallLegacyTargetInstallDir } else { [string]$env:OPENVTS_LEGACY_TARGET_DIR }
    $eDir = [string]$env:OPENVTS_EXISTING_DIR
    $lDir = if (-not [string]::IsNullOrWhiteSpace($UninstallLegacyOpenVtsDir)) { $UninstallLegacyOpenVtsDir } else { [string]$env:OPENVTS_LEGACY_DIR }
    $legKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\OpenVTS-Live'
    if (-not [string]::IsNullOrWhiteSpace($UninstallLegacyRegKey)) { $legKey = $UninstallLegacyRegKey }
    elseif (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_LEGACY_UNINST_KEY)) { $legKey = [string]$env:OPENVTS_LEGACY_UNINST_KEY }
    $legIdx = if (-not [string]::IsNullOrWhiteSpace($UninstallLegacyTxnIndexPath)) { $UninstallLegacyTxnIndexPath } else { [string]$env:OPENVTS_TXN_INDEX_PATH }
    $legRecDir = if (-not [string]::IsNullOrWhiteSpace($UninstallLegacyRecoverDir)) { $UninstallLegacyRecoverDir } else { [string]$env:OPENVTS_RECOVER_LEGACY_DIR }
    # Step 1: Pending transaction recovery (must run first).
    $recOut = @(Invoke-NakaLiveLegacyUninstall `
        -LegacyDir $lDir `
        -LegacyUninstRegKey $legKey `
        -TargetInstallDir $tDir `
        -TxnIndexPath $legIdx `
        -RecoverLegacyDir $legRecDir `
        -SkipRegistryCheck:$UninstallLegacySkipRegistryCheck `
        -RecoverOnly)
    $recCode = if ($recOut.Count -gt 0) { [int]$recOut[$recOut.Count - 1] } else { 1 }
    if ($recCode -ne 0) {
        Write-Output ('PREFLIGHT_STAGE:RECOVER:' + $recCode)
        foreach ($line in $recOut) { if ($line -is [string]) { Write-Output $line } }
        exit $recCode
    }
    # Step 2: Target uninstaller ownership verification.
    $tuRes = Test-NakaLiveTargetUninstallerSafe -TargetDir $tDir -LegacyDir $lDir
    if (-not $tuRes.ok) {
        Write-Output ('PREFLIGHT_STAGE:UNINSTALLER:11')
        Write-Output ('TARGET_UNINST_ABORT: ' + $tuRes.reason)
        exit 11
    }
    # Step 3: Shortcut ownership verification.
    $scRes = Test-NakaLiveShortcutsSafe -TargetDir $tDir -ExistingDir $eDir -LegacyDir $lDir -IncludeLegacy
    if (-not $scRes.ok) {
        Write-Output ('PREFLIGHT_STAGE:SHORTCUT:11')
        Write-Output ('SHORTCUT_PREFLIGHT_ABORT: ' + $scRes.reason)
        exit 11
    }
    Write-Output ('INSTALL_PREFLIGHT_OK: ' + [string]$tuRes.kind)
    exit 0
}

if ($UninstallLegacyVerifyShortcutsOnly) {
    $tDir = if (-not [string]::IsNullOrWhiteSpace($UninstallLegacyTargetInstallDir)) { $UninstallLegacyTargetInstallDir } else { [string]$env:OPENVTS_LEGACY_TARGET_DIR }
    $eDir = [string]$env:OPENVTS_EXISTING_DIR
    $lDir = if (-not [string]::IsNullOrWhiteSpace($UninstallLegacyOpenVtsDir)) { $UninstallLegacyOpenVtsDir } else { [string]$env:OPENVTS_LEGACY_DIR }
    $scRes = Test-NakaLiveShortcutsSafe -TargetDir $tDir -ExistingDir $eDir -LegacyDir $lDir -IncludeLegacy
    if (-not $scRes.ok) {
        Write-Output ('SHORTCUT_PREFLIGHT_ABORT: ' + $scRes.reason)
        exit 11
    }
    Write-Output 'SHORTCUT_PREFLIGHT_OK'
    exit 0
}

if ($UninstallRemoveOwnedShortcutsForInstall) {
    $tDir = if (-not [string]::IsNullOrWhiteSpace($UninstallLegacyTargetInstallDir)) { $UninstallLegacyTargetInstallDir } else { [string]$env:OPENVTS_LEGACY_TARGET_DIR }
    $eDir = [string]$env:OPENVTS_EXISTING_DIR
    $lDir = if (-not [string]::IsNullOrWhiteSpace($UninstallLegacyOpenVtsDir)) { $UninstallLegacyOpenVtsDir } else { [string]$env:OPENVTS_LEGACY_DIR }
    $rmRes = Remove-NakaLiveOwnedShortcuts -TargetDir $tDir -ExistingDir $eDir -LegacyDir $lDir -IncludeLegacy -AbortOnConflict
    if (-not $rmRes.ok) {
        Write-Output ('SHORTCUT_REMOVE_ABORT: ' + $rmRes.reason)
        exit 11
    }
    Write-Output ('SHORTCUT_REMOVE_OK: removed=' + @($rmRes.removed).Count)
    exit 0
}

if ($UninstallRemoveOwnedShortcuts) {
    $tDir = if (-not [string]::IsNullOrWhiteSpace($UninstallLegacyTargetInstallDir)) { $UninstallLegacyTargetInstallDir } else { [string]$env:OPENVTS_LEGACY_TARGET_DIR }
    $rmRes = Remove-NakaLiveOwnedShortcuts -TargetDir $tDir
    if (-not [string]::IsNullOrWhiteSpace([string]$rmRes.reason)) {
        Write-Output ([string]$rmRes.reason)
    } else {
        Write-Output ('SHORTCUT_UNINST_OK: removed=' + @($rmRes.removed).Count)
    }
    exit 0
}

if ($UninstallLegacyVerifyTargetUninstallerOnly) {
    $tDir = if (-not [string]::IsNullOrWhiteSpace($UninstallLegacyTargetInstallDir)) { $UninstallLegacyTargetInstallDir } else { [string]$env:OPENVTS_LEGACY_TARGET_DIR }
    $lDir = if (-not [string]::IsNullOrWhiteSpace($UninstallLegacyOpenVtsDir)) { $UninstallLegacyOpenVtsDir } else { [string]$env:OPENVTS_LEGACY_DIR }
    $tuRes = Test-NakaLiveTargetUninstallerSafe -TargetDir $tDir -LegacyDir $lDir
    if (-not $tuRes.ok) {
        Write-Output ('TARGET_UNINST_ABORT: ' + $tuRes.reason)
        exit 11
    }
    Write-Output ('TARGET_UNINST_OK: ' + [string]$tuRes.kind)
    exit 0
}

if ($UninstallLegacyCommitPending) {
    $cTarget = if (-not [string]::IsNullOrWhiteSpace($UninstallLegacyTargetInstallDir)) { $UninstallLegacyTargetInstallDir } else { [string]$env:OPENVTS_LEGACY_TARGET_DIR }
    $cIdx = if (-not [string]::IsNullOrWhiteSpace($UninstallLegacyTxnIndexPath)) { $UninstallLegacyTxnIndexPath } else { [string]$env:OPENVTS_TXN_INDEX_PATH }
    $cOut = @(Invoke-NakaLiveCommitPendingTxn -TargetDir $cTarget -TxnIndexPath $cIdx -RequireHandoff:$UninstallLegacyRequireHandoff -SkipRegistryCheck:$UninstallLegacySkipRegistryCheck)
    $cCode = if ($cOut.Count -gt 0) { [int]$cOut[$cOut.Count - 1] } else { 1 }
    foreach ($line in $cOut) { if ($line -is [string]) { Write-Output $line } }
    exit $cCode
}

if ($UninstallLegacyRecoverOnly -or -not [string]::IsNullOrWhiteSpace($UninstallLegacyOpenVtsDir) -or -not [string]::IsNullOrWhiteSpace($env:OPENVTS_LEGACY_DIR)) {
    $legDir = if (-not [string]::IsNullOrWhiteSpace($UninstallLegacyOpenVtsDir)) { $UninstallLegacyOpenVtsDir } else { [string]$env:OPENVTS_LEGACY_DIR }
    $legUninst = if (-not [string]::IsNullOrWhiteSpace($UninstallLegacyRegUninstallString)) { $UninstallLegacyRegUninstallString } else { [string]$env:OPENVTS_LEGACY_UNINST_STR }
    $legTarget = if (-not [string]::IsNullOrWhiteSpace($UninstallLegacyTargetInstallDir)) { $UninstallLegacyTargetInstallDir } else { [string]$env:OPENVTS_LEGACY_TARGET_DIR }
    $legStage = if (-not [string]::IsNullOrWhiteSpace($UninstallLegacyStageDir)) { $UninstallLegacyStageDir } else { [string]$env:OPENVTS_LEGACY_STAGE_DIR }
    $legIdx = if (-not [string]::IsNullOrWhiteSpace($UninstallLegacyTxnIndexPath)) { $UninstallLegacyTxnIndexPath } else { [string]$env:OPENVTS_TXN_INDEX_PATH }
    $legRecDir = if (-not [string]::IsNullOrWhiteSpace($UninstallLegacyRecoverDir)) { $UninstallLegacyRecoverDir } else { [string]$env:OPENVTS_RECOVER_LEGACY_DIR }
    $legKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\OpenVTS-Live'
    if (-not [string]::IsNullOrWhiteSpace($UninstallLegacyRegKey)) { $legKey = $UninstallLegacyRegKey }
    elseif (-not [string]::IsNullOrWhiteSpace($env:OPENVTS_LEGACY_UNINST_KEY)) { $legKey = [string]$env:OPENVTS_LEGACY_UNINST_KEY }
    $legOut = @(Invoke-NakaLiveLegacyUninstall `
        -LegacyDir $legDir `
        -RecordedUninstallString $legUninst `
        -LegacyUninstRegKey $legKey `
        -LegacyAppPathsRegKey $UninstallLegacyAppPathsRegKey `
        -LegacySoftwareRegKey $UninstallLegacySoftwareRegKey `
        -ExpectedDisplayName $UninstallLegacyDisplayName `
        -TargetInstallDir $legTarget `
        -NewPayloadStageDir $legStage `
        -TxnIndexPath $legIdx `
        -RecoverLegacyDir $legRecDir `
        -SkipRegistryCheck:$UninstallLegacySkipRegistryCheck `
        -SkipProcessKill:$UninstallLegacySkipProcessKill `
        -VerifyIdentityOnly:$UninstallLegacyVerifyIdentityOnly `
        -RecoverOnly:$UninstallLegacyRecoverOnly `
        -DeferCommit:$UninstallLegacyDeferCommit `
        -BackupShortcuts:$UninstallLegacyBackupShortcuts)
    $legCode = 1
    if ($legOut.Count -gt 0) { $legCode = [int]$legOut[$legOut.Count - 1] }
    foreach ($line in $legOut) {
        if ($line -is [string]) { Write-Output $line }
    }
    exit $legCode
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
